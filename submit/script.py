"""DACON 236749 제출 추론 스크립트.

평가 서버가 submit.zip 을 풀고 이 파일을 그대로 실행한다:

    ./model/              가중치 (panns/, head_mel.pt)
    ./script.py           이 파일
    ./requirements.txt
    ./data/               읽기 전용 평가 데이터 (test/ + sample_submission.csv)
    ./output/             여기에 submission.csv 를 써야 함

제약: 인터넷 차단, 추론 60분/1,200파일, 파일 단위 독립 예측.

구성 (하이브리드)
  - VOICE_PRESENT / MUSIC_PRESENT : **PANNs Cnn14** (Apache-2.0)
    리더보드 실측 CPS 0.98932. 자체 헤드보다 확실히 낫다.
  - FILE / VOICE / MUSIC _FAKE_PROB : **자체 학습 멀티헤드 CNN**
    log-mel + CNN, 생성기 홀드아웃 기준 ADS 0.7950 (file .190 / voice .131 / music .280).

  존재 여부를 PANNs 로 고정하면 이번 제출의 점수 변화가 곧 ADS 변화가 되어
  로컬 검증셋과 리더보드 사이의 오프셋을 깨끗하게 잴 수 있다.

비상업 라이선스 자산은 포함하지 않는다 (DF-Arena 1B 미사용).
전처리는 scripts/train_head.py 와 **정확히 같아야 한다**. 다르면 학습한 것과
다른 입력을 주게 된다.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
PANNS_DIR = MODEL_DIR / "panns"
HEAD_PATH = MODEL_DIR / "head_mel.pt"
W2V2_DIR = MODEL_DIR / "w2v2"
W2V2_HEAD = MODEL_DIR / "head_w2v2.pt"
OUTPUT_DIR = ROOT / "output"

TARGET_SR = 16_000
PANNS_SR = 32_000
SEG = 64_600                      # train_head.py 와 동일
N_FFT, HOP = 1024, 256            # train_head.py 와 동일
SILENCE_RMS = 1e-5
MAX_SEGMENTS = 12

AUDIO_EXTS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"}
PRED_COLUMNS = ["FILE_FAKE_PROB", "VOICE_FAKE_PROB", "MUSIC_FAKE_PROB",
                "VOICE_PRESENT_PROB", "MUSIC_PRESENT_PROB"]
NEUTRAL = 0.5
START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 경로

def find_test_dir() -> Path:
    for c in (ROOT / "data" / "test", ROOT / "open" / "data" / "test",
              ROOT / "data" / "open" / "test", ROOT / "test", ROOT / "data"):
        if c.is_dir() and any(p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()):
            return c
    for c in sorted(ROOT.rglob("*")):
        if c.is_dir() and c.name != "model" and any(
                p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()):
            return c
    raise FileNotFoundError("평가 오디오를 찾지 못했다")


def read_sample_submission() -> tuple[list[str], list[str] | None]:
    for c in (ROOT / "data" / "sample_submission.csv",
              ROOT / "open" / "data" / "sample_submission.csv",
              ROOT / "sample_submission.csv"):
        if c.is_file():
            with c.open("r", encoding="utf-8-sig", newline="") as f:
                rd = csv.DictReader(f)
                cols = [x.strip() for x in (rd.fieldnames or []) if x.strip()]
                ids = [str(r[rd.fieldnames[0]]).strip() for r in rd]
            log(f"컬럼 {cols}")
            return cols, ids
    hits = list(ROOT.rglob("sample_submission.csv"))
    if hits:
        with hits[0].open("r", encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            cols = [x.strip() for x in (rd.fieldnames or []) if x.strip()]
            ids = [str(r[rd.fieldnames[0]]).strip() for r in rd]
        return cols, ids
    return ["ID"] + PRED_COLUMNS, None


# ---------------------------------------------------------------- 오디오

def load_audio(path: Path) -> np.ndarray:
    try:
        import soundfile as sf
        w, sr = sf.read(str(path), always_2d=False, dtype="float32")
        w = np.asarray(w)
    except Exception:
        import librosa
        w, sr = librosa.load(str(path), sr=None, mono=True)
        w = np.asarray(w)
    if w.ndim > 1:
        w = w.mean(axis=1)
    w = w.astype(np.float32, copy=False)
    if int(sr) != TARGET_SR:
        try:
            import soxr
            w = soxr.resample(w, int(sr), TARGET_SR).astype(np.float32)
        except Exception:
            import librosa
            w = librosa.resample(w, orig_sr=int(sr), target_sr=TARGET_SR).astype(np.float32)
    return w


def segment_starts(n: int) -> list[int]:
    if n <= SEG:
        return [0]
    last = n - SEG
    st = list(range(0, last + 1, SEG))
    if st[-1] != last:
        st.append(last)
    if len(st) > MAX_SEGMENTS:
        idx = np.linspace(0, len(st) - 1, MAX_SEGMENTS).round().astype(int)
        st = [st[i] for i in dict.fromkeys(idx)]
    return st


def take_segment(w: np.ndarray, s: int) -> np.ndarray:
    if w.size < SEG:
        return np.tile(w, SEG // max(w.size, 1) + 1)[:SEG].astype(np.float32)
    return w[s:s + SEG].astype(np.float32, copy=False)


# ---------------------------------------------------------------- 모델

def build_head(n_mels: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 5),
    )


class FakeModel:
    """자체 학습 멀티헤드. 세그먼트별 로짓을 평균해 파일 확률을 낸다."""

    def __init__(self) -> None:
        self.model = None
        try:
            import torch
            ck = torch.load(str(HEAD_PATH), map_location="cpu", weights_only=False)
            self.n_mels = int(ck["n_mels"])
            self.mu, self.sd = float(ck["mu"]), float(ck["sd"])
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            m = build_head(self.n_mels)
            m.load_state_dict(ck["state_dict"])
            self.model = m.to(self.device).eval()
            log(f"판별기 로드 ({self.device}) n_mels={self.n_mels}")
        except Exception:
            log("판별기 로드 실패 → 진위는 중립값\n" + traceback.format_exc())

    def predict(self, w: np.ndarray) -> dict[str, float]:
        if self.model is None:
            return {c: NEUTRAL for c in PRED_COLUMNS[:3]}
        import librosa
        import torch

        feats = []
        for s in segment_starts(w.size):
            seg = take_segment(w, s)
            m = librosa.feature.melspectrogram(y=seg, sr=TARGET_SR, n_fft=N_FFT,
                                               hop_length=HOP, n_mels=self.n_mels)
            feats.append(librosa.power_to_db(m, ref=np.max).astype(np.float32))
        x = (np.stack(feats) - self.mu) / self.sd
        with torch.inference_mode():
            xb = torch.from_numpy(x).unsqueeze(1).to(self.device)
            logits = self.model(xb).float().mean(0)      # 세그먼트 로짓 평균
            p = torch.sigmoid(logits).cpu().numpy()
        return {"FILE_FAKE_PROB": float(p[0]),
                "VOICE_FAKE_PROB": float(p[1]),
                "MUSIC_FAKE_PROB": float(p[2])}


class W2V2Model:
    """동결 wav2vec2-xls-r-300m (Apache-2.0) + 학습된 헤드.

    log-mel CNN 이 음성에서 EER 0.306 인데 이 모델은 0.101 이다.
    반대로 음악은 log-mel 이 0.139, 이쪽이 0.375 다. 음성 자기지도 표현이라
    음악 아티팩트를 못 본다. 그래서 **축별로 나눠 쓴다** (main 참고).
    """

    def __init__(self) -> None:
        self.model = None
        try:
            import torch
            import torch.nn as nn
            from transformers import AutoModel

            ck = torch.load(str(W2V2_HEAD), map_location="cpu", weights_only=False)
            self.mu, self.sd = ck["mu"], ck["sd"]
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.backbone = AutoModel.from_pretrained(str(W2V2_DIR)).to(self.device).eval()
            dim = self.backbone.config.hidden_size
            h = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 5))
            h.load_state_dict(ck["state_dict"])
            self.model = h.to(self.device).eval()
            log(f"wav2vec2 로드 ({self.device}) dim={dim}")
        except Exception:
            log("wav2vec2 로드 실패 → log-mel 만 사용\n" + traceback.format_exc())

    def predict(self, w: np.ndarray) -> dict[str, float] | None:
        if self.model is None:
            return None
        import torch

        segs = []
        for s in segment_starts(w.size):
            x = take_segment(w, s)
            segs.append(((x - x.mean()) / (x.std() + 1e-7)).astype(np.float32))
        with torch.inference_mode():
            xb = torch.from_numpy(np.stack(segs)).to(self.device)
            hid = self.backbone(xb).last_hidden_state.mean(dim=1).float().cpu().numpy()
            hid = (hid - self.mu) / self.sd
            lg = self.model(torch.from_numpy(hid.astype(np.float32)).to(self.device))
            p = torch.sigmoid(lg.float().mean(0)).cpu().numpy()
        return {"FILE_FAKE_PROB": float(p[0]), "VOICE_FAKE_PROB": float(p[1]),
                "MUSIC_FAKE_PROB": float(p[2])}


class PresenceModel:
    """PANNs Cnn14 (Apache-2.0). 리더보드 실측 CPS 0.98932."""

    def __init__(self) -> None:
        self.model = None
        try:
            import torch
            src = PANNS_DIR / "class_labels_indices.csv"
            dst = Path.home() / "panns_data" / "class_labels_indices.csv"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copy2(src, dst)
            from panns_inference import AudioTagging, labels
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AudioTagging(
                checkpoint_path=str(PANNS_DIR / "Cnn14_mAP=0.431.pth"),
                device=self.device)
            g = json.loads((PANNS_DIR / "component_labels.json").read_text(encoding="utf-8"))
            idx = {n: i for i, n in enumerate(labels)}
            self.vi = [idx[n] for n in g["voice"] if n in idx]
            self.mi = [idx[n] for n in g["music"] if n in idx]
            log(f"PANNs 로드 ({self.device})")
        except Exception:
            log("PANNs 로드 실패 → 존재 여부는 중립값\n" + traceback.format_exc())

    def predict(self, w: np.ndarray) -> tuple[float, float]:
        if self.model is None:
            return NEUTRAL, NEUTRAL
        if float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0, 0.0
        import librosa
        segs = [librosa.resample(take_segment(w, s), orig_sr=TARGET_SR,
                                 target_sr=PANNS_SR, res_type="soxr_hq").astype(np.float32)
                for s in segment_starts(w.size)]
        pr, _ = self.model.inference(np.stack(segs))
        return (float(pr[:, self.vi].max()) if self.vi else NEUTRAL,
                float(pr[:, self.mi].max()) if self.mi else NEUTRAL)


# ---------------------------------------------------------------- 메인

def main() -> int:
    test_dir = find_test_dir()
    columns, wanted = read_sample_submission()
    id_col = columns[0]

    files = {p.stem: p for p in sorted(test_dir.iterdir())
             if p.suffix.lower() in AUDIO_EXTS}
    log(f"오디오 {len(files)}개 @ {test_dir}")
    order = wanted if wanted else sorted(files)
    extra = [i for i in files if i not in set(order)]
    if extra:
        order = list(order) + sorted(extra)

    presence, fake, w2v2 = PresenceModel(), FakeModel(), W2V2Model()
    load_done = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, infer_start = [], time.time()
    for i, sid in enumerate(order, 1):
        vals = {c: NEUTRAL for c in PRED_COLUMNS}
        p = files.get(sid)
        if p is not None:
            try:
                w = load_audio(p)
                vals.update(fake.predict(w))
                # 축별로 강한 쪽을 쓴다. 검증셋(미지 생성기 4종) 실측:
                #   voice  log-mel .306 / w2v2 .101  → w2v2
                #   music  log-mel .139 / w2v2 .375  → log-mel
                #   file   각각 .208/.235, 평균이 .180 으로 둘보다 낫다 → 평균
                wp = w2v2.predict(w)
                if wp is not None:
                    vals["VOICE_FAKE_PROB"] = wp["VOICE_FAKE_PROB"]
                    vals["FILE_FAKE_PROB"] = (vals["FILE_FAKE_PROB"]
                                              + wp["FILE_FAKE_PROB"]) / 2
                v, m = presence.predict(w)
                vals["VOICE_PRESENT_PROB"] = v
                vals["MUSIC_PRESENT_PROB"] = m
            except Exception:
                log(f"{p.name} 실패 → 중립값\n" + traceback.format_exc())
        row = {id_col: sid}
        row.update({c: round(float(np.clip(vals.get(c, NEUTRAL), 0, 1)), 10)
                    for c in columns[1:]})
        rows.append(row)
        if i % 100 == 0 or i == len(order):
            log(f"{i}/{len(order)}")

    out = OUTPUT_DIR / "submission.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=columns)
        wtr.writeheader()
        wtr.writerows(rows)

    el = time.time() - infer_start
    log(f"저장 완료: {out} ({len(rows)}행)")
    log(f"TIMING load={load_done - START:.2f}s infer={el:.2f}s "
        f"files={len(rows)} per_file={el / max(len(rows), 1):.3f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
