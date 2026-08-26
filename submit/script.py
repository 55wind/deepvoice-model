"""DACON 236749 제출 추론 스크립트.

평가 서버가 submit.zip 을 풀고 이 파일을 그대로 실행한다. 실행 시점의 트리:

    ./model/              참가자 가중치
    ./script.py           이 파일
    ./requirements.txt
    ./data/               읽기 전용 평가 데이터 (test/ + sample_submission.csv)
    ./output/             여기에 submission.csv 를 써야 함

제약:
  - 인터넷 차단. 모델·설정은 전부 model/ 안에 들어 있어야 한다.
  - 추론 60분 / 1,200파일 → 파일당 약 3초.
  - 파일 단위 독립 예측. 다른 파일의 통계로 보정하면 실격.

현재 단계에서 무엇을 예측하는가
  - VOICE_PRESENT / MUSIC_PRESENT : PANNs Cnn14 (Apache-2.0) 로 실제 예측한다.
    총점의 10%(CPS)를 차지하며 zero-shot 으로 바로 점수가 난다.
  - FILE / VOICE / MUSIC _FAKE_PROB : 아직 학습된 판별기가 없어 중립값을 낸다.
    EER 은 순위 기반이므로 상수는 정확히 0.5 가 된다.

왜 DF-Arena 1B 를 쓰지 않는가
  공식 베이스라인에 들어 있지만 비상업 라이선스이고 파생물에도 그 제한이 전이된다.
  대회 동의사항의 "수상작 저작권 독점 귀속" 및 "제한 없는 권리 표명" 조항과 충돌한다.
  자세한 근거는 docs/baseline_analysis.md §4.
  진위 판별은 Apache-2.0 백본(facebook/wav2vec2-xls-r-1b)을 자체 데이터로
  파인튜닝해 채운다.

이 파일은 self-contained 다. src/ 를 import 하지 않는다.
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# 추론에는 model/ 안의 로컬 파일만 쓴다. 평가 서버는 인터넷이 막혀 있다.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
PANNS_DIR = MODEL_DIR / "panns"
OUTPUT_DIR = ROOT / "output"

TARGET_SR = 16_000
PANNS_SR = 32_000
SEGMENT_SAMPLES = 64_600          # 16kHz 기준 4.04초. 평가 데이터 최소 길이가 4초다.
SILENCE_RMS = 1e-5
MAX_SEGMENTS = 16                 # 1분 파일이면 15개. 시간 예산 방어용 상한.

AUDIO_EXTS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"}

DEFAULT_PRED_COLUMNS = [
    "FILE_FAKE_PROB",
    "VOICE_FAKE_PROB",
    "MUSIC_FAKE_PROB",
    "VOICE_PRESENT_PROB",
    "MUSIC_PRESENT_PROB",
]
NEUTRAL_FAKE = 0.5

START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 경로 탐색

def find_test_dir() -> Path:
    """평가 데이터 디렉토리를 찾는다.

    데이터·평가 탭 구조도는 data/test 다. 규칙 탭에만 open/ 이라는 표기가
    한 번 나오는데 공식 베이스라인도 data/test 를 쓴다. 그래도 방어적으로 본다.
    """
    for c in (ROOT / "data" / "test", ROOT / "open" / "data" / "test",
              ROOT / "data" / "open" / "test", ROOT / "test", ROOT / "data"):
        if c.is_dir() and any(p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()):
            return c
    for c in sorted(ROOT.rglob("*")):
        if c.is_dir() and c.name != "model" and any(
            p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()
        ):
            return c
    raise FileNotFoundError(
        f"평가 오디오를 찾지 못했다. 트리: {[p.name for p in ROOT.iterdir()]}")


def find_sample_submission() -> Path | None:
    for c in (ROOT / "data" / "sample_submission.csv",
              ROOT / "open" / "data" / "sample_submission.csv",
              ROOT / "sample_submission.csv"):
        if c.is_file():
            return c
    hits = list(ROOT.rglob("sample_submission.csv"))
    return hits[0] if hits else None


def read_sample_submission(path: Path | None) -> tuple[list[str], list[str] | None]:
    """(컬럼 순서, ID 순서). 공식 파일에는 BOM 이 있어 utf-8-sig 로 읽는다."""
    if path is None:
        log("sample_submission.csv 없음 → 기본 컬럼 순서 사용")
        return ["ID"] + DEFAULT_PRED_COLUMNS, None
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = [c.strip() for c in (reader.fieldnames or []) if c.strip()]
        ids = [str(r[reader.fieldnames[0]]).strip() for r in reader]
    log(f"컬럼 순서: {columns}")
    log(f"제출 양식 ID {len(ids)}개")
    return columns, ids


# ---------------------------------------------------------------- 오디오

def load_audio(path: Path, sr: int = TARGET_SR) -> np.ndarray:
    try:
        import soundfile as sf

        wav, native_sr = sf.read(str(path), always_2d=False, dtype="float32")
        wav = np.asarray(wav)
    except Exception:
        import librosa

        wav, native_sr = librosa.load(str(path), sr=None, mono=True)
        wav = np.asarray(wav)

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32, copy=False)

    if int(native_sr) != sr:
        try:
            import soxr

            wav = soxr.resample(wav, int(native_sr), sr).astype(np.float32)
        except Exception:
            import librosa

            wav = librosa.resample(wav, orig_sr=int(native_sr),
                                   target_sr=sr).astype(np.float32)
    return wav


def segment_starts(n: int) -> list[int]:
    if n <= SEGMENT_SAMPLES:
        return [0]
    last = n - SEGMENT_SAMPLES
    starts = list(range(0, last + 1, SEGMENT_SAMPLES))
    if starts[-1] != last:
        starts.append(last)
    if len(starts) > MAX_SEGMENTS:            # 균등하게 솎아낸다
        idx = np.linspace(0, len(starts) - 1, MAX_SEGMENTS).round().astype(int)
        starts = [starts[i] for i in dict.fromkeys(idx)]
    return starts


def take_segment(wav: np.ndarray, start: int) -> np.ndarray:
    if wav.size < SEGMENT_SAMPLES:
        reps = SEGMENT_SAMPLES // max(wav.size, 1) + 1
        return np.tile(wav, reps)[:SEGMENT_SAMPLES].astype(np.float32)
    return wav[start:start + SEGMENT_SAMPLES].astype(np.float32, copy=False)


# ---------------------------------------------------------------- 존재 여부

class PresenceModel:
    """PANNs Cnn14 로 음성/음악 존재 확률을 낸다 (Apache-2.0)."""

    def __init__(self) -> None:
        self.model = None
        self.voice_idx: list[int] = []
        self.music_idx: list[int] = []
        try:
            import json

            import torch

            # panns_inference 는 라벨 파일을 ~/panns_data 에서 찾는다.
            src = PANNS_DIR / "class_labels_indices.csv"
            dst = Path.home() / "panns_data" / "class_labels_indices.csv"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copy2(src, dst)

            from panns_inference import AudioTagging, labels

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AudioTagging(
                checkpoint_path=str(PANNS_DIR / "Cnn14_mAP=0.431.pth"),
                device=self.device,
            )
            groups = json.loads(
                (PANNS_DIR / "component_labels.json").read_text(encoding="utf-8"))
            index = {name: i for i, name in enumerate(labels)}
            self.voice_idx = [index[n] for n in groups["voice"] if n in index]
            self.music_idx = [index[n] for n in groups["music"] if n in index]
            log(f"PANNs 로드 완료 ({self.device}) "
                f"voice {len(self.voice_idx)}개 / music {len(self.music_idx)}개 라벨")
        except Exception:
            log("PANNs 로드 실패 → 존재 여부도 중립값\n" + traceback.format_exc())
            self.model = None

    def predict(self, wav: np.ndarray) -> tuple[float, float]:
        if self.model is None:
            return NEUTRAL_FAKE, NEUTRAL_FAKE
        if float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)))) < SILENCE_RMS:
            return 0.0, 0.0

        import librosa

        segs = []
        for s in segment_starts(wav.size):
            seg = take_segment(wav, s)
            segs.append(librosa.resample(seg, orig_sr=TARGET_SR,
                                         target_sr=PANNS_SR,
                                         res_type="soxr_hq").astype(np.float32))
        batch = np.stack(segs)
        preds, _ = self.model.inference(batch)
        voice = float(preds[:, self.voice_idx].max()) if self.voice_idx else NEUTRAL_FAKE
        music = float(preds[:, self.music_idx].max()) if self.music_idx else NEUTRAL_FAKE
        return voice, music


# ---------------------------------------------------------------- 메인

def main() -> int:
    test_dir = find_test_dir()
    columns, wanted_ids = read_sample_submission(find_sample_submission())
    id_col = columns[0]

    files = {p.stem: p for p in sorted(test_dir.iterdir())
             if p.suffix.lower() in AUDIO_EXTS}
    log(f"평가 오디오 {len(files)}개 @ {test_dir}")
    if not files:
        raise FileNotFoundError(f"{test_dir} 에 오디오가 없다")

    # 출력 순서는 제출 양식을 따른다. 양식이 없으면 파일명 순.
    order = wanted_ids if wanted_ids else sorted(files)
    missing = [i for i in order if i not in files]
    if missing:
        log(f"주의: 양식에 있으나 오디오가 없는 ID {len(missing)}개 (중립값 처리)")
    extra = [i for i in files if i not in set(order)]
    if extra:
        log(f"주의: 오디오에만 있는 ID {len(extra)}개 → 뒤에 덧붙인다")
        order = list(order) + sorted(extra)

    presence = PresenceModel()
    load_done = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "submission.csv"

    rows = []
    infer_start = time.time()
    for i, sid in enumerate(order, 1):
        v = m = NEUTRAL_FAKE
        path = files.get(sid)
        if path is not None:
            try:
                v, m = presence.predict(load_audio(path))
            except Exception:
                # 한 파일이 죽어도 제출 전체를 날리지 않는다.
                log(f"{path.name} 실패 → 중립값\n" + traceback.format_exc())
        values = {
            "FILE_FAKE_PROB": NEUTRAL_FAKE,
            "VOICE_FAKE_PROB": NEUTRAL_FAKE,
            "MUSIC_FAKE_PROB": NEUTRAL_FAKE,
            "VOICE_PRESENT_PROB": float(np.clip(v, 0.0, 1.0)),
            "MUSIC_PRESENT_PROB": float(np.clip(m, 0.0, 1.0)),
        }
        row = {id_col: sid}
        row.update({c: round(values.get(c, NEUTRAL_FAKE), 10) for c in columns[1:]})
        rows.append(row)
        if i % 100 == 0 or i == len(order):
            log(f"{i}/{len(order)}")

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    log(f"저장 완료: {out_path} ({len(rows)}행 x {len(columns)}컬럼)")
    # 시간 예산 검증용. 고정비용(모델 로딩)과 파일당 비용을 분리해서 남긴다.
    infer_elapsed = time.time() - infer_start
    log(f"TIMING load={load_done - START:.2f}s "
        f"infer={infer_elapsed:.2f}s files={len(rows)} "
        f"per_file={infer_elapsed / max(len(rows), 1):.3f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
