"""DACON 236749 제출 추론 스크립트.

평가 서버가 submit.zip을 풀고 이 파일을 그대로 실행한다. 실행 시점의 트리:

    ./model/              참가자 가중치
    ./script.py           이 파일
    ./requirements.txt
    ./data/               읽기 전용 평가 데이터 (test/ + sample_submission.csv)
    ./output/             여기에 submission.csv를 써야 함

제약:
  - 인터넷 차단. 모델·설정은 전부 model/ 안에 들어 있어야 한다.
  - 추론 60분 / 1,200파일 → 파일당 약 3초.
  - 파일 단위 독립 예측. 다른 파일의 통계로 보정하면 실격.

이 파일은 self-contained다. src/ 를 import하지 않는다.
"""

from __future__ import annotations

import csv
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
OUTPUT_DIR = ROOT / "output"
TARGET_SR = 16_000
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus"}

DEFAULT_PRED_COLUMNS = [
    "FILE_FAKE_PROB",
    "VOICE_FAKE_PROB",
    "MUSIC_FAKE_PROB",
    "VOICE_PRESENT_PROB",
    "MUSIC_PRESENT_PROB",
]

START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 경로 탐색

def find_test_dir() -> Path:
    """평가 데이터 디렉토리를 찾는다.

    대회 문서가 data/ 와 open/ 를 혼용해서 쓰므로 후보를 순서대로 본다.
    """
    candidates = [
        ROOT / "data" / "test",
        ROOT / "open" / "data" / "test",
        ROOT / "data" / "open" / "test",
        ROOT / "test",
        ROOT / "data",
    ]
    for c in candidates:
        if c.is_dir() and any(p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()):
            return c
    # 최후 수단: 오디오가 들어 있는 아무 디렉토리나 재귀 탐색.
    for c in sorted(ROOT.rglob("*")):
        if c.is_dir() and c.name != "model" and any(
            p.suffix.lower() in AUDIO_EXTS for p in c.iterdir()
        ):
            return c
    raise FileNotFoundError(f"평가 오디오를 찾지 못했다. 트리: {[p.name for p in ROOT.iterdir()]}")


def find_sample_submission() -> Path | None:
    for c in [
        ROOT / "data" / "sample_submission.csv",
        ROOT / "open" / "data" / "sample_submission.csv",
        ROOT / "sample_submission.csv",
    ]:
        if c.is_file():
            return c
    hits = list(ROOT.rglob("sample_submission.csv"))
    return hits[0] if hits else None


def read_columns(sample_path: Path | None) -> list[str]:
    """제출 컬럼 순서는 공식 sample_submission.csv를 그대로 따른다."""
    if sample_path is None:
        log("sample_submission.csv 없음 → 기본 컬럼 순서 사용")
        return ["ID"] + DEFAULT_PRED_COLUMNS
    with sample_path.open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    header = [h.strip() for h in header if h.strip()]
    log(f"컬럼 순서: {header}")
    return header


# ---------------------------------------------------------------- 오디오 로딩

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

            wav = librosa.resample(wav, orig_sr=int(native_sr), target_sr=sr).astype(np.float32)
    return wav


# ---------------------------------------------------------------- 예측기

class Predictor:
    """model/ 안의 가중치를 로드해 5개 확률을 예측한다.

    아직 학습된 모델이 없으면 중립값(0.5)을 낸다. 스캐폴드 단계에서 제출
    파이프라인 자체를 검증하기 위한 것이고, 실제 점수는 나오지 않는다.
    """

    def __init__(self) -> None:
        self.model = None
        self.device = "cpu"
        ckpts = sorted(MODEL_DIR.glob("*.pt")) + sorted(MODEL_DIR.glob("*.pth"))
        if not ckpts:
            log("model/ 에 체크포인트 없음 → 중립값(0.5) 폴백")
            return
        try:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = torch.jit.load(str(ckpts[0]), map_location=self.device)
            self.model.eval()
            log(f"모델 로드: {ckpts[0].name} on {self.device}")
        except Exception:
            log("모델 로드 실패 → 중립값 폴백\n" + traceback.format_exc())
            self.model = None

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        if self.model is None:
            return {c: 0.5 for c in DEFAULT_PRED_COLUMNS}

        import torch

        with torch.inference_mode():
            x = torch.from_numpy(wav).float().unsqueeze(0).to(self.device)
            out = self.model(x)
            if isinstance(out, dict):
                probs = {k: float(v.squeeze()) for k, v in out.items()}
            else:
                v = torch.sigmoid(out).squeeze().tolist()
                probs = dict(zip(DEFAULT_PRED_COLUMNS, v))

        # 규칙: 음성/음악 중 하나라도 FAKE면 파일 전체가 FAKE.
        # 파일 확률을 성분 확률과 모순 없게 맞춰 준다.
        if "FILE_FAKE_PROB" not in probs:
            vf = probs.get("VOICE_FAKE_PROB", 0.0) * probs.get("VOICE_PRESENT_PROB", 1.0)
            mf = probs.get("MUSIC_FAKE_PROB", 0.0) * probs.get("MUSIC_PRESENT_PROB", 1.0)
            probs["FILE_FAKE_PROB"] = 1.0 - (1.0 - vf) * (1.0 - mf)
        return {c: float(np.clip(probs.get(c, 0.5), 0.0, 1.0)) for c in DEFAULT_PRED_COLUMNS}


# ---------------------------------------------------------------- 메인

def main() -> int:
    test_dir = find_test_dir()
    sample_path = find_sample_submission()
    columns = read_columns(sample_path)
    id_col = columns[0]

    files = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    log(f"평가 오디오 {len(files)}개 @ {test_dir}")
    if not files:
        raise FileNotFoundError(f"{test_dir} 에 오디오가 없다")

    predictor = Predictor()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "submission.csv"

    rows = []
    for i, path in enumerate(files, 1):
        try:
            wav = load_audio(path)
            probs = predictor.predict(wav)
        except Exception:
            # 한 파일이 죽어도 전체 제출을 날리지 않는다. 중립값으로 채운다.
            log(f"{path.name} 실패 → 중립값\n" + traceback.format_exc())
            probs = {c: 0.5 for c in DEFAULT_PRED_COLUMNS}
        row = {id_col: path.stem}
        row.update({c: probs.get(c, 0.5) for c in columns[1:]})
        rows.append(row)
        if i % 100 == 0 or i == len(files):
            log(f"{i}/{len(files)}")

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    log(f"저장 완료: {out_path} ({len(rows)}행 x {len(columns)}컬럼)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
