"""오디오 디코딩 유틸 (학습용).

평가 데이터는 MP3 / WAV / FLAC이 섞여 있고 전부 16 kHz로 표준화되어 있다.
디코더는 확장자에 관계없이 mono float32 파형을 돌려줘야 한다.

주의: ``submit/script.py``는 self-contained여야 하므로 이 모듈을 import하지
않고 같은 로직을 복제해 갖고 있다. 여기를 고치면 script.py도 같이 고칠 것.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TARGET_SR = 16_000


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """mono float32 파형을 반환한다. 실패하면 예외 대신 빈 배열이 아니라 raise."""
    path = str(path)
    wav, native_sr = _decode(path)

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32, copy=False)

    if native_sr != sr:
        wav = resample(wav, native_sr, sr)
    return wav


def _decode(path: str) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        wav, native_sr = sf.read(path, always_2d=False, dtype="float32")
        return np.asarray(wav), int(native_sr)
    except Exception:
        # libsndfile이 못 읽는 컨테이너(일부 MP3 등)는 librosa/audioread 경유.
        import librosa

        wav, native_sr = librosa.load(path, sr=None, mono=False)
        return np.asarray(wav).T if np.asarray(wav).ndim > 1 else np.asarray(wav), int(native_sr)


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    try:
        import soxr

        return soxr.resample(wav, orig_sr, target_sr).astype(np.float32)
    except Exception:
        import librosa

        return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def segment(wav: np.ndarray, seg_len: int, hop: int | None = None) -> list[np.ndarray]:
    """파일을 세그먼트로 자른다.

    대회 규칙상 한 파일을 세그먼트로 나눠 추론하고 종합하는 것은 허용된다.
    (다른 파일의 정보를 쓰는 것만 금지)
    """
    hop = hop or seg_len
    if len(wav) <= seg_len:
        return [np.pad(wav, (0, max(0, seg_len - len(wav))))]
    out = []
    for start in range(0, len(wav) - seg_len + 1, hop):
        out.append(wav[start : start + seg_len])
    tail = wav[-seg_len:]
    if not np.array_equal(tail, out[-1]):
        out.append(tail)
    return out
