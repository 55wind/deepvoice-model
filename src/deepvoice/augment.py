"""학습 시 증강.

목적은 두 가지다.

1. **생성기 고유 단서를 못 쓰게 만든다.**
   홀드아웃 실험에서 voice EER 이 0.079(같은 생성기) → 0.390(다른 생성기)로
   무너졌다. 모델이 "가짜 음성"이 아니라 vocos 의 지문을 외운 결과다.
   전역 스펙트럼 기울기·레벨·대역폭 같은 저수준 단서를 무작위로 흔들면
   그런 지문에 기댈 수 없게 된다.

2. **평가 도메인을 흉내낸다.**
   평가셋은 MP3/WAV/FLAC 이 섞여 있고 전화채널이 포함된다고 명시되어 있다.
   학습을 전부 깨끗한 WAV 로 하면 그 자체가 도메인 갭이 된다.

주의: 증강은 **진짜와 가짜에 똑같이** 적용해야 한다. 한쪽에만 걸면
그것이 새로운 지름길이 된다.
"""

from __future__ import annotations

import numpy as np

SR = 16_000


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def random_gain(x: np.ndarray, rng, lo_db: float = -12.0, hi_db: float = 6.0) -> np.ndarray:
    """레벨 단서 제거. 보코더 출력이 조용하다는 것 같은 단서를 무의미하게 만든다."""
    g = 10 ** (rng.uniform(lo_db, hi_db) / 20)
    return (x * g).astype(np.float32)


def random_tilt(x: np.ndarray, rng, max_db: float = 6.0) -> np.ndarray:
    """스펙트럼 기울기를 무작위로 흔든다.

    vocos 재합성물은 2-5kHz 가 원본보다 1.5~1.6배 강했다. 그 전역 기울기 하나로
    진위가 갈리면 다른 생성기에서 무너진다. 1차 필터로 기울기를 흔들어 없앤다.
    """
    slope_db = rng.uniform(-max_db, max_db)
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    # 0Hz 에서 나이퀴스트까지 선형으로 slope_db 만큼 기울인다.
    gain_db = slope_db * (f / (SR / 2))
    X = X * (10 ** (gain_db / 20))
    return np.fft.irfft(X, n=n).astype(np.float32)


def random_bandlimit(x: np.ndarray, rng, p: float = 0.5) -> np.ndarray:
    """대역 제한. 전화채널(300-3400Hz)과 일반 대역을 섞는다."""
    if rng.random() > p:
        return x
    lo = rng.choice([0.0, 100.0, 300.0])
    hi = rng.choice([3400.0, 4000.0, 6000.0, 7500.0])
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n=n).astype(np.float32)


def add_noise(x: np.ndarray, rng, snr_db_range=(10.0, 40.0), p: float = 0.5) -> np.ndarray:
    if rng.random() > p:
        return x
    snr = rng.uniform(*snr_db_range)
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise *= _rms(x) / (10 ** (snr / 20)) / (_rms(noise) or 1.0)
    return (x + noise).astype(np.float32)


def mp3_roundtrip(x: np.ndarray, rng, p: float = 0.4) -> np.ndarray:
    """MP3 재압축. 평가셋에 MP3 가 섞여 있다.

    libsndfile 1.2 가 MP3 쓰기를 지원하므로 ffmpeg 없이 된다.
    실패하면 원본을 그대로 돌려준다 (증강은 최선 노력).
    """
    if rng.random() > p:
        return x
    try:
        import io

        import soundfile as sf

        buf = io.BytesIO()
        peak = float(np.max(np.abs(x))) or 1.0
        sf.write(buf, (x / peak * 0.95).astype(np.float32), SR,
                 format="MP3")
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32", always_2d=False)
        y = np.asarray(y)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return (y[: len(x)] * peak).astype(np.float32)
    except Exception:
        return x


def clip_distort(x: np.ndarray, rng, p: float = 0.2) -> np.ndarray:
    if rng.random() > p:
        return x
    t = rng.uniform(0.3, 0.9) * (float(np.max(np.abs(x))) or 1.0)
    return np.clip(x, -t, t).astype(np.float32)


def augment(x: np.ndarray, rng) -> np.ndarray:
    """학습용 증강 체인. 진짜·가짜에 동일하게 적용할 것."""
    x = random_tilt(x, rng)
    x = random_bandlimit(x, rng)
    x = add_noise(x, rng)
    x = mp3_roundtrip(x, rng)
    x = clip_distort(x, rng)
    x = random_gain(x, rng)
    peak = float(np.max(np.abs(x)))
    if peak > 0.99:
        x = x / peak * 0.99
    return x.astype(np.float32)
