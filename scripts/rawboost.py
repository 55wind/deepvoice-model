"""RawBoost — 안티스푸핑 일반화를 위한 원시 파형 증강.

왜 이게 필요한가 (2026-09-06)
  이틀 반 동안 헤드를 다섯 번 학습해 다섯 번 다 리더보드에서 졌다. 그런데
  **잘 맞출수록 더 크게 졌다.**

      head_gen1    약하게 맞춤     실제 +0.004
      head_pm      더 맞춤         실제 −0.004
      head_voice1  가장 잘 맞춤    실제 −0.025   (로컬은 54% 개선이었다)

  원인은 **증강이 하나도 없다**는 것이다. 깨끗한 무증강 오디오의 특징으로
  학습하니 헤드가 우리 오디오의 잡음 특성(채널·코덱·기기)을 외운다. 평가셋은
  그 특성이 다르므로 잘 외울수록 더 크게 어긋난다.

  문헌의 표준은 정반대다.

      구조   wav2vec2 프론트엔드 + AASIST 백엔드 (SSL 을 파인튜닝)
      증강   RawBoost 가 일반화의 핵심 레버 — ASVspoof 2021 LA 에서 상대 27%

  RawBoost 는 외부 데이터가 필요 없고 **전화통신 시나리오를 겨냥해 설계**됐다.
  평가셋에 전화채널이 포함된다는 규격과 정확히 맞는다.

  Tak et al., "RawBoost: A Raw Data Boosting and Augmentation Method applied to
  Automatic Speaker Verification Anti-Spoofing", ICASSP 2022. arXiv:2111.04433

세 가지 성분
  1. 선형·비선형 합성곱 잡음 (LnL)
       무작위 노치 FIR 을 신호와 그 거듭제곱에 걸어 인코딩·마이크·증폭기의
       선형/비선형 왜곡을 흉내낸다.
  2. 충격성 신호의존 가산 잡음 (ISD)
       표본의 일부에만 신호에 비례하는 잡음을 얹는다. 클릭·드롭아웃에 해당.
  3. 정상 신호독립 가산 잡음 (SSI)
       색깔 있는 백색잡음을 무작위 SNR 로 더한다. 배경 잡음에 해당.

  조합은 논문의 알고리즘 번호를 따른다.

      1  LnL 단독        2  ISD 단독        3  SSI 단독
      4  1→2 직렬       5  1→2→3 직렬     6  1+2 병렬
      7  기본값. 1→2→3 직렬을 확률적으로 섞는다

**라벨은 바뀌지 않는다.** 증강은 채널 왜곡을 흉내내는 것이지 성분을 새로
생성하지 않는다. 진짜는 진짜로, 가짜는 가짜로 남는다.

    python scripts/rawboost.py --demo
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SR = 16_000

# 논문·공식 구현의 기본값. 우리 쪽에서 바꾸지 않는다 — 튜닝하면 또 우리
# 검증셋에 맞추는 짓이 된다.
DEFAULTS = dict(
    nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000,
    minCoeff=10, maxCoeff=100, minG=0, maxG=0,
    minBiasLinNonLin=5, maxBiasLinNonLin=20, N_f=5,
    P=10, g_sd=2, SNRmin=10, SNRmax=40,
)


def _rand(lo, hi, rng, integer=False):
    # 공식 구현은 legacy np.random.uniform 을 써서 lo > hi 여도 조용히 뒤집힌
    # 범위를 돌려준다. Generator 는 거기서 예외를 던진다. 순서를 강제한다.
    if lo > hi:
        lo, hi = hi, lo
    v = float(rng.uniform(lo, hi))
    return int(v) if integer else v


def _norm(x: np.ndarray, always: bool) -> np.ndarray:
    peak = float(np.amax(np.abs(x))) if x.size else 0.0
    if peak < 1e-12:
        return x
    if always or peak > 1.0:
        return x / peak
    return x


def _notch_coeffs(rng, nBands, minF, maxF, minBW, maxBW,
                  minCoeff, maxCoeff, minG, maxG, fs) -> np.ndarray:
    """노치 대역통과 FIR 을 여러 개 겹쳐 무작위 주파수 응답을 만든다."""
    from scipy import signal

    b = np.array([1.0])
    for _ in range(nBands):
        fc = _rand(minF, maxF, rng)
        bw = _rand(minBW, maxBW, rng)
        c = _rand(minCoeff, maxCoeff, rng, integer=True)
        if c % 2 == 0:                      # firwin 은 대역통과에 홀수 탭이 필요
            c += 1
        f1, f2 = fc - bw / 2, fc + bw / 2
        f1 = max(f1, 1e-3)
        f2 = min(f2, fs / 2 - 1e-3)
        if f2 <= f1:
            continue
        b = np.convolve(signal.firwin(c, [f1, f2], window="hamming", fs=fs), b)
    G = _rand(minG, maxG, rng)
    _, h = signal.freqz(b, 1, fs=fs)
    peak = float(np.amax(np.abs(h)))
    if peak < 1e-12:
        return b
    return (10 ** (G / 20)) * b / peak


def _fir(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """군지연을 보정해 길이를 맞춘 FIR 적용."""
    from scipy import signal

    n = b.shape[0] + 1
    y = signal.lfilter(b, 1, np.pad(x, (0, n), "constant"))
    return y[n // 2: y.shape[0] - n // 2]


def lnl_convolutive(x: np.ndarray, rng, **kw) -> np.ndarray:
    """알고리즘 1. 신호와 그 거듭제곱에 서로 다른 FIR 을 걸어 더한다.

    i=0 은 선형 항, i>=1 은 비선형 항이다. 비선형 항은 이득을 낮춰
    (minBiasLinNonLin) 선형 항이 지배하게 둔다 — 안 그러면 소리가 망가진다.
    """
    p = {**DEFAULTS, **kw}
    y = np.zeros_like(x, dtype=np.float64)
    for i in range(p["N_f"]):
        minG, maxG = p["minG"], p["maxG"]
        if i >= 1:
            # 비선형 항은 −20 ~ −5 dB 로 눌러 선형 항이 지배하게 둔다.
            # 하한에서 **큰** 편향을, 상한에서 **작은** 편향을 빼야 순서가 맞다.
            minG -= p["maxBiasLinNonLin"]
            maxG -= p["minBiasLinNonLin"]
        b = _notch_coeffs(rng, p["nBands"], p["minF"], p["maxF"], p["minBW"],
                          p["maxBW"], p["minCoeff"], p["maxCoeff"],
                          minG, maxG, SR)
        y = y + _fir(np.power(x.astype(np.float64), i + 1), b)
    y = y - y.mean()
    return _norm(y, False).astype(np.float32)


def isd_additive(x: np.ndarray, rng, **kw) -> np.ndarray:
    """알고리즘 2. 표본의 일부(0~P%)에만 신호에 비례하는 잡음을 얹는다."""
    p = {**DEFAULTS, **kw}
    y = x.astype(np.float64).copy()
    beta = _rand(0, p["P"], rng)
    n = int(x.shape[0] * (beta / 100.0))
    if n <= 0:
        return x.astype(np.float32)
    idx = rng.permutation(x.shape[0])[:n]
    # 두 균등분포의 곱 — 대부분 작고 가끔 큰, 충격성 분포가 된다
    f_r = (2 * rng.random(n) - 1) * (2 * rng.random(n) - 1)
    y[idx] = y[idx] + p["g_sd"] * x[idx] * f_r
    return _norm(y, False).astype(np.float32)


def ssi_additive(x: np.ndarray, rng, **kw) -> np.ndarray:
    """알고리즘 3. 색깔 있는 백색잡음을 무작위 SNR 로 더한다."""
    p = {**DEFAULTS, **kw}
    noise = rng.normal(0, 1, x.shape[0])
    b = _notch_coeffs(rng, p["nBands"], p["minF"], p["maxF"], p["minBW"],
                      p["maxBW"], p["minCoeff"], p["maxCoeff"],
                      p["minG"], p["maxG"], SR)
    noise = _norm(_fir(noise, b), True)
    nn = float(np.linalg.norm(noise, 2))
    xn = float(np.linalg.norm(x, 2))
    if nn < 1e-12 or xn < 1e-12:
        return x.astype(np.float32)
    snr = _rand(p["SNRmin"], p["SNRmax"], rng)
    noise = noise / nn * xn / (10.0 ** (0.05 * snr))
    return (x.astype(np.float64) + noise).astype(np.float32)


def rawboost(x: np.ndarray, rng, algo: int = 7, **kw) -> np.ndarray:
    """논문의 알고리즘 번호대로 조합한다.

    기본값 7 은 1→2→3 을 확률적으로 섞는 것이다. 공식 구현의 algo 8(=랜덤)에
    해당하며, 한 종류만 계속 거는 것보다 분포가 넓다.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    if algo == 1:
        return lnl_convolutive(x, rng, **kw)
    if algo == 2:
        return isd_additive(x, rng, **kw)
    if algo == 3:
        return ssi_additive(x, rng, **kw)
    if algo == 4:
        return isd_additive(lnl_convolutive(x, rng, **kw), rng, **kw)
    if algo == 5:
        return ssi_additive(isd_additive(lnl_convolutive(x, rng, **kw),
                                         rng, **kw), rng, **kw)
    if algo == 6:                                   # 1 과 2 를 병렬로 더한다
        a = lnl_convolutive(x, rng, **kw)
        b = isd_additive(x, rng, **kw)
        return _norm(a.astype(np.float64) + b, False).astype(np.float32)
    # algo 7: 각 단계를 독립적으로 켜고 끈다.
    y, used = x, False
    if rng.random() < 0.7:
        y, used = lnl_convolutive(y, rng, **kw), True
    if rng.random() < 0.5:
        y, used = isd_additive(y, rng, **kw), True
    if rng.random() < 0.5:
        y, used = ssi_additive(y, rng, **kw), True
    if not used:
        # 셋 다 건너뛰면 원본과 **완전히 같은** 행이 캐시에 들어간다. 깨끗한
        # 캐시에 이미 있는 데이터라 순수한 낭비다(실측 32개 중 6개). 적어도
        # 하나는 건다 — 확률상 가장 강한 LnL 로.
        y = lnl_convolutive(y, rng, **kw)
    return y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()
    if not args.demo:
        print(__doc__)
        return 0

    rng = np.random.default_rng(args.seed)
    t = np.arange(SR * 4) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t)
         + 0.2 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
    print(f"{'알고리즘':10s} {'RMS':>9s} {'피크':>8s} {'원본과의 상관':>12s}")
    print(f"{'원본':10s} {np.sqrt((x**2).mean()):9.4f} "
          f"{np.abs(x).max():8.4f} {1.0:12.4f}")
    for a in (1, 2, 3, 4, 5, 6, 7):
        y = rawboost(x, np.random.default_rng(args.seed + a), algo=a)
        n = min(len(x), len(y))
        c = float(np.corrcoef(x[:n], y[:n])[0, 1])
        print(f"{a:<10d} {np.sqrt((y**2).mean()):9.4f} "
              f"{np.abs(y).max():8.4f} {c:12.4f}")
    print("\n상관이 1 에 너무 가까우면 증강이 약한 것이고, 0 에 가까우면 "
          "신호를 부순 것이다. 0.3~0.95 사이가 정상이다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
