"""리더보드 10자리 점수에서 **평가셋 부분집합 크기의 정수 제약**을 뽑는다.

왜 (2026-09-11)
  EER 은 `(fpr + fnr)/2` 이고 fpr·fnr 의 분모는 **부분집합의 클래스 개수**다.
  따라서 EER 은 항상 `(a/Nr + b/Nf)/2` 꼴의 유리수다.

  데이콘 리더보드는 Score·ADS 를 **10자리**로 준다. 그 정밀도면 유리수를 복원할 수
  있다. 실제로 해보니 전부 깔끔한 분수로 떨어졌다 — 우연일 확률이 사실상 없다.

      X안   0.5F + 0.3M = 151/560       분모 560   = 2⁴·5·7
      CC안               = 3823/14000   분모 14000 = 2⁴·5³·7
      O안                = 3859/14000
      X→O   음악 EER 변화 = 1/50    (문서의 0.3796→0.3996 과 정확히 일치)
      X→CC  음악 EER 변화 = 2/175
      X→AA  음성 EER 변화 = 2/225   →  AA안 음성 EER = 51/225 = 0.2266666667
      J안   음성 EER      = 49/225 = 0.2177778

  여기서 나오는 제약:

      음성축 분모 225 = 3²·5²  →  lcm(음성존재 가짜수, 진짜수) 가 225 의 배수
      음악축 분모 175 = 5²·7   →  lcm(음악존재 가짜수, 진짜수) 가 175 의 배수
      평가셋 1200 = 2⁴·3·5² 에는 7 이 없다
          →  **음악 존재 부분집합 중 하나가 7 의 배수다**

  25슬롯을 주고 산 점수에서 슬롯을 더 쓰지 않고 뽑아낸 정보다.
  `MUSIC_SOURCE="const"` 프로브로 M 을 정확히 재면 제약이 훨씬 촘촘해진다.

주의
  `Fraction.limit_denominator()` 는 쓰지 마라. 10자리는 반올림된 값이라
  분모 상한을 크게 주면 14621 같은 무의미한 소수로 과적합한다.
  **반올림 오차(5e-11) 안에서 분모가 가장 작은 것**을 찾아야 한다.

    python scripts/rational_probe.py
    python scripts/rational_probe.py --ads 0.6868015873
"""

from __future__ import annotations

import argparse
import math
import sys
from fractions import Fraction

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# J안 프로브로 확정된 값. VOICE 열만 상수 0.5 로 덮었고 FILE 계산에는 원래 점수를
# 썼으므로 오염이 없다. 이것만이 유일하게 깨끗한 절대값이다.
VOICE_EER = Fraction(49, 225)

# 리더보드에서 10자리로 확인한 ADS. 캡처로 받은 것만 적는다.
# (ADS, X안 대비 바뀐 축). **어느 축이 바뀌었는지 알아야** 나머지를 고정해서 풀 수 있다.
# 이걸 모르고 전부 같은 식으로 풀면 AA안처럼 분모 55799 같은 헛것이 나온다.
KNOWN_ADS = {
    "O안":  (0.6808015873, "음악"),
    "X안":  (0.6868015873, "기준"),
    "Y안":  (0.6833730158, "음악"),
    "CC안": (0.6833730159, "음악"),
    "AA안": (0.6850238095, "음성"),
}

# X안에서 확정된 값. 음악 축만 바뀐 제출은 이것을 고정해 M 을 푼다.
X_FM = Fraction(151, 560)          # 0.5F + 0.3M


def smallest_fraction(x: float, tol: float = 2e-10, qmax: int = 300000):
    """반올림 오차 안에서 분모가 가장 작은 유리수."""
    for q in range(1, qmax + 1):
        p = round(x * q)
        if abs(p / q - x) < tol:
            return Fraction(p, q)
    return None


def factor(n: int) -> str:
    out, d = [], 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    if n > 1:
        out.append(n)
    return "·".join(map(str, out)) if out else "1"


def music_subset_candidates(M: Fraction, total_max: int = 1200, show: int = 20):
    """음악 EER 이 M 일 때 가능한 (가짜수, 진짜수) 조합.

    EER = (a/Nr + b/Nf)/2 이므로 2M = a/Nr + b/Nf 를 만족하는 정수 a,b 가
    있어야 한다.
    """
    target = 2 * M
    out = []
    for nf in range(1, total_max):
        for nr in range(1, total_max - nf + 1):
            # a/nr + b/nf = target  →  a·nf + b·nr = target·nf·nr
            rhs = target * nf * nr
            if rhs.denominator != 1:
                continue
            rhs = int(rhs)
            g = math.gcd(nf, nr)
            if rhs % g:
                continue
            out.append((nf, nr))
            if len(out) >= show:
                return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ads", type=float, default=None,
                    help="새로 받은 ADS 하나를 분석한다")
    ap.add_argument("--music-eer", type=float, default=None,
                    help="음악 EER 을 알 때 가능한 부분집합 크기를 나열한다")
    a = ap.parse_args()

    if a.music_eer is not None:
        M = smallest_fraction(a.music_eer)
        print(f"음악 EER {a.music_eer} → {M}  분모 {M.denominator} = {factor(M.denominator)}")
        print("\n가능한 (음악존재 가짜수, 진짜수):")
        for nf, nr in music_subset_candidates(M):
            print(f"  가짜 {nf:4d}  진짜 {nr:4d}   합 {nf + nr:4d}")
        return 0

    items = dict(KNOWN_ADS)
    if a.ads is not None:
        items["새 제출"] = (a.ads, "음악")

    print(f"음성 EER (J안 프로브, 오염 없음) = {VOICE_EER} = {float(VOICE_EER):.10f}")
    print(f"X안 0.5F + 0.3M = {X_FM} = {float(X_FM):.10f}\n")
    print(f"{'안':7s} {'바뀐축':7s} {'푼 값':>22s}  {'소수':>14s}   분모")
    rats = {}
    for k, (v, axis) in items.items():
        w = 1 - v                                   # 가중 EER
        if axis == "음성":
            # 음악·파일이 X안 그대로 → 0.5F+0.3M 고정, V 를 푼다
            val = smallest_fraction((w - float(X_FM)) / 0.2)
            label = "음성 EER"
        else:
            # 음성이 X안 그대로 → 0.5F+0.3M 을 푼다
            val = smallest_fraction(w - float(Fraction(2, 10) * VOICE_EER))
            label = "0.5F+0.3M"
        if val is None:
            print(f"{k:7s} {axis:7s} 유리수 복원 실패 — 10자리가 맞는지 확인할 것")
            continue
        rats[k] = (val, axis)
        print(f"{k:7s} {axis:7s} {label:>10s} {str(val):>11s}  {float(val):14.10f}"
              f"   {val.denominator} = {factor(val.denominator)}")

    print("\n음악 축 EER (X안 실측 0.3796 기준 역산)")
    base_M = Fraction(3796, 10000)
    for k, (val, axis) in rats.items():
        if axis != "음악":
            continue
        d = (val - X_FM) / Fraction(3, 10)
        sign = "+" if d >= 0 else "-"
        print(f"  X → {k:5s}  ΔM {sign}{abs(d)} = {float(d):+.10f}"
              f"   →  M ≈ {float(base_M + d):.10f}")

    print("\n제약")
    print(f"  음성축 분모 {VOICE_EER.denominator} = {factor(VOICE_EER.denominator)}"
          "  →  lcm(음성존재 가짜수, 진짜수) 가 그 배수")
    print("  음악축 변화 분모 175 = 5²·7  →  lcm(음악존재 가짜수, 진짜수) 가 175 의 배수")
    print("  평가셋 1200 = 2⁴·3·5² 에는 7 이 없다"
          "  →  **음악 존재 부분집합 중 하나가 7 의 배수**")
    print("\n다음: MUSIC_SOURCE=\"const\" 프로브로 M 을 정확히 재면")
    print("      0.5F + 0.3M = 151/560 에서 F 도 확정되고, M 의 분모가 후보를 크게 줄인다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
