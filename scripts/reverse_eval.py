"""리더보드 실측치로 **평가셋 구성을 역설계**한다.

왜 이걸 하는가 (2026-09-11, 185등)
  25번 제출해서 얻은 진짜 자산은 점수가 아니라 (설정 → 평가셋 실제 EER) 표다.
  이건 평가셋에 대한 직접 관측이고 우리만 가진 것이다. 그런데 지금까지
  "다음에 뭘 바꿀까" 고르는 데만 썼다.

  우리 검증셋은 리더보드를 12번 이상 반대로 예측했다. 원인도 확인됐다 —
  검증 가짜의 29~32% 가 학습셋에 그대로 있었고, 검증에 "학습에서 안 본
  생성기" 가 0개였다. 저울이 고장 나 있었다.

  저울을 고치는 방법: 우리 풀에서 **출처군별 비율** p 를 찾아, 그 비율로 잰
  EER 이 리더보드 실측치와 맞게 만든다.

      해가 있으면   → p 가 평가셋 구성이다. 그리고 리더보드를 맞추는
                     검증셋이 생긴다. 이후로는 슬롯을 안 쓰고 고를 수 있다.
      해가 없으면   → 우리 풀에 평가셋의 어떤 종류가 아예 없다는 뜻이다.
                     잔차가 무엇이 없는지 알려준다.

  제출 슬롯을 하나도 쓰지 않는다.

주의
  가중 EER 은 표본 가중치를 그대로 반영해야 한다. 가중치를 "그 출처군이
  평가셋에서 차지하는 비율" 로 해석하므로, FPR/FNR 을 가중 누적으로 센다.

    python scripts/reverse_eval.py --axis music
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "external" / "generated"
DOCS = ROOT / "docs"

# 리더보드에서 역산된 실측치. 출처는 docs/submission_log.md.
TARGETS = {
    "music": {"mert_full": 0.3796, "sonics_full": 0.3906, "const": 0.5000},
    "voice": {"antidf_voice": None},          # DF-Arena 점수 캐시가 아직 없다
}


def weighted_eer(score, label, w):
    """표본 가중치를 반영한 EER. w 는 그 표본이 평가셋에서 갖는 질량이다."""
    o = np.argsort(-score, kind="mergesort")
    s, y, ww = score[o], label[o], w[o]
    pos = float((ww * y).sum())
    neg = float((ww * (1 - y)).sum())
    if pos <= 0 or neg <= 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(ww * y) / pos
    fpr = np.cumsum(ww * (1 - y)) / neg
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val4")
    ap.add_argument("--axis", default="music", choices=["music", "voice"])
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    rows = list(csv.DictReader((GEN / f"{a.split}_labels.csv").open(encoding="utf-8")))
    ids = [r["ID"] for r in rows]

    def load(name):
        p = DOCS / f"{name}_{a.split}.json"
        if not p.is_file():
            return None
        d = json.loads(p.read_text())
        return np.array([d.get(i) if d.get(i) is not None else np.nan for i in ids])

    scorers = {}
    mert, son = load("mert"), load("sonics")
    if mert is not None:
        scorers["mert_full"] = mert
    if son is not None:
        scorers["sonics_full"] = son
    if not scorers:
        sys.exit("점수 캐시가 없다. scripts/eval_sonics.py 등을 먼저 돌려라")

    if a.axis == "music":
        keep = np.array([r["MUSIC_PRESENT"] == "1" for r in rows])
        lab = np.array([int(r["MUSIC_FAKE"]) for r in rows])
        grp = np.array([(r.get("music_dataset") or "-") for r in rows])
    else:
        keep = np.array([r["VOICE_PRESENT"] == "1" for r in rows])
        lab = np.array([int(r["VOICE_FAKE"]) for r in rows])
        grp = np.array([(r.get("voice_dataset") or "-") for r in rows])

    for v in scorers.values():
        keep &= ~np.isnan(v)
    S = {k: v[keep] for k, v in scorers.items()}
    y = lab[keep]
    g = grp[keep]
    names = sorted(set(g))
    gi = np.array([names.index(x) for x in g])
    tg = {k: v for k, v in TARGETS[a.axis].items() if k in S}

    print(f"{a.split} / {a.axis} 축: 표본 {int(keep.sum()):,}개, 출처군 {len(names)}개")
    print(f"맞출 목표: " + "  ".join(f"{k}={v:.4f}" for k, v in tg.items()))
    print(f"현재 우리 풀 그대로(균등):  " +
          "  ".join(f"{k}={weighted_eer(S[k], y, np.ones_like(y, float)):.4f}"
                    for k in tg))
    print()

    def loss(p):
        w = p[gi]
        return sum((weighted_eer(S[k], y, w) - t) ** 2 for k, t in tg.items())

    rng = np.random.default_rng(a.seed)
    best, bestp = np.inf, None
    for r in range(a.restarts):
        p = rng.dirichlet(np.ones(len(names)))
        cur = loss(p)
        step = 0.35
        for it in range(a.iters):
            q = p * np.exp(rng.normal(0, step, len(names)))
            q /= q.sum()
            lq = loss(q)
            if lq < cur:
                p, cur = q, lq
            if it % 800 == 799:
                step *= 0.6
        if cur < best:
            best, bestp = cur, p
    p = bestp
    w = p[gi]
    print(f"최적 잔차 RMS = {np.sqrt(best / max(len(tg),1)):.5f}")
    print("맞춘 결과:  " + "  ".join(
        f"{k}={weighted_eer(S[k], y, w):.4f}(목표 {t:.4f})" for k, t in tg.items()))
    print(f"\n{'출처군':30s} {'라벨':5s} {'표본':>5s}  {'추정 비율':>9s}")
    order = np.argsort(-p)
    for j in order:
        m = gi == j
        if m.sum() == 0:
            continue
        print(f"{names[j]:30s} {'가짜' if y[m].mean() > 0.5 else '진짜':5s} "
              f"{int(m.sum()):5d}  {p[j]*100:8.2f}%")
    fake_mass = float((w * y).sum() / w.sum())
    print(f"\n추정 가짜 비율(가중) {fake_mass:.1%}")
    out = DOCS / f"reverse_{a.axis}_{a.split}.json"
    out.write_text(json.dumps({"groups": names, "p": p.tolist(),
                               "targets": tg, "rms": float(np.sqrt(best))},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
