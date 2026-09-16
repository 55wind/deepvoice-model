"""복제본 r2 에서 **음성 창 집계 방식**을 비교한다 (CPU 전용).

왜 (2026-09-16)
  운영진 답변 Q2·Q3 — "일부 구간이라도 FAKE 면 성분은 FAKE".
  지금 제출은 presence 가중 **평균**이라 부분 생성에서 희석된다.
  2단계가 저장한 창별 점수로 집계만 바꿔 EER 을 다시 잰다. GPU 를 쓰지 않는다.

    python scripts/check_voice_agg_replica.py --tag r2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    fnr = 1 - np.cumsum(t) / t.sum()
    fpr = np.cumsum(1 - t) / (1 - t).sum()
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def wquantile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 1e-9:
        return float(v.mean())
    return float(v[int(np.searchsorted(c, q * c[-1]))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r2")
    a = ap.parse_args()
    rep = ROOT / "data" / "external" / "interim" / "replica" / a.tag
    dump = json.loads((rep / "voice_dump.json").read_text(encoding="utf-8"))
    meta = {m["id"]: m for m in json.loads((rep / "meta.json").read_text(encoding="utf-8"))}

    AGGS = {
        "presence_wmean(현재)": lambda v, w: float((v * w).sum() / w.sum()) if w.sum() > 1e-3 else float(v.mean()),
        "embed_mean(II·JJ)":    None,
        "mean(가중없음)":        lambda v, w: float(v.mean()),
        "max":                  lambda v, w: float(v.max()),
        "top2_mean":            lambda v, w: float(np.sort(v)[-2:].mean()),
        "top3_mean":            lambda v, w: float(np.sort(v)[-3:].mean()),
        "wq75":                 lambda v, w: wquantile(v, w, 0.75),
        "wq90":                 lambda v, w: wquantile(v, w, 0.90),
    }

    ids = [i for i in dump if meta[i]["VOICE_PRESENT"] == 1]
    y = np.array([meta[i]["VOICE_FAKE"] for i in ids])
    part = np.array(["partial" in meta[i]["how"] for i in ids])
    print(f"음성 존재 {len(ids)}개 (가짜 {int(y.sum())}) · 부분생성 {int(part.sum())}개\n")
    print(f"{'집계':22s} {'전체':>8s} {'부분생성만':>10s} {'통짜만':>8s}")
    rows = []
    for name, fn in AGGS.items():
        sc = []
        for i in ids:
            d = dump[i]
            if fn is None:
                sc.append(np.nan if d["emb"] is None else d["emb"])
                continue
            if not d["sw"]:
                sc.append(np.nan); continue
            v = np.asarray(d["sw"], float)
            w = np.asarray(d["pw"], float)
            n = min(v.size, w.size)
            sc.append(fn(v[:n], w[:n]))
        sc = np.array(sc, float)
        # 부분생성 파일만 가짜로 섞어 재는 건 왜곡이므로, 진짜는 공통으로 둔다
        pf = part | (y == 0)
        wf = (~part) | (y == 0)
        e, ep, ew = eer(sc, y), eer(sc[pf], y[pf]), eer(sc[wf], y[wf])
        rows.append((name, e, ep, ew))
        print(f"{name:22s} {e:8.4f} {ep:10.4f} {ew:8.4f}")
    best = min(rows, key=lambda r: r[1])
    cur = [r for r in rows if r[0].startswith("presence_wmean")][0]
    print(f"\n현재 {cur[1]:.4f} → 최고 {best[0]} {best[1]:.4f}  (차이 {cur[1]-best[1]:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
