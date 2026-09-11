"""AASIST 를 얹으면 DF-Arena 의 **겹침**이 줄어드는지 본다.

왜 두 번째 모델인가 (2026-09-02 진단)
  DF-Arena 단독의 점수 분포를 꼬리까지 보니 두 부류가 크게 겹친다.

      가짜 436개   q05 0.5869   q10 0.7826   q20 0.8780
      진짜 464개   q80 0.8011   q90 0.8878   q95 0.9571

  0.78~0.89 구간에 양쪽이 함께 있다. 경계를 다시 긋는 헤드 파인튜닝으로는
  겹친 부분이 안 풀린다 — 실제로 세 번 시도해 축당 0.008 / 0.011 / (기대)0.001
  이었다. **겹침 자체를 줄이려면 다른 관점이 필요하다.**

  AASIST 는 구조가 완전히 다르다.

      DF-Arena  wav2vec2-XLS-R 1B (SSL) + conformer      1,150M 파라미터
      AASIST    Sinc conv + RawNet2 잔차 + 그래프 어텐션    0.3M 파라미터, SSL 없음

  구조가 다르면 **틀리는 지점이 다르다.** 둘 다 가짜라 할 때만 가짜로 보면
  오경보가 곱으로 줄어든다. 학습 데이터를 맞출 필요가 없다는 게 장점이다.

무엇을 재는가
  검증셋 900개에 AASIST 를 돌려 단독 EER 과, DF-Arena 캐시 점수와의 결합 EER 을
  같이 낸다. 결합이 DF-Arena 단독(0.1467)을 못 이기면 이 방향도 접는다.

  AASIST 는 ASVspoof2019 LA 로만 학습됐다 — 우리 검증셋의 asv4-hold 는
  같은 계열이라 유리하게 나올 수 있다. 그래서 출처별로도 쪼개 본다.

    python scripts/probe_aasist.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
GENERATED = DATA / "generated"
ONNX = DATA / "models" / "aasist" / "aasist.onnx"
DF_CACHE = DATA / "features" / "baseline_raw_val_900.json"

SR, SEG = 16_000, 64_600
SILENCE_RMS = 1e-5


def eer(scores: np.ndarray, is_fake: np.ndarray) -> float:
    o = np.argsort(-scores, kind="mergesort")
    y = is_fake[o]
    nf, nr = int(y.sum()), int((1 - y).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    frr = 1.0 - np.cumsum(y) / nf
    far = np.cumsum(1 - y) / nr
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def find_track(split: str, tid: str) -> Path:
    base = GENERATED / split / tid
    for ext in (".flac", ".mp3", ".wav"):
        p = base.with_suffix(ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"{base} 를 못 찾겠다")


def seg_starts(n: int) -> list[int]:
    if n <= SEG:
        return [0]
    last = n - SEG
    st = list(range(0, last + 1, SEG))
    if st[-1] != last:
        st.append(last)
    return st


def take(a: np.ndarray, s: int) -> np.ndarray:
    if a.size < SEG:
        return np.tile(a, SEG // a.size + 1)[:SEG].astype(np.float32)
    return a[s:s + SEG].astype(np.float32, copy=False)


def rank(x: np.ndarray) -> np.ndarray:
    """0~1 순위로 바꾼다. 두 모델의 점수 눈금이 달라 그대로 섞으면 한쪽이 삼킨다."""
    o = np.argsort(np.argsort(x))
    return o / max(len(x) - 1, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    import onnxruntime as ort
    import soundfile as sf

    rows = list(csv.DictReader(
        (GENERATED / f"{args.split}_labels.csv").open(encoding="utf-8")))
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    print(f"{len(rows):,}개 채점 (AASIST 0.3M, CPU)", flush=True)
    t0, scores = time.time(), {}
    for i, r in enumerate(rows, 1):
        a, sr = sf.read(str(find_track(args.split, r["ID"])),
                        dtype="float32", always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) < SILENCE_RMS:
            scores[r["ID"]] = np.array([0.0, 0.0])
            continue
        segs = np.stack([take(a, s) for s in seg_starts(a.size)])
        outs = []
        for k in range(0, len(segs), args.batch):
            outs.append(sess.run(None, {iname: segs[k:k + args.batch]})[0])
        scores[r["ID"]] = np.concatenate(outs).mean(axis=0)
        if i % 150 == 0:
            print(f"  {i:,}/{len(rows):,}  ({time.time() - t0:.0f}s)", flush=True)

    ids = [r["ID"] for r in rows]
    lg = np.stack([scores[t] for t in ids])
    y = np.array([int(r["VOICE_FAKE"]) for r in rows])
    ds = np.array([r["voice_dataset"] or "(없음)" for r in rows])

    # 어느 로짓이 가짜인지 모른다. 두 방향을 다 재고 나은 쪽을 쓴다.
    e0, e1 = eer(lg[:, 0], y), eer(lg[:, 1], y)
    col = 0 if e0 < e1 else 1
    aas = lg[:, col]
    print(f"\n로짓 0 EER {e0:.4f} / 로짓 1 EER {e1:.4f} → {col} 번이 가짜 쪽")

    # DF-Arena 캐시(분리 보컬 스템 점수)
    raw = json.loads(DF_CACHE.read_text(encoding="utf-8"))
    dmap = {t: float(np.mean(v)) for t, v in zip(raw["ids"], raw["vf"])}
    df = np.array([dmap[t] for t in ids])

    ra, rd = rank(aas), rank(df)
    combos = {
        "DF-Arena 단독": rd,
        "AASIST 단독": ra,
        "평균": (ra + rd) / 2,
        "최소(둘 다 가짜라 할 때만)": np.minimum(ra, rd),
        "최대": np.maximum(ra, rd),
        "곱": ra * rd,
        "DF 0.7 + AA 0.3": 0.7 * rd + 0.3 * ra,
    }
    print(f"\n{'결합식':32s}  VOICE EER")
    for k, v in combos.items():
        print(f"{k:32s}  {eer(v, y):.4f}")

    print(f"\n{'출처':22s} {'라벨':5s} {'n':>4s}   DF중앙   AASIST중앙")
    for d in sorted(set(ds), key=lambda z: -np.median(df[ds == z])):
        m = ds == d
        lab = "가짜" if y[m][0] == 1 else "진짜"
        print(f"{d:22s} {lab:5s} {m.sum():4d}   {np.median(df[m]):.4f}   "
              f"{np.median(rank(aas)[m]):.4f}")

    out = ROOT / "docs" / f"aasist_probe_{args.split}.json"
    out.write_text(json.dumps(
        {"ids": ids, "aasist": aas.tolist(), "col": col}, ensure_ascii=False),
        encoding="utf-8")
    print(f"\n원시 점수 → {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
