"""변환한 AntiDeepfake 모델을 우리 검증셋에 돌린다.

헤드는 AdaptiveAvgPool1d + Linear(D,2) 다(모델 카드 원문). 어느 인덱스가
spoof 인지는 카드에 "Score = real logit" 이라고만 적혀 있어 확정이 안 되므로,
라벨을 아는 표본으로 **직접 정한다**. 두 방향 EER 을 다 찍고 낮은 쪽을 쓴다.

    python scripts/eval_antideepfake.py --split val4 --limit 200 --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "external" / "generated"
SR = 16000
SEG = 64600          # DF-Arena 와 같은 4.0375초 창


def eer(s, y):
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def find(split, i):
    for ext in (".flac", ".wav", ".mp3", ".ogg"):
        p = GEN / split / (i + ext)
        if p.exists():
            return p
    raise FileNotFoundError(i)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "antideepfake_mms300m"))
    ap.add_argument("--split", default="val4")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--agg", default="mean", choices=["mean", "max"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    import librosa
    import soundfile as sf
    from transformers import Wav2Vec2Model

    torch.backends.cudnn.enabled = False
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    ssl = Wav2Vec2Model.from_pretrained(a.model).to(dev).eval()
    hd = torch.load(str(Path(a.model) / "head.pt"), map_location="cpu",
                    weights_only=False)
    head = nn.Linear(hd["hidden"], 2)
    head.load_state_dict({"weight": hd["weight"], "bias": hd["bias"]})
    head = head.to(dev).eval()
    print(f"{a.model}  SSL {sum(p.numel() for p in ssl.parameters())/1e6:.0f}M  "
          f"device={dev}", flush=True)

    rows = list(csv.DictReader((GEN / f"{a.split}_labels.csv").open(encoding="utf-8")))
    if a.limit:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in rng.permutation(len(rows))[:a.limit]]

    sc = np.full(len(rows), np.nan)
    t0 = time.time()
    for k, r in enumerate(rows):
        try:
            x, sr = sf.read(str(find(a.split, r["ID"])), dtype="float32",
                            always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            x = np.asarray(x, dtype=np.float32)
            if x.size < SEG:
                x = np.tile(x, SEG // max(x.size, 1) + 1)[:SEG]
            starts = list(range(0, max(1, x.size - SEG + 1), SEG))
            if starts[-1] != x.size - SEG:
                starts.append(x.size - SEG)
            vals = []
            for s0 in starts:
                seg = torch.from_numpy(x[s0:s0 + SEG])[None].to(dev)
                with torch.inference_mode():
                    h = ssl(seg).last_hidden_state.mean(dim=1)
                    lo = head(h.float())
                    # 인덱스 1 을 기준 점수로 두고, 방향은 아래에서 정한다
                    vals.append(float(torch.softmax(lo, dim=-1)[0, 1]))
            sc[k] = float(np.mean(vals) if a.agg == "mean" else np.max(vals))
        except Exception as e:
            print(f"  건너뜀 {r['ID']}: {type(e).__name__}: {e}", flush=True)
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(rows)}  {el/(k+1)*1000:.0f}ms/개  "
                  f"남은 {(len(rows)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    ok = ~np.isnan(sc)
    vp = np.array([r["VOICE_PRESENT"] == "1" for r in rows])
    vf = np.array([int(r["VOICE_FAKE"]) for r in rows])
    ff = np.array([int(r["FILE_FAKE"]) for r in rows])
    src = np.array([(r.get("voice_dataset") or r.get("music_dataset") or "-")
                    for r in rows])

    sel = ok & vp
    e1, e0 = eer(sc[sel], vf[sel]), eer(-sc[sel], vf[sel])
    sign = 1 if e1 <= e0 else -1
    print(f"\n인덱스1 을 spoof 로 볼 때 음성 EER {e1:.4f} / 뒤집으면 {e0:.4f}"
          f"  → sign={sign}")
    s = sign * sc
    print(f"음성존재 {int(sel.sum()):4d}개  음성 EER {eer(s[sel], vf[sel]):.4f}"
          f"   (현행 DF-Arena 실제 0.2180)")
    print(f"전체     {int(ok.sum()):4d}개  파일 EER {eer(s[ok], ff[ok]):.4f}"
          f"   (현행 실제 0.3117)")
    print(f"\n{'출처':30s} {'라벨':5s} {'n':>5s}  중앙 점수")
    for d in sorted(set(src[sel]), key=lambda z: -np.median(s[sel & (src == z)])):
        s2 = sel & (src == d)
        print(f"{d:30s} {'가짜' if vf[s2][0] else '진짜':5s} {int(s2.sum()):5d}  "
              f"{np.median(s[s2]):+.4f}")
    if a.out:
        json.dump({r["ID"]: (None if np.isnan(sc[i]) else float(sign * sc[i]))
                   for i, r in enumerate(rows)}, open(a.out, "w"))
        print("저장", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
