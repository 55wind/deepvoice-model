"""MERT 층별 반주 임베딩에서 음악 헤드의 층·풀링 조합을 고른다 (CPU).

왜 (2026-09-14)
  v2(마지막 층 평균)는 검증 EER 0.2137. 목표는 0.15.
  scripts/embed_music_stems.py 가 층 L 개 x (평균, 표준편차) 를 저장해 두었으므로
  조합을 전부 시험할 수 있다.

과적합 방지 — 검증을 둘로 나눈다
  조합이 수십~백 개라 검증셋 하나로 고르고 같은 셋으로 보고하면 운 좋은 조합을
  고르게 된다(검증셋 과적합). 원본 경로 해시로 검증을 반씩 나눠

      A (선택용)   조합과 에폭을 고른다
      B (보고용)   고른 것 하나만 **한 번** 잰다. 목표 0.15 는 B 기준이다

  같은 곡이 A·B 양쪽에 들어가지 않는다(원본 파일 단위 해시).

손실 가중
  라벨을 먼저 반반으로, 그 안에서 도메인을 같게. FMC 생성기 셋은 한 코퍼스,
  사람 노래 반주(fma-rv·musan-rv)는 "분리 흔적이 있는 진짜" 한 부류로 묶는다.

    python scripts/train_music_layers.py --model 95m
    python scripts/train_music_layers.py --model 330m --save music_layers_best.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "external" / "feats"
MODELS = ROOT / "models"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def domain_of(d):
    if d.startswith("fmc-"):
        return "fmc"
    if d in ("fma-rv", "musan-rv"):
        return "human-song-stem"
    return d


def half(path):
    return int(hashlib.sha1(path.encode("utf-8")).hexdigest()[:8], 16) % 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("95m", "330m"), required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--save", default="")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.set_num_threads(8)

    d = FEATS / f"mstem_{a.model}"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    done = np.load(d / "done.npy")
    E = np.load(d / "emb.npy", mmap_mode="r")
    N, L, D2 = E.shape
    D = D2 // 2
    E = np.asarray(E, dtype=np.float32)
    alive = (done == 1) & (np.abs(E).reshape(N, -1).sum(1) > 0)
    split = np.array([r["split"] for r in man])
    y = np.array([r["MUSIC_FAKE"] for r in man])
    ds = np.array([r["dataset"] for r in man])
    dom = np.array([domain_of(x) for x in ds])
    hv = np.array([half(r["path"]) for r in man])
    human = np.isin(ds, ["fma-rv", "musan-rv"]) & (split == "train")

    va_all = alive & (split == "val")
    A, B = va_all & (hv == 0), va_all & (hv == 1)
    print(f"{a.model}: {L}층 x {D}  살아있음 {int(alive.sum()):,}/{N:,}")
    print(f"  검증 A {int(A.sum())}  B {int(B.sum())}   "
          f"B 구성 {dict(Counter(ds[B]))}")

    songs = np.isin(ds, ["sonics-fv", "fma-rv"])
    inst = ~songs

    def fit(tr_mask, feat_fn):
        torch.manual_seed(a.seed)
        Xtr, ytr, dtr = feat_fn(tr_mask), y[tr_mask], dom[tr_mask]
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        Xtr = (Xtr - mu) / sd
        XA = (feat_fn(A) - mu) / sd
        cells = np.array([f"{p}:{q}" for p, q in zip(ytr, dtr)])
        size = Counter(cells)
        nd = {lab: len(set(dtr[ytr == lab])) for lab in (0, 1)}
        w = np.array([1 / (2 * nd[p] * size[c]) for p, c in zip(ytr, cells)], np.float32)
        w *= len(w) / w.sum()
        m = nn.Sequential(nn.Linear(Xtr.shape[1], a.hidden), nn.ReLU(),
                          nn.Dropout(0.3), nn.Linear(a.hidden, 2))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        lf = nn.CrossEntropyLoss(reduction="none")
        X, Y, W = torch.from_numpy(Xtr), torch.from_numpy(ytr), torch.from_numpy(w)
        XAt = torch.from_numpy(XA.astype(np.float32))
        rng = np.random.default_rng(a.seed)
        best, best_state, best_ep = 1.0, None, 0
        for ep in range(1, a.epochs + 1):
            m.train()
            order = rng.permutation(len(Y))
            for s0 in range(0, len(Y), 128):
                ix = torch.from_numpy(order[s0:s0 + 128])
                opt.zero_grad(set_to_none=True)
                (lf(m(X[ix]), Y[ix]) * W[ix]).mean().backward()
                opt.step()
            m.eval()
            with torch.inference_mode():
                pA = torch.softmax(m(XAt), -1)[:, 1].numpy()
            e = eer(pA, y[A])
            if e < best:
                best, best_ep = e, ep
                best_state = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_state); m.eval()
        return m, mu, sd, best, best_ep

    def score(m, mu, sd, mask, feat_fn):
        with torch.inference_mode():
            return torch.softmax(m(torch.from_numpy(((feat_fn(mask) - mu) / sd).astype(np.float32))), -1)[:, 1].numpy()

    results = []
    base_tr = alive & (split == "train")
    for with_human in (False, True):
        tr = base_tr if with_human else base_tr & ~human
        for pool in ("mean", "meanstd"):
            for l in list(range(L)) + ["avg"]:
                if l == "avg":
                    fn = (lambda msk, p=pool: E[msk].mean(1)[:, :D] if p == "mean" else E[msk].mean(1))
                else:
                    fn = (lambda msk, ll=l, p=pool: E[msk, ll, :D] if p == "mean" else E[msk, ll, :])
                m, mu, sd, eA, ep = fit(tr, fn)
                results.append((eA, with_human, pool, l, ep))
                print(f"  사람노래={'O' if with_human else 'X'} {pool:7s} 층 {str(l):>3s}  "
                      f"A EER {eA:.4f} (ep {ep})", flush=True)

    results.sort(key=lambda r: r[0])
    print("\nA 기준 상위 5")
    for r in results[:5]:
        print(f"  A {r[0]:.4f}  사람노래={'O' if r[1] else 'X'}  {r[2]}  층 {r[3]}")

    eA, with_human, pool, l, _ = results[0]
    tr = base_tr if with_human else base_tr & ~human
    if l == "avg":
        fn = (lambda msk, p=pool: E[msk].mean(1)[:, :D] if p == "mean" else E[msk].mean(1))
    else:
        fn = (lambda msk, ll=l, p=pool: E[msk, ll, :D] if p == "mean" else E[msk, ll, :])
    m, mu, sd, eA, ep = fit(tr, fn)
    pB = score(m, mu, sd, B, fn)
    yB, dB = y[B], ds[B]
    eB = eer(pB, yB)
    print(f"\n선택: {a.model} 사람노래={'O' if with_human else 'X'} {pool} 층 {l} (ep {ep})")
    print(f"  **B(보고용) EER {eB:.4f}**   A {eA:.4f}   목표 0.15 {'통과' if eB <= 0.15 else '미달'}")
    print(f"  B 노래끼리 {eer(pB[songs[B]], yB[songs[B]]):.4f}   "
          f"연주끼리 {eer(pB[inst[B]], yB[inst[B]]):.4f}")
    print(f"  {'도메인':26s} {'라벨':4s} {'n':>4s}  P>0.5")
    for dn in sorted(set(dB)):
        k = dB == dn
        print(f"  {dn:26s} {'AI' if yB[k][0] else '진짜':4s} {int(k.sum()):4d}  {(pB[k] > 0.5).mean():5.1%}")

    if a.save:
        MODELS.mkdir(exist_ok=True)
        torch.save({"state": m.state_dict(), "mu": mu, "sd": sd, "eer": eB, "eer_A": eA,
                    "epoch": ep, "model": a.model, "layer": l, "pool": pool,
                    "hidden": a.hidden, "in_dim": int(mu.shape[-1]),
                    "with_human_songs": with_human, "crop_sec": 12.0},
                   MODELS / a.save)
        print(f"저장 models/{a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
