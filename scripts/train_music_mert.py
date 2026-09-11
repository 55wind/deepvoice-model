"""MERT 임베딩 위에 음악 축 분류기를 학습한다.

왜 작은 헤드인가 (2026-09-10)
  DF-Arena 헤드 학습은 9전 9패다. 그 헤드는 185M 파라미터를 1~2만 표본으로
  움직였다. 여기서는 반대로 간다.

      입력    768차원 벡터 하나 (30초 전체의 시간 평균)
      헤드    768 → 256 → 2,  약 0.2M 파라미터
      표본    음악이 있는 파일 수천 개

  파라미터가 표본보다 적다. 외울 것이 없으니 지문 암기가 구조적으로 어렵다.
  아홉 번의 실패가 "잘 맞출수록 더 크게 진다" 였던 것과 정반대 조건이다.

무엇을 배우는가
  **음악이 있는 파일에서만** MUSIC_FAKE 를 배운다. 대회 채점이 그렇게 한다
  (COMPETITION.md 84행). 음악이 없는 파일을 넣으면 "음악 유무" 를 배우게 되고,
  그게 AI음악 AST 가 실패한 이유였다(EER 0.4539, 알고 보니 음악/음성 구분).

생성기 홀드아웃
      학습   sonics-suno + gen-acestep-music
      검증   sonics-udio + gen-acestep-music-val    ← 학습에서 한 번도 안 본다

    python scripts/train_music_mert.py --epochs 30
    python scripts/train_music_mert.py --zero-shot-only
"""

from __future__ import annotations

import argparse
import collections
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
OUT_DIR = ROOT / "models"


def eer(scores: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-scores, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load(split: str, suffix: str = ""):
    d = DATA / "feats" / f"mert_{split}{suffix}"
    emb = np.load(d / "emb.npy")
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if len(man) != emb.shape[0]:
        sys.exit(f"{split}: 임베딩 {emb.shape[0]} 와 목록 {len(man)} 가 어긋난다")
    # 음악이 있는 파일만. 채점이 그렇게 하고, 없는 파일을 섞으면 "음악 유무" 를
    # 배운다 — AI음악 AST 가 정확히 그 실패를 했다.
    keep = np.array([r["MUSIC_PRESENT"] == "1" for r in man])
    # 무음이라 0 벡터로 남은 행은 버린다
    keep &= np.abs(emb).sum(axis=1) > 0
    y = np.array([int(r["MUSIC_FAKE"]) for r in man])[keep]
    src = np.array([(r["music_dataset"] or r["voice_dataset"] or "-")
                    for r in man])[keep]
    import collections as _c
    fake_src = _c.Counter(src[y == 1])
    print(f"  가짜 음악 출처: {dict(fake_src.most_common(5))}", flush=True)
    print(f"{split}: {int(keep.sum()):,}/{len(man):,} (음악 존재)  "
          f"가짜 {y.mean():.1%}", flush=True)
    return emb[keep], y, src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-split", default="train4")
    ap.add_argument("--val-split", default="val4")
    ap.add_argument("--model", default="95m", choices=["95m", "330m"],
                    help="어느 MERT 캐시를 쓸지. 330m 은 1024차원")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--tag", default="mert1")
    ap.add_argument("--seed", type=int, default=311)
    ap.add_argument("--balance-src", action="store_true",
                    help="가짜 음악을 **출처별로 균등 가중**한다. train5 는 가짜의 "
                         "85%가 ACE-Step 이라 사실상 ACE-Step 탐지기가 된다 — "
                         "X안이 로컬 0.2358 → 실제 0.3796 으로 떨어진 원인으로 본다")
    ap.add_argument("--zero-shot-only", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    suffix = "" if args.model == "95m" else f"_{args.model}"
    Xtr, ytr, str_src = load(args.train_split, suffix)
    Xva, yva, sva = load(args.val_split, suffix)

    # 표준화는 **학습셋 통계로만** 한다. 검증셋 통계를 쓰면 누수다.
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd

    print(f"\n참고: 현재 음악 축 실제 EER 0.3996 (DF-Arena 파인튜닝 헤드)")
    if args.zero_shot_only:
        return 0

    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], args.hidden), nn.ReLU(),
        nn.Dropout(args.dropout),
        nn.Linear(args.hidden, 2)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"헤드 {n_par/1e6:.2f}M 파라미터 / 학습 표본 {len(ytr):,}", flush=True)

    # 표본 가중치. 기본은 진짜/가짜 균형만 맞춘다.
    sw = np.where(ytr == 1,
                  len(ytr) / (2 * max((ytr == 1).sum(), 1)),
                  len(ytr) / (2 * max((ytr == 0).sum(), 1))).astype(np.float32)
    if args.balance_src:
        # 가짜 안에서 출처별 질량을 같게 만든다. ACE-Step 2,380 개와
        # SONICS 405 개가 같은 무게를 갖도록 개별 표본 가중을 조정한다.
        import collections as _c
        cnt = _c.Counter(str_src[ytr == 1])
        k = len(cnt)
        for s, n_ in cnt.items():
            m = (ytr == 1) & (str_src == s)
            sw[m] *= (len(ytr[ytr == 1]) / k) / n_
        print(f"출처 균등 가중 적용: {k}종  " +
              "  ".join(f"{s}x{(len(ytr[ytr==1])/k)/n_:.2f}"
                        for s, n_ in cnt.most_common(4)), flush=True)
    swt = torch.from_numpy(sw).to(dev)
    lossf = nn.CrossEntropyLoss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    Xt = torch.from_numpy(Xtr).float().to(dev)
    yt = torch.from_numpy(ytr).long().to(dev)
    Xv = torch.from_numpy(Xva).float().to(dev)
    rng = np.random.default_rng(args.seed)

    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / f"music_{args.tag}.pt"
    best, best_ep = 1.0, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(yt))
        tot = 0.0
        for s in range(0, len(order), args.batch):
            idx = torch.from_numpy(order[s:s + args.batch]).to(dev)
            opt.zero_grad(set_to_none=True)
            loss = (lossf(model(Xt[idx]), yt[idx]) * swt[idx]).mean()
            loss.backward()
            opt.step()
            tot += float(loss)
        model.eval()
        with torch.inference_mode():
            p = torch.softmax(model(Xv).float(), dim=-1)[:, 1].cpu().numpy()
        e = eer(p, yva)
        mark = ""
        if e < best:
            best, best_ep = e, ep
            torch.save({"state": model.state_dict(), "eer": e, "epoch": ep,
                        "mu": mu, "sd": sd, "args": vars(args)}, ckpt)
            mark = "  ← 저장"
        if ep % 5 == 0 or mark:
            print(f"epoch {ep:3d}  loss {tot/max(1,len(order)//args.batch):.4f}  "
                  f"검증 음악 EER {e:.4f}{mark}", flush=True)

    print(f"\n최고 {best:.4f} (epoch {best_ep})   현재 실제 0.3996  "
          f"({time.time()-t0:.0f}s)")
    # 출처별로 쪼개 본다 — 지문 암기 여부는 여기서 드러난다
    ck = torch.load(str(ckpt), map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"]); model.eval()
    with torch.inference_mode():
        p = torch.softmax(model(Xv).float(), dim=-1)[:, 1].cpu().numpy()
    print(f"\n{'출처':26s} {'라벨':5s} {'n':>5s}  중앙 P(AI음악)")
    for d in sorted(set(sva), key=lambda z: -np.median(p[sva == z])):
        sel = sva == d
        print(f"{d:26s} {'가짜' if yva[sel][0] else '진짜':5s} "
              f"{int(sel.sum()):5d}  {np.median(p[sel]):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
