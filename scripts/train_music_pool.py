"""MERT 임베딩 위에 음악 축 분류기를 학습한다 — **정직한 홀드아웃 판**.

이전 판(train_music_mert.py)과 무엇이 다른가
  같은 구조(768 -> 256 -> 2, 약 0.2M)를 쓴다. X안이 26번 중 유일하게 이긴
  조합이고, 파라미터를 늘리면 지문을 외운다는 것이 확인됐다.

  바뀐 것은 **데이터**다.

      전   우리가 직접 섞은 합성셋. 가짜 음악 생성기는 ACE-Step 하나.
           검증에 "학습에서 안 본 생성기" 가 0개.
           -> 로컬 EER 0.0979, 실제 0.4057. 4배. 암기량을 재고 있었다.

      후   아무도 안 섞은 원본만. 가짜 생성기 4종 학습 / 2종 검증.
           검증 2종(mustango·stable_audio_open)은 학습에 한 번도 안 나온다.
           믹싱이 없으므로 "우리 믹싱 코드" 라는 지문도 없다.

  즉 이번 검증 숫자는 **처음으로 탐지 성능을 재는 값**이다.
  이전 수치와 직접 비교하면 안 된다 — 재는 대상이 다르다.

왜 음악부터인가
  음악 축이 유일한 병목이다. 리더보드 실측으로 M = 71/175 = 0.4057 이고
  무작위(0.5)보다 0.094 나을 뿐이다. 가중치가 0.3 이라 여기서만 0.077 이 나온다.
  그리고 음악은 믹싱이 필요 없어 음성·노래 데이터를 기다리지 않아도 된다.

기준선
  MERT 제로샷(헤드 없이)과 반드시 비교한다. **제로샷을 못 이기면 올리지 않는다.**
  밑바닥 학습이 13전 2패한 뒤 세운 규율이다.

    python scripts/train_music_pool.py --epochs 30
    python scripts/train_music_pool.py --zero-shot-only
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
FEATS = ROOT / "data" / "external" / "feats"
OUT_DIR = ROOT / "models"


def eer(scores: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-scores, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load(split: str, tag: str):
    d = FEATS / f"mert_{tag}_{split}"
    emb = np.load(d / "emb.npy")
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if len(man) != emb.shape[0]:
        sys.exit(f"{split}: 임베딩 {emb.shape[0]} 와 목록 {len(man)} 가 어긋난다")
    keep = np.abs(emb).sum(axis=1) > 0          # 무음이라 0 벡터로 남은 행은 버린다
    y = np.array([int(r["MUSIC_FAKE"]) for r in man])[keep]
    src = np.array([r["dataset"] for r in man])[keep]
    print(f"{split}: {int(keep.sum()):,}/{len(man):,}  가짜 {y.mean():.1%}")
    print(f"  가짜 출처 {dict(collections.Counter(src[y == 1]).most_common(6))}")
    print(f"  진짜 출처 {dict(collections.Counter(src[y == 0]).most_common(6))}")
    return emb[keep], y, src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pool")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--out", default="music_pool.pt")
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--zero-shot-only", action="store_true")
    a = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr, str_src = load("train", a.tag)
    Xva, yva, sva = load("val", a.tag)

    unseen = sorted(set(sva[yva == 1]) - set(str_src[ytr == 1]))
    print(f"\n검증에만 있는 가짜 생성기: {unseen}")
    if not unseen:
        print("  ** 검증에 '학습에서 안 본 생성기' 가 없다. 이 숫자는 암기량이다. **")

    # 표준화는 **학습셋 통계로만**. 검증 통계를 쓰면 누수다.
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd

    # 기준선: 학습 없이 임베딩 첫 주성분으로 가른 값. 헤드가 이걸 못 이기면 의미 없다.
    c1 = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
    base = Xva @ c1
    print(f"\n기준선(평균차 투영) 검증 음악 EER {eer(base, yva):.4f}")
    print(f"리더보드 실측 현재 음악 EER 0.4057 (무작위 0.5)")
    if a.zero_shot_only:
        return 0

    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], a.hidden), nn.ReLU(),
        nn.Dropout(a.dropout),
        nn.Linear(a.hidden, 2)).to(dev)
    print(f"헤드 {sum(p.numel() for p in model.parameters())/1e6:.2f}M / "
          f"학습 표본 {len(ytr):,}", flush=True)

    sw = np.where(ytr == 1,
                  len(ytr) / (2 * max((ytr == 1).sum(), 1)),
                  len(ytr) / (2 * max((ytr == 0).sum(), 1))).astype(np.float32)
    swt = torch.from_numpy(sw).to(dev)
    lossf = nn.CrossEntropyLoss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    Xt = torch.from_numpy(Xtr).float().to(dev)
    yt = torch.from_numpy(ytr).long().to(dev)
    Xv = torch.from_numpy(Xva).float().to(dev)
    rng = np.random.default_rng(a.seed)

    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / a.out
    best, best_ep = 1.0, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(yt))
        tot = 0.0
        for s in range(0, len(order), a.batch):
            idx = torch.from_numpy(order[s:s + a.batch]).to(dev)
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
                        "mu": mu, "sd": sd, "args": vars(a)}, ckpt)
            mark = "  ← 저장"
        if ep % 5 == 0 or mark:
            print(f"epoch {ep:3d}  loss {tot/max(1,len(order)//a.batch):.4f}  "
                  f"검증 음악 EER {e:.4f}{mark}", flush=True)

    print(f"\n최고 {best:.4f} (epoch {best_ep})   {time.time()-t0:.0f}s")
    ck = torch.load(str(ckpt), map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"]); model.eval()
    with torch.inference_mode():
        p = torch.softmax(model(Xv).float(), dim=-1)[:, 1].cpu().numpy()
    print(f"\n{'출처':26s} {'라벨':5s} {'n':>6s}  중앙 P(AI음악)")
    for d in sorted(set(sva), key=lambda z: -np.median(p[sva == z])):
        sel = sva == d
        print(f"{d:26s} {'가짜' if yva[sel][0] else '진짜':5s} "
              f"{int(sel.sum()):6d}  {np.median(p[sel]):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
