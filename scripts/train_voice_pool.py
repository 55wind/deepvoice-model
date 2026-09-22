"""음성 축 헤드를 **외부 한국어 데이터만**으로 학습한다.

위치 (2026-09-13)
  음악 축은 train_music_pool.py 로 새 데이터에 옮겼다(검증 EER 0.0756).
  음성 축은 아직 제로샷이다 — 우리가 한 번도 학습시킨 적이 없다.
  리더보드 실측 V = 49/225 = 0.2178.

  가짜 음성이 **한국어 TTS 12종**(MLAAD ko)으로 들어왔고 진짜는 AI Hub
  상담음성(한국어·전화채널)이다. 처음으로 한국어 대 한국어를 학습한다.

규율
  1) 제로샷(cache_voice_pool.py 가 같은 패스에서 측정)을 **못 이기면 올리지
     않는다**. 밑바닥 학습이 13전 2패한 뒤 세운 규칙이다.
  2) 구조는 768/1024 -> 256 -> 2 로 고정. 26번 중 유일하게 이긴 X안의 크기다.
     키우면 생성기 지문을 외운다.
  3) 표준화는 학습셋 통계로만.
  4) 검증 TTS 4종은 학습에 없다. 이 숫자는 암기량이 아니라 일반화다.

입력
  emb_df  DF-Arena 1B 공유특징 평균 (1024)
  emb_ad  AntiDeepfake MMS-300M 풀링 (1024)
  --feat both 면 두 개를 이어 2048 로 쓴다. 오차가 독립적이라는 제3자 실측이
  앙상블 근거다(HANDOFF 4.3).

    python scripts/train_voice_pool.py --feat both --epochs 30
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


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_one(split, tag, feat):
    d = FEATS / f"{tag}_{split}"
    if not (d / "zeroshot.npy").is_file():
        return None
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    df = np.load(d / "emb_df.npy")
    ad = np.load(d / "emb_ad.npy")
    zs = np.load(d / "zeroshot.npy")
    X = {"df": df, "ad": ad, "both": np.concatenate([df, ad], axis=1)}[feat]
    keep = np.abs(X).sum(axis=1) > 0
    y = np.array([int(r["VOICE_FAKE"]) for r in man])
    ds = np.array([r["dataset"] for r in man])
    kind = np.array([tag] * len(man))
    return X[keep], y[keep], ds[keep], zs[keep], kind[keep]


def load(split, tags, feat):
    """여러 묶음(말소리·가창)을 이어 붙인다.

    평가셋의 음성 축은 말하기와 노래를 **둘 다** 포함한다. 한쪽만 학습하면
    다른 쪽이 제로샷으로 남는다. 그래서 한 헤드로 같이 학습하고, 측정은
    묶음별로 따로 찍는다 — 합쳐진 숫자 하나만 보면 어디가 깨졌는지 모른다.
    """
    parts = [load_one(split, t, feat) for t in tags]
    got = [q for q in parts if q is not None]
    miss = [t for t, q in zip(tags, parts) if q is None]
    if miss:
        print(f"  (없어서 건너뜀: {miss})")
    if not got:
        sys.exit(f"{split}: 캐시가 하나도 없다")
    X = np.concatenate([q[0] for q in got])
    y = np.concatenate([q[1] for q in got])
    ds = np.concatenate([q[2] for q in got])
    zs = np.concatenate([q[3] for q in got])
    kd = np.concatenate([q[4] for q in got])
    print(f"{split}: {len(y):,}개  가짜 {y.mean():.1%}  차원 {X.shape[1]}  "
          f"묶음 {dict(collections.Counter(kd))}")
    print(f"  가짜 {dict(collections.Counter(ds[y==1]).most_common(12))}")
    print(f"  진짜 {dict(collections.Counter(ds[y==0]).most_common(8))}")
    return X, y, ds, zs, kd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="voice,song",
                    help="쉼표로 구분. voice=말소리(한국어), song=가창(CtrSVDD)")
    ap.add_argument("--feat", default="both", choices=["df", "ad", "both"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--out", default="voice_pool.pt")
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--save-last", action="store_true",
                    help="검증 최저점 대신 마지막 에폭을 저장한다(검증이 0.0007 로 포화, 2026-09-23)")
    a = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    Xtr, ytr, dtr, ztr, ktr = load("train", tags, a.feat)
    Xva, yva, dva, zva, kva = load("val", tags, a.feat)

    unseen = sorted(set(dva[yva == 1]) - set(dtr[ytr == 1]))
    print(f"\n검증에만 있는 TTS: {unseen}")
    if not unseen:
        print("  ** 안 본 생성기가 0개다. 이 숫자는 암기량이다. **")

    print(f"\n{'제로샷 기준선':18s} {'검증 EER':>9s}")
    names = ["df_mean", "df_max", "antidf_mean", "antidf_max"]
    zbest, zname = 1.0, ""
    for j, nm in enumerate(names):
        e = eer(zva[:, j], yva)
        print(f"{nm:18s} {e:9.4f}")
        if e < zbest:
            zbest, zname = e, nm
    ens = np.nanmean(zva[:, [0, 2]], axis=1)
    e = eer(ens, yva)
    print(f"{'앙상블 mean':18s} {e:9.4f}")
    if e < zbest:
        zbest, zname = e, "앙상블"
    print(f"-> 이겨야 하는 값 {zbest:.4f} ({zname})")

    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd

    model = nn.Sequential(nn.Linear(Xtr.shape[1], a.hidden), nn.ReLU(),
                          nn.Dropout(a.dropout), nn.Linear(a.hidden, 2)).to(dev)
    print(f"\n헤드 {sum(p.numel() for p in model.parameters())/1e6:.2f}M / "
          f"학습 {len(ytr):,}", flush=True)

    sw = np.where(ytr == 1, len(ytr) / (2 * max((ytr == 1).sum(), 1)),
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
        if e < best or (a.save_last and ep == a.epochs):
            best, best_ep = e, ep
            torch.save({"state": model.state_dict(), "eer": e, "epoch": ep,
                        "mu": mu, "sd": sd, "feat": a.feat, "args": vars(a)},
                       ckpt)
            mark = "  ← 저장"
        if ep % 5 == 0 or mark:
            print(f"epoch {ep:3d}  loss {tot/max(1,len(order)//a.batch):.4f}  "
                  f"검증 음성 EER {e:.4f}{mark}", flush=True)

    print(f"\n최고 {best:.4f} (epoch {best_ep})  {time.time()-t0:.0f}s")
    print(f"제로샷 {zbest:.4f} → 헤드 {best:.4f}  "
          f"{'개선' if best < zbest else '**제로샷이 더 낫다 — 올리지 않는다**'}")
    ck = torch.load(str(ckpt), map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"]); model.eval()
    with torch.inference_mode():
        p = torch.softmax(model(Xv).float(), dim=-1)[:, 1].cpu().numpy()
    print(f"\n{'출처':34s} {'라벨':5s} {'n':>6s}  중앙 P(가짜)  제로샷df")
    for d in sorted(set(dva), key=lambda z: -np.median(p[dva == z])):
        s = dva == d
        print(f"{d:34s} {'가짜' if yva[s][0] else '진짜':5s} {int(s.sum()):6d}  "
              f"{np.median(p[s]):11.4f}  {np.nanmedian(zva[s,0]):7.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
