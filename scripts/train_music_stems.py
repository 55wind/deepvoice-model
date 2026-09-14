"""Train a music head on cached HTDemucs-instrumental MERT embeddings.

Each (label, source-domain) contributes equal total loss.  This prevents a
large FMA or Suno subset from becoming a corpus identifier for the label.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATS, MODELS = ROOT / "data" / "external" / "feats", ROOT / "models"


def eer(scores, labels):
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]; nf, nr = int(y.sum()), int((1-y).sum())
    fnr, fpr = 1 - np.cumsum(y)/nf, np.cumsum(1-y)/nr
    i = int(np.argmin(np.abs(fpr-fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def load(tag, split):
    folder = FEATS / f"mert_{tag}_{split}"
    x = np.load(folder / "emb.npy")
    rows = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    done = np.load(folder / "done.npy")
    y = np.asarray([r["MUSIC_FAKE"] for r in rows], dtype=np.int64)
    # FakeMusicCaps 생성기 셋은 **한 코퍼스**다. 따로 세면 가짜 도메인이 4개가 되어
    # 노래 생성기(SONICS)가 가짜 손실의 1/4 만 받는다. 코퍼스 단위로 묶는다.
    domain = np.asarray(["fmc" if r["dataset"].startswith("fmc-") else r["dataset"]
                         for r in rows])
    keep = (done == 1) & (np.abs(x).sum(1) > 0)
    return x[keep], y[keep], domain[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="song_music")
    ap.add_argument("--extra-train-tags", default="",
                    help="학습에 더 붙일 캐시 태그들(쉼표). 검증은 --tag 것만 쓴다")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--out", default="music_song_stem.pt")
    args = ap.parse_args()
    import torch
    import torch.nn as nn
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xt, yt, dt = load(args.tag, "train"); xv, yv, dv = load(args.tag, "val")
    for extra in [t.strip() for t in args.extra_train_tags.split(",") if t.strip()]:
        xe, ye, de = load(extra, "train")
        xt, yt, dt = np.concatenate([xt, xe]), np.concatenate([yt, ye]), np.concatenate([dt, de])
    # 사람 노래 반주(fma-rv·musan-rv)는 **보컬 분리 흔적이 있는 진짜**라는 한 부류다.
    # 도메인을 코퍼스별로 두면 진짜 도메인 수가 늘어 이 부류의 가중이 흐려진다.
    dt = np.asarray(["human-song-stem" if d in ("fma-rv", "musan-rv") else d for d in dt])
    print(f"train {len(yt):,}: {Counter(zip(yt,dt))}")
    print(f"val   {len(yv):,}: {Counter(zip(yv,dv))}")
    if set(yt) != {0,1} or set(yv) != {0,1}:
        raise SystemExit("both splits need both labels")
    mu, sd = xt.mean(0, keepdims=True), xt.std(0, keepdims=True) + 1e-6
    xt, xv = (xt-mu)/sd, (xv-mu)/sd
    model = nn.Sequential(nn.Linear(768,256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256,2)).to(dev)
    # First make labels balanced, then make source domains balanced within a
    # label.  Equalising all cells directly would accidentally give 75% of the
    # loss to real music when there are three real domains and one AI domain.
    cells = np.asarray([f"{y}:{d}" for y,d in zip(yt,dt)])
    sizes = Counter(cells)
    domains_by_label = {label: len(set(dt[yt == label])) for label in (0, 1)}
    weights = np.asarray([1 / (2 * domains_by_label[y] * sizes[c])
                          for y, c in zip(yt, cells)], np.float32)
    weights *= len(weights)/weights.sum()
    X, Y, W = torch.from_numpy(xt).float().to(dev), torch.from_numpy(yt).to(dev), torch.from_numpy(weights).to(dev)
    XV = torch.from_numpy(xv).float().to(dev)
    opt, lossfn = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2), nn.CrossEntropyLoss(reduction="none")
    rng, best = np.random.default_rng(args.seed), 1.0
    MODELS.mkdir(exist_ok=True)
    for epoch in range(1,args.epochs+1):
        model.train()
        order = rng.permutation(len(Y))
        for start in range(0,len(Y),128):
            ix = torch.from_numpy(order[start:start+128]).to(dev)
            opt.zero_grad(set_to_none=True); loss=(lossfn(model(X[ix]),Y[ix])*W[ix]).mean(); loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode(): p=torch.softmax(model(XV),-1)[:,1].cpu().numpy()
        score=eer(p,yv)
        if score < best:
            best=score; torch.save({"state":model.state_dict(),"mu":mu,"sd":sd,"eer":score,"epoch":epoch,"args":vars(args)},MODELS/args.out)
        if epoch == 1 or epoch % 5 == 0: print(f"epoch {epoch:02d}: val EER {score:.4f}; best {best:.4f}")
    ck = torch.load(MODELS/args.out, map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"]); model.eval()
    with torch.inference_mode(): p=torch.softmax(model(XV),-1)[:,1].cpu().numpy()
    print(f"\n최고 epoch {ck['epoch']}  검증 EER {ck['eer']:.4f}")
    print(f"{'domain':26s} {'label':5s} {'n':>5s}  median  P>0.5")
    for d in sorted(set(dv)):
        ix = dv == d
        print(f"{d:26s} {'AI' if yv[ix][0] else 'real':5s} {ix.sum():5d}  {np.median(p[ix]):.4f}  {(p[ix]>0.5).mean():5.1%}")


if __name__ == "__main__":
    main()
