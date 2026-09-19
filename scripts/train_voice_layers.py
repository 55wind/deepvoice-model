"""음성 헤드 — DF 특징 + AntiDeepfake **전 층**. train_voice_pool.py 와 같은 데이터·가중·선택.

왜 (2026-09-20) 음악 헤드를 13층으로 바꿔 LB +0.0069. 음성 헤드는 AntiDeepfake 마지막 층만 쓴다.
풀링 last(대조군 = 지금 제출과 같은 정보) / mean / wsum(층 가중 학습 후 고정) / concat.
주의: 검증 EER 은 지금 헤드가 0.0007 로 **포화**다. 판정은 gate_voice_layers.py(r2)로 한다.

    python scripts/train_voice_layers.py --pool concat --out voice_L_concat.pt
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
FEATS, MODELS = ROOT / "data" / "external" / "feats", ROOT / "models"
TAGS = ["voice", "koreal"]          # voice_pool_ko.pt 와 같은 묶음


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    fnr, fpr = 1 - np.cumsum(t) / t.sum(), np.cumsum(1 - t) / (1 - t).sum()
    i = int(np.argmin(np.abs(fpr - fnr))); return float((fnr[i] + fpr[i]) / 2)


def load(split):
    Ds, As, ys = [], [], []
    for t in TAGS:
        d = FEATS / f"{t}_{split}"
        if not (d / "doneL.npy").exists() or not np.load(d / "doneL.npy").all():
            sys.exit(f"{d.name}: 층 캐시가 끝나지 않았다")
        df = np.load(d / "emb_df.npy"); adl = np.asarray(np.load(d / "emb_adL.npy", mmap_mode="r"), np.float32)
        y = np.array([int(r["VOICE_FAKE"]) for r in json.loads((d / "manifest.json").read_text(encoding="utf-8"))])
        keep = (np.abs(df).sum(1) > 0) & (np.abs(adl).reshape(len(adl), -1).sum(1) > 0)
        Ds.append(df[keep]); As.append(adl[keep]); ys.append(y[keep])
    return np.concatenate(Ds), np.concatenate(As), np.concatenate(ys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["last", "mean", "wsum", "concat"], required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--out", required=True, help="models/ 안의 파일명만")
    a = ap.parse_args()
    import torch, torch.nn as nn
    torch.manual_seed(a.seed)
    Dt, At, yt = load("train"); Dv, Av, yv = load("val")
    L = At.shape[1]
    mdf, sdf = Dt.mean(0, keepdims=True), Dt.std(0, keepdims=True) + 1e-6
    mad, sad = At.mean(0, keepdims=True), At.std(0, keepdims=True) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    din = Dt.shape[1] + (L * At.shape[2] if a.pool == "concat" else At.shape[2])
    head = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)).to(dev)
    lw = nn.Parameter(torch.zeros(L, device=dev))

    def feat(D, A):
        if a.pool == "last": z = A[:, -1]
        elif a.pool == "mean": z = A.mean(1)
        elif a.pool == "concat": z = A.reshape(len(A), -1)
        else: z = (torch.softmax(lw, 0)[None, :, None] * A).sum(1)
        return torch.cat([D, z], 1)
    T = lambda x: torch.from_numpy(x.astype(np.float32)).to(dev)
    XD, XA, Y = T((Dt - mdf) / sdf), T((At - mad) / sad), torch.from_numpy(yt).long().to(dev)
    VD, VA = T((Dv - mdf) / sdf), T((Av - mad) / sad)
    w = np.where(yt == 1, len(yt) / (2 * (yt == 1).sum()), len(yt) / (2 * (yt == 0).sum())).astype(np.float32)
    W = torch.from_numpy(w).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + ([lw] if a.pool == "wsum" else []), lr=1e-3, weight_decay=1e-2)
    lf = nn.CrossEntropyLoss(reduction="none"); rng = np.random.default_rng(a.seed)
    best, state = 9.0, None
    for ep in range(1, a.epochs + 1):
        head.train()
        order = rng.permutation(len(Y))
        for s in range(0, len(Y), 128):
            ix = torch.from_numpy(order[s:s + 128]).to(dev)
            opt.zero_grad(set_to_none=True)
            (lf(head(feat(XD[ix], XA[ix])), Y[ix]) * W[ix]).mean().backward(); opt.step()
        head.eval()
        with torch.inference_mode():
            pv = torch.softmax(head(feat(VD, VA)), -1)[:, 1].cpu().numpy()
        e = eer(pv, yv)
        if e < best:
            best = e
            state = ({k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                     torch.softmax(lw, 0).detach().cpu().numpy().copy(), ep)
    print(f"[{a.pool}] 학습 {len(yt):,} 검증 {len(yv):,}  검증 EER {best:.4f} (epoch {state[2]})")
    torch.save({"state": state[0], "ad_pool": a.pool, "layer_w": state[1].astype(np.float32),
                "mu_df": mdf.astype(np.float32), "sd_df": sdf.astype(np.float32),
                "mu_ad": mad.astype(np.float32), "sd_ad": sad.astype(np.float32),
                "eer": best, "epoch": state[2], "feat": "both", "tags": TAGS}, MODELS / a.out)
    print(f"저장 models/{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
