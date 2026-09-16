"""음악 헤드 v4 — Suno 확장 + 말소리 겹침(대칭) 학습. 제출 경로와 같은 768->256->2.

학습 캐시 (전부 demucs 반주 가운데 12초 -> MERT-95M 마지막 층 평균)
  기존  mert_song_music_v2_train · v2fma_train · v2musan_train
  신규  mitem_v4_train_suno · mitem_v4_train_mix
검증
  v2val   mert_song_music_v2_val   Udio · FMC 2종(안 본 생성기) / FMA 노래 · K-pop · 국악
  bgm     mitem_v4_val_bgm         160곡 x (단독, 0, -10, -20 dB)  — 배경음악 겹침
  suno    mitem_v4_val_suno        Suno 15% (같은 생성기, 적발률만)

에폭 선택 = (v2val EER + bgm EER) / 2. 한 검증에만 맞추지 않게.
가중: 라벨 반반 -> 라벨 안에서 도메인 균등.

    python scripts/train_music_v4.py --out music_v4.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FEATS, MODELS = ROOT / "data" / "external" / "feats", ROOT / "models"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def group(d):
    if d.startswith("mix:"):
        return None                          # 라벨로 정한다
    if d.startswith("fmc"):
        return "fmc"
    if d in ("fma-rv", "musan-rv"):
        return "human-song-stem"
    if d in ("suno-song", "suno-ko-song"):
        return "suno-song"
    return d


def load(folder: Path):
    x = np.load(folder / "emb.npy")
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    done = np.load(folder / "done.npy")
    y = np.array([int(r["MUSIC_FAKE"]) for r in man], dtype=np.int64)
    raw = np.array([r.get("domain") or r.get("dataset") for r in man])
    dom = np.array([("mix-ai" if yy else "mix-real") if str(d).startswith("mix:") else group(str(d))
                    for d, yy in zip(raw, y)])
    keep = (done == 1) & (np.abs(x).sum(1) > 0)
    return x[keep].astype(np.float32), y[keep], dom[keep], raw[keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--no-mix", action="store_true", help="겹침 항목 없이(비교용)")
    ap.add_argument("--add-train", default="", help="학습에 붙일 캐시 폴더(쉼표)")
    ap.add_argument("--add-val", default="", help="검증에 더할 캐시 폴더 name=dir (쉼표)")
    ap.add_argument("--out", default="music_v4.pt")
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)

    tr_dirs = ["mert_song_music_v2_train", "mert_song_music_v2fma_train", "mert_song_music_v2musan_train",
               "mitem_v4_train_suno"] + ([] if a.no_mix else ["mitem_v4_train_mix"])
    tr_dirs += [d.strip() for d in a.add_train.split(",") if d.strip()]
    parts = [load(FEATS / d) for d in tr_dirs if (FEATS / d / "emb.npy").exists()]
    Xt = np.concatenate([p[0] for p in parts]); yt = np.concatenate([p[1] for p in parts])
    dt = np.concatenate([p[2] for p in parts])
    print(f"학습 {len(yt):,}  가짜 {yt.mean():.1%}\n  {dict(Counter(zip(yt.tolist(), dt.tolist())))}")

    V = {}
    extra_val = [tuple(x.split("=", 1)) for x in a.add_val.split(",") if "=" in x]
    for name, d in [("v2val", "mert_song_music_v2_val"), ("bgm", "mitem_v4_val_bgm"),
                    ("suno", "mitem_v4_val_suno")] + extra_val:
        if (FEATS / d / "emb.npy").exists():
            V[name] = load(FEATS / d)
    for k, v in V.items():
        print(f"검증 {k}: {len(v[1]):,}  가짜 {v[1].mean():.1%}")

    mu, sd = Xt.mean(0, keepdims=True), Xt.std(0, keepdims=True) + 1e-6
    cells = np.array([f"{y}:{d}" for y, d in zip(yt, dt)]); size = Counter(cells)
    nd = {lab: len(set(dt[yt == lab])) for lab in (0, 1)}
    w = np.array([1 / (2 * nd[y] * size[c]) for y, c in zip(yt, cells)], np.float32); w *= len(w) / w.sum()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    lf = nn.CrossEntropyLoss(reduction="none")
    X = torch.from_numpy((Xt - mu) / sd).to(dev); Y = torch.from_numpy(yt).to(dev); W = torch.from_numpy(w).to(dev)
    VX = {k: torch.from_numpy(((v[0] - mu) / sd).astype(np.float32)).to(dev) for k, v in V.items()}
    rng = np.random.default_rng(a.seed)
    best, best_state, best_ep = 9.0, None, 0

    def evaluate():
        m.eval()
        with torch.inference_mode():
            return {k: torch.softmax(m(VX[k]), -1)[:, 1].cpu().numpy() for k in V}

    for ep in range(1, a.epochs + 1):
        m.train()
        order = rng.permutation(len(Y))
        for s0 in range(0, len(Y), 128):
            ix = torch.from_numpy(order[s0:s0 + 128]).to(dev)
            opt.zero_grad(set_to_none=True)
            (lf(m(X[ix]), Y[ix]) * W[ix]).mean().backward()
            opt.step()
        P = evaluate()
        e2 = eer(P["v2val"], V["v2val"][1]) if "v2val" in P else np.nan
        eb = eer(P["bgm"], V["bgm"][1]) if "bgm" in P else np.nan
        score = np.nanmean([e2, eb])
        if score < best:
            best, best_ep = score, ep
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if ep == 1 or ep % 10 == 0:
            print(f"epoch {ep:02d}: v2val {e2:.4f}  bgm {eb:.4f}  선택점수 {score:.4f} (best {best:.4f} @ {best_ep})", flush=True)

    m.load_state_dict(best_state)
    P = evaluate()
    print(f"\n선택 epoch {best_ep}")
    if "v2val" in P:
        y2, raw2 = V["v2val"][1], V["v2val"][3]
        print(f"  v2val EER {eer(P['v2val'], y2):.4f}   (반주 v2 는 0.2137)")
        for d in sorted(set(raw2)):
            k = raw2 == d
            print(f"    {d:26s} {'AI' if y2[k][0] else '진짜':4s} {int(k.sum()):4d}  P>0.5 {(P['v2val'][k] > 0.5).mean():5.1%}")
    if "bgm" in P:
        yb, rb = V["bgm"][1], V["bgm"][3]
        lv = np.array([r.split(":")[1] for r in rb])
        print(f"  bgm  EER {eer(P['bgm'], yb):.4f}")
        for L in ("solo", "db0", "db-10", "db-20"):
            k = lv == L
            print(f"    {L:6s} EER {eer(P['bgm'][k], yb[k]):.4f}   AI 적발 {(P['bgm'][k][yb[k]==1] > 0.5).mean():5.1%}  "
                  f"진짜 오탐 {(P['bgm'][k][yb[k]==0] > 0.5).mean():5.1%}   (v2: 0.3250/0.3625/0.3625/0.3750)")
    for k in P:
        if k in ("v2val", "bgm"):
            continue
        yk, rk = V[k][1], V[k][3]
        line = f"  {k}: n={len(yk)}  적발 {(P[k][yk==1] > 0.5).mean():.1%}" if (yk == 1).any() else f"  {k}: n={len(yk)}"
        print(line)
        if len(set(rk)) > 1:
            for d in sorted(set(rk)):
                sel = rk == d          # m 은 모델 변수라 가리면 안 된다
                print(f"    {d:30s} {int(sel.sum()):5d}  중앙 {np.median(P[k][sel]):.4f}  P>0.5 {(P[k][sel] > 0.5).mean():5.1%}")

    MODELS.mkdir(exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "mu": mu, "sd": sd,
                "eer": float(eer(P["v2val"], V["v2val"][1])) if "v2val" in P else None,
                "eer_bgm": float(eer(P["bgm"], V["bgm"][1])) if "bgm" in P else None,
                "epoch": best_ep, "crop_sec": 12.0, "train_dirs": tr_dirs}, MODELS / a.out)
    print(f"저장 models/{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
