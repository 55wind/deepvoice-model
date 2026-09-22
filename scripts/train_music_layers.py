"""음악 헤드 — MERT **13개 층**을 쓰는 버전. 학습·선택 방식은 train_music_v4.py 와 같다.

왜 (2026-09-18)
  지금 헤드는 MERT 마지막 층 평균만 쓴다. r2 층 탐침(5겹 교차검증):
      층 12(현재) 0.2550   층 10 0.1925   층 평균 0.2075   전 층 이어붙임 0.1800
      말 밑에 깔린 AI 음악   층 12 0.3204  ->  이어붙임 0.2646
  마지막 층이 거의 제일 나쁘다. 같은 데이터로 풀링만 바꿔 비교하고 제일 나은 것을 저장한다.

풀링
  last    층 12 만 (지금 제출과 같은 정보 — 대조군)
  mean    13개 층 평균
  concat  13개 층 이어붙임 (9,984 차원)
  wsum    층마다 가중치를 학습(softmax) — 저장할 때 **고정 배열로 굳힌다**.
          추론 쪽은 평범한 Sequential 만 읽으면 된다(제출 스크립트 self-contained 유지).

캐시: scripts/cache_music_items.py --layers 가 만든 mlay_* (N, 13, 768) float16.

    python scripts/train_music_layers.py --pool wsum --stage 1 --out music_L1_wsum.pt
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
TRAIN = {1: ["mlay_L_v2_train", "mlay_L_v2fma", "mlay_L_v2musan"],
         # 3 = 1단계 + ArtifactBench 21종. 2026-09-19: Q 가 1단계로만 학습돼 안 본 생성기
         #     적발이 85.3% -> 52.0% 로 떨어졌다. v5 의 일반화는 ArtifactBench 에서 왔다.
         3: ["mlay_L_v2_train", "mlay_L_v2fma", "mlay_L_v2musan", "mlay_L_v5_ai"],
         # 4 = 2단계(S, LB 0.7507) + 홀드아웃이던 ArtifactBench 4종(chirp v3.5·Udio 최신·
         #     Stable Audio v2·Riffusion). YuE 만 미지 판정용으로 남긴다. 2026-09-19.
         4: ["mlay_L_v2_train", "mlay_L_v2fma", "mlay_L_v2musan",
             "mlay_L_v5_ai", "mlay_L_suno", "mlay_L_mix", "mlay_L_ab_extra"],
         2: ["mlay_L_v2_train", "mlay_L_v2fma", "mlay_L_v2musan",
             "mlay_L_v5_ai", "mlay_L_suno", "mlay_L_mix"]}
VAL = [("v2val", "mlay_L_v2_val"), ("bgm", "mlay_L_bgm")]


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    fnr, fpr = 1 - np.cumsum(t) / t.sum(), np.cumsum(1 - t) / (1 - t).sum()
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def group(d):
    if d.startswith("mix:"):
        return None
    if d.startswith("fmc"):
        return "fmc"
    if d in ("fma-rv", "musan-rv"):
        return "human-song-stem"
    return d


def load(folder: Path):
    x = np.load(folder / "emb.npy", mmap_mode="r")
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    done = np.load(folder / "done.npy")
    y = np.array([int(r["MUSIC_FAKE"]) for r in man], dtype=np.int64)
    raw = np.array([r.get("domain") or r.get("dataset") for r in man])
    dom = np.array([("mix-ai" if yy else "mix-real") if str(d).startswith("mix:") else group(str(d))
                    for d, yy in zip(raw, y)])
    x = np.asarray(x, dtype=np.float32)
    keep = (done == 1) & (np.abs(x).reshape(len(x), -1).sum(1) > 0)
    return x[keep], y[keep], dom[keep], raw[keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["last", "mean", "concat", "wsum"], default="wsum")
    ap.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", default="",
                    help="학습에서 뺄 도메인(쉼표, 접두사 일치). 기여도 측정용")
    ap.add_argument("--out", required=True, help="models/ 안의 파일명만")
    ap.add_argument("--extra-train", action="append", default=[],
                    help="FEATS 아래의 추가 학습 캐시 디렉터리")
    ap.add_argument("--extra-val", action="append", default=[],
                    help="FEATS 아래의 추가 검증 캐시 디렉터리")
    ap.add_argument("--selection-val", default="",
                    help="선택 기준 검증 키. 추가 검증을 주면 그 키를 권장")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)

    requested_train = TRAIN[a.stage] + a.extra_train
    dirs = [d for d in requested_train if (FEATS / d / "emb.npy").exists()]
    miss = [d for d in requested_train if d not in dirs]
    if miss:
        sys.exit(f"캐시 없음: {miss}")          # 조용히 건너뛰지 않는다 (18-A 함정)
    parts = [load(FEATS / d) for d in dirs]
    Xt = np.concatenate([p[0] for p in parts]); yt = np.concatenate([p[1] for p in parts])
    dt = np.concatenate([p[2] for p in parts]); rt = np.concatenate([p[3] for p in parts])
    drop = [x.strip() for x in a.drop.split(",") if x.strip()]
    if drop:
        keep = ~np.array([any(str(r).startswith(x) for x in drop) for r in rt])
        print(f"제외 {drop}: {int((~keep).sum()):,}개 빠짐")
        Xt, yt, dt = Xt[keep], yt[keep], dt[keep]
    val_dirs = dict(VAL)
    val_dirs.update((d, d) for d in a.extra_val)
    V = {k: load(FEATS / d) for k, d in val_dirs.items()
         if (FEATS / d / "emb.npy").exists()}
    selection_val = a.selection_val or ("v2val" if not a.extra_val else a.extra_val[0])
    if selection_val not in V:
        sys.exit(f"선택 검증 캐시 없음: {selection_val}")
    print(f"[{a.pool}] 학습 {len(yt):,} 가짜 {yt.mean():.1%}  검증 " +
          ", ".join(f"{k} {len(v[1]):,}" for k, v in V.items()), flush=True)

    mu = Xt.mean(0, keepdims=True); sd = Xt.std(0, keepdims=True) + 1e-6   # (1,13,768)
    cells = np.array([f"{y}:{d}" for y, d in zip(yt, dt)]); size = Counter(cells)
    nd = {lab: len(set(dt[yt == lab])) for lab in (0, 1)}
    w = np.array([1 / (2 * nd[y] * size[c]) for y, c in zip(yt, cells)], np.float32); w *= len(w) / w.sum()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    din = 13 * 768 if a.pool == "concat" else 768
    head = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)).to(dev)
    lw = nn.Parameter(torch.zeros(13, device=dev))             # wsum 전용

    def pool(Z):                                               # Z: (B,13,768) 표준화됨
        if a.pool == "last":
            return Z[:, 12]
        if a.pool == "mean":
            return Z.mean(1)
        if a.pool == "concat":
            return Z.reshape(len(Z), -1)
        return (torch.softmax(lw, 0)[None, :, None] * Z).sum(1)

    params = list(head.parameters()) + ([lw] if a.pool == "wsum" else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    lf = nn.CrossEntropyLoss(reduction="none")
    X = torch.from_numpy(((Xt - mu) / sd).astype(np.float32)).to(dev)
    Y = torch.from_numpy(yt).to(dev); W = torch.from_numpy(w).to(dev)
    VX = {k: torch.from_numpy(((v[0] - mu) / sd).astype(np.float32)).to(dev) for k, v in V.items()}
    rng = np.random.default_rng(a.seed)
    best, best_state, best_ep = 9.0, None, 0

    def evaluate():
        head.eval()
        with torch.inference_mode():
            return {k: torch.softmax(head(pool(VX[k])), -1)[:, 1].cpu().numpy() for k in V}

    for ep in range(1, a.epochs + 1):
        head.train()
        order = rng.permutation(len(Y))
        for s0 in range(0, len(Y), 128):
            ix = torch.from_numpy(order[s0:s0 + 128]).to(dev)
            opt.zero_grad(set_to_none=True)
            (lf(head(pool(X[ix])), Y[ix]) * W[ix]).mean().backward()
            opt.step()
        P = evaluate()
        e2 = eer(P["v2val"], V["v2val"][1])
        es = eer(P[selection_val], V[selection_val][1])
        eb = eer(P["bgm"], V["bgm"][1]) if "bgm" in P else np.nan
        score = np.nanmean([es, e2, eb])
        if score < best:
            best, best_ep = score, ep
            best_state = ({k: v.detach().clone() for k, v in head.state_dict().items()},
                          torch.softmax(lw, 0).detach().cpu().numpy().copy())
        if ep == 1 or ep % 10 == 0:
            print(f"epoch {ep:02d}: {selection_val} {es:.4f}  "
                  f"v2val {e2:.4f}  bgm {eb:.4f}  선택 {score:.4f} "
                  f"(best {best:.4f} @ {best_ep})", flush=True)

    head.load_state_dict(best_state[0])
    lw_final = best_state[1]
    with torch.no_grad():
        lw.copy_(torch.log(torch.from_numpy(lw_final).to(dev) + 1e-12))
    P = evaluate()
    print(f"\n[{a.pool}] 선택 epoch {best_ep}")
    print(f"  {selection_val} EER {eer(P[selection_val], V[selection_val][1]):.4f}")
    print(f"  v2val EER {eer(P['v2val'], V['v2val'][1]):.4f}")
    if "bgm" in P:
        yb, rb = V["bgm"][1], V["bgm"][3]; lv = np.array([r.split(":")[1] for r in rb])
        print(f"  bgm   EER {eer(P['bgm'], yb):.4f}   " + "  ".join(
            f"{L} {eer(P['bgm'][lv == L], yb[lv == L]):.4f}" for L in ("solo", "db0", "db-10", "db-20")))
    if a.pool == "wsum":
        print("  층 가중치 " + " ".join(f"{i}:{v:.2f}" for i, v in enumerate(lw_final)))

    MODELS.mkdir(exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in head.state_dict().items()},
                "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
                "pool": a.pool, "layer_w": lw_final.astype(np.float32),
                "eer": float(eer(P[selection_val], V[selection_val][1])),
                "eer_selection": selection_val,
                "eer_bgm": float(eer(P["bgm"], V["bgm"][1])) if "bgm" in P else None,
                "epoch": best_ep, "crop_sec": 12.0, "train_dirs": dirs}, MODELS / a.out)
    print(f"저장 models/{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
