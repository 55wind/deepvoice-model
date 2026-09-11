"""캐시된 SSL 특징 위에서 DF-Arena 의 conformer 만 파인튜닝한다.

전제
  `scripts/cache_ssl_feats.py` 가 conformer 입력(201x1280)을 디스크에 구워뒀다.
  SSL 은 얼려 있으므로 여기서는 GPU 가 가볍고 한 판이 몇 분이면 끝난다.

**제로샷 기준선이 공짜다**
  같은 캐시에 사전학습 conformer 를 그대로 돌린 값이 제로샷이다. 입력이 완전히
  같으므로 파인튜닝과 공정하게 비교된다. 이 스크립트는 항상 둘 다 찍는다.

  자체 모델을 세 번 학습해 세 번 다 리더보드에서 무너졌다. 그때 없었던 규율이
  이것이다 — **미지의 생성기에서 제로샷을 못 이기면 올리지 않는다.**

홀드아웃
  학습 A01~A06 / 검증 A07~A19. 겹치지 않는다(ASVspoof2019 LA 설계).

라벨
  DF-Arena 규약. spoof=0, bonafide=1. 따라서 logits[:,0] 이 spoof 다.
  가짜 점수 = softmax(logits)[:,0].

    python scripts/train_conformer.py --epochs 6
    python scripts/train_conformer.py --zero-shot-only     # 기준선만 잰다
"""

from __future__ import annotations

import argparse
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
FEATS = DATA / "feats" / "asvspoof_min"
DF_BIN = DATA / "raw" / "dacon-open" / "baseline" / "model" / "df_arena_1b" / "pytorch_model.bin"
MODEL_DIR = DATA / "raw" / "dacon-open" / "baseline" / "model"
OUT_DIR = ROOT / "models"

T_FRAMES, D_EMB = 201, 1280


def eer(scores: np.ndarray, is_fake: np.ndarray) -> float:
    """가짜 점수와 정답(1=가짜)에서 EER. 문턱을 훑어 FAR 과 FRR 이 만나는 곳."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], is_fake[order]
    n_fake, n_real = int(y.sum()), int((1 - y).sum())
    if n_fake == 0 or n_real == 0:
        return float("nan")
    # 문턱을 위에서 내리며: 지금까지 가짜로 부른 것들
    tp = np.cumsum(y)                 # 맞게 가짜라 한 것
    fp = np.cumsum(1 - y)             # 진짜를 가짜라 한 것
    frr = 1.0 - tp / n_fake           # 가짜를 놓친 비율
    far = fp / n_real                 # 진짜를 가짜라 한 비율
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


class Head:
    """first_bn + selu + conformer. DF-Arena 에서 이 부분만 떼어 학습한다."""

    @staticmethod
    def build(device, train_encoders: int):
        import torch
        import torch.nn as nn

        if str(MODEL_DIR) not in sys.path:
            sys.path.insert(0, str(MODEL_DIR))
        from df_arena_1b.conformer import FinalConformer

        class _H(nn.Module):
            def __init__(self):
                super().__init__()
                self.first_bn = nn.BatchNorm2d(num_features=1)
                self.selu = nn.SELU(inplace=True)
                self.conformer = FinalConformer(
                    emb_size=1280, heads=4, ffmult=4,
                    exp_fac=2, kernel_size=31, n_encoders=4)

            def forward(self, x):                 # x (B,T,D)
                x = self.first_bn(x.unsqueeze(1))
                x = self.selu(x).squeeze(1)
                out, _ = self.conformer(x)
                return out                        # (B,2)

        h = _H()

        # 사전학습 가중치에서 시작한다. **랜덤 초기화가 아니다** — 밑바닥 학습이
        # 세 번 실패한 이유가 제로샷 일반화를 버리고 시작했기 때문이다.
        # 5 GB 원본 대신 미리 뽑아둔 0.74 GB 초기값을 쓴다. 원본을 여기서 읽으면
        # 그 5 GB 가 프로세스에 남아(파이썬이 OS 에 곧바로 반환하지 않는다)
        # 증강 캐시를 mmap 할 여유가 사라진다 — 2026-09-07 에 학습이 두 번
        # 메모리 부족으로 강제 종료됐다. scripts/export_head_init.py 가 만든다.
        init = ROOT / "models" / "head_init.pt"
        if init.is_file():
            print(f"헤드 초기값 적재 ({init.stat().st_size / 1024**3:.2f} GB)",
                  flush=True)
            want = torch.load(str(init), map_location="cpu", weights_only=True)
        else:
            print(f"사전학습 가중치 적재 "
                  f"({DF_BIN.stat().st_size / 1024**3:.1f} GB, CPU) — "
                  f"export_head_init.py 를 돌리면 0.74 GB 로 줄어든다", flush=True)
            sd = torch.load(str(DF_BIN), map_location="cpu", weights_only=True)
            want = {}
            for k, v in sd.items():
                for pre in ("backbone.first_bn.", "backbone.conformer."):
                    if k.startswith(pre):
                        want[k[len("backbone."):]] = v
            del sd
        missing, unexpected = h.load_state_dict(want, strict=False)
        del want
        print(f"  실린 키 {len(missing)=} {len(unexpected)=}", flush=True)
        if unexpected:
            sys.exit(f"예상 못한 키가 있다: {unexpected[:5]}")

        # 하위 encoder 를 얼린다. 185M 을 13k 표본으로 다 풀면 과적합한다.
        if train_encoders < 4:
            for i, blk in enumerate(h.conformer.encoder_blocks):
                if i < 4 - train_encoders:
                    for p in blk.parameters():
                        p.requires_grad_(False)
        n_tr = sum(p.numel() for p in h.parameters() if p.requires_grad)
        print(f"  학습 대상 {n_tr / 1e6:.1f}M / 전체 "
              f"{sum(p.numel() for p in h.parameters()) / 1e6:.1f}M", flush=True)
        return h.to(device)


def load_cache() -> tuple[list, list[dict]]:
    man = json.loads((FEATS / "manifest.json").read_text(encoding="utf-8"))
    shards = sorted(FEATS.glob("shard_*.npy"))
    if not shards:
        sys.exit(f"{FEATS} 에 샤드가 없다. cache_ssl_feats.py 를 먼저 돌릴 것")
    parts = [np.load(p, mmap_mode="r") for p in shards]
    n = sum(p.shape[0] for p in parts)
    if n != len(man):
        sys.exit(f"샤드 {n:,}개와 목록 {len(man):,}개가 어긋난다 — 추출이 덜 끝났다")
    return parts, man


def batches(parts, idx, size, shuffle, rng=None):
    """샤드 경계를 넘나들며 배치를 만든다. mmap 이라 통째로 안 올린다."""
    sizes = [p.shape[0] for p in parts]
    offs = np.cumsum([0] + sizes)
    order = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(order), size):
        sel = np.sort(order[s:s + size])
        out = np.empty((len(sel), T_FRAMES, D_EMB), dtype=np.float32)
        for j, g in enumerate(sel):
            k = int(np.searchsorted(offs, g, side="right") - 1)
            out[j] = parts[k][g - offs[k]]
        yield sel, out


def evaluate(h, parts, man, idx, device, bs) -> tuple[float, np.ndarray]:
    import torch

    h.eval()
    scores = np.zeros(len(idx), dtype=np.float64)
    truth = np.array([1 - man[i]["label"] for i in idx], dtype=np.int64)  # 1=가짜
    pos = {g: j for j, g in enumerate(idx)}
    with torch.inference_mode():
        for sel, xb in batches(parts, np.asarray(idx), bs, False):
            x = torch.from_numpy(xb).to(device)
            p = torch.softmax(h(x).float(), dim=-1)[:, 0]      # spoof=0
            for j, g in enumerate(sel):
                scores[pos[int(g)]] = float(p[j])
    return eer(scores, truth), scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--train-encoders", type=int, default=2,
                    help="위에서부터 몇 개 encoder 를 풀지 (0~4)")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--tag", default="ft1")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    # cuDNN 을 끈다. 2026-09-01 에 이것 하나로 갈렸다 — 켜면 conv1d 에서
    # CUDNN_STATUS_EXECUTION_FAILED 로 4샤드마다 죽었고, 끄니 53샤드를 실패
    # 0회로 통과했다. conformer 의 depthwise conv 도 같은 경로를 탄다.
    torch.backends.cudnn.enabled = False

    device = args.device if torch.cuda.is_available() else "cpu"
    parts, man = load_cache()
    tr = [i for i, r in enumerate(man) if r["role"] == "train"]
    ho = [i for i, r in enumerate(man) if r["role"] == "holdout"]
    print(f"학습 {len(tr):,} / 홀드아웃 {len(ho):,}  device={device}", flush=True)

    h = Head.build(device, args.train_encoders)

    t0 = time.time()
    base_eer, _ = evaluate(h, parts, man, ho, device, args.batch)
    print(f"\n제로샷 홀드아웃 EER {base_eer:.4f}   ({time.time() - t0:.0f}s)",
          flush=True)
    if args.zero_shot_only:
        return 0

    # 학습셋은 spoof 6000 / bonafide 2580 으로 기울어 있다. 손실에서 되맞춘다.
    y = np.array([man[i]["label"] for i in tr])
    w = torch.tensor([len(y) / (2 * max((y == 0).sum(), 1)),
                      len(y) / (2 * max((y == 1).sum(), 1))],
                     dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in h.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)

    best, best_ep = base_eer, 0
    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / f"conformer_{args.tag}.pt"

    for ep in range(1, args.epochs + 1):
        h.train()
        tot, nb, t1 = 0.0, 0, time.time()
        for sel, xb in batches(parts, np.asarray(tr), args.batch, True, rng):
            x = torch.from_numpy(xb).to(device)
            t = torch.tensor([man[int(g)]["label"] for g in sel],
                             dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(h(x), t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in h.parameters() if p.requires_grad], 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        e, _ = evaluate(h, parts, man, ho, device, args.batch)
        mark = ""
        if e < best:
            best, best_ep = e, ep
            torch.save({"state": h.state_dict(), "eer": e, "epoch": ep,
                        "args": vars(args)}, ckpt)
            mark = "  ← 저장"
        print(f"epoch {ep}  loss {tot / max(nb, 1):.4f}  "
              f"홀드아웃 EER {e:.4f}  ({time.time() - t1:.0f}s){mark}", flush=True)

    print(f"\n제로샷 {base_eer:.4f}  →  최고 {best:.4f} (epoch {best_ep})")
    if best >= base_eer:
        print("**제로샷을 못 이겼다. 올리지 않는다.**")
    else:
        print(f"개선 {base_eer - best:+.4f}  →  {ckpt.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
