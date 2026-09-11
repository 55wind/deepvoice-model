"""부분 합성을 잡도록 DF-Arena 헤드를 학습한다.

배경 (2026-09-02)
```
전체가 가짜 (통짜 ElevenLabs)   EER 0.0100
22.7초 중 1~3초만 가짜          EER 0.4000      40배
```
  겹쳐 훑어도 0.38 이 한계였다. 분할 문제가 아니라 **4.04초 창에 가짜가 일부만
  들어 있으면 모델이 반응하지 않는 것**이다.

  지금까지 헤드 파인튜닝이 축당 0.01 에 그친 것은 **이미 잘하는 것을 조금 더
  잘하게** 만들었기 때문이다. 이번엔 아예 못 하던 것을 가르친다.

학습 목표는 창 라벨, 평가는 파일 단위
  `SEG_FAKE` 로 학습한다 — 가짜가 걸린 창만 가짜다. 파일 라벨을 모든 창에
  뿌리면 진짜 창을 가짜로 배워 오경보를 새로 만든다.

  평가는 대회와 같게 **파일 단위**로 한다. 창 점수를 모아 파일 점수를 만드는데,
  부분 합성은 일부 창에만 증거가 있으므로 max 계열이 유리할 것으로 본다.
  mean / max / p90 을 다 찍어 확인한다.

  홀드아웃: train 은 ASVspoof A01~A06, val 은 A07~A19 + ElevenLabs 다.

**두 가지를 함께 지켜야 한다**
  부분 합성을 잡게 되면서 통짜 가짜를 놓치거나 진짜에 오경보를 내면 소용없다.
  그래서 기존 검증셋(gen_val, 통짜)에서도 같이 재고 둘 다 보고한다.

    python scripts/train_partial.py --epochs 4
    python scripts/train_partial.py --zero-shot-only
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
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
T_FRAMES, D_EMB = 201, 1280


def _tc():
    spec = importlib.util.spec_from_file_location(
        "tc", ROOT / "scripts" / "train_conformer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(name: str):
    d = DATA / "feats" / name
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    shards = sorted(d.glob("shard_*.npy"))
    if not shards:
        sys.exit(f"{d} 에 샤드가 없다")
    parts = [np.load(p, mmap_mode="r") for p in shards]
    n = sum(p.shape[0] for p in parts)
    if n != len(man):
        sys.exit(f"{name}: 샤드 {n:,} 와 목록 {len(man):,} 가 어긋난다")
    return parts, man


def score_all(tc, h, parts, man, device, bs) -> np.ndarray:
    import torch

    h.eval()
    s = np.zeros(len(man))
    with torch.inference_mode():
        for sel, xb in tc.batches(parts, np.arange(len(man)), bs, False):
            x = torch.from_numpy(xb).to(device)
            p = torch.softmax(h(x).float(), dim=-1)[:, 0]      # spoof=0
            s[sel] = p.detach().cpu().numpy()
    return s


def file_eer(tc, seg: np.ndarray, man: list[dict], key: str) -> dict:
    """창 점수를 파일로 모아 EER. 집계 방식을 다 본다."""
    acc, lab = collections.defaultdict(list), {}
    for i, r in enumerate(man):
        acc[r["ID"]].append(seg[i])
        lab[r["ID"]] = int(r[key])
    ids = sorted(acc)
    y = np.array([lab[t] for t in ids])
    out = {}
    for agg, fn in [("mean", np.mean), ("max", np.max),
                    ("p90", lambda v: np.quantile(v, 0.90))]:
        out[agg] = tc.eer(np.array([fn(acc[t]) for t in ids]), y)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--train-encoders", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="epoch 당 배치 수 상한. 0 이면 전부. "
                         "짧게 끊어야 자주 저장되고, 작업이 죽어도 잃는 게 적다")
    ap.add_argument("--mix", action="store_true",
                    help="통짜(gen_train)를 함께 학습한다. 부분합성만 배우면 "
                         "통짜를 잊는다 — 실측 0.1856 → 0.2389")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--tag", default="partial1")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"
    tc = _tc()

    vp, vm = load("partial_val")
    gp, gm = load("gen_val")            # 기존 통짜 검증셋 — 퇴보 감시용
    print(f"부분합성 검증 {len(vm):,}창 / "
          f"{len({r['ID'] for r in vm}):,}파일", flush=True)

    h = tc.Head.build(device, args.train_encoders)

    def report(tag: str):
        sp = score_all(tc, h, vp, vm, device, args.batch)
        sg = score_all(tc, h, gp, gm, device, args.batch)
        pe = file_eer(tc, sp, vm, "FILE_FAKE")
        ge = file_eer(tc, sg, gm, "FILE_FAKE")
        print(f"  {tag:10s} 부분합성 mean {pe['mean']:.4f} max {pe['max']:.4f} "
              f"p90 {pe['p90']:.4f}   |   통짜 mean {ge['mean']:.4f} "
              f"max {ge['max']:.4f}", flush=True)
        return pe, ge

    t0 = time.time()
    print("\n제로샷:", flush=True)
    base_p, base_g = report("zero-shot")
    print(f"  ({time.time() - t0:.0f}s)")
    if args.zero_shot_only:
        return 0

    tp, tm = load("partial_train")
    y = np.array([int(r["SEG_FAKE"]) for r in tm])
    if args.mix:
        # 통짜 학습셋을 붙인다. 그쪽은 파일 전체가 가짜이므로 모든 창이 가짜다.
        # 부분합성만 배우면 통짜를 잊는다(2026-09-02 실측 0.1856 → 0.2389).
        gp2, gm2 = load("gen_train")
        tp = tp + gp2
        tm = tm + gm2
        y = np.r_[y, np.array([int(r["FILE_FAKE"]) for r in gm2])]
        print(f"통짜 {len(gm2):,}창 합침", flush=True)
    print(f"학습 {len(tm):,}창  가짜창 {int(y.sum()):,} "
          f"({y.mean():.1%}) / 진짜창 {int((1 - y).sum()):,}", flush=True)

    w = torch.tensor([len(y) / (2 * max((y == 1).sum(), 1)),
                      len(y) / (2 * max((y == 0).sum(), 1))],
                     dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in h.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    tgt = 1 - y                          # 로짓 0 = spoof

    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / f"head_{args.tag}.pt"
    resume = OUT_DIR / f"head_{args.tag}.resume.pt"
    best, best_ep, start_ep = base_p["max"], 0, 1
    if resume.is_file():
        rk = torch.load(str(resume), map_location=device, weights_only=False)
        h.load_state_dict(rk["state"]); opt.load_state_dict(rk["opt"])
        start_ep = int(rk["epoch"]) + 1
        best, best_ep = float(rk["best"]), int(rk["best_ep"])
        print(f"이어받기: epoch {rk['epoch']} 까지 끝남 → {start_ep} 부터",
              flush=True)

    for ep in range(start_ep, args.epochs + 1):
        h.train()
        tot, nb, t1 = 0.0, 0, time.time()
        steps = 0
        for sel, xb in tc.batches(parts=tp, idx=np.arange(len(tm)),
                                  size=args.batch, shuffle=True, rng=rng):
            x = torch.from_numpy(xb).to(device)
            t = torch.from_numpy(tgt[sel]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(h(x), t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in h.parameters() if p.requires_grad], 5.0)
            opt.step()
            tot += float(loss); nb += 1
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        print(f"epoch {ep}  loss {tot / max(nb, 1):.4f}  "
              f"({time.time() - t1:.0f}s)", flush=True)
        pe, ge = report(f"epoch {ep}")
        if pe["max"] < best:
            best, best_ep = pe["max"], ep
            torch.save({"state": h.state_dict(), "eer": best, "epoch": ep,
                        "args": vars(args)}, ckpt)
            print("    ← 저장", flush=True)
        torch.save({"state": h.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "best": best, "best_ep": best_ep}, resume)

    resume.unlink(missing_ok=True)
    print(f"\n부분합성(max)  제로샷 {base_p['max']:.4f}  →  최고 {best:.4f} "
          f"(epoch {best_ep})")
    print("**제로샷을 못 이겼다. 올리지 않는다.**" if best >= base_p["max"]
          else f"개선 {base_p['max'] - best:+.4f}  →  {ckpt.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
