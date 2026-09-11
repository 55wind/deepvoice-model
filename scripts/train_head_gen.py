"""우리 합성 데이터셋으로 DF-Arena 헤드를 파인튜닝한다. 목표는 **오경보 감소**다.

2026-09-01 진단
  가짜를 놓치는 게 문제가 아니었다. 출처별 P(가짜) 중앙값:

      가짜  asv4-hold           0.9796      가짜  gen-acestep-vocal  0.9575
      진짜  proc-resynth-rs     0.9374  ←   진짜  musan-rv           0.7570
      진짜  asvspoof-real       0.1101      진짜  (음성 없는 파일)     0.7176

  후처리를 거친 **진짜** 오디오를 0.94 로 찍는다. 규정은 이걸 REAL 이라고 한다
  ("성분을 새로 생성하지 않는 후처리만 적용된 경우"). 실제 사람 노래도, 음성이
  아예 없는 파일도 가짜로 의심한다.

  음성 EER 0.1467 중 0.087 이 이 오경보에서 나온다(셋을 빼면 0.0594).

  그래서 학습 목표는 탐지력이 아니라 경계 다시 긋기다. 사전학습 가중치에서
  출발해 낮은 LR 로 조금만 움직인다.

무엇에 대한 헤드인가
  캐시는 **원본 혼합음**(분리 전) 특징이다. 제출 스크립트의
  `MUSIC_SOURCE="df_full"` / `FILE_SOURCE="df_full"` 이 쓰는 바로 그 입력이고,
  그 둘이 ADS 의 72% 를 차지한다. 분리 스템까지 캐시하려면 HTDemucs 가 붙어
  4시간이 든다 — 메커니즘이 되는지 싸게 본 다음에 투자한다.

  따라서 학습 목표 라벨은 기본이 FILE_FAKE 다.

생성기 홀드아웃
  train 과 val 은 생성기가 겹치지 않는다.
      train  asv15-train / sonics-fv-tr / gen-acestep-music
      val    asv4-hold   / sonics-fv-va / gen-acestep-vocal

  **제로샷을 못 이기면 올리지 않는다.** 밑바닥 학습 세 번이 실패한 뒤 세운 규율이다.

증강 (2026-09-07 추가)
  헤드를 다섯 번 학습해 다섯 번 다 리더보드에서 졌고, **잘 맞출수록 더 크게
  졌다**(gen1 +0.004 → pm −0.004 → voice1 −0.025). 깨끗한 무증강 특징만 보니
  헤드가 "가짜인가" 대신 "우리가 만든 오디오인가"를 배운 탓이다.

  `--aug N` 을 주면 `gen_{split}_aug{N}` 캐시를 **학습에만** 덧붙인다.
  RawBoost 를 건 파형에서 뽑은 특징이다(`scripts/cache_feats_aug.py`).

      학습   깨끗한 것 + 증강한 것
      검증   깨끗한 것만        ← 기준을 바꾸면 이전 수치와 비교가 안 된다

    python scripts/train_head_gen.py --epochs 4
    python scripts/train_head_gen.py --epochs 4 --aug 1 --tag aug1
    python scripts/train_head_gen.py --zero-shot-only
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
    """Head / eer / batches 는 train_conformer.py 것을 쓴다(중복 구현 금지)."""
    spec = importlib.util.spec_from_file_location(
        "tc", ROOT / "scripts" / "train_conformer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(split: str, stem: str = "full", aug: int = 0):
    suffix = "" if stem == "full" else f"_{stem}"
    name = f"gen_{split}{suffix}" + (f"_aug{aug}" if aug else "")
    d = DATA / "feats" / name
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    shards = sorted(d.glob("shard_*.npy"))
    if not shards:
        sys.exit(f"{d} 에 샤드가 없다. cache_feats_gen.py 를 먼저 돌릴 것")
    parts = [np.load(p, mmap_mode="r") for p in shards]
    n = sum(p.shape[0] for p in parts)
    if n != len(man):
        sys.exit(f"{name}: 샤드 {n:,} 와 목록 {len(man):,} 가 어긋난다 — 추출이 덜 끝났다")
    return parts, man


def block_order(n: int, block: int, rng, mirror: int = 0) -> np.ndarray:
    """블록 안에서만 섞은 순서를 만든다.

    왜 (2026-09-07)
      깨끗한 캐시 11.1 GB + 증강 캐시 10.9 GB = 22 GB 를 mmap 으로 연다.
      전역 셔플이면 한 배치가 22 GB 전역에 흩어진 행을 건드리므로 결국 전부
      페이지 캐시에 올라온다. RAM 32 GB 에서 학습이 메모리 부족으로 죽었다.

      블록(기본 2,000행) 안에서만 섞고 블록 순서를 섞으면 상주량이 블록 하나로
      떨어지면서 무작위성은 사실상 유지된다. 한 블록에 이미 수백 개 파일이
      섞여 있어 라벨이 뭉치지 않는다.

    mirror
      증강본을 붙이면 목록이 [깨끗한 n개][증강 n개] 가 되고 i 와 i+mirror 가
      **같은 구간**이다. 블록을 연속 구간으로만 잡으면 배치가 전부 깨끗하거나
      전부 증강이 되는데, `first_bn` 이 BatchNorm 이라 배치 통계가 두 갈래로
      갈린다. 짝을 같은 블록에 넣어 한 배치에 섞이게 한다.
    """
    if block <= 0:
        return rng.permutation(n)
    base = mirror if mirror else n
    out = []
    for s in rng.permutation(int(np.ceil(base / block))):
        lo = int(s) * block
        hi = min(lo + block, base)
        idx = np.arange(lo, hi)
        if mirror:
            idx = np.concatenate([idx, idx + mirror])
        out.append(rng.permutation(idx))
    return np.concatenate(out)


def file_scores(seg_scores: np.ndarray, man: list[dict], target: str):
    """구간 점수를 파일 단위로 평균낸다. 평가는 파일 단위로 해야 EER 이 맞다."""
    acc = collections.defaultdict(list)
    lab = {}
    for i, r in enumerate(man):
        acc[r["ID"]].append(seg_scores[i])
        lab[r["ID"]] = int(r[target])
    ids = sorted(acc)
    return (np.array([np.mean(acc[t]) for t in ids]),
            np.array([lab[t] for t in ids]), ids)


def by_source(seg_scores: np.ndarray, man: list[dict]) -> list[tuple]:
    """출처별 P(가짜) 중앙값. 오경보가 줄었는지 여기서 확인한다."""
    acc = collections.defaultdict(list)
    for i, r in enumerate(man):
        key = (r.get("voice_dataset") or "(음성없음)", r["VOICE_FAKE"])
        acc[key].append(seg_scores[i])
    return sorted(((k[0], k[1], len(v), float(np.median(v)))
                   for k, v in acc.items()), key=lambda x: -x[3])


def evaluate(tc, h, parts, man, device, bs, target):
    import torch

    h.eval()
    s = np.zeros(len(man))
    idx = np.arange(len(man))
    with torch.inference_mode():
        for sel, xb in tc.batches(parts, idx, bs, False):
            x = torch.from_numpy(xb).to(device)
            p = torch.softmax(h(x).float(), dim=-1)[:, 0]      # spoof=0
            s[sel] = p.detach().cpu().numpy()
    fs, fy, _ = file_scores(s, man, target)
    return tc.eer(fs, fy), s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--train-encoders", type=int, default=2)
    ap.add_argument("--target", default="FILE_FAKE",
                    choices=["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE"])
    ap.add_argument("--stem", default="full", choices=["full", "voice"],
                    help="full=원본 혼합음(FILE/MUSIC 축), "
                         "voice=분리 보컬 스템(VOICE 축)")
    ap.add_argument("--aug", type=int, default=0,
                    help="0 이면 깨끗한 캐시만. N>0 이면 gen_{split}_aug{N} 을 "
                         "**학습에만** 덧붙인다. 검증은 항상 깨끗한 쪽이다")
    ap.add_argument("--train-split", default="train",
                    help="학습에 쓸 split 이름. 데이터를 새로 만들면 바뀐다 "
                         "(2026-09-09 의 재구성본은 train2)")
    ap.add_argument("--val-split", default="val",
                    help="검증에 쓸 split 이름")
    ap.add_argument("--max-shards", type=int, default=0,
                    help="학습 캐시에서 앞 N 개 샤드만 쓴다(0 이면 전부). "
                         "gen_train2 가 11 GB 라 mmap 상주가 크고, 다른 "
                         "프로젝트가 RAM 을 잡으면 우리 학습이 먼저 종료된다. "
                         "방향만 볼 때는 일부만 써도 충분하다")
    ap.add_argument("--shuffle-block", type=int, default=2000,
                    help="이 크기의 블록 안에서만 섞는다(0 이면 전역 셔플). "
                         "mmap 상주량을 블록 하나로 묶어 RAM 을 지킨다")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--tag", default="gen1")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.backends.cudnn.enabled = False        # 이 카드에서 conv1d 를 터뜨린다
    device = args.device if torch.cuda.is_available() else "cpu"
    tc = _tc()

    vparts, vman = load(args.val_split, args.stem)
    print(f"검증 {len(vman):,} 구간 / "
          f"{len({r['ID'] for r in vman}):,} 파일  "
          f"목표={args.target}  스템={args.stem}", flush=True)

    h = tc.Head.build(device, args.train_encoders)

    t0 = time.time()
    base, base_seg = evaluate(tc, h, vparts, vman, device, args.batch, args.target)
    print(f"\n제로샷 {args.target} EER {base:.4f}  ({time.time() - t0:.0f}s)")
    print(f"{'출처':22s} {'라벨':5s} {'n':>5s}   중앙")
    for ds, lab, n, med in by_source(base_seg, vman):
        print(f"{ds:22s} {'가짜' if lab == '1' else '진짜':5s} {n:5d}   {med:.4f}")
    if args.zero_shot_only:
        return 0

    tparts, tman = load(args.train_split, args.stem)
    if args.max_shards and args.max_shards < len(tparts):
        # 샤드는 목록 순서와 같은 순서로 저장된다. 앞 N 개만 쓰면 목록도 그만큼
        # 잘라야 인덱스가 어긋나지 않는다.
        keep = sum(p.shape[0] for p in tparts[:args.max_shards])
        tparts, tman = tparts[:args.max_shards], tman[:keep]
        print(f"학습 캐시를 앞 {args.max_shards} 샤드로 제한 "
              f"({keep:,} 구간, 약 {keep * 201 * 1280 * 2 / 1024**3:.1f} GB)",
              flush=True)
    n_clean = len(tman)
    if args.aug:
        # 증강본을 **덧붙인다**(대체가 아니다). 깨끗한 것도 계속 봐야 한다 —
        # 평가셋에 깨끗한 파일도 들어 있기 때문이다.
        aparts, aman = load(args.train_split, args.stem, args.aug)
        tparts = tparts + aparts
        tman = tman + aman
        print(f"증강 {len(aman):,} 구간 합침 (gen_train_aug{args.aug})",
              flush=True)
    y = np.array([int(r[args.target]) for r in tman])
    print(f"\n학습 {len(tman):,} 구간  가짜 {int(y.sum()):,} / "
          f"진짜 {int((1 - y).sum()):,}", flush=True)

    w = torch.tensor([len(y) / (2 * max((y == 1).sum(), 1)),      # 로짓 0 = spoof
                      len(y) / (2 * max((y == 0).sum(), 1))],
                     dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in h.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    # 로짓 인덱스 0 이 spoof 다. 라벨 1(가짜) → 목표 0, 라벨 0(진짜) → 목표 1
    tgt = 1 - y

    best, best_ep = base, 0
    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / f"head_{args.tag}.pt"

    # 이어받기. 이 카드는 "CUDA error: unknown error" 로 예고 없이 튄다
    # (2026-09-01~02 에 추출·학습 양쪽에서 반복). 크래시가 epoch 하나만
    # 잃도록 옵티마이저 상태까지 저장한다. 다시 띄우면 그 다음 epoch 부터 간다.
    resume = OUT_DIR / f"head_{args.tag}.resume.pt"
    start_ep = 1
    if resume.is_file():
        rk = torch.load(str(resume), map_location=device, weights_only=False)
        h.load_state_dict(rk["state"])
        opt.load_state_dict(rk["opt"])
        start_ep = int(rk["epoch"]) + 1
        best, best_ep = float(rk["best"]), int(rk["best_ep"])
        print(f"이어받기: epoch {rk['epoch']} 까지 끝남, 최고 {best:.4f} "
              f"(epoch {best_ep}) — {start_ep} 부터", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        h.train()
        tot, nb, t1 = 0.0, 0, time.time()
        # 셔플은 여기서 직접 한다(shuffle=False). tc.batches 의 전역 셔플은
        # mmap 22 GB 를 통째로 페이지 캐시에 올려 RAM 32 GB 를 넘긴다.
        order = block_order(len(tman), args.shuffle_block, rng,
                            mirror=n_clean if args.aug else 0)
        for sel, xb in tc.batches(parts=tparts, idx=order,
                                  size=args.batch, shuffle=False):
            x = torch.from_numpy(xb).to(device)
            t = torch.from_numpy(tgt[sel]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(h(x), t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in h.parameters() if p.requires_grad], 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        e, seg = evaluate(tc, h, vparts, vman, device, args.batch, args.target)
        mark = ""
        if e < best:
            best, best_ep = e, ep
            torch.save({"state": h.state_dict(), "eer": e, "epoch": ep,
                        "args": vars(args)}, ckpt)
            mark = "  ← 저장"
        torch.save({"state": h.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "best": best, "best_ep": best_ep}, resume)
        print(f"epoch {ep}  loss {tot / max(nb, 1):.4f}  "
              f"검증 EER {e:.4f}  ({time.time() - t1:.0f}s){mark}", flush=True)
        if mark:
            for ds, lab, n, med in by_source(seg, vman)[:5]:
                print(f"    {ds:20s} {'가짜' if lab == '1' else '진짜'} {med:.4f}")

    resume.unlink(missing_ok=True)
    print(f"\n제로샷 {base:.4f}  →  최고 {best:.4f} (epoch {best_ep})")
    print("**제로샷을 못 이겼다. 올리지 않는다.**" if best >= base
          else f"개선 {base - best:+.4f}  →  {ckpt.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
