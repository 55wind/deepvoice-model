"""RawBoost 로 **증강한** 오디오에서 conformer 입력을 캐시한다.

왜 새 스크립트가 필요한가 (2026-09-06)
  헤드를 다섯 번 학습해 다섯 번 다 리더보드에서 졌고, **잘 맞출수록 더 크게
  졌다**(head_gen1 +0.004 → head_pm −0.004 → head_voice1 −0.025).

  원인은 증강이 하나도 없다는 것이다. 깨끗한 무증강 특징으로 학습하니 헤드가
  "가짜인가"가 아니라 "우리가 만든 오디오인가"를 배운다. 자세한 진단은
  `scripts/rawboost.py` 와 `docs/submission_log.md` 의 S안 항목에 있다.

  **그런데 기존 캐시 구조가 증강을 원천적으로 막는다.** 증강은 SSL 을 통과하기
  전 원시 파형에 걸어야 하는데 `cache_feats_gen.py` 는 SSL 출력을 고정해서
  저장했다. 그래서 증강한 파형으로 **다시 추출**해야 한다. 이 스크립트다.

무엇이 다른가
  `cache_feats_gen.py` 와 추출 경로는 완전히 같다. 딱 한 곳, 구간을 잘라낸 뒤
  SSL 에 넣기 전에 RawBoost 를 거는 것만 다르다. 나머지(스템 분리, 무음 처리,
  샤드 재개, 크기 잠금)는 같은 동작이어야 비교가 공정하다. 그래서 그 함수들을
  다시 쓰지 않고 `cache_feats_gen` 에서 그대로 불러 쓴다.

  목록의 각 구간이 `--aug N` 개로 늘어난다.

      aug=0        원본 그대로. 깨끗한 것도 계속 봐야 한다
      aug=1..N     RawBoost 적용

  용량이 (N+1) 배가 된다. 구간당 514 KB 이므로 `--dry-run` 으로 예상치를 먼저
  보고 판단할 것.

  **`--skip-clean` 을 기본으로 쓴다.** aug=0 은 기존 `gen_{split}` 캐시와 같은
  데이터이므로 다시 뽑을 이유가 없다. 학습할 때 두 캐시를 함께 읽으면 된다
  (`train_partial.py` 가 이미 `tp = tp + gp2` 로 그렇게 한다).
  gen_train 기준으로 11.6 GB 와 GPU 두 시간을 아낀다 — 이 머신에서 가장 비싼
  자원이 GPU 가동 시간이다.

재현성
  난수 씨앗을 (ID, seg, aug) 로 정한다. 샤드 단위로 재개하므로, 크래시 뒤에
  다시 띄워도 **같은 구간에는 같은 증강**이 걸린다. 전역 RNG 를 쓰면 재개할
  때마다 다른 소리가 나와 캐시가 조용히 섞인다.

**부하 주의 (2026-09-06)**
  이 작업은 GPU 풀로드로 2~3시간이다. 사용자 판단으로 이 머신은 파워 문제로
  꺼진다. **전원 문제가 해결되기 전에는 돌리지 말 것.**

    python scripts/cache_feats_aug.py --split train --aug 3 --dry-run
    python scripts/cache_feats_aug.py --split train --aug 3
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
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
T_FRAMES, D_EMB = 201, 1280
SILENCE_RMS = 1e-5


def _load(name: str):
    """추출 경로를 재구현하지 않는다. 한쪽만 고치면 캐시가 어긋난다."""
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def seed_for(tid: str, seg: int, aug: int) -> int:
    """(파일, 구간, 증강번호) 마다 고정된 씨앗. 재개해도 같은 소리가 나온다."""
    h = hashlib.sha256(f"{tid}|{seg}|{aug}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def build_manifest(cfg, split: str, suffix: str, aug: int,
                   max_seg: int, skip_clean: bool) -> list[dict]:
    """무증강 목록을 가져와 aug 축으로 늘린다.

    구간 시작점은 원본 길이로 정해지므로 증강과 무관하다 — 6,900 파일의 헤더를
    다시 읽을 이유가 없다.
    """
    for cand in (DATA / "feats" / f"gen_{split}{suffix}" / "manifest.json",
                 DATA / "feats" / f"gen_{split}" / "manifest.json"):
        if cand.is_file():
            print(f"무증강 목록 재사용: {cand}", flush=True)
            base = json.loads(cand.read_text(encoding="utf-8"))
            break
    else:
        print("무증강 목록이 없다. 새로 작성한다(길이를 읽는다)…", flush=True)
        base = cfg.build_manifest(split, max_seg)

    lo = 1 if skip_clean else 0
    man = []
    for r in base:
        for a in range(lo, aug + 1):
            man.append({**r, "aug": a})
    note = " (aug=0 은 기존 캐시를 쓴다)" if skip_clean else ""
    print(f"목록: {len(base):,} 구간 x {aug + 1 - lo} = {len(man):,} 행{note}",
          flush=True)
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--aug", type=int, default=3,
                    help="구간당 증강본 개수. 원본(aug=0)은 여기에 더해진다")
    ap.add_argument("--algo", type=int, default=7,
                    help="RawBoost 알고리즘. 7=확률적 혼합(기본)")
    ap.add_argument("--max-seg", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stem", default="full", choices=["full", "voice"])
    ap.add_argument("--keep-clean", dest="skip_clean", action="store_false",
                    help="aug=0(원본)도 다시 추출한다. 기본은 건너뛴다 — "
                         "기존 gen_{split} 캐시와 같은 데이터다")
    ap.set_defaults(skip_clean=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="목록과 예상 용량만 찍고 GPU 를 건드리지 않는다")
    ap.add_argument("--cudnn", dest="no_cudnn", action="store_false")
    ap.set_defaults(no_cudnn=True)
    args = ap.parse_args()

    cfg = _load("cache_feats_gen")
    rb = _load("rawboost")

    suffix = "" if args.stem == "full" else f"_{args.stem}"
    out_dir = DATA / "feats" / f"gen_{args.split}{suffix}_aug{args.aug}"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"

    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        print(f"기존 목록 사용: {len(man):,} 행", flush=True)
    else:
        man = build_manifest(cfg, args.split, suffix, args.aug, args.max_seg,
                             args.skip_clean)
        man_path.write_text(json.dumps(man), encoding="utf-8")

    # 샤드 크기를 못 바꾸게 잠근다. 번호가 크기에 따라 달라지므로 도중에 바꾸면
    # 250행 기준 shard_0080 자리에 50행 기준 데이터가 들어간다.
    # 2026-09-02 에 실제로 그렇게 캐시가 깨졌다 — 학습하면 라벨이 통째로 어긋난다.
    size_lock = out_dir / "shard_size.txt"
    if size_lock.is_file():
        locked = int(size_lock.read_text(encoding="utf-8").strip())
        if locked != args.shard_size:
            sys.exit(f"이 캐시는 샤드 크기 {locked} 로 만들어졌다. "
                     f"--shard-size {locked} 로 돌리거나 {out_dir} 를 비울 것 "
                     f"(지금 값 {args.shard_size})")
    else:
        size_lock.write_text(str(args.shard_size), encoding="utf-8")

    # 알고리즘·스템이 바뀌면 소리가 달라지는데 샤드 번호는 그대로다. 이어받으면
    # 한 캐시 안에 서로 다른 증강이 섞인다 — 샤드 크기 사고와 같은 종류다.
    cfg_lock = out_dir / "aug_config.json"
    want = {"algo": args.algo, "stem": args.stem, "aug": args.aug,
            "skip_clean": bool(args.skip_clean)}
    if cfg_lock.is_file():
        have = json.loads(cfg_lock.read_text(encoding="utf-8"))
        if have != want:
            sys.exit(f"이 캐시는 {have} 로 만들어졌다. 지금 값은 {want} 다. "
                     f"같은 설정으로 돌리거나 {out_dir} 를 비울 것")
    else:
        cfg_lock.write_text(json.dumps(want), encoding="utf-8")

    n_sh = (len(man) + args.shard_size - 1) // args.shard_size
    todo = [k for k in range(n_sh)
            if not (out_dir / f"shard_{k:04d}.done").is_file()]
    gb = len(man) * T_FRAMES * D_EMB * 2 / 1024 ** 3
    print(f"샤드 {n_sh}개 중 {len(todo)}개 남음  (예상 {gb:.1f} GB)", flush=True)

    if args.dry_run:
        print("--dry-run 이라 여기서 멈춘다. GPU 를 건드리지 않았다.")
        try:
            free = shutil.disk_usage(str(DATA)).free / 1024 ** 3
        except OSError:
            free = None
        if free is not None:
            verdict = "여유 있음" if free > gb * 1.2 else "**부족하다**"
            print(f"남은 디스크 {free:.1f} GB / 필요 {gb:.1f} GB — {verdict}")
        return 0
    if not todo:
        print("이미 전부 있다")
        return 0

    import soundfile as sf
    import torch

    _th = int(os.environ.get("OMP_NUM_THREADS") or 0)
    if _th > 0:
        torch.set_num_threads(_th)
        try:
            torch.set_num_interop_threads(_th)
        except RuntimeError:
            pass

    # cuDNN 은 이 카드에서 conv1d 를 터뜨린다(2026-09-01). 끄면 안정적이다.
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
        print("cuDNN 끔", flush=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    bb = cfg.load_backbone(device)
    hd = cfg.load_htdemucs() if args.stem == "voice" else None
    print(f"backbone 로드 완료 device={device} stem={args.stem} "
          f"algo={args.algo}", flush=True)

    cur_id, cur_a = None, None            # 같은 파일의 구간들은 한 번만 읽는다
    t0 = time.time()
    for j, k in enumerate(todo, 1):
        lo, hi = k * args.shard_size, min((k + 1) * args.shard_size, len(man))
        rows = man[lo:hi]
        buf = np.zeros((len(rows), T_FRAMES, D_EMB), dtype=np.float16)

        for i, r in enumerate(rows):
            if r["ID"] != cur_id:
                track = cfg.find_track(args.split, r["ID"])
                if hd is not None:
                    # 분리는 파일당 한 번. 구간마다 하면 4배 든다.
                    a = cfg.separate_voice(track, hd, device)
                else:
                    a, _sr = sf.read(str(track), dtype="float32",
                                     always_2d=False)
                    a = np.asarray(a)
                    if a.ndim > 1:
                        a = a.mean(axis=1)
                cur_id, cur_a = r["ID"], a
            w = cfg.extract(cur_a, r["start"])
            if float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < SILENCE_RMS:
                continue                  # 무음 구간은 0 으로 둔다
            if int(r["aug"]) > 0:
                # 증강은 **SSL 앞**에 걸어야 의미가 있다. 이 세 줄이 이 파일의
                # 존재 이유다. 라벨은 바뀌지 않는다 — 채널 왜곡일 뿐이다.
                rng = np.random.default_rng(
                    seed_for(r["ID"], int(r["seg"]), int(r["aug"])))
                w = rb.rawboost(w, rng, algo=args.algo)
            x = torch.from_numpy(np.ascontiguousarray(w)).to(device)
            buf[i] = cfg.full_feature(
                bb, x)[0].detach().to(torch.float16).cpu().numpy()

        np.save(out_dir / f"shard_{k:04d}.npy", buf)
        (out_dir / f"shard_{k:04d}.done").write_text("ok", encoding="utf-8")
        el = time.time() - t0
        print(f"  샤드 {k:04d} 저장 ({j}/{len(todo)}, "
              f"남은 {(len(todo) - j) * el / j / 60:.0f}분)", flush=True)

    print(f"완료 — {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
