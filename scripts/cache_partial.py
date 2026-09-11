"""부분 합성 데이터의 conformer 입력을 캐시한다.

`cache_feats_gen.py` 와 다른 점은 하나다 — **창 목록을 스스로 만들지 않는다.**
`make_partial.py` 가 창마다 `SEG_FAKE` 를 계산해뒀고, 그 시작점을 그대로 써야
라벨과 특징이 맞는다. 여기서 구간을 다시 자르면 어긋난다.

    python scripts/cache_partial.py --split train
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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
GENERATED = DATA / "generated"
MODEL_DIR = DATA / "raw" / "dacon-open" / "baseline" / "model"
DF_DIR = MODEL_DIR / "df_arena_1b"

SR, SEG = 16_000, 64_600
T_FRAMES, D_EMB = 201, 1280
SILENCE_RMS = 1e-5


def load_backbone(device):
    import torch

    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing
    cwd = Path.cwd()
    os.chdir(DF_DIR)
    try:
        m = DF_Arena_1B_Antispoofing.from_pretrained(
            str(DF_DIR), local_files_only=True, low_cpu_mem_usage=True)
    finally:
        os.chdir(cwd)
    return m.to(device).eval().backbone


def full_feature(bb, x):
    import torch

    with torch.inference_mode():
        out = bb.ssl_model(x.unsqueeze(0))
        y0, full = bb.get_attenF1D(out.hidden_states)
        y0 = bb.sig(bb.fc0(y0))
        y0 = y0.view(y0.shape[0], y0.shape[1], y0.shape[2], -1)
        return torch.sum(full * y0, dim=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import soundfile as sf
    import torch

    th = int(os.environ.get("OMP_NUM_THREADS") or 0)
    if th > 0:
        torch.set_num_threads(th)
        try:
            torch.set_num_interop_threads(th)
        except RuntimeError:
            pass

    name = f"partial_{args.split}"
    rows = list(csv.DictReader(
        (GENERATED / f"{name}_windows.csv").open(encoding="utf-8")))
    out_dir = DATA / "feats" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    lock = out_dir / "shard_size.txt"
    if lock.is_file():
        want = int(lock.read_text(encoding="utf-8").strip())
        if want != args.shard_size:
            sys.exit(f"이 캐시는 샤드 크기 {want} 로 만들어졌다 "
                     f"(지금 {args.shard_size})")
    else:
        lock.write_text(str(args.shard_size), encoding="utf-8")

    (out_dir / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")

    n_sh = (len(rows) + args.shard_size - 1) // args.shard_size
    todo = [k for k in range(n_sh)
            if not (out_dir / f"shard_{k:04d}.done").is_file()]
    print(f"창 {len(rows):,}개 / 샤드 {n_sh}개 중 {len(todo)}개 남음  "
          f"(예상 {len(rows) * T_FRAMES * D_EMB * 2 / 1024**3:.1f} GB)", flush=True)
    if not todo:
        print("이미 전부 있다")
        return 0

    # cuDNN 은 이 카드에서 conv1d 를 터뜨린다(2026-09-01). 끈다.
    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"
    bb = load_backbone(device)
    print(f"backbone 로드 완료 device={device}", flush=True)

    cur_id, cur_a = None, None
    t0 = time.time()
    for j, k in enumerate(todo, 1):
        lo, hi = k * args.shard_size, min((k + 1) * args.shard_size, len(rows))
        part = rows[lo:hi]
        buf = np.zeros((len(part), T_FRAMES, D_EMB), dtype=np.float16)
        for i, r in enumerate(part):
            if r["ID"] != cur_id:
                a, _ = sf.read(str(GENERATED / name / f"{r['ID']}.flac"),
                               dtype="float32", always_2d=False)
                cur_id, cur_a = r["ID"], np.asarray(a)
            s = int(r["start"])
            w = cur_a[s:s + SEG]
            if w.size < SEG:
                w = np.pad(w, (0, SEG - w.size))
            if float(np.sqrt(np.mean(w ** 2))) < SILENCE_RMS:
                continue
            x = torch.from_numpy(w.astype(np.float32)).to(device)
            buf[i] = full_feature(bb, x)[0].detach().to(torch.float16).cpu().numpy()
        np.save(out_dir / f"shard_{k:04d}.npy", buf)
        (out_dir / f"shard_{k:04d}.done").write_text("ok", encoding="utf-8")
        el = time.time() - t0
        print(f"  샤드 {k:04d} ({j}/{len(todo)}, 남은 "
              f"{(len(todo) - j) * el / j / 60:.0f}분)", flush=True)

    print(f"완료 — {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
