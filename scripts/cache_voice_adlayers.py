"""음성 헤드용 AntiDeepfake **전 층** 특징 — 기존 voice/koreal 캐시와 같은 행·같은 창으로.

왜 (2026-09-20)
  음악 헤드는 MERT 마지막 층 -> 13개 층으로 바꿔 LB +0.0069 (S). 음성 헤드는 DF-Arena
  (이미 전 층 주의 결합) + AntiDeepfake **마지막 층만** 쓴다. 같은 걸 음성에 건다.
  DF 특징(emb_df.npy)은 기존 캐시를 그대로 쓰고 AntiDeepfake 층만 새로 뽑는다 —
  DF-Arena 1B 를 안 올려서 가볍고, 행 순서가 정의상 일치한다.

  cache_voice_pool.py 와 같은 입력: load_audio -> get_segment_starts[:MAX_WIN=6] -> 창별
  last_hidden_state 대신 hidden_states 전부, 시간 평균 -> 창 평균. float16.

    python scripts/cache_voice_adlayers.py --tag voice --split train --max-items 2000
"""
from __future__ import annotations

import argparse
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
FEATS = ROOT / "data" / "external" / "feats"
INTERIM = ROOT / "data" / "external" / "interim"
MAX_WIN = 6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()
    import torch
    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    d = FEATS / f"{a.tag}_{a.split}"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    n = len(man)
    ep, dp = d / "emb_adL.npy", d / "doneL.npy"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ad = S.AntiDeepfakeModel(dev)
    if ad.model is None:
        sys.exit("AntiDeepfake 로드 실패")
    emb = None
    if ep.exists():
        emb = np.lib.format.open_memmap(ep, mode="r+")
        if emb.shape[0] != n:
            sys.exit(f"캐시 행 수 불일치: {ep}={emb.shape[0]:,}, manifest={n:,}")
        if dp.exists():
            done = np.load(dp)
            if done.shape != (n,):
                sys.exit(f"완료 마스크 크기 불일치: {dp}={done.shape}, manifest={(n,)}")
        else:
            # A guard may stop the process after the memmap is created but before
            # the first checkpoint.  Recover written rows instead of crashing or
            # discarding a potentially large cache.
            done = np.zeros(n, np.uint8)
            for j in range(0, n, 128):
                block = np.asarray(emb[j:j + 128])
                axes = tuple(range(1, block.ndim))
                done[j:j + len(block)] = np.any(block != 0, axis=axes)
            np.save(dp, done)
            print(f"완료 마스크 복구: {int(done.sum()):,}/{n:,}", flush=True)
    else:
        if dp.exists():
            print(f"경고: 특징 캐시가 없어 완료 마스크를 무시함: {dp}", flush=True)
        done = np.zeros(n, np.uint8)
    todo = np.flatnonzero(done == 0)
    print(f"{a.tag}_{a.split}: 전체 {n:,} 남은 {len(todo):,}", flush=True)
    if not len(todo):
        print("complete"); return 0
    if a.max_items:
        todo = todo[:a.max_items]
    t0 = time.time()
    for c, i in enumerate(todo, 1):
        try:
            audio = S.load_audio(str(INTERIM / man[i]["path"]))
            starts = S.get_segment_starts(audio.size)[:MAX_WIN]
            segs = np.stack([S.extract_segment(audio, s0) for s0 in starts])
            acc = []
            for k in range(0, len(segs), a.batch):
                x = torch.from_numpy(segs[k:k + a.batch]).to(dev)
                with torch.inference_mode():
                    hs = ad.ssl(x, output_hidden_states=True).hidden_states
                    acc.append(torch.stack([h.mean(dim=1) for h in hs], 1).float().cpu().numpy())  # (B,L,D)
            z = np.concatenate(acc).mean(0)                                                          # (L,D)
            if emb is None:
                emb = np.lib.format.open_memmap(ep, mode="w+", dtype=np.float16, shape=(n,) + z.shape)
                emb[:] = 0
                print(f"층 {z.shape[0]} x {z.shape[1]}", flush=True)
            emb[i] = z.astype(np.float16)
        except Exception as e:
            print(f"  건너뜀 {man[i]['path']}: {type(e).__name__} {e}", flush=True)
            if "CUDA" in str(e):
                break
        done[i] = 1
        if c % 200 == 0 or c == len(todo):
            if emb is not None:
                emb.flush()
            np.save(dp, done)
            el = time.time() - t0
            print(f"  {c:,}/{len(todo):,}  {el/c*1000:.0f} ms/개", flush=True)
    if emb is not None:
        emb.flush()
    np.save(dp, done)
    print("complete" if done.all() else f"chunk done; 남은 {int((done == 0).sum()):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
