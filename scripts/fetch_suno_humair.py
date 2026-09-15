"""humair025/suno-audio (MIT, Suno 곡 49,698 개, MP3 내장 arrow) 일부를 받는다.

왜 (2026-09-15)
  LL 프로브로 음악 축이 0.4029 로 확정됐고, 배경음악 시험에서 반주 헤드 v2 는 원래
  형태의 AI 음악을 절반만 잡았다(단독 적발 54%, -20dB 겹침 34%). 학습 AI 음악이
  FakeMusicCaps 5종 + SONICS 일부 + ACE-Step 뿐이다. 이 세트는 **오디오가 파일 안에
  들어 있어** Suno CDN(403 차단)을 거치지 않는다.

  nyuuzyou/suno(메타데이터 65만 곡)는 CDN 이 403 이라 쓸 수 없었다. 접근 차단을
  우회하지 않는다.

속도
  단일 연결 0.64 MB/s, hf_xet 파일 1개 3.8 MB/s(2026-09-15 실측). 샤드를 동시에
  받아 합산 속도를 올린다. 캐시는 E: (data/external/hf-cache) — C: 에 쓰지 않는다.

    HF_HOME=data/external/hf-cache python scripts/fetch_suno_humair.py --batches 0-9 --workers 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "raw" / "suno-humair"
REPO = "humair025/suno-audio"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="0-9")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    lo, _, hi = a.batches.partition("-")
    wanted = set(range(int(lo), int(hi or lo) + 1))

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(REPO, files_metadata=True)
    files = [(s.rfilename, s.size) for s in info.siblings
             if s.rfilename.endswith(".arrow") and int(s.rfilename.split("/")[0].split("_")[1]) in wanted]
    total = sum(sz or 0 for _, sz in files)
    print(f"샤드 {len(files)}개  {total/1024**3:.1f} GB", flush=True)

    def need(name, size):
        p = DEST / name
        return not (p.is_file() and size and p.stat().st_size == size)

    todo = [(n, s) for n, s in files if need(n, s)]
    for n, s in todo:                       # 크기가 안 맞는 부분 파일은 지우고 다시 받는다
        p = DEST / n
        if p.is_file():
            p.unlink()
    print(f"받을 것 {len(todo)}개", flush=True)

    t0, done_bytes = time.time(), 0

    def fetch(name, size):
        for attempt in range(5):
            try:
                hf_hub_download(REPO, name, repo_type="dataset", local_dir=str(DEST))
                got = (DEST / name).stat().st_size
                if size and got != size:
                    raise IOError(f"크기 불일치 {got} != {size}")
                return name, got
            except Exception as exc:
                wait = 15 * (2 ** attempt)
                print(f"  재시도 {name} ({type(exc).__name__}: {str(exc)[:80]}) {wait}s 후", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"실패 {name}")

    fails = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, n, s) for n, s in todo]
        for k, f in enumerate(as_completed(futs), 1):
            try:
                _, got = f.result()
                done_bytes += got
            except Exception as exc:
                fails += 1
                print(f"  {exc}", flush=True)
            el = time.time() - t0
            print(f"  {k}/{len(todo)}  {done_bytes/1024**3:.1f} GB  {done_bytes/1048576/el:.1f} MB/s  "
                  f"남은 {(len(todo)-k)*el/k/60:.0f}분", flush=True)
    print(f"완료 (실패 {fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
