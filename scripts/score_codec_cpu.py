"""r4(코덱 시험셋)을 **CPU 로** 채점한다. GPU 가 죽었을 때의 경로.

왜 (2026-09-17)
  GPU 가 'GPU is lost' 로 내려갔고 재부팅은 블랙박스 때문에 못 한다.
  그런데 질문 자체는 CPU 로 답할 수 있다 — **같은 곡의 orig vs mp3 짝비교**다.
  분리(HTDemucs)를 건너뛰고 원본에 음악 헤드를 직접 건다. 연주곡은 분리해도
  거의 그대로라 근사가 타당하고, 짝비교라 분리 유무가 방향을 바꾸지 않는다.

  묻는 것: MP3 압축이 **진짜 음악의 점수를 가짜 쪽으로 미는가**.
  대회 규정은 "후처리만 적용된 것은 REAL" 이므로 밀면 안 된다.

중간에 멈춰도 이어서 간다.

    python scripts/score_codec_cpu.py --tag r4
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
ORDER = {"real_inst": 0, "real_song": 1, "ai_song": 2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r4")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4) - 1))

    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)

    rep = ROOT / "data" / "external" / "interim" / "replica" / a.tag
    meta = {m["id"]: m for m in json.loads((rep / "meta.json").read_text(encoding="utf-8"))}
    ids = sorted(meta, key=lambda i: (ORDER.get(meta[i]["group"], 9), meta[i]["pair"]))
    if a.limit:
        ids = ids[: a.limit]
    print(f"{a.tag}: {len(ids):,}개 (CPU)", flush=True)

    device = torch.device("cpu")
    mert = S.MertMusicModel(device)
    if getattr(mert, "model", None) is None:
        sys.exit("MERT 로드 실패")
    print("MERT v5 헤드 로드 완료 (CPU)", flush=True)

    out_path = rep / "codec_cpu.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0, done = time.time(), 0
    for k, i in enumerate(ids, 1):
        if i in out:
            continue
        x = S.load_audio(rep / "audio" / f"{i}.flac")
        v = mert.music_fake(x)
        out[i] = None if v is None else float(v)
        done += 1
        if done % 20 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(ids)}  {el/done:.2f}s/파일  "
                  f"남은 {el/done*(len(ids)-k)/60:.0f}분", flush=True)
            out_path.write_text(json.dumps(out), encoding="utf-8")
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"완료 {len(out):,}개 -> {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
