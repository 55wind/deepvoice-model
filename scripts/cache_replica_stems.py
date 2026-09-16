"""복제본 채점 1단계 — **PANNs 존재 + HTDemucs 분리만** 돌려 디스크에 캐시한다.

왜 (2026-09-16)
  전체 모델 스택(DF-Arena 1B + AntiDeepfake + SONICS + MERT + PANNs + HTDemucs)을
  한 번에 올려 1,200개를 돌리다 **GPU 9.8/10.2 GB · 165W 로 컴퓨터가 꺼졌다**.
  단계를 쪼갠다. 이 단계는 작은 모델 둘만 올린다(대략 1.5 GB).

  분리 결과는 한 번만 만들면 이후 모든 실험(집계 방식 비교, ArtifactNet 포함 여부)이
  그걸 재사용한다. 다시 분리할 일이 없다.

중간에 꺼져도 이어서 간다 — 이미 만든 파일은 건너뛴다.

    python scripts/cache_replica_stems.py --tag r2 --limit 0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--limit", type=int, default=0, help="0=전부. 속도 실측용으로 줄인다")
    a = ap.parse_args()

    import soundfile as sf
    import torch

    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)                       # main() 은 __main__ 가드로 안 돈다

    rep = ROOT / "data" / "external" / "interim" / "replica" / a.tag
    out = rep / "stems"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((rep / "audio").glob("*.flac"))
    if a.limit:
        files = files[: a.limit]
    print(f"{a.tag}: {len(files):,}개")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panns, voice_idx, music_idx = S.load_panns_model(device)
    htdemucs = S.load_htdemucs_model()
    print("PANNs · HTDemucs 로드 완료", flush=True)

    meta_path = rep / "stem_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    import time
    t0, done = time.time(), 0
    for k, p in enumerate(files, 1):
        vpth, mpth = out / f"{p.stem}_v.flac", out / f"{p.stem}_m.flac"
        if p.stem in meta and vpth.exists() and mpth.exists():
            continue
        audio = S.load_audio(p)
        vp, mp, vw = S.predict_presence_windows(panns, voice_idx, music_idx, audio)
        va, ma = S.separate_voice_and_music(p, htdemucs, device)
        sf.write(str(vpth), np.asarray(va, np.float32), S.AUDIO_SAMPLE_RATE, format="FLAC")
        sf.write(str(mpth), np.asarray(ma, np.float32), S.AUDIO_SAMPLE_RATE, format="FLAC")
        meta[p.stem] = {"vp": float(vp), "mp": float(mp),
                        "vw": np.asarray(vw, np.float32).tolist()}
        done += 1
        if done % 25 == 0:
            el = time.time() - t0
            eta = el / done * (len(files) - k) / 60
            print(f"  {k}/{len(files)}  {el/done:.2f}s/파일  남은 {eta:.0f}분", flush=True)
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"완료 {len(meta):,}개 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
