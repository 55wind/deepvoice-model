"""ArtifactBench v1 의 AI 곡(22개 생성기)을 16 kHz mono FLAC 으로 뽑는다.

왜 (2026-09-16)
  우리 학습의 AI 음악은 FakeMusicCaps 5종 + SONICS(Suno/Udio) + Suno + 자체 ACE-Step 뿐이었고,
  LB 음악 축은 0.4029 에서 안 움직였다. ArtifactBench 는 **22개 생성기**(MusicGen S/M/L,
  Stable Audio v1/v2, Suno v3/v3.5/v4, Udio 여러 판, Riffusion, DiffRhythm, YuE,
  Google Chirp v2/v3/v3.5)를 담고 오디오가 parquet 에 들어 있다. 생성기 다양성이
  일반화의 핵심이라는 것이 그 벤치마크의 결론이기도 하다.

  진짜 쪽은 YouTube ID 목록이라 받지 않는다. 우리 진짜 음악(FMA·K-pop·국악·MUSAN)을 쓴다.

  라이선스 CC BY-NC 4.0 — docs/sources.md 에 기록한다.

곡 중앙 30초만 저장한다(학습은 가운데 12초를 쓴다).
generator 를 데이터셋 이름으로 삼아 생성기 홀드아웃을 걸 수 있게 한다.

    python scripts/extract_artifactbench.py --workers 6
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "raw" / "artifactbench"
DEST = ROOT / "data" / "external" / "raw" / "ab"
SR, KEEP = 16000, 30.0


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")
    return f"ab-{s or 'unknown'}"


def do_shard(path: str):
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa
    t = pq.read_table(path)
    cols = t.column_names
    rows = t.to_pylist()
    out = {}
    for r in rows:
        gen = r.get("source") or r.get("generator") or "unknown"   # source 가 더 세분화돼 있다
        if str(r.get("label", "ai")).lower() in ("real", "0"):
            continue
        b = r.get("audio_bytes")
        if b is None:
            aud = r.get("audio")
            b = aud.get("bytes") if isinstance(aud, dict) else aud
        tid = r.get("track_id") or r.get("path") or ""
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(tid))[-60:] or f"{abs(hash(b)) % 10**12}"
        d = DEST / slug(gen) / "extracted"
        f = d / f"{name}.flac"
        if f.exists():
            out[slug(gen)] = out.get(slug(gen), 0) + 1
            continue
        try:
            try:
                x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
            except Exception:
                x, sr = librosa.load(io.BytesIO(b), sr=None, mono=True)
            x = np.asarray(x, np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            k = int(KEEP * SR)
            if x.size > k:
                s0 = (x.size - k) // 2
                x = x[s0:s0 + k]
            if x.size < 5 * SR:
                raise ValueError("5초 미만")
            d.mkdir(parents=True, exist_ok=True)
            sf.write(str(f), x, SR, format="FLAC")
            out[slug(gen)] = out.get(slug(gen), 0) + 1
        except Exception:
            out["fail"] = out.get("fail", 0) + 1
    return Path(path).name, out, cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    shards = sorted(str(p) for p in SRC.glob("shard_*.parquet"))
    print(f"샤드 {len(shards)}개")
    total = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_shard, s): s for s in shards}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                name, cnt, cols = f.result()
            except Exception as exc:
                print(f"  실패 {Path(futs[f]).name}: {type(exc).__name__}: {exc}", flush=True)
                continue
            if k == 1:
                print(f"  컬럼: {cols}")
            for kk, v in cnt.items():
                total[kk] = total.get(kk, 0) + v
            if k % 10 == 0:
                print(f"  {k}/{len(shards)}  누적 {sum(total.values()):,}", flush=True)
    print(f"\n완료 {sum(total.values()):,}")
    for kk in sorted(total):
        print(f"  {kk:34s} {total[kk]:5d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
