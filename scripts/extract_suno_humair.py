"""humair025/suno-audio arrow 샤드에서 곡을 꺼내 16 kHz mono FLAC 으로 저장한다.

분류 (메타데이터 기준)
  suno-inst      연주곡   tags 에 instrumental, 또는 prompt(가사)가 비었거나 [Instrumental]
  suno-ko-song   한국어 노래   제목·가사에 한글, 또는 tags 에 k-pop/korean
  suno-song      그 밖의 노래

  음악 축 기준으로 셋 다 MUSIC_FAKE=1 이다(417333: 보컬+반주를 함께 생성한 AI 노래는
  FILE=VOICE=MUSIC=1). 연주곡은 평가셋 "음악" 유형(보컬 없는 반주·악기음)과 같은 형태다.

길이
  곡 중앙값이 3분이다. **가운데 30초**만 저장한다(학습은 가운데 12초를 쓴다).

라이선스
  데이터셋 MIT (docs/sources.md 에 기록). 곡 자체는 Suno 생성물이다.

    python scripts/extract_suno_humair.py --per-shard 0
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "raw" / "suno-humair"
RAW = ROOT / "data" / "external" / "raw"
SR = 16000
KEEP_SEC = 30.0
HANGUL = re.compile(r"[가-힣]")


def classify(title, prompt, tags):
    t = (tags or "").lower()
    p = (prompt or "").strip()
    if "instrumental" in t or not p or p.lower().strip("[] ") == "instrumental":
        return "suno-inst"
    if HANGUL.search(f"{title or ''} {p}") or re.search(r"k-?pop|korean", t):
        return "suno-ko-song"
    return "suno-song"


def decode(b):
    import soundfile as sf
    import librosa
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    except Exception:
        x, sr = librosa.load(io.BytesIO(b), sr=None, mono=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1) if x.shape[0] > x.shape[-1] or x.shape[1] <= 2 else x.mean(axis=0)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x


def do_shard(key: str) -> tuple[str, dict, list]:
    """샤드 하나를 처리한다(별도 프로세스)."""
    import soundfile as sf
    import datasets
    counts = {"suno-inst": 0, "suno-ko-song": 0, "suno-song": 0, "fail": 0}
    meta = []
    ds = datasets.Dataset.from_file(str(SRC / key))
    ds = ds.cast_column("audio", datasets.Audio(decode=False))
    seen = set()
    for i in range(len(ds)):
        r = ds[i]
        if r["id"] in seen:                 # 같은 곡이 여러 행으로 들어 있다
            continue
        seen.add(r["id"])
        kind = classify(r.get("title"), r.get("prompt"), r.get("tags"))
        out = RAW / kind / "extracted" / f"{r['id']}.flac"
        try:
            if not out.exists():
                x = decode(r["audio"]["bytes"])
                k = int(KEEP_SEC * SR)
                if x.size > k:
                    s0 = (x.size - k) // 2
                    x = x[s0:s0 + k]
                if x.size < 5 * SR:
                    raise ValueError("5초 미만")
                out.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out), x, SR, format="FLAC")
            counts[kind] += 1
            meta.append({"id": r["id"], "kind": kind, "shard": key, "title": r.get("title"),
                         "tags": r.get("tags"), "model": r.get("model_name"), "duration": r.get("duration")})
        except Exception:
            counts["fail"] += 1
    return key, counts, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wait-download", action="store_true",
                    help="다운로드가 끝날 때까지 새 샤드를 계속 기다리며 처리한다")
    a = ap.parse_args()

    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    done_f = SRC / "extracted_shards.json"
    done = set(json.loads(done_f.read_text(encoding="utf-8"))) if done_f.exists() else set()
    total = {"suno-inst": 0, "suno-ko-song": 0, "suno-song": 0, "fail": 0}
    meta_f = SRC / "extracted_meta.jsonl"
    while True:
        keys = [str(p.relative_to(SRC)).replace("\\", "/") for p in sorted(SRC.glob("batch_*/data-*.arrow"))]
        todo = [k for k in keys if k not in done]
        if todo:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = {ex.submit(do_shard, k): k for k in todo}
                for f in as_completed(futs):
                    k = futs[f]
                    try:
                        key, counts, meta = f.result()
                    except Exception as exc:
                        print(f"  샤드 실패 {k}: {type(exc).__name__}: {exc}", flush=True)
                        continue
                    for kk, v in counts.items():
                        total[kk] += v
                    with meta_f.open("a", encoding="utf-8") as mf:
                        for m in meta:
                            mf.write(json.dumps(m, ensure_ascii=False) + "\n")
                    done.add(key)
                    done_f.write_text(json.dumps(sorted(done)), encoding="utf-8")
                    print(f"  {len(done)}샤드  {total}", flush=True)
        if not a.wait_download:
            break
        log = ROOT / "logs_fetch_suno.log"
        finished = log.exists() and "완료" in log.read_text(encoding="utf-8", errors="ignore")
        if finished and not [k for k in (str(p.relative_to(SRC)).replace("\\", "/")
                                         for p in SRC.glob("batch_*/data-*.arrow")) if k not in done]:
            break
        time.sleep(30)
    print(f"완료 {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
