"""ASVspoof 2019 LA parquet 에서 오디오를 뽑아 16kHz mono FLAC 으로 저장한다.

왜 중요한가
  지금까지 만든 가짜는 전부 **재합성**이었고, 리더보드에서 ADS 0.5034 로
  아무것도 전이되지 않았다 (로컬 홀드아웃은 0.8554). 평가셋의 가짜는 **생성**이다.

  ASVspoof 2019 LA 는 **실제 TTS/VC 시스템 19종(A01~A19)의 출력**이다.
  재합성이 아니라 생성이고, 이 대회가 요구하는 문제와 성질이 같다.

  train 과 eval 의 공격 시스템 집합이 서로 겹치지 않게 설계되어 있어
  '미지의 생성기 일반화'를 그대로 측정할 수 있다.

    python scripts/extract_asvspoof.py --limit 8000
    python scripts/extract_asvspoof.py --split validation --limit 4000

출력
    <interim>/asvspoof-real/*.flac   (key=0, bonafide)  role=RS
    <interim>/asvspoof-fake/*.flac   (key=1, spoof)     role=FS
    각각 매니페스트 CSV. 파일명에 system_id 를 넣어 생성기별 홀드아웃이 가능하다.

라이선스: ODC-By (에딘버러 원본 LICENSE_text.txt 에서 확인). 미러는 라이선스를 바꾸지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")
SRC = Path("E:/dacon236749_data/raw/asvspoof2019-hf/data")

TARGET_SR = 16_000
MIN_SEC = 1.0
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]
ATTR = "ASVspoof 2019 LA Database (ODC-By), University of Edinburgh DataShare 10283/3336"


def resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return x
    try:
        import soxr
        return soxr.resample(x, a, b).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(x, orig_sr=a, target_sr=b).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train",
                    choices=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=8000, help="진짜·가짜 각각의 상한")
    ap.add_argument("--per-system", type=int, default=0,
                    help="공격 시스템(A01~A19)당 상한. parquet 이 시스템 순으로 "
                         "정렬돼 있어 이걸 안 주면 앞쪽 시스템만 뽑힌다")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import soundfile as sf

    files = sorted(SRC.glob(f"{args.split}-*.parquet"))
    if not files:
        sys.exit(f"{SRC} 에 {args.split} parquet 이 없다")

    suffix = "" if args.split == "train" else f"-{args.split}"
    real_dir = INTERIM / f"asvspoof-real{suffix}"
    fake_dir = INTERIM / f"asvspoof-fake{suffix}"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    rows_real, rows_fake = [], []
    sys_count: Counter[str] = Counter()
    n_real = n_fake = skipped = 0

    for pf_path in files:
        pf = pq.ParquetFile(str(pf_path))
        print(f"{pf_path.name}: {pf.metadata.num_rows:,}행", flush=True)
        for batch in pf.iter_batches(batch_size=256):
            d = batch.to_pydict()
            for i in range(len(d["key"])):
                key = int(d["key"][i])
                if key == 0 and n_real >= args.limit:
                    continue
                if key == 1 and n_fake >= args.limit:
                    continue
                if key == 1 and args.per_system:
                    sid = str(d["system_id"][i]).strip() or "-"
                    if sys_count[sid] >= args.per_system:
                        continue
                try:
                    a = d["audio"][i]
                    raw = a["bytes"] if isinstance(a, dict) else a
                    w, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    w = np.asarray(w)
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    if int(sr) != TARGET_SR:
                        w = resample(w, int(sr), TARGET_SR)
                    if len(w) < MIN_SEC * TARGET_SR:
                        skipped += 1
                        continue
                    peak = float(np.max(np.abs(w)))
                    if peak < 1e-5:
                        skipped += 1
                        continue

                    sysid = str(d["system_id"][i]).strip() or "-"
                    stem = str(d["audio_file_name"][i])
                    # 생성기별 홀드아웃이 가능하도록 system_id 를 파일명에 넣는다.
                    name = f"{sysid}__{stem}.flac"
                    dst_dir = real_dir if key == 0 else fake_dir
                    sf.write(str(dst_dir / name), w.astype(np.float32), TARGET_SR,
                             format="FLAC", subtype="PCM_16")
                    row = {
                        "path": f"{dst_dir.name}/{name}",
                        "dataset": dst_dir.name,
                        "role": "RS" if key == 0 else "FS",
                        "license": f"ODC-By — {ATTR}",
                        "tier": "A",
                        "duration_s": round(len(w) / TARGET_SR, 3),
                        "orig_sr": TARGET_SR, "orig_channels": 1, "orig_format": "FLAC",
                    }
                    if key == 0:
                        rows_real.append(row); n_real += 1
                    else:
                        rows_fake.append(row); n_fake += 1
                        sys_count[sysid] += 1
                except Exception:
                    skipped += 1
            if n_real >= args.limit and n_fake >= args.limit and not args.per_system:
                break
        if n_real >= args.limit and n_fake >= args.limit and not args.per_system:
            break

    for name, rows in ((real_dir.name, rows_real), (fake_dir.name, rows_fake)):
        with (INTERIM / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    print(f"\n진짜(RS) {n_real:,}개 / 가짜(FS) {n_fake:,}개  (건너뜀 {skipped})")
    print("공격 시스템별 개수:")
    for s, c in sorted(sys_count.items()):
        print(f"  {s}: {c:,}")
    print(f"  → {INTERIM}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
