"""내려받은 원본을 16kHz mono FLAC 으로 정규화하고 풀 매니페스트를 만든다.

평가 데이터가 전부 16kHz 로 표준화되어 있으므로 학습 데이터도 같은 조건으로 맞춘다.
FLAC 은 무손실이라 라벨(REAL/FAKE)이 오염되지 않고 WAV 의 절반 이하다.
**코덱 열화는 학습 시점에 무작위로 입히는 것이지 저장할 때 굽는 게 아니다.**

    python scripts/normalize_audio.py --name musan
    python scripts/normalize_audio.py --all --workers 6
    python scripts/normalize_audio.py --aggregate        # 매니페스트만 합치기

출력
    E:\\dacon236749_data\\interim\\<dataset>\\...\\*.flac
    E:\\dacon236749_data\\interim\\<dataset>.csv          데이터셋별 매니페스트
    E:\\dacon236749_data\\interim\\pool_manifest.csv      전체 합본

매니페스트 컬럼
    path, dataset, role, license, tier, duration_s, orig_sr, orig_channels, orig_format
role 은 configs/datasets.yaml 의 값(RS/FS/RM/FM/RV/NOISE/RIR)이고,
라벨 조합은 이 role 에서 나온다 (docs/data_strategy.md §2).
"""

from __future__ import annotations

import argparse
import csv
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "datasets.yaml"
_EXTERNAL = ROOT / "data" / "external"
RAW = (_EXTERNAL / "raw") if _EXTERNAL.exists() else (ROOT / "data" / "raw")
AIHUB = (_EXTERNAL / "aihub") if _EXTERNAL.exists() else (ROOT / "data" / "aihub")
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")

TARGET_SR = 16_000
MIN_SECONDS = 1.0          # 이보다 짧으면 버린다 (평가 데이터 최소 길이는 4초)
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".au", ".aiff"}

FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]


def convert_one(args: tuple[str, str]) -> dict | None:
    """워커. 실패하면 None 을 돌려주고 전체는 계속 간다."""
    src_s, dst_s = args
    src, dst = Path(src_s), Path(dst_s)
    if dst.exists():
        try:
            info = sf.info(str(dst))
            return {"duration_s": round(info.frames / info.samplerate, 3),
                    "orig_sr": None, "skipped": True}
        except Exception:
            dst.unlink(missing_ok=True)

    try:
        info = sf.info(str(src))
        wav, sr = sf.read(str(src), always_2d=False, dtype="float32")
        wav = np.asarray(wav)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            try:
                import soxr
                wav = soxr.resample(wav, sr, TARGET_SR)
            except Exception:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
        wav = wav.astype(np.float32, copy=False)

        dur = len(wav) / TARGET_SR
        if dur < MIN_SECONDS:
            return None

        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak < 1e-5:
            return None                      # 무음 파일
        if peak > 1.0:
            wav = wav / peak                 # 클리핑 방지 (float 입력이 1을 넘는 경우)

        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), wav, TARGET_SR, format="FLAC", subtype="PCM_16")
        return {
            "duration_s": round(dur, 3),
            "orig_sr": info.samplerate,
            "orig_channels": info.channels,
            "orig_format": info.format,
            "skipped": False,
        }
    except Exception:
        return {"error": traceback.format_exc(limit=1)}


def source_dir(entry: dict) -> Path | None:
    name = entry["name"]
    for c in [RAW / name / "extracted", RAW / name, AIHUB / name]:
        if c.is_dir() and any(True for _ in c.rglob("*")):
            return c
    return None


def normalize_dataset(entry: dict, workers: int, limit: int | None) -> int:
    name = entry["name"]
    src_root = source_dir(entry)
    if src_root is None:
        print(f"  건너뜀: {name} — 원본이 없다 (아직 안 받았거나 해제 전)")
        return 0

    role = entry.get("role")
    role = ",".join(role) if isinstance(role, list) else str(role)
    dst_root = INTERIM / name

    files = [p for p in sorted(src_root.rglob("*")) if p.suffix.lower() in AUDIO_EXTS]
    if limit:
        files = files[:limit]
    if not files:
        print(f"  건너뜀: {name} — 오디오 파일이 없다 ({src_root})")
        return 0

    print(f"  {name}: {len(files):,}개 → {dst_root}")
    jobs = [(str(p), str(dst_root / p.relative_to(src_root).with_suffix(".flac")))
            for p in files]

    rows, failed, skipped, dropped = [], 0, 0, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(convert_one, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            src_s, dst_s = futs[fut]
            r = fut.result()
            if r is None:
                dropped += 1
            elif "error" in r:
                failed += 1
                if failed <= 3:
                    print(f"    실패 {Path(src_s).name}: {r['error'].strip().splitlines()[-1]}")
            else:
                if r.get("skipped"):
                    skipped += 1
                rows.append({
                    "path": str(Path(dst_s).relative_to(INTERIM)).replace("\\", "/"),
                    "dataset": name,
                    "role": role,
                    "license": entry.get("license"),
                    "tier": entry.get("tier"),
                    "duration_s": r.get("duration_s"),
                    "orig_sr": r.get("orig_sr"),
                    "orig_channels": r.get("orig_channels"),
                    "orig_format": r.get("orig_format"),
                })
            if i % 2000 == 0:
                print(f"    {i:,}/{len(jobs):,}", flush=True)

    out = INTERIM / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    hours = sum(r["duration_s"] or 0 for r in rows) / 3600
    print(f"    완료 {len(rows):,}개 / {hours:.1f}시간"
          f"  (기존 {skipped:,} · 너무짧거나무음 {dropped:,} · 실패 {failed:,})")
    print(f"    매니페스트: {out}")
    return len(rows)


def aggregate() -> None:
    # **`pool_` 로 시작하는 것은 전부 뺀다.** 합본 자신뿐 아니라 백업들
    # (pool_manifest_v2_before_sonics_split.csv 등)도 풀 전체의 복사본이라,
    # 안 걸러내면 합칠 때마다 전체가 한 벌씩 더 들어간다.
    # 2026-09-11 에 이것 때문에 99,073 행이 1,053,788 행이 됐다(10.6배).
    parts = sorted(p for p in INTERIM.glob("*.csv")
                   if not p.name.startswith("pool_"))
    if not parts:
        print("합칠 매니페스트가 없다")
        return
    out = INTERIM / "pool_manifest.csv"
    total, by_role, seen = 0, {}, set()
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for p in parts:
            with p.open(encoding="utf-8", newline="") as g:
                for row in csv.DictReader(g):
                    if set(row) - set(FIELDS):
                        continue
                    if row["path"] in seen:      # 두 번째 방어선
                        continue
                    seen.add(row["path"])
                    w.writerow(row)
                    total += 1
                    r = row["role"]
                    by_role[r] = by_role.get(r, 0) + float(row["duration_s"] or 0)
    print(f"\npool_manifest.csv: {total:,}개")
    for r, sec in sorted(by_role.items(), key=lambda x: -x[1]):
        print(f"  {r:<16} {sec / 3600:8.1f}시간")
    print(f"  → {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="변환 없이 매니페스트만 합친다")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="데이터셋당 N개만 (점검용)")
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return 0

    cfg = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    entries = cfg["datasets"]
    if args.name:
        todo = [e for e in entries if e["name"] == args.name]
        if not todo:
            sys.exit(f"{args.name} 를 매니페스트에서 찾을 수 없다")
    elif args.all:
        # tier C 는 애초에 받지 않으므로 원본이 없을 것이다. 방어적으로 한 번 더 거른다.
        todo = [e for e in entries if e.get("tier") in ("A", "B")]
    else:
        sys.exit("--name <이름> 또는 --all 을 줄 것")

    INTERIM.mkdir(parents=True, exist_ok=True)
    print(f"정규화: 16kHz mono FLAC → {INTERIM}")
    total = 0
    for e in todo:
        total += normalize_dataset(e, args.workers, args.limit)
    if total:
        aggregate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
