"""FMA 트랙을 라이선스로 걸러 사용 가능한 track_id 목록을 뽑는다.

FMA 오디오는 트랙마다 라이선스가 다르다. 89%가 NC/ND라 그냥 쓰면 안 된다.
docs/data_strategy.md §4 판정에 따라 tier A / tier B 만 남긴다.

    python scripts/filter_fma_license.py                    # 통계만
    python scripts/filter_fma_license.py -o allow.csv       # 허용 목록 저장
    python scripts/filter_fma_license.py --tier AB -o allow.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
_RAW = (_EXTERNAL / "raw") if _EXTERNAL.exists() else (ROOT / "data" / "raw")
DEFAULT_CSV = _RAW / "fma-metadata" / "extracted" / "fma_metadata" / "raw_tracks.csv"

# license_image_file_large 의 파일명이 가장 깔끔한 분류 키다.
TIER = {
    "by": "A",
    "cc-zero": "A",
    "publicdomain": "A",
    "by-sa": "B",          # share-alike: 원본 그대로만, 파생물은 제출 제외
    "by-nc": "C",
    "by-nc-sa": "C",
    "by-nc-nd": "C",
    "by-nd": "C",
    "downloadonly": "C",   # FMA-Limited: 다운로드만 허용
}


def classify(url) -> str:
    if not isinstance(url, str):
        return "unknown"
    m = re.search(r"/([a-z0-9-]+)\.png$", url)
    return m.group(1) if m else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--tier", default="A", help="남길 tier 문자열. 기본 A, share-alike 포함은 AB")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.is_file():
        sys.exit(f"{path} 가 없다. 먼저 `python scripts/fetch_data.py --name fma-metadata`")

    df = pd.read_csv(
        path,
        usecols=["track_id", "license_title", "license_image_file_large"],
        low_memory=False,
    )
    df["license_key"] = df["license_image_file_large"].map(classify)
    df["tier"] = df["license_key"].map(lambda k: TIER.get(k, "C"))

    n = len(df)
    print(f"전체 {n:,}곡\n")
    counts = df.groupby(["tier", "license_key"]).size().sort_values(ascending=False)
    for (tier, key), c in counts.items():
        print(f"  tier {tier}  {key:<14} {c:>7,}  ({c / n * 100:4.1f}%)")

    keep = df[df["tier"].isin(set(args.tier))]
    print(f"\ntier {args.tier} 허용: {len(keep):,}곡 ({len(keep) / n * 100:.1f}%)")

    if args.output:
        out = Path(args.output)
        keep[["track_id", "license_key", "tier", "license_title"]].to_csv(
            out, index=False, encoding="utf-8"
        )
        print(f"저장: {out}")
        print("이 track_id 만 오디오에서 골라 쓸 것. FMA 경로는 "
              "fma_full/<track_id 앞3자리>/<track_id 6자리>.mp3 규칙이다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
