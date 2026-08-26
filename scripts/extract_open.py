"""data/open.zip 을 풀고 안에 든 baseline_submit.zip 도 함께 펼친다.

    python scripts/extract_open.py [--zip data/open.zip]

풀고 나면:
    data/open/data/test/            더미 오디오 3개
    data/open/data/sample_submission.csv
    data/open/baseline_submit.zip
    data/open/baseline/             baseline_submit.zip 압축 해제본

sample_submission.csv의 실제 컬럼 순서를 출력한다. submit/script.py가 이 순서를
따르므로 한 번은 눈으로 확인할 것.
"""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}B" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """zip slip 방지: 대상 밖으로 나가는 경로는 거부한다."""
    dest = dest.resolve()
    for member in zf.namelist():
        target = (dest / member).resolve()
        if not str(target).startswith(str(dest)):
            sys.exit(f"위험한 경로가 zip에 들어 있다: {member}")
    zf.extractall(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "data" / "open.zip"))
    ap.add_argument("--dest", default=str(ROOT / "data" / "open"))
    args = ap.parse_args()

    src = Path(args.zip)
    if not src.is_file():
        sys.exit(f"{src} 가 없다")
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"풀기: {src} ({human(src.stat().st_size)}) → {dest}")
    with zipfile.ZipFile(src) as z:
        safe_extract(z, dest)

    inner = next(iter(dest.rglob("baseline_submit.zip")), None)
    if inner:
        baseline_dir = dest / "baseline"
        baseline_dir.mkdir(exist_ok=True)
        print(f"풀기: {inner.name} ({human(inner.stat().st_size)}) → {baseline_dir}")
        with zipfile.ZipFile(inner) as z:
            safe_extract(z, baseline_dir)
        tops = sorted({p.name for p in baseline_dir.iterdir()})
        print(f"  베이스라인 최상위: {tops}")

    sample = next(iter(dest.rglob("sample_submission.csv")), None)
    if sample:
        with sample.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            first = next(reader, None)
        print()
        try:
            shown = sample.resolve().relative_to(ROOT)
        except ValueError:
            shown = sample          # --dest 가 ROOT 밖이면 절대경로 그대로
        print(f"sample_submission.csv: {shown}")
        print(f"  컬럼 ({len(header)}): {header}")
        if first:
            print(f"  첫 행:        {first}")
        print("  → submit/script.py 는 이 순서를 그대로 따른다.")
    else:
        print("경고: sample_submission.csv 를 찾지 못했다")

    test_dir = next((p for p in dest.rglob("test") if p.is_dir()), None)
    if test_dir:
        files = sorted(p.name for p in test_dir.iterdir())
        print(f"test/ ({len(files)}개): {files[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
