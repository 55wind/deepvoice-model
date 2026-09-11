"""submit/ 디렉토리를 대회 규격 submit.zip으로 묶는다.

구조가 조금이라도 어긋나면 설치 오류가 나므로, 압축 전에 규격을 강제한다.

    python scripts/build_submit.py [-o dist/submit.zip]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_TOP = {"model", "script.py", "requirements.txt"}
# submit_hybrid/ 는 스모크 테스트용 data/·output/ 을 함께 둔다. 제출물이 아니므로
# 압축에서 빼고, 규격 검사에서도 "규격 외 항목" 으로 보지 않는다.
LOCAL_ONLY = {"data", "output"}
ZIP_LIMIT = 10 * 1024**3          # 10GB
UNPACKED_LIMIT = 32 * 1024**3     # 32GB
WEIGHT_EXTS = {".pt", ".pth", ".onnx", ".safetensors", ".bin", ".ckpt"}
SKIP = {".DS_Store", "Thumbs.db", "__pycache__", ".ipynb_checkpoints"}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}B" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


def collect(src: Path) -> list[Path]:
    files = []
    for p in sorted(src.rglob("*")):
        if any(part in SKIP for part in p.parts) or p.suffix == ".pyc":
            continue
        if p.relative_to(src).parts[0] in LOCAL_ONLY:
            continue
        if p.is_file():
            files.append(p)
    return files


def check_structure(src: Path) -> list[str]:
    errors = []
    top = {p.name for p in src.iterdir()
           if p.name not in SKIP and p.name not in LOCAL_ONLY}
    missing = REQUIRED_TOP - top
    if missing:
        errors.append(f"필수 항목 누락: {sorted(missing)}")
    extra = top - REQUIRED_TOP
    if extra:
        errors.append(f"최상위에 규격 외 항목이 있다 (설치 오류 원인): {sorted(extra)}")
    if not (src / "model").is_dir():
        errors.append("model/ 이 디렉토리가 아니다")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "submit"),
                    help="묶을 디렉토리 (기본 submit/, 하이브리드는 submit_hybrid/)")
    ap.add_argument("-o", "--output", default=str(ROOT / "dist" / "submit.zip"))
    ap.add_argument(
        "--allow-empty-model",
        action="store_true",
        help="model/ 이 비어 있어도 진행 (파이프라인 점검용)",
    )
    args = ap.parse_args()
    src = Path(args.src).resolve()
    if not src.is_dir():
        print(f"ERROR: {src} 가 없다", file=sys.stderr)
        return 1

    errors = check_structure(src)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    files = collect(src)
    weights = [p for p in files if p.suffix in WEIGHT_EXTS]
    if not weights and not args.allow_empty_model:
        print(
            "ERROR: model/ 에 가중치가 없다. 의도한 것이면 --allow-empty-model",
            file=sys.stderr,
        )
        return 1

    unpacked = sum(p.stat().st_size for p in files)
    if unpacked > UNPACKED_LIMIT:
        print(f"ERROR: 압축 해제 크기 {human(unpacked)} > 32GB", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            # arcname에서 소스 디렉토리를 벗겨야 최상위가 model/, script.py, requirements.txt 가 된다.
            z.write(p, p.relative_to(src).as_posix())

    size = out.stat().st_size
    if size > ZIP_LIMIT:
        print(f"ERROR: zip {human(size)} > 10GB", file=sys.stderr)
        return 1

    with zipfile.ZipFile(out) as z:
        tops = sorted({n.split("/")[0] for n in z.namelist()})

    print(f"{out}")
    print(f"  zip {human(size)} / 압축해제 {human(unpacked)} / 파일 {len(files)}개")
    print(f"  최상위: {tops}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
