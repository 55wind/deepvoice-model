"""submit.zip을 평가 서버와 같은 레이아웃으로 풀어 실제로 돌려 본다.

제출 오류는 일일 제출 횟수(3회)를 깎는다. 올리기 전에 여기서 먼저 잡는다.

    python scripts/validate_submit.py                  # dist/submit.zip 검증
    python scripts/validate_submit.py --data data/open # 테스트 데이터 위치 지정

검사 항목
  1. zip 최상위 구조가 model/, script.py, requirements.txt 인가
  2. script.py 가 오류 없이 끝나는가
  3. output/submission.csv 가 생겼는가
  4. 행 수 = 입력 오디오 수, 컬럼이 sample_submission.csv와 동일한가
  5. 모든 확률이 0~1 이고 숫자인가
  6. 소요 시간이 60분 예산 대비 어느 정도인가 (1,200개 환산)
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
EVAL_FILE_COUNT = 1200
EVAL_TIME_BUDGET_S = 60 * 60

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL  {msg}")


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def find_data_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            sys.exit(f"데이터 디렉토리를 찾을 수 없다: {p}")
        return p
    for c in [ROOT / "data" / "open" / "data", ROOT / "data" / "open", ROOT / "data"]:
        if (c / "test").is_dir():
            return c
    sys.exit("test/ 를 가진 데이터 디렉토리를 찾지 못했다. --data 로 지정할 것")


def check_zip_structure(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        tops = sorted({n.split("/")[0] for n in z.namelist()})
    if set(tops) == {"model", "script.py", "requirements.txt"}:
        ok(f"최상위 {tops}")
    else:
        fail(f"최상위가 규격과 다르다: {tops}")


def check_csv(out_csv: Path, n_inputs: int, sample_src: Path) -> None:
    if not out_csv.is_file():
        fail("output/submission.csv 가 생기지 않았다")
        return
    ok(f"생성됨 ({out_csv.stat().st_size}B)")

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        fail("submission.csv 가 비어 있다")
        return
    header = list(rows[0].keys())

    if len(rows) == n_inputs:
        ok(f"{len(rows)}행 = 입력 수")
    else:
        fail(f"{len(rows)}행 != 입력 {n_inputs}개")

    if sample_src.is_file():
        with sample_src.open("r", encoding="utf-8-sig", newline="") as f:
            want = [h.strip() for h in next(csv.reader(f)) if h.strip()]
        if header == want:
            ok(f"컬럼 일치 {header}")
        else:
            fail(f"컬럼 불일치 / got {header} / want {want}")

    bad = []
    for r in rows:
        for k, v in r.items():
            if k == header[0]:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                bad.append(f"{r[header[0]]}.{k}={v!r}")
                continue
            if fv != fv or not (0.0 <= fv <= 1.0):
                bad.append(f"{r[header[0]]}.{k}={v}")
    if bad:
        fail(f"0~1 범위 밖이거나 숫자가 아닌 값 {len(bad)}개: {bad[:5]}")
    else:
        ok("모든 확률이 0~1")


def check_time_budget(stdout: str, elapsed: float, n_inputs: int) -> None:
    """1,200개 환산 시간.

    모델 로딩은 파일 수와 무관한 고정비용이다. 더미 3개로 전체 경과시간을 400배
    하면 로딩비용도 400배가 되어 실제와 완전히 다른 값이 나온다. script.py 가
    남기는 TIMING 줄에서 고정비용과 파일당 비용을 분리해 쓴다.
    """
    m = re.search(r"TIMING load=([\d.]+)s infer=([\d.]+)s files=(\d+) "
                  r"per_file=([\d.]+)s", stdout)
    if not m:
        print("        TIMING 줄을 찾지 못했다. 전체 경과시간으로 대략만 본다")
        if n_inputs:
            projected = elapsed / n_inputs * EVAL_FILE_COUNT
            print(f"        (참고) 단순 환산 {projected / 60:.1f}분 "
                  f"— 로딩비용이 과대반영된 값이다")
        return

    load_s, _, files, per_file = float(m[1]), float(m[2]), int(m[3]), float(m[4])
    projected = load_s + per_file * EVAL_FILE_COUNT
    pct = projected / EVAL_TIME_BUDGET_S * 100
    print(f"        고정(모델 로딩) {load_s:.1f}s + 파일당 {per_file:.3f}s x 1,200")
    msg = f"1,200개 환산 {projected / 60:.1f}분 (예산의 {pct:.0f}%)"
    if projected < EVAL_TIME_BUDGET_S:
        ok(msg)
    else:
        fail(msg + " — 60분 초과")

    if files < 10:
        print(f"        주의: 표본이 {files}개뿐이라 파일당 비용 추정이 거칠다")
    print("        로컬이 CPU 라면 평가 서버(L4 GPU)에서는 더 빠르다. 보수적 추정이다.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?", default=str(ROOT / "dist" / "submit.zip"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--keep", action="store_true", help="샌드박스를 지우지 않는다")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="script.py 에 넘길 장치. 남이 GPU 를 쓰는 중이면 cpu")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.is_file():
        sys.exit(f"{zip_path} 가 없다. 먼저 scripts/build_submit.py 를 돌릴 것")

    data_root = find_data_root(args.data)
    test_src = data_root / "test"
    sample_src = data_root / "sample_submission.csv"

    print(f"zip   {zip_path}")
    print(f"data  {data_root}")

    print()
    print("[1] zip 구조")
    check_zip_structure(zip_path)

    # 6GB 패키지를 푼다. 시스템 TEMP 는 C: 라서 여기에 풀면 안 된다
    # ("c에는 뭐 하지마"). data/external 은 E: 로 걸린 정션이므로 그쪽에 푼다.
    _ext = ROOT / "data" / "external"
    _tmp_root = (_ext / "tmp") if _ext.exists() else None
    if _tmp_root is not None:
        _tmp_root.mkdir(parents=True, exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix="dacon236749_",
                                    dir=str(_tmp_root) if _tmp_root else None))
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(sandbox)

        # 평가 서버가 붙여 주는 부분을 흉내낸다.
        shutil.copytree(test_src, sandbox / "data" / "test")
        if sample_src.is_file():
            shutil.copy2(sample_src, sandbox / "data" / "sample_submission.csv")
        (sandbox / "output").mkdir(exist_ok=True)

        n_inputs = len(
            [p for p in (sandbox / "data" / "test").iterdir()
             if p.suffix.lower() in AUDIO_EXTS]
        )

        print()
        print(f"[2] script.py 실행 (입력 {n_inputs}개)")
        t0 = time.time()
        # script.py 의 --device 기본값은 cuda 다(평가 서버 기준). 로컬에서 다른
        # 프로젝트가 GPU 를 쓰고 있으면 --device cpu 로 비켜서 검증할 수 있다.
        # CUDA_VISIBLE_DEVICES="" 로 카드를 숨기는 방법은 쓰지 말 것 — PANNs 가
        # map_location=cuda 로 로드하다 죽어서 패키지 결함처럼 보인다(실측 11:55).
        proc = subprocess.run(
            [sys.executable, "script.py", "--device", args.device],
            cwd=sandbox,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = time.time() - t0
        for line in (proc.stdout or "").splitlines()[-15:]:
            print(f"        | {line}")
        if proc.returncode == 0:
            ok(f"종료 코드 0, {elapsed:.1f}s")
        else:
            fail(f"종료 코드 {proc.returncode}")
            print((proc.stderr or "")[-3000:])

        print()
        print("[3] submission.csv")
        check_csv(sandbox / "output" / "submission.csv", n_inputs, sample_src)

        print()
        print("[4] 시간 예산")
        check_time_budget(proc.stdout or "", elapsed, n_inputs)
    finally:
        if args.keep:
            print(f"\n샌드박스 보존: {sandbox}")
        else:
            shutil.rmtree(sandbox, ignore_errors=True)

    print()
    if failures:
        print(f"실패 {len(failures)}건 — 제출하지 말 것")
        return 1
    print("전부 통과. 제출 가능.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
