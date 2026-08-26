"""configs/datasets.yaml 을 읽어 데이터셋을 내려받고 해제한다.

    python scripts/fetch_data.py --list                 # 계획만 본다
    python scripts/fetch_data.py --phase 1              # 1단계 전부
    python scripts/fetch_data.py --name musan           # 하나만
    python scripts/fetch_data.py --phase 1 --dry-run

동작 원칙
  - **Tier C(NC/ND)는 스크립트가 거부한다.** docs/data_strategy.md §4 판정에 따른
    것이고, 실수로 섞여 들어가는 걸 코드 레벨에서 막는 게 목적이다.
  - 이어받기(HTTP Range)를 쓴다. 중간에 끊겨도 다시 돌리면 이어서 받는다.
  - 받기 전에 여유 디스크를 확인한다. D드라이브가 빠듯하다.
  - 해제에 성공하면 아카이브를 지운다 (--keep-archive 로 유지).
  - 받는 즉시 attribution 을 data/raw/<name>/SOURCE.txt 와 data/raw/sources.json 에
    기록한다. 2차 평가의 출처 명시 의무는 나중에 몰아서 쓰면 반드시 빠진다.
"""

from __future__ import annotations

import argparse
import http.client
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import yaml

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "datasets.yaml"

# 대용량은 E: 로 보낸다. data/external 은 E:\dacon236749_data 로 걸린 junction 이고,
# 없으면 D: 안으로 떨어진다 (D: 여유가 72GB뿐이라 오래 못 간다).
_EXTERNAL = ROOT / "data" / "external"
RAW = (_EXTERNAL / "raw") if _EXTERNAL.exists() else (ROOT / "data" / "raw")
AIHUB = (_EXTERNAL / "aihub") if _EXTERNAL.exists() else (ROOT / "data" / "aihub")
SOURCES_JSON = RAW / "sources.json"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) dacon236749-fetch/1.0"
DISK_HEADROOM_GB = 5.0


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1024**3


# ------------------------------------------------------------------ 다운로드

def resolve_zenodo(record_id: int) -> list[tuple[str, str, int]]:
    """Zenodo 레코드의 (파일명, URL, 크기) 목록."""
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    out = []
    for f in data.get("files", []):
        link = (f.get("links") or {}).get("self")
        if link:
            out.append((f.get("key", "file"), link, int(f.get("size") or 0)))
    return out


def download(url: str, dest: Path, expect_gb: float | None = None,
             max_attempts: int = 40) -> Path:
    """Range 이어받기 다운로드. 끝까지 받을 때까지 반복한다.

    DACON/OpenSLR 쪽 서버가 전송을 중간에 끊는 일이 실제로 있었다
    (`curl: (18) end of response with ... bytes missing`). 한 번의 스트림이
    끝났다고 완료로 처리하면 잘린 파일을 그대로 해제하게 되므로,
    **Content-Length 와 실제 크기가 맞을 때까지** 이어받기를 반복한다.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    total_expected: int | None = None

    for attempt in range(1, max_attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if total_expected is not None and have >= total_expected:
            break
        if attempt > 1:
            print(f"    이어받기 재시도 {attempt}/{max_attempts}"
                  f" ({human(have)}"
                  f"{'/' + human(total_expected) if total_expected else ''})")
        try:
            total_expected = _download_once(url, dest, expect_gb)
        except urllib.error.HTTPError as e:
            if e.code == 416:      # 이미 다 받음
                break
            raise
        if total_expected is None:
            break                  # 서버가 길이를 안 알려주면 검증할 방법이 없다
        if dest.stat().st_size >= total_expected:
            break
    else:
        raise RuntimeError(f"{max_attempts}회 시도했지만 끝까지 받지 못했다: {dest}")

    final = dest.stat().st_size
    if total_expected and final != total_expected:
        raise RuntimeError(
            f"크기 불일치: 받은 {final:,} != 서버 {total_expected:,} ({dest})")
    print(f"    완료 {human(final)}")
    return dest


def _download_once(url: str, dest: Path, expect_gb: float | None) -> int | None:
    """한 번의 스트림. 전체 기대 크기를 돌려준다 (모르면 None)."""
    have = dest.stat().st_size if dest.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"

    req = urllib.request.Request(url, headers=headers)
    resp = urllib.request.urlopen(req, timeout=120)   # 416 은 호출부가 처리한다

    total = int(resp.headers.get("Content-Length") or 0)
    if resp.status == 206:
        total += have
        mode = "ab"
        print(f"    이어받기: {human(have)} 부터")
    else:
        if have:
            print("    서버가 이어받기를 거부했다. 처음부터 다시 받는다")
        have = 0
        mode = "wb"

    if expect_gb and total and abs(total / 1024**3 - expect_gb) / expect_gb > 0.25:
        print(f"    주의: 예상 {expect_gb}GB 인데 서버는 {total / 1024**3:.2f}GB 라고 한다")

    start = time.time()
    last = 0.0
    try:
        with resp, dest.open(mode) as f:
            while chunk := resp.read(1024 * 512):
                f.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last > 5:
                    last = now
                    rate = have / max(now - start, 1e-6)
                    pct = f"{have / total * 100:5.1f}%" if total else "  ?  "
                    eta = (total - have) / rate / 60 if total and rate else 0
                    print(f"    {pct}  {human(have)}"
                          f"{'/' + human(total) if total else ''}"
                          f"  {human(rate)}/s  ETA {eta:.0f}분", flush=True)
    except (OSError, EOFError, http.client.HTTPException) as e:
        # 서버가 중간에 끊는 경우. 받은 데까지는 파일에 남아 있으므로
        # 호출부가 Range 로 이어받는다.
        print(f"    전송 중단 ({type(e).__name__}: {e}) — 이어받는다")

    return total or None


# ------------------------------------------------------------------ 압축 해제

def extract(archive: Path, dest: Path, kind: str) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"    해제 → {dest}")
    try:
        if kind in ("tar.gz", "tgz", "tar"):
            with tarfile.open(archive, "r:*") as t:
                _safe_tar(t, dest)
        elif kind == "zip":
            with zipfile.ZipFile(archive) as z:
                _safe_zip(z, dest)
        elif kind == "7z":
            return _extract_7z(archive, dest)
        else:
            print(f"    알 수 없는 아카이브 형식: {kind}")
            return False
    except Exception as e:
        print(f"    해제 실패: {e}")
        return False
    return True


def _safe_tar(t: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for m in t.getmembers():
        if not (root / m.name).resolve().is_relative_to(root):
            raise ValueError(f"아카이브 밖으로 나가는 경로: {m.name}")
    t.extractall(dest)


def _safe_zip(z: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for n in z.namelist():
        if not (root / n).resolve().is_relative_to(root):
            raise ValueError(f"아카이브 밖으로 나가는 경로: {n}")
    z.extractall(dest)


def _extract_7z(archive: Path, dest: Path) -> bool:
    try:
        import py7zr

        with py7zr.SevenZipFile(archive, "r") as z:
            z.extractall(str(dest))
        return True
    except ImportError:
        pass
    for exe in ("7z", r"C:\Program Files\7-Zip\7z.exe"):
        if shutil.which(exe) or Path(exe).is_file():
            r = subprocess.run([exe, "x", str(archive), f"-o{dest}", "-y"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return True
            print(f"    7z 실패: {r.stderr[-500:]}")
            return False
    print("    7z 해제 도구가 없다. `pip install py7zr` 또는 7-Zip 설치")
    return False


# ------------------------------------------------------------------ 출처 기록

def record_source(entry: dict, dest: Path) -> None:
    """받는 즉시 출처를 남긴다. 2차 평가에서 요구한다."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "SOURCE.txt").write_text(
        f"name:        {entry['name']}\n"
        f"license:     {entry.get('license', '?')}\n"
        f"tier:        {entry.get('tier', '?')}\n"
        f"attribution: {entry.get('attribution', '')}\n"
        f"url:         {entry.get('url', '')}\n"
        f"role:        {entry.get('role', '')}\n"
        f"fetched:     {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        encoding="utf-8",
    )
    RAW.mkdir(parents=True, exist_ok=True)
    all_src = {}
    if SOURCES_JSON.is_file():
        all_src = json.loads(SOURCES_JSON.read_text(encoding="utf-8"))
    all_src[entry["name"]] = {
        "license": entry.get("license"),
        "tier": entry.get("tier"),
        "attribution": entry.get("attribution"),
        "url": entry.get("url"),
        "role": entry.get("role"),
        "fetched": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    SOURCES_JSON.write_text(json.dumps(all_src, ensure_ascii=False, indent=2),
                            encoding="utf-8")


# ------------------------------------------------------------------ 본체

def select(entries: list[dict], args) -> list[dict]:
    out = []
    for e in entries:
        if args.name:
            if e["name"] != args.name:
                continue
        else:
            if not e.get("enabled"):
                continue
            if args.phase is not None and e.get("phase") != args.phase:
                continue
            if e.get("tier") not in args.tier:
                continue
        out.append(e)
    return out


def handle(entry: dict, args) -> str:
    name = entry["name"]
    tier = entry.get("tier")
    print(f"\n=== {name}  [tier {tier} / {entry.get('license')}] ===")

    if tier == "C":
        # 코드 레벨 차단. 실수로 섞이는 걸 막는 게 이 가드의 존재 이유다.
        print("    거부: Tier C(NC/ND)는 대회 동의사항 B-10(b)·B-16과 충돌한다.")
        print("    근거: docs/data_strategy.md §4")
        return "refused"

    if tier == "B":
        print("    주의: share-alike. 원본 그대로만 학습에 쓰고,")
        print("          이걸로 만든 파생물은 2차 평가 제출 데이터에 넣지 말 것.")

    caveat_text = {
        "third-party-redistribution": "제3자 제공 금지 → 2차 평가 '학습데이터 일체 제출' 전 확인 필요",
        "no-overseas-transfer": "국외 반출 금지 → 해외 클라우드 GPU 사용 불가",
        "korean-nationals-only": "내국인만 신청 가능",
    }
    for c in entry.get("caveats") or []:
        print(f"    조건: {caveat_text.get(c, c)}")

    mode = entry.get("fetch", "direct")
    if mode == "aihub":
        return handle_aihub(entry, args)

    if mode == "manual":
        print("    수동 다운로드가 필요하다:")
        for line in (entry.get("instructions") or "").strip().splitlines():
            print(f"      {line}")
        return "manual"

    if mode == "zenodo":
        try:
            files = resolve_zenodo(entry["zenodo_record"])
        except Exception as e:
            print(f"    Zenodo 조회 실패: {e}")
            return "error"
        if not files:
            print("    Zenodo 레코드에 파일이 없다")
            return "error"
        print(f"    Zenodo 파일 {len(files)}개:")
        for fn, _, sz in files:
            print(f"      {fn}  {human(sz)}")
        targets = [(fn, url, sz) for fn, url, sz in files]
    else:
        fn = entry.get("filename") or entry["download"].rstrip("/").split("/")[-1]
        targets = [(fn, entry["download"], int((entry.get("size_gb") or 0) * 1024**3))]

    need_gb = sum(sz for _, _, sz in targets) / 1024**3 or (entry.get("size_gb") or 0)
    avail = free_gb(RAW)
    # 해제 공간까지 감안해 여유를 본다.
    print(f"    필요 약 {need_gb:.1f}GB (+해제분) / 여유 {avail:.1f}GB")
    if avail < need_gb * 2 + DISK_HEADROOM_GB:
        print(f"    경고: 디스크가 빠듯하다. 해제 후 아카이브를 지우며 진행한다"
              f" (--keep-archive 미사용 권장)")
    if avail < need_gb + DISK_HEADROOM_GB:
        print("    중단: 아카이브를 받을 공간조차 부족하다")
        return "no-space"

    if args.dry_run:
        for fn, url, _ in targets:
            print(f"    [dry-run] {url}\n              → {RAW / name / fn}")
        return "dry-run"

    dest_dir = RAW / name
    for fn, url, _ in targets:
        archive_path = dest_dir / fn
        print(f"    받는 중: {fn}")
        try:
            download(url, archive_path, entry.get("size_gb"))
        except Exception as e:
            print(f"    다운로드 실패: {e}")
            return "error"

        kind = entry.get("archive") or _guess_archive(fn)
        if kind:
            if extract(archive_path, dest_dir / "extracted", kind):
                if not args.keep_archive:
                    archive_path.unlink()
                    print("    아카이브 삭제 (디스크 확보)")
            else:
                return "extract-failed"

    record_source(entry, dest_dir)
    print("    출처 기록: SOURCE.txt / data/raw/sources.json")
    return "ok"


def handle_aihub(entry: dict, args) -> str:
    """AI Hub 데이터셋. aihubshell 로 받는다.

    사람이 먼저 해야 하는 일이 있다 (자동화 불가):
      1) aihub.or.kr 회원가입 + 로그인 (내국인만 신청 가능)
      2) 데이터셋 상세페이지에서 '다운로드' 클릭 → 신청 → **승인 완료**
      3) 오픈 API 페이지에서 API key 발급
    그 다음 AIHUB_API_KEY 환경변수를 넣고 이 스크립트를 돌리면 된다.
    """
    import os

    sn = entry["aihub_dataset_sn"]
    dest = AIHUB / entry["name"]
    size = entry.get("size_gb") or 0
    print(f"    AI Hub dataSetSn={sn}  약 {size}GB")
    print(f"    상세: https://aihub.or.kr/aihubdata/data/view.do"
          f"?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn={sn}")
    print(f"    대상: {dest}")

    # 해제에 다운로드 용량의 2~3배가 필요하다 (AI Hub 안내).
    avail = free_gb(AIHUB)
    print(f"    필요 약 {size * 3:.0f}GB (해제 포함) / 여유 {avail:.0f}GB")
    if size and avail < size * 3:
        print("    경고: 해제 공간이 부족할 수 있다")

    key = os.environ.get("AIHUB_API_KEY", "").strip()
    shell = shutil.which("aihubshell")

    if args.dry_run or not key or not shell:
        if not shell:
            print("    aihubshell 이 PATH 에 없다")
        if not key:
            print("    AIHUB_API_KEY 환경변수가 없다")
        print("    수동 절차:")
        print("      1) aihub.or.kr 로그인 → 위 상세페이지 → [다운로드] 신청 → 승인 확인")
        print("      2) https://aihub.or.kr/devsport/apishell/list.do?currMenu=403&topMenu=100")
        print("         에서 API key 발급")
        print('      3) $env:AIHUB_API_KEY = "<발급받은 키>"')
        print(f"      4) aihubshell -mode l -datasetkey {sn}    # 파일 목록/용량 확인")
        print(f"      5) aihubshell -mode d -datasetkey {sn} -aihubapikey $env:AIHUB_API_KEY")
        print(f"         (일부만 받으려면 -filekey 1,2,3)")
        return "manual"

    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["aihubshell", "-mode", "d", "-datasetkey", str(sn), "-aihubapikey", key]
    if entry.get("aihub_filekey"):
        cmd += ["-filekey", str(entry["aihub_filekey"])]
    print(f"    실행: aihubshell -mode d -datasetkey {sn} -aihubapikey ***")
    r = subprocess.run(cmd, cwd=dest)
    if r.returncode != 0:
        print(f"    aihubshell 실패 (exit {r.returncode}). 승인 상태를 확인할 것")
        return "error"
    record_source(entry, dest)
    return "ok"


def _guess_archive(fn: str) -> str | None:
    low = fn.lower()
    if low.endswith((".tar.gz", ".tgz")):
        return "tar.gz"
    if low.endswith(".zip"):
        return "zip"
    if low.endswith(".7z"):
        return "7z"
    if low.endswith(".tar"):
        return "tar"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--tier", default="AB", help="허용 tier 문자열. 기본 AB")
    ap.add_argument("--name", default=None, help="이 데이터셋 하나만")
    ap.add_argument("--list", action="store_true", help="계획만 출력")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-archive", action="store_true",
                    help="해제 후에도 아카이브를 남긴다 (디스크 여유 있을 때만)")
    args = ap.parse_args()

    cfg = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    entries = cfg["datasets"]

    if args.list:
        print(f"{'name':<24} {'tier':<5} {'phase':<6} {'role':<18} {'size':<8} license")
        print("-" * 92)
        for e in entries:
            role = e.get("role")
            role = ",".join(role) if isinstance(role, list) else str(role)
            size = f"{e['size_gb']}GB" if e.get("size_gb") else "-"
            mark = " " if e.get("enabled") else "·"
            print(f"{mark}{e['name']:<23} {e.get('tier',''):<5} "
                  f"{str(e.get('phase','-')):<6} {role:<18} {size:<8} {e.get('license')}")
        print("\n· = enabled: false")
        return 0

    todo = select(entries, args)
    if not todo:
        print("해당하는 데이터셋이 없다. --list 로 확인할 것")
        return 1

    print(f"대상 {len(todo)}개: {', '.join(e['name'] for e in todo)}")
    print(f"여유 디스크: {free_gb(RAW):.1f}GB")

    results = {}
    for e in todo:
        results[e["name"]] = handle(e, args)

    print("\n" + "=" * 60)
    for name, status in results.items():
        print(f"  {status:<15} {name}")
    bad = [n for n, s in results.items() if s in ("error", "extract-failed", "no-space")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
