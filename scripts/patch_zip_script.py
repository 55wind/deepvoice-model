"""제출 zip 안의 script.py 만 갈아끼운다.

왜 필요한가
  패키지 하나가 5.7GB 다. build_submit.py 로 다시 묶으면 모델 가중치
  6.4GB 를 통째로 다시 deflate 한다. 바꾸는 것은 40KB 짜리 script.py
  하나뿐인데 그 비용을 치를 이유가 없다.

  그래서 나머지 항목은 **압축된 바이트 그대로** 옮긴다. 다시 풀지도,
  다시 압축하지도 않는다. CRC·크기는 원본 중앙 디렉터리 값을 그대로 쓴다.

    python scripts/patch_zip_script.py IN.zip OUT.zip NEW_SCRIPT.py
"""
from __future__ import annotations

import struct
import sys
import zipfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

CHUNK = 8 << 20


def copy_raw(fin, zout, info) -> None:
    fin.seek(info.header_offset)
    head = fin.read(30)
    if head[:4] != b"PK\x03\x04":
        raise SystemExit(f"{info.filename}: 로컬 헤더가 아니다")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    fin.seek(info.header_offset + 30 + name_len + extra_len)

    out = zipfile.ZipInfo(info.filename, info.date_time)
    out.compress_type = info.compress_type
    out.external_attr = info.external_attr
    out.internal_attr = info.internal_attr
    out.create_system = info.create_system
    out.CRC = info.CRC
    out.file_size = info.file_size
    out.compress_size = info.compress_size
    out.flag_bits = 0
    out.header_offset = zout.fp.tell()
    # 4GB 를 넘는 항목(df_arena_1b 4.6GB)은 zip64 로 써야 한다.
    zip64 = (info.file_size > 0xFFFFFFFF or info.compress_size > 0xFFFFFFFF
             or out.header_offset > 0xFFFFFFFF)
    zout.fp.write(out.FileHeader(zip64=zip64))

    left = info.compress_size
    while left:
        buf = fin.read(min(CHUNK, left))
        if not buf:
            raise SystemExit(f"{info.filename}: 데이터가 모자란다")
        zout.fp.write(buf)
        left -= len(buf)

    zout.filelist.append(out)
    zout.NameToInfo[out.filename] = out
    # ZipFile.close() 는 start_dir 로 되돌아가 중앙 디렉터리를 쓴다. 정규
    # 경로(writestr)를 거치지 않았으므로 여기서 직접 밀어 주지 않으면
    # 방금 쓴 데이터를 중앙 디렉터리가 덮어써 깨진 zip 이 된다.
    zout.start_dir = zout.fp.tell()
    zout._didModify = True


def main() -> int:
    src, dst, script = (Path(a) for a in sys.argv[1:4])
    body = script.read_bytes()
    zin = zipfile.ZipFile(src)
    if "script.py" not in zin.namelist():
        raise SystemExit("원본에 script.py 가 없다")
    with open(src, "rb") as fin, zipfile.ZipFile(dst, "w",
                                                 zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename == "script.py":
                zout.writestr("script.py", body)
            else:
                copy_raw(fin, zout, info)
    out = zipfile.ZipFile(dst)
    bad = out.testzip()
    if bad:
        raise SystemExit(f"검사 실패: {bad}")
    if len(out.namelist()) != len(zin.namelist()):
        raise SystemExit("항목 수가 다르다")
    print(f"{dst}  {dst.stat().st_size/1024**3:.1f}GB  "
          f"{len(out.namelist())}개 항목  script.py {len(body)}B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
