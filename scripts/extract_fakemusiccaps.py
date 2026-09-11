"""FakeMusicCaps zip 을 풀고 생성기별로 정리한다.

왜 (2026-09-11)
  리더보드 실측으로 우리 검증 풀이 평가셋을 재현 못 한다는 것을 증명했다
  (docs/diagnosis_2026-09-11.md 5.2). 우리 풀의 가짜 음악 생성기가
  ACE-Step **하나뿐**이라, 정직하게 홀드아웃하면 음악 축 검증 표본이 0개가 된다.

  FakeMusicCaps 는 MusicCaps 캡션으로 텍스트→음악 모델 5종이 만든 27,605개다.
  우리가 만든 가짜는 전부 **노래 생성기**(ACE-Step / Suno / Udio)였고
  반주·BGM·효과음 계열은 0개였다. 그 구멍을 메운다.

      audioldm2 · MusicGen_medium · musicldm · mustango · stable_audio_open
      각 5,521개, 압축해제 16.6 GiB

  Zenodo 15063698, CC-BY-NC-4.0. 데이콘이 CC-BY-NC 사용 가능하다고 공식 답변했다.

주의
  zip 안에 macOS 가 만든 `__MACOSX/` 항목이 27,610개 들어 있다. 오디오가 아니므로
  건너뛴다. 안 거르면 파일 수가 두 배로 보이고 매니페스트가 오염된다.

    python scripts/extract_fakemusiccaps.py
    python scripts/extract_fakemusiccaps.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "raw" / "fakemusiccaps" / "FakeMusicCaps.zip"
DEST = ROOT / "data" / "external" / "raw" / "fakemusiccaps"
GENERATORS = ("audioldm2", "MusicGen_medium", "musicldm", "mustango",
              "stable_audio_open")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not SRC.is_file():
        sys.exit(f"{SRC} 가 없다")

    z = zipfile.ZipFile(SRC)
    infos = [i for i in z.infolist()
             if not i.is_dir()
             and not i.filename.startswith("__MACOSX/")
             and i.filename.lower().endswith(".wav")]
    per = Counter(i.filename.split("/")[0] for i in infos)
    total = sum(i.file_size for i in infos)

    print(f"오디오 {len(infos):,}개 / 압축해제 {total / 1024 ** 3:.2f} GiB")
    for g, n in sorted(per.items()):
        sz = sum(i.file_size for i in infos if i.filename.startswith(g + "/"))
        print(f"  {g:22s} {n:6,}개  {sz / 1024 ** 3:6.2f} GiB")
    missing = set(GERR := GENERATORS) - set(per)
    if missing:
        print(f"  예상과 다른 구성 — 빠진 생성기: {sorted(missing)}")
    if a.dry_run:
        return 0

    t0 = time.time()
    done = 0
    for k, info in enumerate(infos):
        out = DEST / info.filename
        if out.is_file() and out.stat().st_size == info.file_size:
            done += 1
            continue                      # 재실행 안전
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as fin, out.open("wb") as fout:
            while True:
                buf = fin.read(1 << 20)
                if not buf:
                    break
                fout.write(buf)
        done += 1
        if done % 2000 == 0:
            el = time.time() - t0
            print(f"  {done:,}/{len(infos):,}  {el / 60:.1f}분 경과, "
                  f"남은 {(len(infos) - done) * el / done / 60:.1f}분", flush=True)

    print(f"\n완료 {done:,}개, {(time.time() - t0) / 60:.1f}분")
    for g in sorted(per):
        n = len(list((DEST / g).glob("*.wav")))
        print(f"  {g:22s} {n:6,}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
