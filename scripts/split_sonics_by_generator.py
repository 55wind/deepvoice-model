"""SONICS 를 **생성기별로** 재분할한다 — Suno 는 학습, Udio 는 검증.

왜 (2026-09-08)
  지금까지의 "생성기 홀드아웃" 은 홀드아웃이 아니었다.

      sonics-fv-tr (학습용)   suno 397 + udio 406
      sonics-fv-va (검증용)   suno 147 + udio 153     ← 같은 생성기가 양쪽에
      파일 1,103개가 두 개 이상의 데이터셋 이름으로 중복 등록

  학습과 검증에 같은 생성기가 들어 있으면 **아는 생성기를 평가**하는 것이다.
  평가셋의 가짜는 우리가 본 적 없는 생성기로 만들어졌다. 로컬 점수가 실제보다
  좋게 나온 이유 중 하나가 이것이다.

  SONICS 파일명에 생성기가 박혀 있다(`fake_00001_suno_0.mp3`). 이걸로 가르면
  진짜 미지 생성기 검증이 된다.

      sonics-suno   2,478곡  →  학습 전용
      sonics-udio   2,522곡  →  검증 전용

  어느 쪽을 검증에 둘지는 임의다. 다만 **한 번 정하면 바꾸지 않는다** —
  검증 결과를 보고 배정을 바꾸면 그 순간 검증이 아니라 튜닝이 된다.

  기존 sonics-* 조각(-tr/-va/-bal/-val)은 전부 지운다. 중복 등록이 있어
  남겨두면 어느 이름으로 걸러도 반대쪽 생성기가 새어 들어온다.

    python scripts/split_sonics_by_generator.py --dry-run
    python scripts/split_sonics_by_generator.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
POOL = INTERIM / "pool_manifest.csv"

GEN_RE = re.compile(r"_(suno|udio)_")
NEW_NAME = {"suno": "sonics-suno", "udio": "sonics-udio"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not POOL.is_file():
        sys.exit(f"{POOL} 가 없다")
    rows = list(csv.DictReader(POOL.open(encoding="utf-8")))
    fields = list(rows[0].keys())

    keep, sonics = [], []
    for r in rows:
        (sonics if r["dataset"].startswith("sonics") else keep).append(r)
    print(f"전체 {len(rows):,}행   sonics 계열 {len(sonics):,}행")

    # 파일 하나가 여러 조각에 등록돼 있다. 파일명 기준으로 한 번만 남긴다.
    byfile: dict[str, dict] = {}
    unknown = 0
    for r in sonics:
        fn = r["path"].split("/")[-1]
        m = GEN_RE.search(fn)
        if not m:
            unknown += 1
            continue
        if fn in byfile:
            continue
        r = dict(r)
        r["dataset"] = NEW_NAME[m.group(1)]
        byfile[fn] = r
    if unknown:
        print(f"  생성기를 알 수 없는 파일 {unknown}개 — 버린다")

    new = list(byfile.values())
    c = collections.Counter(r["dataset"] for r in new)
    print(f"\n재분할 결과 ({len(new):,}곡, 중복 제거 전 {len(sonics):,})")
    for k in ("sonics-suno", "sonics-udio"):
        print(f"  {k:14s} {c.get(k, 0):5,}  "
              f"{'학습 전용' if k.endswith('suno') else '검증 전용'}")

    out = keep + new
    print(f"\n풀 {len(rows):,} → {len(out):,}행 "
          f"(중복 {len(rows) - len(out):,}행 제거)")

    if args.dry_run:
        print("\n--dry-run 이라 쓰지 않았다.")
        return 0

    backup = POOL.with_name("pool_manifest_v2_before_sonics_split.csv")
    if not backup.is_file():
        shutil.copy2(POOL, backup)
        print(f"백업 → {backup.name}")
    with POOL.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"기록 완료 → {POOL}")
    print("\n앞으로 --fake-datasets 에 이렇게 쓴다:")
    print("  학습  ... ,sonics-suno,gen-acestep-music")
    print("  검증  ... ,sonics-udio        ← Udio 는 학습에서 한 번도 안 본다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
