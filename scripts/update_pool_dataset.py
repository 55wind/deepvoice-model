"""풀에서 **한 데이터셋만** 갈아끼운다.

왜 (2026-09-08)
  `normalize_audio.py --aggregate` 를 돌렸다가 풀이 망가졌다.

      73,972행  →  227,682행 (모든 행이 3중복)
      재합성 FAKE 라벨이 되살아나고 SONICS 재분할이 되돌아갔다

  aggregate 는 개별 매니페스트를 전부 다시 읽어 풀을 새로 쓴다. 풀에 직접 가한
  수정(`fix_pool_roles.py`, `split_sonics_by_generator.py`)은 개별 매니페스트에
  없으므로 그때 전부 사라진다. 백업에서 복구하고 수정을 다시 적용해야 했다.

  새 곡을 추가할 때 필요한 것은 "전부 다시 읽기" 가 아니라 **그 데이터셋만
  갈아끼우기** 다. 나머지 행은 손대지 않는다.

    python scripts/update_pool_dataset.py gen-acestep-music --dry-run
    python scripts/update_pool_dataset.py gen-acestep-music
"""

from __future__ import annotations

import argparse
import collections
import csv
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="갈아끼울 데이터셋 이름")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = INTERIM / f"{args.dataset}.csv"
    if not src.is_file():
        sys.exit(f"{src} 가 없다")
    if not POOL.is_file():
        sys.exit(f"{POOL} 가 없다")

    pool = list(csv.DictReader(POOL.open(encoding="utf-8")))
    fields = list(pool[0].keys())
    new = list(csv.DictReader(src.open(encoding="utf-8")))
    if not new:
        sys.exit(f"{src} 가 비어 있다")

    old_n = sum(1 for r in pool if r["dataset"] == args.dataset)
    keep = [r for r in pool if r["dataset"] != args.dataset]
    # 풀의 컬럼 순서를 따른다. 매니페스트에 없는 컬럼은 빈 값으로 채운다.
    add = [{k: r.get(k, "") for k in fields} for r in new]
    out = keep + add

    role = collections.Counter(r["role"] for r in add)
    print(f"{args.dataset}: {old_n:,} → {len(add):,}행  역할 {dict(role)}")
    print(f"풀 {len(pool):,} → {len(out):,}행")

    # 풀 전체가 크게 흔들리면 무언가 잘못된 것이다. aggregate 사고를 겪은 뒤라
    # 조용히 넘어가지 않는다.
    if abs(len(out) - len(pool)) > max(len(add), 1) + old_n:
        sys.exit("풀 크기 변화가 예상 범위를 벗어난다. 중단한다")

    if args.dry_run:
        print("--dry-run 이라 쓰지 않았다.")
        return 0

    backup = POOL.with_name(f"pool_manifest_before_{args.dataset}.csv")
    shutil.copy2(POOL, backup)
    with POOL.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"백업 {backup.name}  →  기록 완료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
