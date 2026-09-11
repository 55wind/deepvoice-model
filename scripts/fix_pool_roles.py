"""재합성 데이터의 역할을 FAKE → REAL 로 되돌린다.

왜 (2026-09-07)
  `docs/data_strategy.md` 515행에 이미 적혀 있던 실수를 이제야 고친다.

      FAKE(1) = AI 로 생성된 음성 또는 음악 성분.
      실제 원천 오디오에 **성분을 새로 생성하지 않는** 후처리만 적용된 경우는 REAL.

  우리는 보코더·코덱 재합성(vocos / EnCodec / Griffin-Lim) 10,379개를 FAKE 로
  줬다. 이것들은 진짜 음원을 코덱에 통과시킨 것이고 새 성분을 만들지 않는다.
  규정상 REAL 이다.

      모델이 배운 규칙      "코덱·보코더 아티팩트가 보이면 가짜"
      평가셋의 현실          REAL 에도 잡음 제거·음량 조정을 거친 오디오가 있다
      결과                   **진짜를 가짜라고 답한다**

  음악 축 EER 0.411 이 무작위(0.5)에 가까웠던 것이 이걸로 설명된다. 학습셋의
  40% 가 음악 가짜였고 그 96% 가 이 잘못 라벨된 재합성이었다.

  같은 조작이 우리 풀 안에서 양쪽으로 라벨돼 있기도 하다 —
  `proc-resynth-rm`(640)은 RM(진짜), `gen-vocos-kpop`(4,376)은 FM(가짜)이다.

무엇이 진짜 FAKE 로 남는가
  파형이 **원본 없이 모델에서 나온 것**만 남긴다.

      FS  ASVspoof TTS/VC            29,600
      FV  SONICS(AI 노래) + ACE-Step  6,555
      FM  ACE-Step 반주                  250   ← 이것뿐이다

  FM 이 250 개로 줄어든다. 음악 축은 ADS 의 30% 인데 가짜 재료가 이것뿐이므로
  AI 반주를 더 만들어야 한다. 그게 다음 작업이고, 이 스크립트는 그 전제다.

  오디오 파일은 건드리지 않는다. 라벨의 의미만 바꾼다.

    python scripts/fix_pool_roles.py --dry-run
    python scripts/fix_pool_roles.py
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

# 진짜 음원을 코덱·보코더에 통과시킨 것들. 새 성분이 없으므로 REAL 이다.
# 원본이 무엇이었는지는 파일 경로로 확인했다(2026-09-07):
#   kpop/gugak/music → AI Hub 실제 음악, speech → AI Hub 상담 음성.
TO_REAL = {
    "gen-vocos-kpop": "RM",
    "gen-vocos-music": "RM",
    "gen-encodec24-kpop": "RM",
    "gen-encodec48-music": "RM",
    "gen-encodec48_3k-kpop": "RM",
    "gen-encodec48_12k-gugak": "RM",
    "gen-griffinlim-kpop": "RM",
    "gen-encodec24-speech": "RS",
    "gen-encodec24_12k-speech": "RS",
    "gen-encodec24_1k5-speech": "RS",
    "gen-griffinlim-speech": "RS",
    "gen-vocos-aihub-counsel-voice": "RS",
}

# 파형이 원본 없이 모델에서 나온 것. 이건 그대로 FAKE 다.
KEEP_FAKE = {"gen-acestep-music", "gen-acestep-vocal"}


def summarize(rows: list[dict], title: str) -> None:
    c = collections.Counter(r["role"] for r in rows)
    print(f"\n{title}")
    for role in ("RS", "FS", "RM", "FM", "RV", "FV"):
        if c.get(role):
            print(f"  {role:4s} {c[role]:7,}")
    other = {k: v for k, v in c.items()
             if k not in ("RS", "FS", "RM", "FM", "RV", "FV")}
    if other:
        print(f"  기타 {other}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not POOL.is_file():
        sys.exit(f"{POOL} 가 없다")
    rows = list(csv.DictReader(POOL.open(encoding="utf-8")))
    fields = list(rows[0].keys())
    summarize(rows, f"바꾸기 전 ({len(rows):,}행)")

    # 이름이 gen- 으로 시작하는데 두 목록 어디에도 없으면 조용히 넘어가면 안 된다.
    # 새 생성기를 추가하고 여기를 안 고치면 또 같은 실수가 반복된다.
    unknown = {r["dataset"] for r in rows
               if r["dataset"].startswith("gen-")
               and r["dataset"] not in TO_REAL
               and r["dataset"] not in KEEP_FAKE}
    if unknown:
        sys.exit(f"분류되지 않은 생성 데이터셋이 있다: {sorted(unknown)}\n"
                 f"재합성이면 TO_REAL 에, 생성물이면 KEEP_FAKE 에 넣을 것")

    changed = collections.Counter()
    for r in rows:
        new = TO_REAL.get(r["dataset"])
        if new and r["role"] != new:
            changed[f"{r['dataset']}  {r['role']} → {new}"] += 1
            r["role"] = new

    print(f"\n바꾼 항목 {sum(changed.values()):,}개")
    for k, v in sorted(changed.items()):
        print(f"  {k:44s} {v:6,}")
    summarize(rows, f"바꾼 뒤 ({len(rows):,}행)")

    fm = sum(1 for r in rows if r["role"] == "FM")
    print(f"\n**FM(AI 생성 반주)이 {fm:,}개다.** 음악 축은 ADS 의 30% 인데 "
          f"가짜 재료가 이것뿐이다. 더 만들어야 한다.")

    if args.dry_run:
        print("\n--dry-run 이라 쓰지 않았다.")
        return 0

    backup = POOL.with_name("pool_manifest_v1_resynth_as_fake.csv")
    if not backup.is_file():
        shutil.copy2(POOL, backup)
        print(f"\n원본 백업 → {backup.name}")
    with POOL.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"기록 완료 → {POOL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
