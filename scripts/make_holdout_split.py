"""풀을 학습/검증으로 **완전히 갈라 놓는다**.

왜 (2026-09-11, 185등)
  지금까지 검증셋이 리더보드를 12번 넘게 반대로 예측했다. 원인을 코드에서 확인했다.

      train5 vs val4 : 검증 가짜 원본의 29.0% 가 학습셋에 그대로 있었다
      train6 vs val6 : 31.8%   (acestep_00001.flac, acestep_00002.flac …)
      검증셋에 "학습에서 안 본 생성기" = **0개**

  `--fake-datasets` 옵션은 있었는데 강제되지 않았다. 그래서 같은 생성기가
  양쪽에 들어갔고, 로컬 EER 은 탐지 성능이 아니라 **암기량**을 쟀다.
  MERT 가 ACE-Step 에 중앙 1.000, 진짜 음악에 0.000 을 준 것이 그 증거다
  (로컬 0.0979 → 실제 0.3796).

무엇을 강제하는가
  1. 가짜 생성기는 학습·검증 중 **한쪽에만** 나온다.
  2. 원본 파일은 양쪽에 걸치지 않는다. 풀의 path 가 `dataset/파일` 이므로
     데이터셋을 가르면 파일도 자동으로 갈린다. 데이터셋을 쪼개 쓸 때는
     경로 해시로 가른다.
  3. **라벨이 애매한 것은 양쪽 모두에서 뺀다.** 보코더·뉴럴코덱 재합성이
     REAL 인지 FAKE 인지 대회가 답하지 않았다(토크 417333 미답변). 우리는
     REAL 로 단정했고(커밋 9596adf, 10,379개), 그 직후 음성 학습이 무너졌다
     (S안 로컬 0.0622 → 실제 0.3442). 단정하지 않는 것이 안전한 처리다.

    python scripts/make_holdout_split.py            # 계획 확인만
    python scripts/make_holdout_split.py --write    # pool_train/val.csv 생성
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
POOL = INTERIM / "pool_manifest.csv"

# 라벨이 애매해 양쪽에서 뺀다. 재합성·뉴럴코덱은 대회가 REAL 이라 하지 않았고
# 우리도 단정할 근거가 없다. 학계 관례(CodecFake)는 FAKE 로 본다.
AMBIGUOUS_PREFIX = ("gen-vocos-", "gen-encodec", "gen-griffinlim-", "proc-resynth-")

# 가짜 생성기 배분. **한쪽에만** 넣는다.
FAKE_TRAIN = {
    "asv2021df-train", "asv15-train", "asv-train5",
    "asvspoof-fake", "asvspoof-fake-seen", "asvspoof-fake-validation",
    "sonics-suno",            # Suno 계열 노래
    "gen-acestep-music", "gen-acestep-vocal",
}
FAKE_VAL = {
    "asv2021df-val", "asv4-hold", "asv-holdA06",
    "asvspoof-fake-unseen", "asvspoof-fake-test",
    "sonics-udio",            # Udio 계열 — 학습에 없다
    # FakeMusicCaps 도착 후 여기에 텍스트→음악 생성기 2~3종을 넣는다.
    # 지금 FM 은 gen-acestep-music 하나뿐이라 **음악 축 홀드아웃이 불가능**하다.
}

# 진짜는 생성기 개념이 없다. 데이터셋 단위로 가르되, 큰 것은 경로 해시로 쪼갠다.
REAL_TRAIN = {"asvspoof-real", "asvspoof-real-validation", "musan-rs",
              "musan-rm", "musan-rv"}
REAL_VAL = {"asvspoof-real-test", "aihub-gugak-score-audio", "fma-rv"}
REAL_SPLIT_BY_HASH = {"aihub-counsel-voice", "fma-rm", "aihub-kpop-loop"}
HASH_VAL_FRAC = 0.25


def side_by_hash(path: str) -> str:
    h = int(hashlib.sha1(path.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < HASH_VAL_FRAC else "train"


def assign(row) -> str:
    d = row["dataset"]
    if any(d.startswith(p) for p in AMBIGUOUS_PREFIX):
        return "excluded"
    if d in FAKE_TRAIN or d in REAL_TRAIN:
        return "train"
    if d in FAKE_VAL or d in REAL_VAL:
        return "val"
    if d in REAL_SPLIT_BY_HASH:
        return side_by_hash(row["path"])
    return "unassigned"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    if not POOL.is_file():
        sys.exit(f"{POOL} 가 없다")
    rows = list(csv.DictReader(POOL.open(encoding="utf-8")))
    for r in rows:
        r["_side"] = assign(r)

    by = Counter(r["_side"] for r in rows)
    print(f"풀 {len(rows):,}행 → " + "  ".join(f"{k} {v:,}" for k, v in by.most_common()))

    un = sorted({r["dataset"] for r in rows if r["_side"] == "unassigned"})
    if un:
        print(f"\n**배분 안 된 데이터셋 {len(un)}개** — 계획에 넣어야 한다:")
        for d in un:
            n = sum(1 for r in rows if r["dataset"] == d)
            role = next(r["role"] for r in rows if r["dataset"] == d)
            print(f"   {d:34s} {role:4s} {n:6,}")

    # --- 강제 검사 -----------------------------------------------------------
    fails = []
    tr_ds = {r["dataset"] for r in rows if r["_side"] == "train"}
    va_ds = {r["dataset"] for r in rows if r["_side"] == "val"}
    both = (tr_ds & va_ds) - REAL_SPLIT_BY_HASH
    if both:
        fails.append(f"데이터셋이 양쪽에 있다: {sorted(both)}")
    tr_p = {r["path"] for r in rows if r["_side"] == "train"}
    va_p = {r["path"] for r in rows if r["_side"] == "val"}
    if tr_p & va_p:
        fails.append(f"원본 파일이 양쪽에 있다: {len(tr_p & va_p):,}개")
    FAKE_ROLES = {"FS", "FM", "FV"}
    tr_gen = {r["dataset"] for r in rows if r["_side"] == "train" and r["role"] in FAKE_ROLES}
    va_gen = {r["dataset"] for r in rows if r["_side"] == "val" and r["role"] in FAKE_ROLES}
    if tr_gen & va_gen:
        fails.append(f"가짜 생성기가 양쪽에 있다: {sorted(tr_gen & va_gen)}")

    print(f"\n학습 가짜 생성기 {len(tr_gen)}종: {sorted(tr_gen)}")
    print(f"검증 가짜 생성기 {len(va_gen)}종: {sorted(va_gen)}")

    # 역할별 커버리지 — 검증에 그 역할의 가짜가 없으면 그 축은 못 잰다
    print(f"\n{'역할':6s} {'학습':>8s} {'검증':>8s}   비고")
    for role in ("FS", "FM", "FV", "RS", "RM", "RV"):
        t = sum(1 for r in rows if r["_side"] == "train" and r["role"] == role)
        v = sum(1 for r in rows if r["_side"] == "val" and r["role"] == role)
        note = ""
        if role in FAKE_ROLES and v == 0:
            note = "← 검증에 없다. 이 축은 측정 불가"
        elif role == "FM":
            g = {r["dataset"] for r in rows if r["role"] == "FM"}
            note = f"생성기 {len(g)}종뿐 ({sorted(g)}) — 홀드아웃 불가"
        print(f"{role:6s} {t:8,} {v:8,}   {note}")

    if fails:
        print("\n**검사 실패**")
        for f in fails:
            print("   " + f)
        return 1
    print("\n검사 통과: 생성기·파일 모두 겹치지 않는다")

    if a.write:
        for side in ("train", "val"):
            out = INTERIM / f"pool_{side}.csv"
            sel = [r for r in rows if r["_side"] == side]
            cols = [c for c in rows[0] if c != "_side"]
            with out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in sel:
                    w.writerow({c: r[c] for c in cols})
            print(f"저장 {out}  {len(sel):,}행")
    return 0


if __name__ == "__main__":
    sys.exit(main())
