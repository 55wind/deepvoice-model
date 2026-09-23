"""음악 헤드 학습의 **진짜 쪽**을 늘린다 — 학습 분할에서 아직 안 쓴 진짜 음악.

왜 (2026-09-23)
  X(음성 증강 앙상블)가 LB 0.7572 로 올랐다. 원인은 "학습이 평가셋 조건을 못 봤다 + 진짜/가짜
  불균형"이었다. 음악도 같다: 학습 진짜 ≈ 2,100 · 가짜 ≈ 6,900. 평가셋 음악 EER 이 0.37 인데
  AI 노래(가짜 음악의 71%)는 로컬 0.12 로 잡는다 → 진짜 음악을 대량으로 가짜라 부르고 있어야
  산수가 맞는다. 그 오탐은 noisy_or 로 파일 축(0.5)까지 번진다.

  pool_train 의 RM(진짜 음악) 중 기존 학습 캐시에 없는 것만 고른다. 검증·관문 음원은 안 쓴다.

    python scripts/build_music_real_items.py --kpop 1000 --fma 1000 --tag real_pilot
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
FEATS, INTERIM = ROOT / "data/external/feats", ROOT / "data/external/interim"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kpop", type=int, default=1000)
    ap.add_argument("--fma", type=int, default=1000)
    ap.add_argument("--musan", type=int, default=0)
    ap.add_argument("--skip", default="", help="이미 만든 items json(쉼표) — 거기 든 것도 뺀다")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=923)
    a = ap.parse_args()
    used = set()
    # 실제 음악 헤드 학습(stage 2) 세트와 검증 세트만 제외한다. mert_pool_* 처럼 캐싱만 해둔
    # 폴더까지 세면 전부 "사용됨"이 된다(2026-09-23 실수).
    for name in ("L_v2_train", "L_v2fma", "L_v2musan", "L_v5_ai", "L_suno", "L_mix", "L_v2_val", "L_bgm"):
        m = FEATS / f"mlay_{name}" / "manifest.json"
        if m.exists():
            used |= {str(r.get("path", "")).replace("\\", "/") for r in json.loads(m.read_text(encoding="utf-8"))}
    for f in [x for x in a.skip.split(",") if x]:
        used |= {i["path"] for i in json.loads((FEATS / f).read_text(encoding="utf-8"))}
    rows = [r for r in csv.DictReader((INTERIM / "pool_train.csv").open(encoding="utf-8"))
            if r["role"] == "RM" and r["path"] not in used]
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    rng = np.random.default_rng(a.seed)
    items = []
    for ds, n in (("aihub-kpop-loop", a.kpop), ("fma-rm", a.fma), ("musan-rm", a.musan)):
        pool = by.get(ds, [])
        pick = [pool[i] for i in rng.permutation(len(pool))[:n]]
        items += [{"id": f"{a.tag}/{ds}/{k:05d}", "path": p, "MUSIC_FAKE": 0, "domain": ds,
                   "speech": None, "level_db": None} for k, p in enumerate(pick)]
        print(f"  {ds}: 미사용 {len(pool):,} 중 {len(pick):,}")
    out = FEATS / f"items_{a.tag}.json"
    out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items):,} → {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
