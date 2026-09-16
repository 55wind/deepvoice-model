"""음악 헤드 v5 목록 — ArtifactBench 22개 생성기를 넣고 **생성기 홀드아웃**을 건다.

왜 (2026-09-16)
  LB 음악 축은 0.4029 에서 안 움직였다. 우리 학습 AI 음악이 FakeMusicCaps 5종 +
  Suno/Udio + 자체 ACE-Step 뿐이었다. ArtifactBench 는 22개 생성기를 담았고,
  그 벤치마크의 결론이 "생성기 다양성이 일반화를 만든다" 이다.

홀드아웃 (학습에 한 번도 안 나오는 생성기)
  ab-mom-yue · ab-aime-stable-audio-v2 · ab-sonics-chirp-v3-5 · ab-udio-cdn-latest ·
  ab-aime-riffusion   + 기존 검증(Udio SONICS · FMC mustango/stableaudio)

구성
  train_ai   ArtifactBench 학습 생성기 전부 + Suno(v4 학습분) — 가운데 12초 반주 스템
  val_ai     홀드아웃 5종
  진짜는 기존 캐시를 그대로 붙인다(mert_song_music_v2_train · v2fma · v2musan).

    python scripts/build_music_v5_items.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "raw"
FEATS = ROOT / "data" / "external" / "feats"
HOLDOUT = {"ab-mom-yue", "ab-aime-stable-audio-v2", "ab-sonics-chirp-v3-5",
           "ab-udio-cdn-latest", "ab-aime-riffusion"}


def main() -> int:
    AB = RAW / "ab"          # 추출본은 raw/ab/ab-<생성기>/extracted 에 있다
    gens = sorted(p.name for p in AB.glob("ab-*") if (p / "extracted").is_dir())
    if not gens:
        sys.exit("ArtifactBench 추출본이 없다")
    tr, va = [], []
    for g in gens:
        files = sorted((AB / g / "extracted").glob("*.flac"))
        dst = va if g in HOLDOUT else tr
        for f in files:
            dst.append({"id": f"{g}/{f.stem}", "path": str(f), "MUSIC_FAKE": 1,
                        "domain": g, "speech": None, "level_db": None})
        print(f"  {g:34s} {len(files):5d}  {'검증(홀드아웃)' if g in HOLDOUT else '학습'}")
    print(f"학습 AI {len(tr):,} · 검증 AI {len(va):,}")
    for name, items in (("v5_train_ai", tr), ("v5_val_ai", va)):
        p = FEATS / f"items_{name}.json"
        p.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(items):,} → {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
