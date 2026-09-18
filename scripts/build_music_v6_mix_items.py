"""음악 헤드 v6 — **ArtifactBench 21종을 말소리 밑에 깔아** 학습 항목을 만든다.

왜 (2026-09-17)
  r2 실측: 가짜 음악 유형별 EER
      AI 노래            0.1800
      AI 연주곡 단독      0.3050
      AI 음악 + 진짜 말   0.4300   점수 중앙값 0.0019  <- 확신하고 틀린다

  원인을 찾았다. 겹침 학습(mitem_v4_train_mix, 1,200개)은 있는데 그 가짜가 전부
  **옛 생성기**(sonics-fv · suno · fmc)다. v5 로 새로 넣은 ArtifactBench 21종
  2,898개는 **깨끗하고 큰 원본으로만** 학습됐다. 말소리 밑에 깔린 걸 본 적이 없다.

  추론은 HTDemucs 로 분리한 반주 스템을 본다. cache_music_items.py 는 speech/level_db
  가 있으면 말소리를 섞고 분리까지 해서 캐싱한다 — 학습과 추론 조건이 같아진다.

  진짜도 같은 수로 섞는다. 안 그러면 "겹침 = 가짜" 라는 지름길을 판다.

    python scripts/build_music_v6_mix_items.py --ai 1500 --real 1200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
FEATS, INTERIM = EXT / "feats", EXT / "interim"
LEVELS = [0, -5, -10, -15, -20]
HOLDOUT = {"ab-mom-yue", "ab-aime-stable-audio-v2", "ab-sonics-chirp-v3-5",
           "ab-udio-cdn-latest", "ab-aime-riffusion"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", type=int, default=1500)
    ap.add_argument("--real", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20260917)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    ai = [i for i in json.loads((FEATS / "items_v5_train_ai.json").read_text(encoding="utf-8"))
          if i["domain"] not in HOLDOUT]
    print(f"ArtifactBench 학습 생성기 {len(ai):,}곡 ({len({i['domain'] for i in ai})}종)")

    def v2(tag):
        return json.loads((FEATS / f"mert_{tag}_train" / "manifest.json").read_text(encoding="utf-8"))
    v2tr = v2("song_music_v2") + v2("song_music_v2fma") + v2("song_music_v2musan")
    real = [{"path": r["path"], "domain": r["dataset"]} for r in v2tr if int(r["MUSIC_FAKE"]) == 0]
    print(f"진짜 음악 {len(real):,}곡")

    speech = [r["path"] for r in csv.DictReader((INTERIM / "pool_train.csv").open(encoding="utf-8"))
              if r["role"] == "RS"
              and r["dataset"] in ("aihub-counsel-voice", "zeroth-korean", "aihub-korean-speech")
              and float(r["duration_s"] or 0) >= 8.0]
    print(f"겹침용 한국어 진짜 말소리 {len(speech):,}")
    if not speech:
        sys.exit("말소리 풀이 비었다")

    out = []
    for label, pool, n in ((1, ai, a.ai), (0, real, a.real)):
        idx = rng.permutation(len(pool))
        picks = [pool[idx[k % len(pool)]] for k in range(n)]      # 부족하면 순환
        for j, p in enumerate(picks):
            out.append({"id": f"v6mix{label}_{j:05d}", "path": str(p["path"]),
                        "MUSIC_FAKE": label, "domain": f"v6mix:{p['domain']}",
                        "speech": speech[int(rng.integers(0, len(speech)))],
                        "level_db": LEVELS[j % len(LEVELS)]})
    p = FEATS / "items_v6_mix.json"
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    c = Counter((i["MUSIC_FAKE"], i["level_db"]) for i in out)
    print(f"완료 {len(out):,} -> {p.name}")
    for k in sorted(c): print(f"  가짜={k[0]} {k[1]:>4} dB : {c[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
