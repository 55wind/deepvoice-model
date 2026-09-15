"""음악 헤드 v4 의 새 캐시 목록을 만든다.

구성
  train_suno   Suno 연주곡·한국어 노래·일반 노래 (id 해시 85%)            MUSIC_FAKE=1
  val_suno     같은 분류의 나머지 15%                                    MUSIC_FAKE=1
  train_mix    말소리 겹침본 — AI 600 / 진짜 600. **양쪽 같은 음량 분포**
               AI:   Suno(학습쪽) · SONICS Suno(v2 학습) · FMC 3종(v2 학습)
               진짜: FMA 연주 · K-pop 루프 · MUSAN 음악 · 사람 노래(FMA·MUSAN)
               말소리: pool_train 의 한국어 진짜(상담·Zeroth·Kspon)
               음량: 말소리 대비 {0, -5, -10, -15, -20} dB 균등
  val_bgm      scripts/make_bgm_testset.py 의 160곡 x (단독, 0, -10, -20 dB)

기존 캐시(같은 경로)는 학습기에서 그대로 붙인다:
  mert_song_music_v2_train · v2fma_train · v2musan_train · v2_val

    python scripts/build_music_v4_items.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
RAW, INTERIM, FEATS = EXT / "raw", EXT / "interim", EXT / "feats"
LEVELS = [0, -5, -10, -15, -20]


def h(s):
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def main() -> int:
    rng = np.random.default_rng(2026915)
    tr_suno, va_suno = [], []
    for kind in ("suno-inst", "suno-ko-song", "suno-song"):
        files = sorted((RAW / kind / "extracted").glob("*.flac"))
        if kind == "suno-song" and len(files) > 1600:
            files = [files[i] for i in sorted(rng.permutation(len(files))[:1600])]
        for f in files:
            it = {"id": f"{kind}/{f.stem}", "path": str(f), "MUSIC_FAKE": 1, "domain": kind,
                  "speech": None, "level_db": None}
            (va_suno if h(f.stem) < 0.15 else tr_suno).append(it)
        print(f"  {kind}: {len(files)}")

    def v2(tag, split):
        return json.loads((FEATS / f"mert_{tag}_{split}" / "manifest.json").read_text(encoding="utf-8"))
    v2tr = v2("song_music_v2", "train") + v2("song_music_v2fma", "train") + v2("song_music_v2musan", "train")
    ai_pool = [{"path": str(Path(i["path"])), "domain": i["domain"]} for i in tr_suno]
    ai_pool += [{"path": r["path"], "domain": "fmc" if r["dataset"].startswith("fmc-") else r["dataset"]}
                for r in v2tr if r["MUSIC_FAKE"] == 1]
    real_pool = [{"path": r["path"], "domain": r["dataset"]} for r in v2tr if r["MUSIC_FAKE"] == 0]

    speech = [r["path"] for r in csv.DictReader((INTERIM / "pool_train.csv").open(encoding="utf-8"))
              if r["role"] == "RS" and r["dataset"] in ("aihub-counsel-voice", "zeroth-korean", "aihub-korean-speech")
              and float(r["duration_s"] or 0) >= 8.0]
    print(f"  겹침용 한국어 진짜 말소리(학습쪽) {len(speech):,}")

    mix = []
    for label, pool in ((1, ai_pool), (0, real_pool)):
        picks = [pool[i] for i in rng.permutation(len(pool))[:600]]
        for j, p in enumerate(picks):
            mix.append({"id": f"mix{label}_{j:04d}", "path": p["path"], "MUSIC_FAKE": label,
                        "domain": f"mix:{p['domain']}", "speech": speech[int(rng.integers(0, len(speech)))],
                        "level_db": LEVELS[j % len(LEVELS)]})

    bgm_meta = json.loads((INTERIM / "bgmtest" / "meta.json").read_text(encoding="utf-8"))
    val_bgm = [{"id": f"{lv}/{m['id']}", "path": str(INTERIM / "bgmtest" / lv / f"{m['id']}.flac"),
                "MUSIC_FAKE": m["MUSIC_FAKE"], "domain": f"bgm:{lv}:{m['kind']}", "speech": None, "level_db": None}
               for lv in ("solo", "db0", "db-10", "db-20") for m in bgm_meta]

    for name, items in (("train_suno", tr_suno), ("val_suno", va_suno), ("train_mix", mix), ("val_bgm", val_bgm)):
        p = FEATS / f"items_v4_{name}.json"
        p.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(items):,}  가짜 {sum(i['MUSIC_FAKE'] for i in items):,} → {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
