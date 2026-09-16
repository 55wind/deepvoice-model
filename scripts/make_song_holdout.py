"""AI **노래** 탐지가 진짜 실력인지, 생성기 계통이 겹쳐서 나온 낙관인지 가른다.

왜 (2026-09-17)
  r2 에서 AI 노래(보컬+반주)의 음악 EER 이 0.1800 으로 유독 좋았다. 그런데 r2 의
  AI 노래는 Udio(SONICS) · Suno 이고, 음악 헤드 v5 의 학습 데이터와 **계통이 겹친다.**
  평가셋 가짜 음악의 71% 가 AI 노래이므로(역산), 이 0.1800 이 낙관이면 병목의 위치가
  통째로 바뀐다.

세 묶음을 같은 경로(HTDemucs 분리 -> v5 헤드)로 통과시킨다.
  unseen  학습에 한 번도 안 나온 노래 생성기 — YuE · Suno chirp v3.5 · Udio 최신
  seen    r2 와 같은 계통 — Udio(SONICS 검증) · Suno
  real    사람 노래 — FMA-rv

r2 와 같은 전처리(RMS -23 dB, 4~60초 무작위 구간)를 쓴다. 조건이 다르면 비교가 안 된다.

    python scripts/make_song_holdout.py --tag r3 --n 150
    python scripts/cache_replica_stems.py --tag r3
    python scripts/score_replica_music.py --tag r3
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
INTERIM, RAW, FEATS = EXT / "interim", EXT / "raw", EXT / "feats"
SR = 16000
RMS = 10 ** (-23 / 20)
UNSEEN = ["ab-mom-yue", "ab-sonics-chirp-v3-5", "ab-udio-cdn-latest"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r3")
    ap.add_argument("--n", type=int, default=150, help="묶음당 개수")
    ap.add_argument("--seed", type=int, default=2026917)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    rng = np.random.default_rng(a.seed)

    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    val_suno = json.loads((FEATS / "items_v4_val_suno.json").read_text(encoding="utf-8"))

    pools = {
        "unseen": [str(p) for g in UNSEEN
                   for p in sorted((RAW / "ab" / g / "extracted").glob("*.flac"))],
        "seen": [p for p in by["sonics-fv"] if "udio" in p]
                + [i["path"] for i in val_suno if i["domain"] != "suno-inst"],
        "real": by["fma-rv"],
    }
    for k, v in pools.items():
        print(f"  {k}: {len(v):,}")
        if len(v) < a.n:
            sys.exit(f"{k} 부족 ({len(v)} < {a.n})")

    def load(path):
        p = Path(path)
        x, sr = sf.read(str(p if p.is_absolute() else INTERIM / p),
                        dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        n = int(rng.uniform(4.0, 60.0) * SR)
        if x.size > n:
            s0 = int(rng.integers(0, x.size - n))
            x = x[s0:s0 + n]
        r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
        return (x * (RMS / r)).astype(np.float32)

    out = INTERIM / "replica" / a.tag
    (out / "audio").mkdir(parents=True, exist_ok=True)
    meta, k = [], 0
    for grp in ("unseen", "seen", "real"):
        pick = [pools[grp][i] for i in rng.permutation(len(pools[grp]))[: a.n]]
        for src in pick:
            x = load(src)
            pk = float(np.max(np.abs(x))) + 1e-9
            if pk > 0.99:
                x = x * (0.99 / pk)
            fid = f"S_{k:04d}"
            sf.write(str(out / "audio" / f"{fid}.flac"), x, SR, format="FLAC")
            meta.append({"id": fid, "group": grp, "kind": "mixed", "how": "ai_song",
                         "VOICE_PRESENT": 1, "MUSIC_PRESENT": 1,
                         "VOICE_FAKE": int(grp != "real"), "MUSIC_FAKE": int(grp != "real"),
                         "FILE_FAKE": int(grp != "real"), "sec": round(x.size / SR, 1)})
            k += 1
        print(f"  {grp} {a.n}개 완료", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료 {len(meta)} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
