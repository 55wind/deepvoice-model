"""평가셋이 MP3·WAV·FLAC 혼합인 것이 **진짜 음악을 가짜로 밀고 있는지** 잰다.

왜 (2026-09-17)
  r3 에서 AI 노래는 처음 보는 생성기도 0.1200 으로 잡았다. 평가셋 가짜 음악의 71% 가
  AI 노래인데 평가 음악 EER 은 0.3927 이다. 산수가 안 맞는다 -> 진짜 쪽에서 무너진다.

  우리 진짜 음악은 전부 자체 파이프라인의 16 kHz FLAC/WAV 다. 평가셋은
  **확장자가 MP3/WAV/FLAC 혼합**(COMPETITION.md 92행)이다. MP3 복원 흔적을
  생성 흔적으로 오인하면 그것만으로 EER 이 0.39 까지 갈 수 있다.

  대회 규정: "후처리만 적용된 경우는 REAL". 즉 압축된 진짜는 반드시 진짜여야 한다.

구성 — 같은 음원을 변형만 바꿔 두 벌 만든다(진짜·AI 양쪽 모두에 적용).
  orig    지금 우리 파이프라인 그대로
  mp3hi   MP3 compression_level=0.0 (가벼운 압축)
  mp3lo   MP3 compression_level=0.9 (강한 압축)

    python scripts/make_codec_testset.py --tag r4 --n 100
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
INTERIM, RAW = EXT / "interim", EXT / "raw"
SR = 16000
RMS = 10 ** (-23 / 20)
UNSEEN = ["ab-mom-yue", "ab-sonics-chirp-v3-5", "ab-udio-cdn-latest"]
VARIANTS = {"orig": None, "mp3hi": 0.0, "mp3lo": 0.9}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r4")
    ap.add_argument("--n", type=int, default=100, help="묶음당 개수")
    ap.add_argument("--seed", type=int, default=2026917)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    rng = np.random.default_rng(a.seed)

    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    pools = {
        "real_song": by["fma-rv"],
        "real_inst": by["fma-rm"] + by["aihub-gugak-score-audio"] + by["aihub-kpop-loop"],
        "ai_song": [str(p) for g in UNSEEN
                    for p in sorted((RAW / "ab" / g / "extracted").glob("*.flac"))],
    }
    for k, v in pools.items():
        print(f"  {k}: {len(v):,}")

    def load(path):
        p = Path(path)
        x, sr = sf.read(str(p if p.is_absolute() else INTERIM / p),
                        dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        n = int(rng.uniform(8.0, 40.0) * SR)
        if x.size > n:
            s0 = int(rng.integers(0, x.size - n))
            x = x[s0:s0 + n]
        r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
        x = x * (RMS / r)
        pk = float(np.max(np.abs(x))) + 1e-9
        return (x * (0.99 / pk) if pk > 0.99 else x).astype(np.float32)

    tmp = Path(tempfile.mkdtemp())

    def codec(x, level):
        """MP3 로 인코딩했다 되읽는다. 평가셋 파일이 겪은 것과 같은 경로."""
        if level is None:
            return x
        p = tmp / "t.mp3"
        sf.write(str(p), x, SR, format="MP3", compression_level=level)
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        y = np.asarray(y, np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y if sr == SR else librosa.resample(y, orig_sr=sr, target_sr=SR)

    out = INTERIM / "replica" / a.tag
    (out / "audio").mkdir(parents=True, exist_ok=True)
    meta, k = [], 0
    for grp in ("real_song", "real_inst", "ai_song"):
        pick = [pools[grp][i] for i in rng.permutation(len(pools[grp]))[: a.n]]
        for j, src in enumerate(pick):
            base = load(src)
            for vname, lvl in VARIANTS.items():
                x = codec(base, lvl)
                fid = f"C_{k:04d}"
                sf.write(str(out / "audio" / f"{fid}.flac"), x, SR, format="FLAC")
                meta.append({"id": fid, "group": grp, "variant": vname, "pair": f"{grp}_{j}",
                             "kind": "mixed" if grp != "real_inst" else "music_only",
                             "how": "ai_song" if grp == "ai_song" else "",
                             "VOICE_PRESENT": int(grp != "real_inst"), "MUSIC_PRESENT": 1,
                             "VOICE_FAKE": int(grp == "ai_song"),
                             "MUSIC_FAKE": int(grp == "ai_song"),
                             "FILE_FAKE": int(grp == "ai_song"),
                             "sec": round(x.size / SR, 1)})
                k += 1
        print(f"  {grp} {a.n}곡 x {len(VARIANTS)}변형 완료", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료 {len(meta)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
