"""**측정 전용** 순차 혼합 파일을 만든다. 학습에는 절대 쓰지 않는다.

왜 (2026-09-14)
  대회 개요의 오디오 유형 정의:
      "혼합: 음성과 음악이 동시에 **또는 순차적으로** 포함된 오디오"
  토크 417333 운영진 답변: "일부 구간에만 존재하더라도 PRESENT=1".

  우리 로컬 검증은 전부 **한 종류만 담긴 깨끗한 클립**이다. 그런데
      음성 헤드(II안)   로컬 0.0007 -> LB 변화 없음
      음악 헤드(JJ안)   로컬 0.2137 -> LB 변화 없음
  JJ안 음악 헤드는 반주 스템의 **가운데 12초**만 보고, 음성 헤드는 **파일 전체
  창 평균**을 본다. 말소리 뒤에 음악이 이어지는 파일이면 가운데 12초가 말소리
  구간(반주 스템은 빈 신호)일 수 있고, 음성은 음악 구간의 빈 보컬 스템에 희석된다.
  이 가설을 재려면 순차 파일이 필요하다.

구성 (검증 쪽 파일만 사용)
  음악 4종 x N:
      AI 노래      sonics-fv (Udio)
      AI 연주      fmc-mustango · fmc-stableaudio
      사람 노래    fma-rv
      사람 연주    fma-rm(검증 해시) · aihub-gugak-score-audio
  각 파일 = 한국어 말소리(진짜/가짜 반반, 5~15초) 앞 또는 뒤 + 음악(10~30초)
  구간마다 RMS 를 -23 dBFS 로 맞춘다(음량으로 구별되지 않게).
  비교용으로 **같은 음악 구간만** 담은 단독 파일도 저장한다.

라벨
  MUSIC_FAKE = 음악 구간이 AI
  VOICE_FAKE = 말소리가 가짜 OR 음악 구간의 보컬이 AI(Udio 는 보컬도 AI, 417333)
  FILE_FAKE  = 둘 중 하나라도

    python scripts/make_seq_testset.py --n 60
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
INTERIM = ROOT / "data" / "external" / "interim"
OUT = INTERIM / "seqtest"
SR = 16000
TARGET_RMS = 10 ** (-23 / 20)

MUSIC = {
    "ai_song":   (["sonics-fv"], 1, True),
    "ai_inst":   (["fmc-mustango", "fmc-stableaudio"], 1, False),
    "real_song": (["fma-rv"], 0, False),
    "real_inst": (["fma-rm", "aihub-gugak-score-audio"], 0, False),
}
SPEECH_REAL = ["aihub-counsel-voice", "zeroth-korean", "aihub-korean-speech"]


def load(path):
    import librosa
    import soundfile as sf
    x, sr = sf.read(str(INTERIM / path), dtype="float32", always_2d=False)
    x = np.asarray(x)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


def level(x):
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return x * (TARGET_RMS / r) if r > 1e-6 else x


def crop(x, lo, hi, rng):
    n = int(rng.uniform(lo, hi) * SR)
    if x.size <= n:
        return x
    s0 = int(rng.integers(0, x.size - n))
    return x[s0:s0 + n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="음악 종류당 파일 수")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    import soundfile as sf
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    real_speech = [r for d in SPEECH_REAL for r in by.get(d, []) if r["role"] == "RS"]
    fake_speech = [r for d, v in by.items() if d.startswith("mlaad-ko-") for r in v]
    print(f"말소리 진짜 {len(real_speech):,} / 가짜 {len(fake_speech):,}")

    (OUT / "seq").mkdir(parents=True, exist_ok=True)
    (OUT / "solo").mkdir(parents=True, exist_ok=True)
    meta = []
    for kind, (datasets, mfake, ai_vocal) in MUSIC.items():
        pool = [r for d in datasets for r in by.get(d, [])]
        if kind == "ai_song":
            pool = [r for r in pool if "udio" in r["path"]]
        if len(pool) < a.n:
            sys.exit(f"{kind}: 검증 파일 {len(pool)}개 < {a.n}")
        picks = [pool[i] for i in rng.permutation(len(pool))[:a.n]]
        for j, mr in enumerate(picks):
            sfake = int(rng.random() < 0.5)
            sr_ = (fake_speech if sfake else real_speech)[int(rng.integers(0, len(fake_speech if sfake else real_speech)))]
            m = level(crop(load(mr["path"]), 10, 30, rng))
            s = level(crop(load(sr_["path"]), 5, 15, rng))
            gap = np.zeros(int(0.3 * SR), np.float32)
            speech_first = bool(rng.random() < 0.5)
            seq = np.concatenate([s, gap, m] if speech_first else [m, gap, s])[:60 * SR]
            fid = f"{kind}_{j:03d}"
            sf.write(str(OUT / "seq" / f"{fid}.flac"), seq, SR, format="FLAC")
            sf.write(str(OUT / "solo" / f"{fid}.flac"), m, SR, format="FLAC")
            vfake = int(sfake or ai_vocal)
            meta.append({"id": fid, "kind": kind, "MUSIC_FAKE": mfake, "VOICE_FAKE": vfake,
                         "FILE_FAKE": int(mfake or vfake), "speech_fake": sfake,
                         "speech_first": speech_first, "music_sec": round(m.size / SR, 1),
                         "speech_sec": round(s.size / SR, 1), "music_src": mr["path"],
                         "speech_src": sr_["path"], "music_has_vocal": kind.endswith("song")})
        print(f"  {kind}: {a.n}개")
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료 {len(meta)}개 → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
