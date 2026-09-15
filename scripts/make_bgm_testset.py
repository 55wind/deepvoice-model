"""**측정 전용** 배경음악 겹침 세트. 학습에는 쓰지 않는다.

왜 (2026-09-15)
  LL 음악 프로브로 KK안 음악 EER 이 **423/1050 = 0.4029** 로 확정됐다. X안(0.4057)
  이후 판별기를 네 번 바꿨는데(FMC 학습 MERT, SONICS 제로샷, 반주 v2 — 로컬 Udio 적발
  70%) 음악 축은 한 번도 안 움직였다. 성격이 다른 판별기가 전부 0.40 에 붙는다는 것은
  판별기가 아니라 **평가셋 음악 파일의 형태**가 우리 시험과 다르다는 뜻이다.

  대회 개요의 혼합 정의는 "음성과 음악이 **동시에** 또는 순차적으로". 순차는 KK안에서
  시험했다(음악 축은 영향 없음). 남은 것은 **말소리 밑에 작게 깔린 배경음악**이다.
  음악이 작으면 demucs 반주 스템에 말소리 잔향이 섞이고, MERT 특징추출기가 음량을
  정규화하므로 판별기가 분리 흔적만 보게 된다. PANNs 음악 존재 AUC 가 0.98 인 것
  (들리긴 한다)과도 맞는다.

구성 (검증 쪽 파일만)
  음악 4종 x N (make_seq_testset.py 와 같은 분류)
  각 파일 = 한국어 말소리(10~20초) 위에 같은 길이의 음악을 **겹쳐** 깐다.
  음악 음량 = 말소리 RMS 대비 0 / -10 / -20 dB 세 벌. 말소리는 -23 dBFS.
  비교용 음악 단독(같은 구간)도 저장한다.

    python scripts/make_bgm_testset.py --n 40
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
OUT = INTERIM / "bgmtest"
SR = 16000
SPEECH_RMS = 10 ** (-23 / 20)
LEVELS = (0, -10, -20)
MUSIC = {
    "ai_song":   (["sonics-fv"], 1),
    "ai_inst":   (["fmc-mustango", "fmc-stableaudio"], 1),
    "real_song": (["fma-rv"], 0),
    "real_inst": (["fma-rm", "aihub-gugak-score-audio"], 0),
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


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=916)
    a = ap.parse_args()

    import soundfile as sf
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    speech = ([r for d in SPEECH_REAL for r in by.get(d, []) if r["role"] == "RS"] +
              [r for d, v in by.items() if d.startswith("mlaad-ko-") for r in v])
    speech = [r for r in speech if float(r["duration_s"] or 0) >= 6.0]

    for lv in LEVELS:
        (OUT / f"db{lv}").mkdir(parents=True, exist_ok=True)
    (OUT / "solo").mkdir(parents=True, exist_ok=True)
    meta = []
    for kind, (datasets, mfake) in MUSIC.items():
        pool = [r for d in datasets for r in by.get(d, [])]
        if kind == "ai_song":
            pool = [r for r in pool if "udio" in r["path"]]
        picks = [pool[i] for i in rng.permutation(len(pool))[:a.n]]
        for j, mr in enumerate(picks):
            sr_ = speech[int(rng.integers(0, len(speech)))]
            s = load(sr_["path"])
            n = min(s.size, int(rng.uniform(10, 20) * SR))
            s = s[:n] * (SPEECH_RMS / rms(s[:n]))
            m = load(mr["path"])
            if m.size < n:
                m = np.tile(m, n // m.size + 1)
            s0 = int(rng.integers(0, m.size - n + 1))
            m = m[s0:s0 + n]
            fid = f"{kind}_{j:03d}"
            sf.write(str(OUT / "solo" / f"{fid}.flac"), m * (SPEECH_RMS / rms(m)), SR, format="FLAC")
            for lv in LEVELS:
                mix = s + m * (SPEECH_RMS * 10 ** (lv / 20) / rms(m))
                peak = np.max(np.abs(mix))
                if peak > 0.99:
                    mix = mix * (0.99 / peak)
                sf.write(str(OUT / f"db{lv}" / f"{fid}.flac"), mix.astype(np.float32), SR, format="FLAC")
            meta.append({"id": fid, "kind": kind, "MUSIC_FAKE": mfake,
                         "speech_fake": int(sr_["dataset"].startswith("mlaad-ko-")),
                         "sec": round(n / SR, 1), "music_src": mr["path"], "speech_src": sr_["path"]})
        print(f"  {kind}: {len(picks)}")
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료 {len(meta)}개 x (단독 + {len(LEVELS)}음량) → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
