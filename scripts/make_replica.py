"""평가셋 **복제본** — LB 로 교정해서 로컬 시험장의 신뢰도를 만든다 (측정 전용).

왜 (2026-09-16)
  26번 넘는 실패의 공통 원인은 로컬 개선이 LB 로 안 넘어간 것이다. 로컬 검증이
  평가셋과 달랐기 때문이다. 이번엔 **LB 점수를 정확히 아는 변형들을 복제본이 재현하는지**
  먼저 확인하고, 재현될 때만 그 시험장의 숫자를 믿는다.

구성 — 평가셋 정수 역산(HANDOFF 3-B, 15.2)에서
  1,200 파일 · 음성 존재 900(가짜 450 / 진짜 450) · 음악 존재 700(가짜 175 / 진짜 525)
  파일 가짜 500  ->  혼합 400,  음성·음악 둘 다 가짜 x = 450 + 175 - 500 = 125

  유형               개수(기본값)   만드는 법
  음성만  가짜       vo_f=225       MLAAD ko 안 본 TTS 4종
  음성만  진짜       vo_r=275       상담음성 · Zeroth · Kspon (검증 쪽)
  음악만  가짜       mo_f=25        FMC mustango·stableaudio · Suno 연주곡(검증 15%)
  음악만  진짜       mo_r=275       FMA 연주 · 국악 · K-pop 루프
  혼합   둘 다 가짜  125            AI 노래: Udio(SONICS 검증) · Suno 노래(검증 15%)
  혼합   음성가짜    v_m=100        TTS 말소리 + 진짜 음악 (동시/순차)
  혼합   음악가짜    m_m=25         진짜 말소리 + AI 음악 (동시/순차)
  혼합   둘 다 진짜  150            사람 노래(FMA-rv) 반 + 진짜 말소리+진짜 음악 반

  v_m · m_m 는 평가셋에서 모르는 값이다. --vm --mm 으로 바꿔 교정한다.
  동시 혼합은 음악을 말소리 대비 0~-20 dB, 순차는 같은 음량으로 잇는다.
  음성이 있는 파일의 --tel 비율(기본 15%)에 전화채널(make_tel_testset.telephone)을
  라벨과 무관하게 입힌다. 길이 4~60 초.

학습에는 쓰지 않는다. 모든 원본은 검증 쪽이다.

    python scripts/make_replica.py --tag r1
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--vm", type=int, default=100, help="혼합 중 음성만 가짜")
    ap.add_argument("--mm", type=int, default=25, help="혼합 중 음악만 가짜")
    ap.add_argument("--tel", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=2026916)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    spec = importlib.util.spec_from_file_location("tel", ROOT / "scripts" / "make_tel_testset.py")
    tel = importlib.util.module_from_spec(spec); spec.loader.exec_module(tel)
    rng = np.random.default_rng(a.seed)

    both_f, both_r = 125, 400 - 125 - a.vm - a.mm
    vo_f = 450 - both_f - a.vm
    mo_f = 175 - both_f - a.mm
    vo_r = 900 - 400 - vo_f
    mo_r = 700 - 400 - mo_f
    assert min(vo_f, vo_r, mo_f, mo_r, both_r) >= 0, "음수 개수 — --vm/--mm 조정"
    print(f"음성만 가짜 {vo_f} 진짜 {vo_r} | 음악만 가짜 {mo_f} 진짜 {mo_r} | "
          f"혼합 둘다가짜 {both_f} 음성가짜 {a.vm} 음악가짜 {a.mm} 둘다진짜 {both_r}")

    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    val_suno = json.loads((FEATS / "items_v4_val_suno.json").read_text(encoding="utf-8"))
    pools = {
        "sp_fake": [p for d, v in by.items() if d.startswith("mlaad-ko-") for p in v],
        "sp_real": by["aihub-counsel-voice"] + by["zeroth-korean"] + by["aihub-korean-speech"],
        "mu_fake": by["fmc-mustango"] + by["fmc-stableaudio"] + [i["path"] for i in val_suno if i["domain"] == "suno-inst"],
        "mu_real": by["fma-rm"] + by["aihub-gugak-score-audio"] + by["aihub-kpop-loop"],
        "song_fake": [p for p in by["sonics-fv"] if "udio" in p] + [i["path"] for i in val_suno if i["domain"] != "suno-inst"],
        "song_real": by["fma-rv"],
    }
    for k, v in pools.items():
        print(f"  {k}: {len(v):,}")

    def pick(key):
        return pools[key][int(rng.integers(0, len(pools[key])))]

    def load(path, lo=4.0, hi=60.0):
        p = Path(path)
        x, sr = sf.read(str(p if p.is_absolute() else INTERIM / p), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        n = int(rng.uniform(lo, hi) * SR)
        if x.size > n:
            s0 = int(rng.integers(0, x.size - n))
            x = x[s0:s0 + n]
        r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
        return (x * (RMS / r)).astype(np.float32)

    def mix(sp, mu):
        if rng.random() < 0.5:                                  # 동시: 음악을 밑에 깐다
            n = sp.size
            if mu.size < n:
                mu = np.tile(mu, n // mu.size + 1)
            return sp + mu[:n] * 10 ** (rng.uniform(-20, 0) / 20), "concurrent"
        gap = np.zeros(int(rng.uniform(0.1, 1.0) * SR), np.float32)   # 순차
        parts = [sp, gap, mu] if rng.random() < 0.5 else [mu, gap, sp]
        return np.concatenate(parts)[:60 * SR], "sequential"

    plan = ([("voice_only", 1, None)] * vo_f + [("voice_only", 0, None)] * vo_r +
            [("music_only", None, 1)] * mo_f + [("music_only", None, 0)] * mo_r +
            [("mixed", 1, 1)] * both_f + [("mixed", 1, 0)] * a.vm +
            [("mixed", 0, 1)] * a.mm + [("mixed", 0, 0)] * both_r)
    order = rng.permutation(len(plan))
    out = INTERIM / "replica" / a.tag
    (out / "audio").mkdir(parents=True, exist_ok=True)
    meta = []
    for k, idx in enumerate(order):
        kind, vf, mf = plan[idx]
        how = ""
        if kind == "voice_only":
            x = load(pick("sp_fake" if vf else "sp_real"))
        elif kind == "music_only":
            x = load(pick("mu_fake" if mf else "mu_real"))
        elif vf == 1 and mf == 1:
            x, how = load(pick("song_fake")), "ai_song"
        elif vf == 0 and mf == 0 and rng.random() < 0.5:
            x, how = load(pick("song_real")), "human_song"
        else:
            sp = load(pick("sp_fake" if vf else "sp_real"), 4, 25)
            mu = load(pick("mu_fake" if mf else "mu_real"), 4, 35)
            x, how = mix(sp, mu)
        telc = kind != "music_only" and rng.random() < a.tel
        if telc:
            x = tel.telephone(x)
        pk = float(np.max(np.abs(x))) + 1e-9
        if pk > 0.99:
            x = x * (0.99 / pk)
        fid = f"R_{k:04d}"
        sf.write(str(out / "audio" / f"{fid}.flac"), x.astype(np.float32), SR, format="FLAC")
        vp = int(kind != "music_only"); mp = int(kind != "voice_only")
        meta.append({"id": fid, "kind": kind, "how": how, "tel": bool(telc),
                     "VOICE_PRESENT": vp, "MUSIC_PRESENT": mp,
                     "VOICE_FAKE": int(vf or 0), "MUSIC_FAKE": int(mf or 0),
                     "FILE_FAKE": int(bool(vf) or bool(mf)), "sec": round(x.size / SR, 1)})
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(plan)}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    c = lambda key, v=1: sum(m[key] == v for m in meta)
    print(f"완료 {len(meta)}  파일가짜 {c('FILE_FAKE')}  음성존재 {c('VOICE_PRESENT')} (가짜 "
          f"{sum(m['VOICE_FAKE'] for m in meta if m['VOICE_PRESENT'])})  음악존재 {c('MUSIC_PRESENT')} (가짜 "
          f"{sum(m['MUSIC_FAKE'] for m in meta if m['MUSIC_PRESENT'])}) → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
