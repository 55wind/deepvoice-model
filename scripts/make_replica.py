"""평가셋 **복제본** — LB 로 교정해서 로컬 시험장의 신뢰도를 만든다 (측정 전용).

왜 (2026-09-16)
  26번 넘는 실패의 공통 원인은 로컬 개선이 LB 로 안 넘어간 것이다. 로컬 검증이
  평가셋과 달랐기 때문이다. 이번엔 **LB 점수를 정확히 아는 변형들을 복제본이 재현하는지**
  먼저 확인하고, 재현될 때만 그 시험장의 숫자를 믿는다.

구성 — **균형**. 평가셋 비율을 역산해서 넣지 않는다 (2026-09-16 변경)
  운영진이 리더보드 프로빙을 "권장하지 않는다"고 답했다(talkboard 417702 Q4).
  그리고 애초에 필요가 없었다. **EER 은 계급 비율과 무관하다.** 축별 50:50 이면
  모델 비교력은 역산 구성과 똑같고, 역산 의존만 사라진다.

  유형               개수(기본값)   만드는 법
  음성만  가짜       200            MLAAD ko 안 본 TTS 4종
  음성만  진짜       200            상담음성 · Zeroth · Kspon (검증 쪽)
  음악만  가짜       200            FMC mustango·stableaudio · Suno 연주곡(검증 15%)
  음악만  진짜       200            FMA 연주 · 국악 · K-pop 루프
  혼합   둘 다 가짜  100            AI 노래: Udio(SONICS 검증) · Suno 노래(검증 15%)
  혼합   음성가짜    100            TTS 말소리 + 진짜 음악 (동시/순차)
  혼합   음악가짜    100            진짜 말소리 + AI 음악 (동시/순차)
  혼합   둘 다 진짜  100            사람 노래(FMA-rv) 반 + 진짜 말소리+진짜 음악 반
  -> 음성 존재 800(가짜 400) · 음악 존재 800(가짜 400) · 파일 가짜 700

**부분 생성** (--partial, 기본 35%)
  운영진 답변 Q2·Q3: "일부 구간이라도 FAKE 면 해당 성분은 FAKE", "여러 원천 중
  일부라도 FAKE 면 FAKE". 가짜 성분의 --partial 비율은 **진짜 원천을 이어붙여**
  전체의 15~45% 만 AI 가 되게 만든다. 라벨은 그대로 1 이다.
  창 점수를 평균내는 집계는 여기서 무너진다 — 그걸 재려고 넣는다.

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
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--solo", type=int, default=200, help="단독 유형 하나당 개수")
    ap.add_argument("--mixed", type=int, default=100, help="혼합 네 조합 하나당 개수")
    ap.add_argument("--partial", type=float, default=0.35,
                    help="가짜 성분 중 진짜를 이어붙여 일부만 AI 로 만드는 비율(Q2·Q3)")
    ap.add_argument("--tel", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=2026916)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    spec = importlib.util.spec_from_file_location("tel", ROOT / "scripts" / "make_tel_testset.py")
    tel = importlib.util.module_from_spec(spec); spec.loader.exec_module(tel)
    rng = np.random.default_rng(a.seed)

    vo_f = vo_r = mo_f = mo_r = a.solo
    both_f = both_r = vm = mm = a.mixed
    n = 4 * a.solo + 4 * a.mixed
    print(f"총 {n} | 음성만 가짜 {vo_f} 진짜 {vo_r} | 음악만 가짜 {mo_f} 진짜 {mo_r} | "
          f"혼합 둘다가짜 {both_f} 음성가짜 {vm} 음악가짜 {mm} 둘다진짜 {both_r} | "
          f"부분생성 {a.partial:.0%}")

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

    def load_comp(fake, comp, lo=4.0, hi=60.0):
        """성분 하나를 만든다. 가짜면 --partial 확률로 **진짜를 이어붙여** 일부 구간만 AI.

        운영진 답변 Q2·Q3 — 일부 구간·일부 원천만 AI 여도 라벨은 1 이다.
        """
        fk, rk = f"{comp}_fake", f"{comp}_real"
        if not fake:
            return load(pick(rk), lo, hi), ""
        x = load(pick(fk), lo, hi)
        if rng.random() >= a.partial:
            return x, ""
        frac = rng.uniform(0.15, 0.45)                 # AI 구간이 전체의 15~45%
        x = x[:max(int(x.size * frac), SR)]
        need = max(int(x.size * (1 - frac) / frac), SR)
        r = load(pick(rk), lo, hi)
        if r.size < need:
            r = np.tile(r, need // r.size + 1)
        r = r[:need]
        gap = np.zeros(int(rng.uniform(0.05, 0.4) * SR), np.float32)
        parts = [x, gap, r] if rng.random() < 0.5 else [r, gap, x]
        return np.concatenate(parts)[:60 * SR], "partial"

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
            [("mixed", 1, 1)] * both_f + [("mixed", 1, 0)] * vm +
            [("mixed", 0, 1)] * mm + [("mixed", 0, 0)] * both_r)
    order = rng.permutation(len(plan))
    out = INTERIM / "replica" / a.tag
    (out / "audio").mkdir(parents=True, exist_ok=True)
    meta = []
    for k, idx in enumerate(order):
        kind, vf, mf = plan[idx]
        how = ""
        if kind == "voice_only":
            x, how = load_comp(vf, "sp")
        elif kind == "music_only":
            x, how = load_comp(mf, "mu")
        elif vf == 1 and mf == 1:
            x, how = load(pick("song_fake")), "ai_song"
        elif vf == 0 and mf == 0 and rng.random() < 0.5:
            x, how = load(pick("song_real")), "human_song"
        else:
            sp, hs = load_comp(vf, "sp", 4, 25)
            mu, hm = load_comp(mf, "mu", 4, 35)
            x, how = mix(sp, mu)
            if hs or hm:
                how += "+partial"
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
    print(f"부분생성 {sum('partial' in m['how'] for m in meta)}개")
    print(f"완료 {len(meta)}  파일가짜 {c('FILE_FAKE')}  음성존재 {c('VOICE_PRESENT')} (가짜 "
          f"{sum(m['VOICE_FAKE'] for m in meta if m['VOICE_PRESENT'])})  음악존재 {c('MUSIC_PRESENT')} (가짜 "
          f"{sum(m['MUSIC_FAKE'] for m in meta if m['MUSIC_PRESENT'])}) → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
