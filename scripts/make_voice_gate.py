"""음성 축 관문 — 학습에 안 쓴 한국어 TTS 4종에 **평가셋 조건**을 입힌 시험셋.

왜 (2026-09-23)
  음성 검증 EER 이 0.0007 로 포화라 헤드끼리 구분이 안 된다. 그 상태로 올린 U 는
  LB 에서 −0.0116 이었다(음성 축은 음악의 2배로 움직인다). 음악의 r3(미지 생성기)가
  LB 순서를 맞혀준 것처럼, 음성에도 **안 본 생성기 + 평가셋 조건** 시험장이 필요하다.

구성 (1,200개 · 음성 존재 전부 · 가짜 600) — EER 분해능 1/600
  음성만 가짜 400 / 진짜 400 · 음악 겹침 가짜 200 / 진짜 200
조건 (평가셋 설명 그대로)
  전화채널 20% · MP3 30% · 부분생성 25%(가짜 중) · 겹침은 동시/순차 반반, 음악 0~-20dB
가짜는 **검증 TTS 4종만** — fish-s2-pro · higgs-audio-v2 · minimax-02-turbo · voxcpm2

    python scripts/make_voice_gate.py --tag v1
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys, tempfile
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
SR, RMS = 16000, 10 ** (-23 / 20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--solo", type=int, default=400, help="음성만 (가짜/진짜 각각)")
    ap.add_argument("--mixed", type=int, default=200, help="음악 겹침 (가짜/진짜 각각)")
    ap.add_argument("--tel", type=float, default=0.20)
    ap.add_argument("--mp3", type=float, default=0.30)
    ap.add_argument("--partial", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20260923)
    a = ap.parse_args()
    import librosa, soundfile as sf
    spec = importlib.util.spec_from_file_location("tel", ROOT / "scripts" / "make_tel_testset.py")
    tel = importlib.util.module_from_spec(spec); spec.loader.exec_module(tel)
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    fake = [p for d, v in by.items() if d.startswith("mlaad-ko-") for p in v]
    real = by["aihub-counsel-voice"] + by["zeroth-korean"] + by["aihub-korean-speech"]
    music = by["fma-rm"] + by["aihub-gugak-score-audio"] + by["aihub-kpop-loop"]
    print(f"가짜 TTS {len(fake):,} · 진짜 음성 {len(real):,} · 진짜 음악 {len(music):,}")
    tmp = Path(tempfile.mkdtemp())

    def load(path, lo=4.0, hi=30.0):
        x, sr = sf.read(str(INTERIM / path), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        n = int(rng.uniform(lo, hi) * SR)
        if x.size > n:
            s0 = int(rng.integers(0, x.size - n)); x = x[s0:s0 + n]
        return (x * (RMS / (float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9))).astype(np.float32)

    def pick(pool):
        return pool[int(rng.integers(0, len(pool)))]

    def speech(is_fake):
        """가짜면 --partial 확률로 진짜를 이어붙여 일부 구간만 AI (규정 Q2)."""
        if not is_fake:
            return load(pick(real)), ""
        x = load(pick(fake))
        if rng.random() >= a.partial:
            return x, ""
        f = rng.uniform(0.15, 0.45)
        x = x[:max(int(x.size * f), SR)]
        need = max(int(x.size * (1 - f) / f), SR)
        r = load(pick(real))
        if r.size < need:
            r = np.tile(r, need // r.size + 1)
        gap = np.zeros(int(rng.uniform(0.05, 0.4) * SR), np.float32)
        parts = [x, gap, r[:need]] if rng.random() < 0.5 else [r[:need], gap, x]
        return np.concatenate(parts)[:60 * SR], "partial"

    def mp3(x):
        p = tmp / "t.mp3"
        sf.write(str(p), x, SR, format="MP3", compression_level=float(rng.choice([0.0, 0.5, 0.9])))
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        y = np.asarray(y, np.float32)
        if y.ndim > 1:
            y = y.mean(1)
        return y if sr == SR else librosa.resample(y, orig_sr=sr, target_sr=SR)

    out = INTERIM / "replica" / a.tag
    (out / "audio").mkdir(parents=True, exist_ok=True)
    plan = ([(1, 0)] * a.solo + [(0, 0)] * a.solo + [(1, 1)] * a.mixed + [(0, 1)] * a.mixed)
    meta = []
    for k, i in enumerate(rng.permutation(len(plan))):
        vf, mixed = plan[i]
        x, how = speech(bool(vf))
        if mixed:
            m = load(pick(music), 4, 35)
            if rng.random() < 0.5:                                   # 동시
                if m.size < x.size:
                    m = np.tile(m, x.size // m.size + 1)
                x = x + m[:x.size] * 10 ** (rng.uniform(-20, 0) / 20)
                how = (how + "+" if how else "") + "concurrent"
            else:                                                    # 순차
                gap = np.zeros(int(rng.uniform(0.1, 1.0) * SR), np.float32)
                parts = [x, gap, m] if rng.random() < 0.5 else [m, gap, x]
                x = np.concatenate(parts)[:60 * SR]
                how = (how + "+" if how else "") + "sequential"
        t = rng.random() < a.tel
        if t:
            x = tel.telephone(x)
        c = rng.random() < a.mp3
        if c:
            x = mp3(x)
        pk = float(np.max(np.abs(x))) + 1e-9
        if pk > 0.99:
            x = x * (0.99 / pk)
        fid = f"G_{k:04d}"
        sf.write(str(out / "audio" / f"{fid}.flac"), x.astype(np.float32), SR, format="FLAC")
        meta.append({"id": fid, "how": how, "tel": bool(t), "mp3": bool(c),
                     "VOICE_PRESENT": 1, "MUSIC_PRESENT": int(mixed),
                     "VOICE_FAKE": int(vf), "MUSIC_FAKE": 0, "FILE_FAKE": int(vf),
                     "kind": "mixed" if mixed else "voice_only", "sec": round(x.size / SR, 1)})
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(plan)}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    c = lambda key: sum(m[key] for m in meta)
    print(f"완료 {len(meta)}  가짜 {c('VOICE_FAKE')}  전화 {c('tel')}  MP3 {c('mp3')}  "
          f"부분생성 {sum('partial' in m['how'] for m in meta)}  겹침 {c('MUSIC_PRESENT')} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
