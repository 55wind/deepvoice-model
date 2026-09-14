"""음악 헤드가 **노래 생성기의 반주**(Suno/Udio)를 잡는지 잰다.

왜 (2026-09-13)
  음악 헤드의 가짜 쪽은 FakeMusicCaps 계열 **하나뿐**이다.

      학습 가짜   fmc-audioldm2 · fmc-musicgen · fmc-musicldm + 자체 ACE-Step
      검증 가짜   fmc-mustango · fmc-stableaudio     <- 같은 코퍼스의 다른 생성기

  전부 **텍스트→음악** 연구 모델이다. 평가셋의 AI 음악이 Suno/Udio 같은
  **노래 생성기**에서 나왔다면 계열이 달라 놓칠 수 있다. 리더보드 실측이
  0.4057(무작위 0.5 에 가깝다)인 것과 맞는 가설이다.

  SONICS 가 정확히 Suno/Udio 곡이다. 추론 경로가 demucs **반주 스템**이므로
  같은 경로로 통과시키면 평가셋 조건을 그대로 재현한다.

      가짜   sonics-fv (Suno/Udio 곡)   -> demucs 반주 -> MERT 헤드
      진짜   fma-rv (사람이 만든 곡)     -> demucs 반주 -> MERT 헤드

  fma-rv 는 음악 학습에 쓰인 fma-rm 과 다른 부분집합(보컬 있는 곡)이다.

언어
  음악·반주는 언어와 무관하다. 한국어 전용 규칙은 음성 축에만 걸린다.

    python scripts/check_music_song.py --n 200
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
MODELS = ROOT / "models"
REPO = "m-a-p/MERT-v1-95M"
MERT_SR = 24000
MAX_SEC = 30.0


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--head", default="music_pool.pt")
    ap.add_argument("--sonics", action="store_true",
                    help="MERT 헤드 대신 SONICS(SpecTTTra, Suno/Udio 로 학습)로 판정한다. "
                         "SONICS 가 여기서 잡는데 리더보드(0.4171)에서 못 잡았다면 "
                         "평가셋 AI 음악은 Suno/Udio 계열이 아니다")
    ap.add_argument("--seed", type=int, default=912)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    import torch
    import torch.nn as nn
    import torchaudio
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    torch.backends.cudnn.enabled = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    fake = [r for r in rows if r["dataset"].startswith("sonics-fv")]
    real = [r for r in rows if r["dataset"] == "fma-rv"]
    if not fake or not real:
        sys.exit(f"표본이 없다 (가짜 {len(fake)} 진짜 {len(real)})")
    rng = np.random.default_rng(a.seed)
    pick = ([fake[i] for i in rng.permutation(len(fake))[:a.n // 2]] +
            [real[i] for i in rng.permutation(len(real))[:a.n // 2]])
    y = np.array([1 if r["dataset"].startswith("sonics-fv") else 0 for r in pick])
    print(f"표본 {len(pick)}개 (AI 곡 {int(y.sum())} / 사람 곡 {int((1-y).sum())})",
          flush=True)

    dm = get_model("htdemucs").cpu().eval()
    if a.sonics:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "sub_hybrid", ROOT / "submit_hybrid" / "script.py")
        S = importlib.util.module_from_spec(spec)
        sys.modules["sub_hybrid"] = S
        spec.loader.exec_module(S)
        son = S.SonicsMusicModel(torch.device(dev))
        if son.model is None:
            sys.exit("SONICS 로드 실패")
        print("판정기 SONICS SpecTTTra-alpha-120s (제로샷)", flush=True)

        def score(x16):
            v = son.music_fake(np.asarray(x16, np.float32))
            return float("nan") if v is None else float(v)
    else:
        mert = AutoModel.from_pretrained(REPO, trust_remote_code=True).to(dev).eval()
        fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True)
        ck = torch.load(str(MODELS / a.head), map_location="cpu", weights_only=False)
        head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
                             nn.Linear(256, 2))
        head.load_state_dict(ck["state"])
        head = head.to(dev).eval()
        mu = torch.from_numpy(np.asarray(ck["mu"], np.float32)).to(dev)
        sd = torch.from_numpy(np.asarray(ck["sd"], np.float32)).to(dev)
        print(f"헤드 {a.head} (자기 검증 EER {ck.get('eer'):.4f})", flush=True)

    def mert_score(x16):
        x = librosa.resample(np.asarray(x16, np.float32), orig_sr=16000,
                             target_sr=MERT_SR)[: int(MAX_SEC * MERT_SR)]
        inp = fe(x, sampling_rate=MERT_SR, return_tensors="pt")
        with torch.inference_mode():
            z = mert(inp["input_values"].to(dev)).last_hidden_state.mean(dim=1)
            z = (z - mu) / sd
                return float(torch.softmax(head(z.float()), dim=-1)[0, 1])

    if not a.sonics:
        score = mert_score

    mix, stem = [], []
    t0 = time.time()
    for k, r in enumerate(pick):
        x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        mix.append(score(x))
        w = torch.from_numpy(x)[None].repeat(dm.audio_channels, 1)
        w = torchaudio.functional.resample(w, 16000, dm.samplerate)
        m, s = w.mean(), w.std()
        with torch.inference_mode():
            src = apply_model(dm, ((w - m) / s)[None], device=dev, shifts=0,
                              split=True, overlap=0.25, progress=False)[0]
        src = src * s + m
        inst = torch.stack([src[i] for i, n in enumerate(dm.sources)
                            if n != "vocals"]).sum(0).mean(0, keepdim=True)
        inst = torchaudio.functional.resample(inst, dm.samplerate, 16000)[0]
        stem.append(score(inst.cpu().numpy()))
        if (k + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(pick)}  {el/(k+1):.2f}s/개  "
                  f"남은 {(len(pick)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    mix, stem = np.array(mix), np.array(stem)
    print(f"\n{'경로':12s} {'EER':>8s}   {'AI곡 중앙':>10s} {'사람곡 중앙':>11s}  "
          f"{'AI곡 P>0.5':>10s}")
    for nm, v in (("원본 혼합음", mix), ("demucs 반주", stem)):
        print(f"{nm:12s} {eer(v, y):8.4f}   {np.median(v[y==1]):10.4f} "
              f"{np.median(v[y==0]):11.4f}  {(v[y==1] > 0.5).mean():10.1%}")
    print(f"\n리더보드 실측 음악 EER 0.4057 (무작위 0.5)")
    e = eer(stem, y)
    print("\n판정:", "노래 생성기 반주도 잡는다 — 음악 축의 구멍은 여기가 아니다"
          if e < 0.20 else
          "**노래 생성기 반주를 못 잡는다 — 음악 축 0.4057 의 설명이 된다**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
