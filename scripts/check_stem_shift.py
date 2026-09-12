"""새 음악 헤드가 **분리 반주 스템**을 거쳐도 살아남는지 잰다.

왜 (2026-09-12)
  FF안(현재 최고 0.7215)은 음악 축을 demucs 반주 스템에 건다. 그런데 새 헤드
  (music_pool.pt)는 **원본 음악 파일**로 학습했다 — 풀의 FM/RM 은 원래 보컬이
  없어서 분리할 필요가 없었기 때문이다.

      학습 입력   원본 음악          -> MERT -> 헤드
      추론 입력   demucs 반주 스템   -> MERT -> 헤드     <- 분리 아티팩트가 낀다

  학습·추론 입력이 다르면 무너진다. 26번 실패 중 여러 번이 이런 분포 불일치였다.
  26,000개 전부에 demucs 를 돌리면 15시간이라, 먼저 표본으로 잰다.

무엇을 재는가
  같은 파일에 대해 (원본) 과 (demucs 반주 스템) 두 경로로 점수를 내고 비교한다.

      EER(원본)   vs   EER(스템)        얼마나 나빠지는가
      점수 상관계수                      순서가 보존되는가

  스템에서도 EER 이 유지되면 재학습이 필요 없다. 무너지면 스템으로 다시
  캐시해서 학습해야 한다(그때는 15시간을 쓸 값어치가 있다).

    python scripts/check_stem_shift.py --n 400
"""
from __future__ import annotations

import argparse
import csv
import json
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
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="가짜·진짜 각각 n/2 개")
    ap.add_argument("--head", default="music_pool.pt")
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

    rows = [r for r in csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8"))
            if r["role"] in ("FM", "RM")]
    rng = np.random.default_rng(a.seed)
    fake = [r for r in rows if r["role"] == "FM"]
    real = [r for r in rows if r["role"] == "RM"]
    pick = ([fake[i] for i in rng.permutation(len(fake))[:a.n // 2]] +
            [real[i] for i in rng.permutation(len(real))[:a.n // 2]])
    y = np.array([1 if r["role"] == "FM" else 0 for r in pick])
    print(f"표본 {len(pick)}개 (가짜 {int(y.sum())} / 진짜 {int((1-y).sum())})", flush=True)

    mert = AutoModel.from_pretrained(REPO, trust_remote_code=True).to(dev).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True)
    dm = get_model("htdemucs").cpu().eval()
    ck = torch.load(str(MODELS / a.head), map_location="cpu", weights_only=False)
    head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(256, 2))
    head.load_state_dict(ck["state"])
    head = head.to(dev).eval()
    mu = torch.from_numpy(np.asarray(ck["mu"], np.float32)).to(dev)
    sd = torch.from_numpy(np.asarray(ck["sd"], np.float32)).to(dev)
    print(f"헤드 {a.head} (검증 EER {ck.get('eer'):.4f})", flush=True)

    def score(x16):
        x = librosa.resample(np.asarray(x16, np.float32), orig_sr=16000,
                             target_sr=MERT_SR)[: int(MAX_SEC * MERT_SR)]
        inp = fe(x, sampling_rate=MERT_SR, return_tensors="pt")
        with torch.inference_mode():
            z = mert(inp["input_values"].to(dev)).last_hidden_state.mean(dim=1)
            z = (z - mu) / sd
            return float(torch.softmax(head(z.float()), dim=-1)[0, 1])

    raw, stem = [], []
    t0 = time.time()
    for k, r in enumerate(pick):
        x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        raw.append(score(x))
        # demucs 는 44.1kHz 스테레오를 기대한다. 제출 스크립트와 같은 경로로 맞춘다.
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
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(pick)}  {el/(k+1):.2f}s/개  "
                  f"남은 {(len(pick)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    raw, stem = np.array(raw), np.array(stem)
    print(f"\n{'경로':10s} {'EER':>8s}   {'가짜 중앙':>10s} {'진짜 중앙':>10s}")
    print(f"{'원본':10s} {eer(raw, y):8.4f}   {np.median(raw[y==1]):10.4f} "
          f"{np.median(raw[y==0]):10.4f}")
    print(f"{'스템':10s} {eer(stem, y):8.4f}   {np.median(stem[y==1]):10.4f} "
          f"{np.median(stem[y==0]):10.4f}")
    print(f"\n두 점수 상관계수 {np.corrcoef(raw, stem)[0,1]:.4f}")
    d = eer(stem, y) - eer(raw, y)
    print(f"스템으로 갈 때 EER 변화 {d:+.4f}")
    print("\n판정:", "스템에서도 유지된다 — 재학습 불필요"
          if d < 0.03 else "스템에서 무너진다 — 스템으로 다시 캐시해 학습해야 한다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
