"""MERT(음악 전용 SSL)로 음악 축 특징을 캐시한다.

왜 음악 축만 따로 하는가 (2026-09-10)
  24번 제출해서 얻은 것이 베이스라인 대비 +0.021 이다. 축별 손실을 보면
  어디가 막혔는지 분명하다.

      축      EER      가중치   가중 손실
      파일    0.3117   0.5      0.156
      음악    0.3996   0.3      0.120   ← 무작위(0.5) 에 가깝다
      음성    0.2180   0.2      0.044

  **음악이 안 풀리면 파일도 안 풀린다.** 규정상 파일은 "음성 또는 음악 중
  하나라도 가짜" 인데, 음악을 못 잡으니 음악만 가짜인 파일에서 파일 축이
  무작위가 된다. 파일(0.3117)이 음성(0.218)보다 나쁜 것이 그 증거다.
  즉 이 축 하나가 ADS 의 80% 를 막고 있다.

  그런데 이 축에 제대로 된 시도를 한 번도 안 했다.

      DF-Arena 반주 스템   0.419    음성 안티스푸핑 모델을 음악에 씀
      DF-Arena 원본        0.411    같음
      파인튜닝 헤드         0.3996   같은 음성 특징 위에서 학습
      AI음악 AST           0.4539   알고 보니 음악/음성 구분을 하고 있었다
      자체 log-mel CNN x3  0.49~0.61  밑바닥 CNN, 게다가 깨진 라벨

  전부 음성 모델을 쓰거나 밑바닥에서 만들었다. **음악 도메인 사전학습 모델을
  쓴 적이 없다.**

MERT
  음악만으로 자기지도 학습한 SSL 이다(m-a-p/MERT-v1-95M, CC-BY-NC-4.0,
  arXiv 2306.00107). DF-Arena 가 음성에서 하는 역할을 음악에서 한다.
  주최측이 2026-09-04 에 비영리 라이선스 사용을 명시적으로 허용했다.

      입력    24 kHz (우리 오디오는 16 kHz 라 리샘플한다)
      출력    768차원 x 프레임, 은닉층 13개
      속도    5초 오디오에 14 ms — 1,200개 파일이 100초면 끝난다

  DF-Arena 처럼 층별 가중합을 쓰지 않고 **마지막 은닉층의 시간 평균**을 쓴다.
  헤드가 작아지고, 우리 표본 수(수천)에 맞는 크기다.

    python scripts/cache_mert.py --split train4
    python scripts/cache_mert.py --split val4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
GENERATED = DATA / "generated"
HF_HOME = DATA / "hf-cache"
# 95M / 330M 을 --model 로 고른다. 330M 은 표현력이 3.3배이고 30초 오디오에
# 329 ms — 1,200 파일이 6.6분이라 60분 예산 안에 넉넉히 들어간다.
REPOS = {"95m": ("m-a-p/MERT-v1-95M", 768),
         "330m": ("m-a-p/MERT-v1-330M", 1024)}
MERT_SR = 24_000
SILENCE_RMS = 1e-5
# 파일당 최대 몇 초를 볼지. MERT 는 가벼워 30초도 부담이 없고, 음악은 구조가
# 길게 나타나므로 짧은 창으로 자르면 오히려 손해다.
MAX_SEC = 30.0


def find_track(split: str, tid: str) -> Path:
    base = GENERATED / split / tid
    for ext in (".flac", ".mp3", ".wav"):
        p = base.with_suffix(ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"{base}.{{flac,mp3,wav}} 중 아무것도 없다")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="95m", choices=["95m", "330m"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    torch.backends.cudnn.enabled = False        # 이 카드에서 conv1d 를 터뜨린다
    device = args.device if torch.cuda.is_available() else "cpu"

    REPO, D_EMB = REPOS[args.model]
    suffix = "" if args.model == "95m" else f"_{args.model}"
    out_dir = DATA / "feats" / f"mert_{args.split}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "emb.npy"
    man_path = out_dir / "manifest.json"
    if emb_path.is_file() and man_path.is_file():
        print(f"이미 있다 — {emb_path}")
        return 0

    rows = list(csv.DictReader(
        (GENERATED / f"{args.split}_labels.csv").open(encoding="utf-8")))
    print(f"{args.split}: {len(rows):,} 파일", flush=True)

    t0 = time.time()
    model = AutoModel.from_pretrained(REPO, trust_remote_code=True)
    model = model.to(device).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True)
    print(f"MERT 로드 {time.time() - t0:.1f}s  device={device}", flush=True)

    emb = np.zeros((len(rows), D_EMB), dtype=np.float32)
    t1 = time.time()
    for i, r in enumerate(rows):
        try:
            a, sr = sf.read(str(find_track(args.split, r["ID"])),
                            dtype="float32", always_2d=False)
            a = np.asarray(a)
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr != MERT_SR:
                a = librosa.resample(a, orig_sr=sr, target_sr=MERT_SR)
            a = np.asarray(a, dtype=np.float32)[: int(MAX_SEC * MERT_SR)]
            if float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) < SILENCE_RMS:
                continue                        # 무음은 0 벡터로 둔다
            inp = fe(a, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                o = model(inp["input_values"].to(device))
            # 마지막 은닉층의 시간 평균. 층별 가중합은 헤드를 키우는데
            # 우리 표본 수로는 과하다.
            emb[i] = o.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
        except Exception as e:
            print(f"  건너뜀 {r['ID']}: {type(e).__name__}", flush=True)
        if (i + 1) % 200 == 0:
            el = time.time() - t1
            print(f"  {i + 1:,}/{len(rows):,}  ({el / (i + 1) * 1000:.0f} ms/개, "
                  f"남은 {(len(rows) - i - 1) * el / (i + 1) / 60:.0f}분)",
                  flush=True)

    np.save(emb_path, emb)
    man_path.write_text(json.dumps(
        [{"ID": r["ID"], "FILE_FAKE": r["FILE_FAKE"],
          "MUSIC_FAKE": r["MUSIC_FAKE"], "VOICE_FAKE": r["VOICE_FAKE"],
          "MUSIC_PRESENT": r["MUSIC_PRESENT"], "VOICE_PRESENT": r["VOICE_PRESENT"],
          "music_dataset": r.get("music_dataset", ""),
          "voice_dataset": r.get("voice_dataset", ""),
          "recipe": r.get("recipe", "")} for r in rows]), encoding="utf-8")
    z = int((np.abs(emb).sum(axis=1) == 0).sum())
    print(f"\n완료 — {emb.shape} → {emb_path}  (전부0 인 행 {z}개)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
