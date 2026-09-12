"""풀에서 **음악 파일만** 골라 MERT 임베딩을 캐시한다.

왜 합성셋이 아니라 풀에서 읽는가 (2026-09-12)
  지금까지는 우리가 직접 섞은 합성셋(train4/5/6…)에서 특징을 뽑았다.
  그 믹싱은 우리 레시피(SNR·전화채널·컨테이너·순차 배치)라 평가셋에 없는
  지문이 된다 — 모델이 "딥보이스인가" 대신 "우리 믹싱 코드를 통과했나" 를
  배운다. 26번 실패의 공통 원인 중 하나다.

  음악 축은 믹싱이 **필요 없다**. 규정의 음악 정의가 "보컬이 없는 반주·악기음만
  포함된 오디오" 이고, 가짜(FakeMusicCaps)도 진짜(FMA·MUSAN·국악)도 원래
  그 형태다. 양쪽 다 아무도 안 섞은 원본이므로 평가셋의 음악 전용 파일과
  정당하게 비교된다.

홀드아웃
  pool_train.csv / pool_val.csv 를 그대로 읽는다. make_holdout_split.py 가
  생성기·파일·캡션ID 겹침을 강제 검사해 통과시킨 파일이다.

      학습 생성기   fmc-audioldm2 · fmc-musicgen · fmc-musicldm · gen-acestep-music
      검증 생성기   fmc-mustango · fmc-stableaudio      <- 학습에 한 번도 안 나온다

  지금까지 검증에 "학습에서 안 본 생성기" 는 **0개**였다(HANDOFF 5.1).
  이번이 처음으로 정직한 측정이다.

    python scripts/cache_mert_pool.py --split train
    python scripts/cache_mert_pool.py --split val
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
FEATS = ROOT / "data" / "external" / "feats"
REPO = "m-a-p/MERT-v1-95M"
MERT_SR = 24000
MAX_SEC = 30.0
SILENCE_RMS = 1e-4

# 음악 역할만 쓴다. FM 이 가짜, RM 이 진짜다.
MUSIC_ROLES = {"FM": 1, "RM": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="pool")
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    torch.backends.cudnn.enabled = False        # 이 카드에서 conv1d 를 터뜨린다
    dev = a.device if torch.cuda.is_available() else "cpu"

    src = INTERIM / f"pool_{a.split}.csv"
    if not src.is_file():
        sys.exit(f"{src} 가 없다. 먼저 scripts/make_holdout_split.py --write")
    rows = [r for r in csv.DictReader(src.open(encoding="utf-8"))
            if r["role"] in MUSIC_ROLES]
    if a.limit:
        rows = rows[:a.limit]
    import collections
    print(f"{a.split}: 음악 {len(rows):,}개  "
          f"{dict(collections.Counter(r['dataset'] for r in rows).most_common(8))}",
          flush=True)

    out_dir = FEATS / f"mert_{a.tag}_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path, man_path = out_dir / "emb.npy", out_dir / "manifest.json"
    if emb_path.is_file() and man_path.is_file():
        print(f"이미 있다 — {emb_path}")
        return 0

    t0 = time.time()
    model = AutoModel.from_pretrained(REPO, trust_remote_code=True).to(dev).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True)
    print(f"MERT 로드 {time.time()-t0:.1f}s  device={dev}", flush=True)

    emb = np.zeros((len(rows), 768), dtype=np.float32)
    t1 = time.time()
    for i, r in enumerate(rows):
        try:
            x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32",
                            always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != MERT_SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=MERT_SR)
            x = np.asarray(x, dtype=np.float32)[: int(MAX_SEC * MERT_SR)]
            if float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) < SILENCE_RMS:
                continue                        # 무음은 0 벡터로 둔다
            inp = fe(x, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                o = model(inp["input_values"].to(dev))
            emb[i] = o.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
        except Exception as e:
            print(f"  건너뜀 {r['path']}: {type(e).__name__}", flush=True)
        if (i + 1) % 500 == 0:
            el = time.time() - t1
            print(f"  {i+1:,}/{len(rows):,}  {el/(i+1)*1000:.0f} ms/개, "
                  f"남은 {(len(rows)-i-1)*el/(i+1)/60:.1f}분", flush=True)

    np.save(emb_path, emb)
    man_path.write_text(json.dumps(
        [{"path": r["path"], "dataset": r["dataset"], "role": r["role"],
          "MUSIC_FAKE": MUSIC_ROLES[r["role"]]} for r in rows],
        ensure_ascii=False), encoding="utf-8")
    z = int((np.abs(emb).sum(axis=1) == 0).sum())
    print(f"\n완료 {emb.shape} → {emb_path}  (전부 0 인 행 {z}개, "
          f"{time.time()-t1:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
