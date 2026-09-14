"""저장된 반주 스템에서 MERT **모든 층**의 평균·표준편차 임베딩을 뽑는다.

왜 (2026-09-14)
  v2 음악 헤드는 MERT-95M **마지막 층 평균**만 봤고 검증 EER 0.2137 에서 멈췄다.
  사람 노래 반주를 학습에 넣자(v3) AI 노래 적발이 70% -> 47% 로 같이 떨어졌다 —
  마지막 층 평균으로는 "분리 흔적" 과 "AI 생성 흔적" 을 깨끗이 못 가른다는 뜻이다.

  SSL 모델은 층마다 담는 정보가 다르다. 마지막 층은 사전학습 목표(음악 토큰
  예측)에 맞춰져 있고, 음색·질감 같은 저수준 흔적은 중간 층에 더 남는다.
  평균만 쓰면 시간축 변동(생성 모델의 매끈함)도 버린다. 그래서

      층 L 개 x (평균 D, 표준편차 D)   를 한 번에 저장해 두고
      어느 층·어느 풀링이 나은지는 CPU 학습으로 고른다.

  스템은 scripts/save_music_stems.py 가 이미 저장했으므로 demucs 를 다시 안 돈다.

모델
  95M   submit_hybrid/model/mert             (13 층 x 768)
  330M  hf-cache MERT-v1-330M snapshot       (25 층 x 1024)

출력 data/external/feats/mstem_<short>/  emb.npy (N, L, 2D) float16 · done.npy · manifest.json

    python scripts/embed_music_stems.py --model 95m --max-items 1000
    python scripts/embed_music_stems.py --model 330m --max-items 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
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
STEMS = INTERIM / "stems12"
MODELS = {
    "95m": str(ROOT / "submit_hybrid" / "model" / "mert"),
    "330m": None,   # 아래에서 snapshot 경로를 찾는다
}
MERT_SR = 24000


def model_dir(short: str) -> str:
    if short == "95m":
        return MODELS["95m"]
    hits = glob.glob(str(ROOT / "data" / "external" / "hf-cache" / "hub" /
                         "models--m-a-p--MERT-v1-330M" / "snapshots" / "*"))
    if not hits:
        sys.exit("MERT-v1-330M snapshot 이 없다")
    return hits[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("95m", "330m"), required=True)
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args()

    man_src = STEMS / "manifest.json"
    if not man_src.is_file():
        sys.exit("먼저 scripts/save_music_stems.py")
    rows = json.loads(man_src.read_text(encoding="utf-8"))
    out = FEATS / f"mstem_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    man_path, emb_path, done_path = out / "manifest.json", out / "emb.npy", out / "done.npy"

    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

    mdir = model_dir(a.model)
    cfg = AutoConfig.from_pretrained(mdir, trust_remote_code=True, local_files_only=True)
    L, D = cfg.num_hidden_layers + 1, cfg.hidden_size

    if man_path.exists():
        if json.loads(man_path.read_text(encoding="utf-8")) != rows:
            sys.exit(f"{out} 는 다른 스템 목록으로 만들어졌다")
        emb = np.lib.format.open_memmap(emb_path, mode="r+")
        done = np.load(done_path)
    else:
        man_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16,
                                        shape=(len(rows), L, 2 * D))
        emb[:] = 0
        done = np.zeros(len(rows), np.uint8)
        np.save(done_path, done)

    todo = np.flatnonzero(done == 0)
    print(f"{a.model}: {L}층 x {D}  전체 {len(rows):,}  남은 {len(todo):,}", flush=True)
    if not len(todo):
        print("complete")
        return 0
    if a.max_items:
        todo = todo[:a.max_items]

    torch.backends.cudnn.enabled = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = AutoModel.from_pretrained(mdir, trust_remote_code=True,
                                      local_files_only=True).to(dev).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(mdir, trust_remote_code=True,
                                                  local_files_only=True)
    print(f"로드 {time.time()-t0:.1f}s  device={dev}", flush=True)

    t1 = time.time()
    for n, i in enumerate(todo, 1):
        r = rows[int(i)]
        stem = INTERIM / r["stem"]
        try:
            if not stem.is_file():
                raise FileNotFoundError(stem.name)     # .fail 로 표시된 원본
            x, sr = sf.read(str(stem), dtype="float32", always_2d=False)
            x = librosa.resample(np.asarray(x, np.float32), orig_sr=sr, target_sr=MERT_SR)
            inp = fe(x, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                hs = model(inp["input_values"].to(dev), output_hidden_states=True).hidden_states
                h = torch.stack(hs, 0)[:, 0].float()                  # (L, T, D)
                feat = torch.cat([h.mean(1), h.std(1)], -1)          # (L, 2D)
            emb[i] = feat.cpu().numpy().astype(np.float16)
        except Exception as exc:
            if "cuda" in str(exc).lower():
                emb.flush(); np.save(done_path, done)
                print(f"CUDA 오류로 중단: {r['stem']} — {exc}", flush=True)
                return 1
            emb[i] = 0                                               # 학습기가 거른다
        done[i] = 1
        if n % 100 == 0 or n == len(todo):
            emb.flush(); np.save(done_path, done)
            el = time.time() - t1
            print(f"  {n}/{len(todo)}  {el/n*1000:.0f}ms/곡", flush=True)
    emb.flush(); np.save(done_path, done)
    left = int((done == 0).sum())
    print(f"chunk done; 남은 {left}" if left else "complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
