"""목록(JSON)의 음악 항목을 **제출 경로 그대로** 임베딩한다 — 말소리 겹침 선택 가능.

경로 (KK안 음악 경로와 동일)
  [선택] 말소리 겹침 -> 16 kHz mono -> 가운데 12초 -> demucs 반주 스템 -> MERT-95M 마지막 층 평균

  scripts/cache_music_stems.py 와 같은 전처리(instrumental())를 쓰므로 기존 v2 캐시
  (mert_song_music_v2_*) 와 섞어 학습할 수 있다.

말소리 겹침 (2026-09-15, 사용자 승인)
  배경음악 시험에서 -20dB 로 깔리면 AI 적발이 54% -> 34% 로 떨어졌다. 평가셋 혼합 정의는
  "음성과 음악이 동시에". AI 음악과 진짜 음악 **양쪽에 똑같은 분포로** 한국어 진짜
  말소리를 겹친다 — "말소리 있음" 이 라벨 단서가 되지 않게.
  항목에 {"speech": 경로, "level_db": -10} 이 있으면 말소리(-23 dBFS) 위에 음악을
  그 음량으로 깐다. 재현을 위해 목록 파일(경로·음량·seed)을 2차 평가 자료로 제출한다.

목록 형식 (JSON 배열)
  {"id": "...", "path": "interim 상대경로 또는 절대경로", "MUSIC_FAKE": 0|1,
   "domain": "...", "speech": null | "...", "level_db": null | -10}

    python scripts/cache_music_items.py --items data/external/feats/items_v4_train.json --tag v4_train --max-items 400
"""
from __future__ import annotations

import argparse
import importlib.util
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
SR, MERT_SR, CROP = 16000, 24000, 12.0
SPEECH_RMS = 10 ** (-23 / 20)
REPO = str(ROOT / "submit_hybrid" / "model" / "mert")


def resolve(p):
    q = Path(p)
    return q if q.is_absolute() else INTERIM / p


def load16(path):
    import librosa
    import soundfile as sf
    x, sr = sf.read(str(resolve(path)), dtype="float32", always_2d=False)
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
    ap.add_argument("--items", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--layers", action="store_true",
                    help="MERT 13개 층 평균을 전부 저장한다(mlay_<tag>, float16). 2026-09-18 층 탐침: "
                         "마지막 층 0.2550 -> 전 층 0.1800 (r2 교차검증)")
    a = ap.parse_args()

    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    out = FEATS / (f"mlay_{a.tag}" if a.layers else f"mitem_{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    man, emb_p, done_p = out / "manifest.json", out / "emb.npy", out / "done.npy"
    if man.exists():
        if json.loads(man.read_text(encoding="utf-8")) != items:
            sys.exit(f"{out} 는 다른 목록으로 만들어졌다")
        emb = np.lib.format.open_memmap(emb_p, mode="r+"); done = np.load(done_p)
    else:
        man.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        emb = np.lib.format.open_memmap(emb_p, mode="w+", dtype=np.float16 if a.layers else np.float32,
                                        shape=(len(items), 13, 768) if a.layers else (len(items), 768))
        emb[:] = 0; done = np.zeros(len(items), np.uint8); np.save(done_p, done)
    todo = np.flatnonzero(done == 0)
    print(f"{a.tag}: 전체 {len(items):,} 남은 {len(todo):,}", flush=True)
    if not len(todo):
        print("complete"); return 0
    if a.max_items:
        todo = todo[:a.max_items]

    import librosa
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    spec = importlib.util.spec_from_file_location("cms", ROOT / "scripts" / "cache_music_stems.py")
    cms = importlib.util.module_from_spec(spec); spec.loader.exec_module(cms)

    torch.backends.cudnn.enabled = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mert = AutoModel.from_pretrained(REPO, trust_remote_code=True, local_files_only=True).to(dev).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    dm = get_model("htdemucs").cpu().eval()
    t0 = time.time()
    for n, i in enumerate(todo, 1):
        it = items[int(i)]
        try:
            m = load16(it["path"])
            k = int(CROP * SR)
            if it.get("speech"):
                s = load16(it["speech"])
                if s.size < k:
                    s = np.tile(s, k // s.size + 1)
                s = s[:k] * (SPEECH_RMS / rms(s[:k]))
                if m.size < k:
                    m = np.tile(m, k // m.size + 1)
                s0 = (m.size - k) // 2
                m = m[s0:s0 + k]
                x = s + m * (SPEECH_RMS * 10 ** (float(it["level_db"]) / 20) / rms(m))
                pk = float(np.max(np.abs(x)))
                if pk > 0.99:
                    x = x * (0.99 / pk)
            else:
                x = m
                if x.size > k:
                    s0 = (x.size - k) // 2
                    x = x[s0:s0 + k]
            stem = cms.instrumental(np.asarray(x, np.float32), dm, torch, torchaudio, apply_model, dev)
            y = librosa.resample(stem, orig_sr=SR, target_sr=MERT_SR)
            inp = fe(y, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                if a.layers:
                    hs = mert(inp["input_values"].to(dev), output_hidden_states=True).hidden_states
                    emb[i] = torch.stack([h.mean(1)[0] for h in hs]).float().cpu().numpy().astype(np.float16)
                else:
                    emb[i] = mert(inp["input_values"].to(dev)).last_hidden_state.mean(1)[0].float().cpu().numpy()
        except Exception as exc:
            if "cuda" in str(exc).lower():
                emb.flush(); np.save(done_p, done)
                print(f"CUDA 오류로 중단: {it['id']} — {exc}", flush=True); return 1
            emb[i] = 0
            print(f"skip {it['id']}: {type(exc).__name__}: {exc}", flush=True)
        done[i] = 1
        if n % 50 == 0 or n == len(todo):
            emb.flush(); np.save(done_p, done)
            print(f"  {n}/{len(todo)}  {(time.time()-t0)/n:.2f}s/개", flush=True)
    emb.flush(); np.save(done_p, done)
    left = int((done == 0).sum())
    print(f"chunk done; 남은 {left}" if left else "complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
