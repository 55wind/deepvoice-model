"""음악 축을 **음악 도메인 모델**로 판정해 본다.

왜 (2026-09-02)
  축별 가중 손실을 보면 음악이 가장 크다.

      파일 0.3117 x0.5 = 0.1559
      음악 0.3996 x0.3 = 0.1199   ←
      음성 0.2180 x0.2 = 0.0436

  그런데 이 축은 한 번도 제대로 공격한 적이 없다.

      DF-Arena (음성 안티스푸핑)   0.411 → 0.3996
      자체 log-mel CNN 세 번        0.566 / 0.609 / 0.493   전부 더 나쁨

  **음성 모델로 음악을 판정하고 있다.** 밑바닥 CNN 이 실패한 것은 데이터가
  부족해서고, 필요한 것은 음악 도메인 사전학습이다.

  AI-Music-Detection/ai_music_detection_large_60s 는 AST(스펙트로그램
  트랜스포머) 기반이고 **AI 생성 음악 vs 사람 작곡** 으로 직접 학습됐다.
  구조도 학습 과제도 DF-Arena 와 완전히 다르다.

무엇을 재는가
  검증셋 900개의 MUSIC_FAKE 로 EER 을 낸다. 가짜 음악 82개는 AI 생성 곡
  (SONICS 44 + ACE-Step 38)이고 진짜는 FMA/MUSAN/후처리 818개다.

  DF-Arena 제로샷(로컬 0.2949)과 비교한다. 크게 낮으면 음악 축을 이 모델로
  갈아끼운다 — 총점 27% 가 걸려 있다.

    python scripts/probe_aimusic.py --model 60s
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
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
GENERATED = DATA / "generated"
MODELS = DATA / "models" / "aimusic"
SR = 16_000


def eer(scores: np.ndarray, is_fake: np.ndarray) -> float:
    o = np.argsort(-scores, kind="mergesort")
    y = is_fake[o]
    nf, nr = int(y.sum()), int((1 - y).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    frr = 1.0 - np.cumsum(y) / nf
    far = np.cumsum(1 - y) / nr
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def find_track(split: str, tid: str) -> Path:
    base = GENERATED / split / tid
    for ext in (".flac", ".mp3", ".wav"):
        p = base.with_suffix(ext)
        if p.is_file():
            return p
    raise FileNotFoundError(str(base))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="60s", choices=["60s", "10s"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from transformers import ASTForAudioClassification, ASTFeatureExtractor

    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"
    mdir = MODELS / args.model

    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    max_len = int(cfg.get("max_length", 1024))
    model = ASTForAudioClassification.from_pretrained(str(mdir)).to(device).eval()
    # 학습 노트북이 기본 AST 전처리를 썼다. max_length 만 체크포인트에 맞춘다.
    fe = ASTFeatureExtractor(max_length=max_len)
    ai_idx = int([k for k, v in cfg["id2label"].items()
                  if "ai" in v.lower()][0])
    print(f"{args.model} 로드 완료  max_length={max_len}  "
          f"ai_generated 인덱스={ai_idx}  device={device}", flush=True)

    rows = list(csv.DictReader(
        (GENERATED / f"{args.split}_labels.csv").open(encoding="utf-8")))

    # 중간 저장 + 이어받기 (2026-09-09 추가)
    #   1,200개를 20분 돌다가 CUDA 오류로 죽으면 처음부터 다시다. 이 카드는
    #   지속 부하에서 예고 없이 튄다 — 실제로 600/1,200 에서 죽었다.
    part = ROOT / "docs" / f"aimusic_{args.model}_{args.split}.partial.json"
    scores = np.zeros(len(rows))
    start = 0
    if part.is_file():
        d = json.loads(part.read_text(encoding="utf-8"))
        if d.get("ids") == [r["ID"] for r in rows]:
            done = d["score"]
            scores[:len(done)] = done
            start = len(done)
            print(f"이어받기: {start:,}/{len(rows):,} 부터", flush=True)

    t0 = time.time()
    for i, r in enumerate(rows):
        if i < start:
            continue
        a, sr = sf.read(str(find_track(args.split, r["ID"])), dtype="float32",
                        always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        inp = fe(a, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            lg = model(inp["input_values"].to(device)).logits.float()
            p = torch.softmax(lg, dim=-1)
        scores[i] = float(p[0, ai_idx])
        if (i + 1) % 100 == 0:
            part.write_text(json.dumps(
                {"ids": [x["ID"] for x in rows],
                 "score": scores[:i + 1].tolist()}), encoding="utf-8")
            print(f"  {i + 1:,}/{len(rows):,}  ({time.time() - t0:.0f}s)",
                  flush=True)

    y = np.array([int(r["MUSIC_FAKE"]) for r in rows])
    mp = np.array([int(r["MUSIC_PRESENT"]) for r in rows])
    print(f"\n음악 EER (전체 {len(y)}개, 가짜 {int(y.sum())})  "
          f"{eer(scores, y):.4f}")
    m = mp == 1
    print(f"음악이 있는 파일만 ({int(m.sum())}개)          "
          f"{eer(scores[m], y[m]):.4f}")

    ds = np.array([r["music_dataset"] or "(음악없음)" for r in rows])
    vd = np.array([r["voice_dataset"] or "-" for r in rows])
    print(f"\n{'출처':22s} {'라벨':5s} {'n':>4s}   AI음악 점수 중앙")
    key = np.where(y == 1, vd, ds)
    for d in sorted(set(key), key=lambda z: -np.median(scores[key == z])):
        sel = key == d
        lab = "가짜" if y[sel][0] == 1 else "진짜"
        print(f"{d:22s} {lab:5s} {sel.sum():4d}   {np.median(scores[sel]):.4f}")

    out = ROOT / "docs" / f"aimusic_{args.model}_{args.split}.json"
    out.write_text(json.dumps(
        {"ids": [r["ID"] for r in rows], "score": scores.tolist()},
        ensure_ascii=False), encoding="utf-8")
    print(f"\n참고: DF-Arena 제로샷 음악 EER 로컬 0.2949 / 실제 0.3996")
    print(f"→ {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
