"""AntiDeepfake(MMS-300M) **백본 미세조정** — 음성 축.

왜 (2026-09-23)
  음성 헤드는 얼린 DF-Arena·AntiDeepfake 특징 위에 작은 MLP 만 학습했다. 가짜 생성기를
  8종 → 195종으로 늘려도(v1 0.0633 → 0.0650) 한국어 판단이 거의 안 바뀌었다 — 특징이
  그대로면 천장이 거기다. MERT 미세조정은 데이터 9,015개에서 실패했지만, 음성은 지금
  **103,107개**(한국어 원본·증강 + 다국어 가짜 원본·증강, 가짜 52,731 / 진짜 50,376)다.

음악 미세조정에서 밟은 함정을 처음부터 반영한다
  - **입력**: 추론(AntiDeepfakeModel·VoicePoolHead)은 `librosa.load(sr=16000, mono)` 원본
    파형의 4.04초 창을 **정규화 없이** ssl 에 넣는다. 학습도 똑같이 한다.
  - **헤드**: 무작위 초기화 대신 AntiDeepfake 자기 헤드에서 시작(ANTIDF_SIGN=-1 이라
    행을 뒤집어 인덱스 1 = 가짜). 시작점이 정확히 지금의 제로샷이다.
  - **워밍업**: 1에폭은 백본을 얼리고 헤드만. CNN 프런트엔드는 끝까지 얼린다.
  - **학습률**: 백본 5e-6, 헤드 1e-4. fp16 + 그래디언트 체크포인팅.
  - **선택**: 검증 EER 이 포화라 쓰지 않는다. 마지막 에폭을 쓰고 판정은 v1 관문으로 한다.

    python scripts/finetune_antidf.py --epochs 3 --batch 8
    python scripts/finetune_antidf.py --max-steps 200     # 속도·메모리 실측
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "external" / "feats"
INTERIM = ROOT / "data" / "external" / "interim"
ADIR = ROOT / "submit_hybrid" / "model" / "antideepfake"
SR, SEG = 16000, 64_600                     # 제출 스크립트의 AUDIO_SAMPLE_RATE, SEGMENT_SAMPLES
TAGS = ["voice", "koreal", "vaug", "vaug2", "vml", "vmlaug"]


class Windows:
    """파일마다 무작위 4.04초 창 하나. 제출 스크립트의 get_segment_starts/extract_segment 와 같다."""

    def __init__(self, rows, seed):
        self.rows, self.seed, self.epoch = rows, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # 필요한 4초만 읽는다. 증강본은 최대 60초라 전체를 디코딩하면 읽기가 병목이 된다
        # (전체 읽기 0.40s/스텝 → 2026-09-23 실측). 구간을 원래 표본율로 읽은 뒤 16kHz 로 바꾼다.
        import librosa
        import soundfile as sf
        path, y = self.rows[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        try:
            info = sf.info(path); sr, n = info.samplerate, info.frames
            need = int(np.ceil(SEG * sr / SR)) + 8
            s0 = int(rng.integers(0, n - need + 1)) if n > need else 0
            a, _ = sf.read(path, start=s0, frames=min(need, n), dtype="float32", always_2d=True)
            a = a.mean(axis=1)
            if sr != SR:
                a = librosa.resample(a, orig_sr=sr, target_sr=SR)
        except Exception:
            a = np.zeros(SEG, np.float32)
        if a.size < SEG:
            a = np.tile(a, SEG // max(a.size, 1) + 1)[:SEG] if a.size else np.zeros(SEG, np.float32)
        return a[:SEG].astype(np.float32), y


def rows_from(tags):
    out = []
    for t in tags:
        for r in json.loads((FEATS / f"{t}_train" / "manifest.json").read_text(encoding="utf-8")):
            p = Path(r["path"])
            out.append((str(p if p.is_absolute() else INTERIM / p), int(r["VOICE_FAKE"])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--lr-backbone", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="속도 실측용. 0=전체")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ad_ft")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import Wav2Vec2Model

    torch.manual_seed(a.seed)
    torch.backends.cudnn.enabled = False                  # 이 카드에서 conv1d 가 터진다(기존 캐시 스크립트와 같다)
    dev = torch.device("cuda")
    rows = rows_from(TAGS)
    y_all = np.array([y for _, y in rows])
    print(f"학습 {len(rows):,}개  가짜 {y_all.mean():.1%}", flush=True)

    ssl = Wav2Vec2Model.from_pretrained(str(ADIR), local_files_only=True).to(dev)
    ssl.freeze_feature_encoder()
    ssl.gradient_checkpointing_enable()
    hd = torch.load(str(ADIR / "head.pt"), map_location="cpu", weights_only=False)
    head = nn.Linear(int(hd["hidden"]), 2)
    with torch.no_grad():                                   # ANTIDF_SIGN=-1: 인덱스0 이 가짜 → 뒤집는다
        head.weight.copy_(torch.as_tensor(hd["weight"]).flip(0))
        head.bias.copy_(torch.as_tensor(hd["bias"]).flip(0))
    head = head.to(dev)

    ck = ROOT / "models" / f"{a.out}.pt"
    start = 0
    if ck.exists() and not a.max_steps:
        st = torch.load(ck, map_location="cpu", weights_only=False)
        ssl.load_state_dict(st["ssl"]); head.load_state_dict(st["head"]); start = st["epoch"]
        print(f"이어서: epoch {start} 부터", flush=True)

    enc = [p for n, p in ssl.named_parameters() if not n.startswith("feature_extractor")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr_backbone},
                             {"params": head.parameters(), "lr": a.lr_head}], weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    lf = nn.CrossEntropyLoss(weight=torch.tensor([1 / (1 - y_all.mean()), 1 / y_all.mean()],
                                                 dtype=torch.float32, device=dev) / 2)
    ds = Windows(rows, a.seed)
    for ep in range(start + 1, a.epochs + 1):
        frozen = ep <= a.warmup
        for p in enc:
            p.requires_grad_(not frozen)
        ssl.train(not frozen); head.train()
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        persistent_workers=False, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed * 100 + ep))
        t0, run, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(dl, 1):
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                h = ssl(x).last_hidden_state.mean(1)
                loss = lf(head(h.float()), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += float(loss); n += 1
            if step % 200 == 0:
                el = time.time() - t0; tot = len(dl) if not a.max_steps else a.max_steps
                print(f"  ep{ep} {step:,}/{tot:,}  loss {run/n:.4f}  {el/step:.2f}s/스텝  "
                      f"남은 {el/step*(tot-step)/60:.0f}분  GPU {torch.cuda.max_memory_allocated()/2**30:.1f}GB  "
                      f"{'헤드만' if frozen else '백본포함'}", flush=True)
                run = n = 0
            if a.max_steps and step >= a.max_steps:
                print(f"실측 끝: {(time.time()-t0)/step:.2f}s/스텝 · 에폭당 {len(dl)*(time.time()-t0)/step/60:.0f}분", flush=True)
                return 0
        torch.save({"ssl": ssl.state_dict(), "head": head.state_dict(), "epoch": ep}, ck)
        print(f"epoch {ep} 저장 ({(time.time()-t0)/60:.0f}분)", flush=True)
    print("끝")
    return 0


if __name__ == "__main__":
    sys.exit(main())
