"""wav2vec2 동결 특징 + 멀티헤드 학습.

왜 백본을 바꾸나
  log-mel + 작은 CNN(38만 파라미터)으로 로컬 홀드아웃 ADS 0.8554 까지 왔다.
  남은 EER(file .147 / voice .065 / music .194)의 상당 부분은 표현력 한계로 보인다.
  wav2vec2 는 대량 음성으로 자기지도 학습된 표현이라 합성 아티팩트를
  log-mel 보다 잘 드러낼 가능성이 크다.

왜 동결인가
  RTX 3080 은 10GB 다. xls-r-300m 전체 파인튜닝은 Adam 상태까지 5GB 를 넘고
  활성값을 더하면 빠듯하다. **백본을 동결하고 특징을 캐싱**하면 헤드 학습은
  수백 MB 로 끝나고, 실험 회전이 빨라진다. 나중에 여유가 생기면 LoRA 로 올린다.

    python scripts/train_w2v2.py --epochs 20
    python scripts/train_w2v2.py --extract-only      # 특징만 캐싱

라이선스: facebook/wav2vec2-xls-r-300m 은 Apache-2.0. DF-Arena 1B(비상업)와 달리
이 대회 규정과 충돌하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HOME", "E:/dacon236749_data/hf-cache")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_EXTERNAL = ROOT / "data" / "external"
GENERATED = (_EXTERNAL / "generated") if _EXTERNAL.exists() else (ROOT / "data" / "generated")
CACHE = (_EXTERNAL / "features") if _EXTERNAL.exists() else (ROOT / "data" / "features")
MODELS = ROOT / "models"

SR = 16_000
SEG = 64_600
BACKBONE = "facebook/wav2vec2-xls-r-300m"
TARGETS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]
LOSS_W = np.array([0.45, 0.18, 0.27, 0.05, 0.05], dtype=np.float32)


def load_split(split: str):
    p = GENERATED / f"{split}_labels.csv"
    if not p.is_file():
        sys.exit(f"{p} 가 없다. compose_dataset.py --split {split} 먼저")
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    paths = [GENERATED / split / f"{r['ID']}.flac" for r in rows]
    y = np.array([[int(r[t]) for t in TARGETS] for r in rows], dtype=np.float32)
    return paths, y


def segments(w: np.ndarray, n_segs: int) -> list[np.ndarray]:
    """파일당 항상 n_segs 개. 개수가 달라지면 파일 단위 복원이 깨진다."""
    if len(w) < SEG:
        w = np.tile(w, SEG // max(len(w), 1) + 1)[:SEG]
    if len(w) == SEG:
        return [w] * n_segs
    st = np.linspace(0, len(w) - SEG, n_segs).astype(int)
    return [w[s:s + SEG] for s in st]


def extract_features(paths, n_segs: int, batch: int, device: str) -> np.ndarray:
    """동결 wav2vec2 의 은닉상태를 시간평균해 (N*n_segs, D) 로 캐싱."""
    import soundfile as sf
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(BACKBONE).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    dim = model.config.hidden_size
    print(f"백본 {BACKBONE} (hidden {dim}) 로드", flush=True)

    out = np.zeros((len(paths) * n_segs, dim), dtype=np.float32)
    buf, idx, t0 = [], 0, time.time()

    def flush():
        nonlocal buf, idx
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).to(device)
        with torch.inference_mode():
            h = model(x).last_hidden_state.mean(dim=1)     # 시간축 평균
        out[idx:idx + len(buf)] = h.float().cpu().numpy()
        idx += len(buf)
        buf = []

    for i, p in enumerate(paths, 1):
        w, _ = sf.read(str(p), dtype="float32", always_2d=False)
        w = np.asarray(w)
        if w.ndim > 1:
            w = w.mean(axis=1)
        for s in segments(w, n_segs):
            s = (s - s.mean()) / (s.std() + 1e-7)          # wav2vec2 관례
            buf.append(s.astype(np.float32))
            if len(buf) >= batch:
                flush()
        if i % 200 == 0:
            print(f"  {i}/{len(paths)}  ({(time.time() - t0) / i:.2f}s/파일)", flush=True)
    flush()
    del model
    if device == "cuda":
        import torch as _t
        _t.cuda.empty_cache()
    return out


def cached(split: str, paths, n_segs: int, batch: int, device: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{split}_xlsr300m_s{n_segs}.npy"
    if f.is_file():
        a = np.load(f)
        if len(a) == len(paths) * n_segs:
            print(f"캐시 사용: {f.name}  {a.shape}")
            return a
        print(f"캐시 크기 불일치 → 재추출 ({len(a)} != {len(paths) * n_segs})")
    a = extract_features(paths, n_segs, batch, device)
    np.save(f, a)
    print(f"캐시 저장: {f.name}  {a.shape}")
    return a


def build_head(dim: int, hidden: int = 512):
    import torch.nn as nn
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(hidden // 2, 5),
    )


def evaluate(model, X, y, device, n_segs):
    import torch
    from deepvoice.metrics import competition_score
    model.eval()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512]).to(device)
            outs.append(model(xb).float().cpu().numpy())
    p = np.concatenate(outs)
    if n_segs > 1:
        p = p.reshape(len(y), n_segs, -1).mean(axis=1)      # 로짓 평균
    p = 1.0 / (1.0 + np.exp(-p))
    return competition_score(
        file_fake_true=y[:, 0], file_fake_pred=p[:, 0],
        voice_fake_true=y[:, 1], voice_fake_pred=p[:, 1],
        music_fake_true=y[:, 2], music_fake_pred=p[:, 2],
        voice_present_true=y[:, 3], voice_present_pred=p[:, 3],
        music_present_true=y[:, 4], music_present_pred=p[:, 4],
    ).as_dict()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--segs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--extract-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--extract-only", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device={device}")

    tr_p, tr_y = load_split(args.train_split)
    va_p, va_y = load_split(args.val_split)
    print(f"train {len(tr_p):,} / val {len(va_p):,}  segs={args.segs}")

    Xtr = cached(args.train_split, tr_p, args.segs, args.extract_batch, device)
    Xva = cached(args.val_split, va_p, args.segs, args.extract_batch, device)
    if args.extract_only:
        return 0

    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    ytr = np.repeat(tr_y, args.segs, axis=0)

    model = build_head(Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    w = torch.from_numpy(LOSS_W).to(device)
    lossf = nn.BCEWithLogitsLoss(reduction="none")

    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), args.batch):
            b = idx[i:i + args.batch]
            xb = torch.from_numpy(Xtr[b]).to(device)
            yb = torch.from_numpy(ytr[b]).to(device)
            opt.zero_grad()
            loss = (lossf(model(xb), yb) * w).mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        m = evaluate(model, Xva, va_y, device, args.segs)
        flag = ""
        if m["score"] > best:
            best = m["score"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            flag = "  *"
        print(f"ep{ep:3d}  loss {tot / len(idx):.4f}  Score {m['score']:.4f}  "
              f"ADS {m['ads']:.4f}  CPS {m['cps']:.4f}  (file {m['file_eer']:.3f} "
              f"voice {m['voice_eer']:.3f} music {m['music_eer']:.3f}){flag}", flush=True)

    MODELS.mkdir(exist_ok=True)
    out = MODELS / "head_w2v2.pt"
    torch.save({"state_dict": best_state, "mu": mu, "sd": sd,
                "backbone": BACKBONE, "dim": int(Xtr.shape[1]),
                "segs": args.segs, "targets": TARGETS}, out)
    print(f"\n최고 Score {best:.4f}  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
