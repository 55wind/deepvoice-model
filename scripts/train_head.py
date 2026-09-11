"""5개 출력을 내는 멀티헤드 판별기를 학습한다.

설계 근거 (docs/data_strategy.md §1, docs/baseline_analysis.md §5)
  - 총점 기여: File 45% / Music 27% / Voice 18% / CPS 10%
  - 베이스라인은 성분별로 따로 예측하고 max·곱으로 결합한다. 여기서는
    **하나의 백본 + 5개 헤드**로 묶고 결합까지 학습시킨다.
  - 3080 10GB 에서 1B 백본을 전체 파인튜닝할 수 없다. 백본을 동결하고
    특징을 캐싱한 뒤 헤드만 학습한다.

    python scripts/train_head.py --features mel --epochs 20
    python scripts/train_head.py --features mel --epochs 20 --device cuda

특징 백엔드
  mel   : log-mel. 의존성 없음, CPU 로도 빠르다. 1차 기준선용.
  w2v2  : wav2vec2-xls-r (Apache-2.0) 동결 특징. transformers 필요.

학습 데이터는 scripts/compose_dataset.py 가 만든 혼합 샘플과 라벨을 쓴다.
평가는 대회 산식 그대로 (src/deepvoice/metrics.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_EXTERNAL = ROOT / "data" / "external"
GENERATED = (_EXTERNAL / "generated") if _EXTERNAL.exists() else (ROOT / "data" / "generated")
MODELS = ROOT / "models"
CACHE = (_EXTERNAL / "features") if _EXTERNAL.exists() else (ROOT / "data" / "features")

SR = 16_000
SEG = 64_600                      # 4.04초. 베이스라인·AASIST 관례
TARGETS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]
# 손실 가중치는 총점 기여도에 맞춘다.
LOSS_W = np.array([0.45, 0.18, 0.27, 0.05, 0.05], dtype=np.float32)


def load_split(split: str) -> tuple[list[Path], np.ndarray, list[dict]]:
    csv_path = GENERATED / f"{split}_labels.csv"
    if not csv_path.is_file():
        sys.exit(f"{csv_path} 가 없다. 먼저 compose_dataset.py --split {split}")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    paths = [GENERATED / split / f"{r['ID']}.flac" for r in rows]
    y = np.array([[int(r[t]) for t in TARGETS] for r in rows], dtype=np.float32)
    return paths, y, rows


def logmel_batch(paths: list[Path], n_mels: int = 80,
                 aug_rounds: int = 0, seed: int = 0,
                 segs_per_file: int = 1) -> np.ndarray:
    """세그먼트 하나를 잘라 log-mel 로. (N, n_mels, T)

    aug_rounds > 0 이면 증강본을 그만큼 더 만들어 이어 붙인다.
    증강은 진짜·가짜에 동일하게 적용된다 (라벨을 보지 않는다).
    """
    import librosa
    import soundfile as sf

    aug = None
    if aug_rounds:
        from deepvoice.augment import augment as aug

    rng = np.random.default_rng(seed)
    out = []
    for p in paths:
        w, _ = sf.read(str(p), dtype="float32", always_2d=False)
        w = np.asarray(w)
        if w.ndim > 1:
            w = w.mean(axis=1)
        # 파일당 **항상 segs_per_file 개**를 만든다. 개수가 파일마다 다르면
        # 검증에서 파일 단위로 되돌릴 때 reshape 가 깨진다.
        if len(w) < SEG:
            w = np.tile(w, SEG // max(len(w), 1) + 1)[:SEG]
        if len(w) == SEG:
            segs = [w] * segs_per_file
        else:
            starts = np.linspace(0, len(w) - SEG, segs_per_file).astype(int)
            segs = [w[s:s + SEG] for s in starts]
        variants = list(segs)
        for _ in range(aug_rounds):
            variants.extend(aug(s, rng) for s in segs)
        for v in variants:
            m = librosa.feature.melspectrogram(y=v, sr=SR, n_fft=1024,
                                               hop_length=256, n_mels=n_mels)
            out.append(librosa.power_to_db(m, ref=np.max).astype(np.float32))
    return np.stack(out)


def cached_logmel(split: str, paths: list[Path], n_mels: int, segs: int,
                  aug_rounds: int = 0, seed: int = 0) -> np.ndarray:
    """log-mel 을 .npy 로 캐싱한다.

    추출에 20분 넘게 걸리는데, 학습이 중간에 끊기면 그걸 처음부터 다시 한다.
    실제로 한 번 끊겨서 에폭 7에서 전부 날렸다. 구성이 바뀌면(파일 수·mel·구간 수)
    캐시를 무시하고 다시 뽑는다.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"{split}_mel{n_mels}_s{segs}" + (f"_aug{aug_rounds}" if aug_rounds else "")
    f = CACHE / f"{tag}.npy"
    want = len(paths) * segs * (aug_rounds + 1)
    if f.is_file():
        a = np.load(f, mmap_mode=None)
        if len(a) == want:
            print(f"캐시 사용: {f.name}  {a.shape}", flush=True)
            return a
        print(f"캐시 크기 불일치 → 재추출 ({len(a)} != {want})", flush=True)
    a = logmel_batch(paths, n_mels, aug_rounds=aug_rounds, seed=seed,
                     segs_per_file=segs)
    np.save(f, a)
    print(f"캐시 저장: {f.name}  {a.shape}", flush=True)
    return a


class Head:
    """작은 CNN + 5개 시그모이드 출력. torch 로 구성한다."""

    @staticmethod
    def build(n_mels: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 5),
        )


def evaluate(model, X, y, device, n_segs: int = 1) -> dict:
    import torch
    from deepvoice.metrics import competition_score

    model.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(X), 64):
            xb = torch.from_numpy(X[i:i + 64]).unsqueeze(1).to(device)
            preds.append(model(xb).float().cpu().numpy())   # 로짓
    p = np.concatenate(preds)
    if n_segs > 1:
        # 추론과 동일하게 **로짓을 평균한 뒤** sigmoid 한다.
        p = p.reshape(len(y), n_segs, -1).mean(axis=1)
    p = 1.0 / (1.0 + np.exp(-p))
    r = competition_score(
        file_fake_true=y[:, 0], file_fake_pred=p[:, 0],
        voice_fake_true=y[:, 1], voice_fake_pred=p[:, 1],
        music_fake_true=y[:, 2], music_fake_pred=p[:, 2],
        voice_present_true=y[:, 3], voice_present_pred=p[:, 3],
        music_present_true=y[:, 4], music_present_pred=p[:, 4],
    )
    return r.as_dict()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-mels", type=int, default=80)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--segs", type=int, default=1,
                    help="파일당 세그먼트 수. 늘리면 학습 표본이 배로 늘고 "
                         "파일 전체를 보게 된다")
    ap.add_argument("--tag", default=None,
                    help="실험 이름. 모델을 models/head_mel_<tag>.pt 로 저장해 "
                         "덮어쓰지 않는다. 생략하면 시각으로 자동 생성")
    ap.add_argument("--aug", type=int, default=0,
                    help="학습셋 증강 배수. 1이면 원본+증강본 2배가 된다")
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device={device}  torch={torch.__version__}")

    tr_paths, tr_y, _ = load_split(args.train_split)
    va_paths, va_y, _ = load_split(args.val_split)
    print(f"train {len(tr_paths):,} / val {len(va_paths):,}")

    t0 = time.time()
    Xtr = cached_logmel(args.train_split, tr_paths, args.n_mels, args.segs,
                        aug_rounds=args.aug, seed=7)
    Xva = cached_logmel(args.val_split, va_paths, args.n_mels, args.segs)
    mult = args.segs * (args.aug + 1)
    if mult > 1:
        tr_y = np.repeat(tr_y, mult, axis=0)
    print(f"특징 추출 {time.time() - t0:.1f}s  shape {Xtr.shape}", flush=True)

    mu, sd = Xtr.mean(), Xtr.std() + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd

    model = Head.build(args.n_mels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    w = torch.from_numpy(LOSS_W).to(device)
    lossf = nn.BCEWithLogitsLoss(reduction="none")

    n_va_files, n_segs = len(va_y), args.segs
    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), args.batch):
            b = idx[i:i + args.batch]
            xb = torch.from_numpy(Xtr[b]).unsqueeze(1).to(device)
            yb = torch.from_numpy(tr_y[b]).to(device)
            opt.zero_grad()
            loss = (lossf(model(xb), yb) * w).mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        m = evaluate(model, Xva, va_y, device, n_segs=n_segs)
        flag = ""
        if m["score"] > best:
            best, best_state = m["score"], {k: v.cpu().clone()
                                            for k, v in model.state_dict().items()}
            flag = "  *"
        print(f"ep{ep:3d}  loss {tot / len(idx):.4f}  "
              f"Score {m['score']:.4f}  ADS {m['ads']:.4f}  CPS {m['cps']:.4f}"
              f"  (file {m['file_eer']:.3f} voice {m['voice_eer']:.3f} "
              f"music {m['music_eer']:.3f}){flag}", flush=True)

    MODELS.mkdir(exist_ok=True)
    # --tag 를 주면 실험별로 따로 저장한다. 안 그러면 매 실험이 head_mel.pt 를
    # 덮어써서 실제로 제출한 모델이 무엇이었는지 되짚을 수 없다(이미 한 번 겪었다).
    out = MODELS / (f"head_mel_{args.tag}.pt" if args.tag else "head_mel.pt")
    torch.save({"state_dict": best_state, "mu": float(mu), "sd": float(sd),
                "n_mels": args.n_mels, "targets": TARGETS}, out)
    print(f"\n최고 Score {best:.4f}  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
