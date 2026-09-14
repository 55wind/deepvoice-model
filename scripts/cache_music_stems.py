"""Cache MERT embeddings from the exact deployed music path.

The music score in ``submit_hybrid`` is computed from the HTDemucs
instrumental stem, not from the original mixture.  This tool deliberately
applies that same transformation to both AI songs and human music.  It is
resumable: embeddings are written to a memmap after every item.

Typical domain-generalisation split (do not mix the two commands):

  # train: Suno songs plus three independent human-music domains
  python scripts/cache_music_stems.py --split train --tag song_music \
      --datasets sonics-fv,fma-rm,aihub-kpop-loop,musan-rm --per-dataset 1500

  # evaluation: unseen Udio songs and held-out human-music domains
  python scripts/cache_music_stems.py --split val --tag song_music \
      --datasets sonics-fv,fma-rv,aihub-kpop-loop,aihub-gugak-score-audio --per-dataset 500
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
FEATS = ROOT / "data" / "external" / "feats"
REPO = "m-a-p/MERT-v1-95M"
INPUT_SR, MERT_SR, MAX_SEC = 16000, 24000, 30.0
FAKE_ROLES = {"FM", "FV"}
REAL_ROLES = {"RM", "RV"}


def parse_counts(spec: str) -> dict[str, int]:
    """'sonics-fv=800,fma-rm=400' -> {'sonics-fv': 800, 'fma-rm': 400}"""
    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, n = part.partition("=")
        out[name.strip()] = int(n) if n else 0
    return out


def pick_rows(split: str, datasets: set[str], per_dataset: int, seed: int,
              counts: dict[str, int] | None = None, exclude: set[str] | None = None):
    rows = list(csv.DictReader((INTERIM / f"pool_{split}.csv").open(encoding="utf-8")))
    if exclude:
        rows = [r for r in rows if r["path"] not in exclude]
    rows = [r for r in rows if r["dataset"] in datasets
            and r["role"] in FAKE_ROLES | REAL_ROLES]
    unknown = datasets - {r["dataset"] for r in rows}
    if unknown:
        raise SystemExit(f"{split}: no usable rows for {sorted(unknown)}")
    out, rng = [], np.random.default_rng(seed)
    for dataset in sorted(datasets):
        group = [r for r in rows if r["dataset"] == dataset]
        order = rng.permutation(len(group))
        n = (counts or {}).get(dataset, per_dataset)
        out.extend(group[i] for i in order[:n or len(group)])
    rng.shuffle(out)
    return out


def instrumental(x16, demucs, torch, torchaudio, apply_model, device):
    """Match submit_hybrid's HTDemucs preprocessing and instrumental sum."""
    wave = torch.from_numpy(x16)[None].repeat(demucs.audio_channels, 1)
    wave = torchaudio.functional.resample(wave, INPUT_SR, demucs.samplerate)
    mean, std = wave.mean(), wave.std().clamp_min(1e-8)
    with torch.inference_mode():
        sources = apply_model(demucs, ((wave - mean) / std)[None], device=device,
                              shifts=0, split=True, overlap=0.25, progress=False)[0]
    sources = sources * std + mean
    inst = torch.stack([sources[i] for i, name in enumerate(demucs.sources)
                        if name != "vocals"]).sum(0).mean(0, keepdim=True)
    return torchaudio.functional.resample(inst, demucs.samplerate, INPUT_SR)[0].cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--datasets", default="", help="comma-separated dataset names")
    ap.add_argument("--counts", default="",
                    help="데이터셋별 개수. 'sonics-fv=800,fma-rm=400'. 주면 --datasets 를 대신한다")
    ap.add_argument("--source-split", choices=("train", "val"), default=None,
                    help="행을 이 풀에서 고른다(기본은 --split 과 같다). 검증 풀에만 있는 "
                         "데이터셋(fma-rv)을 학습에 쓸 때, --exclude-tag 로 검증과 겹치지 않게 한다")
    ap.add_argument("--single-class", action="store_true",
                    help="한쪽 라벨만 담는 추가 학습 캐시를 허용한다(--extra-train-tags 용)")
    ap.add_argument("--exclude-tag", default="",
                    help="이 태그의 검증 manifest 에 있는 파일은 고르지 않는다")
    ap.add_argument("--crop-sec", type=float, default=0.0,
                    help="demucs 전에 곡 **가운데** N초만 자른다. 0=전체. "
                         "demucs 비용이 길이에 비례해서 30초 곡은 곡당 3.3초가 든다(2026-09-14 실측)")
    ap.add_argument("--max-items", type=int, default=0,
                    help="이번 실행에서 최대 N개만 처리하고 종료한다(이어받기 가능). "
                         "GPU 가 불안정해서 묶음 사이에 다른 작업이 GPU 를 잡았는지 확인하려고 쓴다")
    ap.add_argument("--per-dataset", type=int, default=0, help="0 means all")
    ap.add_argument("--tag", default="song_music")
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--retry-zero", action="store_true",
                    help="requeue previously failed zero embeddings before resuming")
    args = ap.parse_args()
    if args.per_dataset < 0:
        ap.error("--per-dataset must be non-negative")
    counts = parse_counts(args.counts) if args.counts else None
    datasets = set(counts) if counts else {x.strip() for x in args.datasets.split(",") if x.strip()}
    if not datasets:
        ap.error("--datasets is empty")

    import librosa
    import soundfile as sf
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"
    exclude = set()
    if args.exclude_tag:
        for sp in ("train", "val"):
            mp = FEATS / f"mert_{args.exclude_tag}_{sp}" / "manifest.json"
            if mp.exists():
                exclude |= {r["path"] for r in json.loads(mp.read_text(encoding="utf-8"))}
        print(f"excluding {len(exclude):,} paths already in tag {args.exclude_tag}", flush=True)
    rows = pick_rows(args.source_split or args.split, datasets, args.per_dataset,
                     args.seed, counts, exclude)
    labels = np.array([int(r["role"] in FAKE_ROLES) for r in rows])
    if len(np.unique(labels)) != 2 and not args.single_class:
        raise SystemExit("selection must contain both fake and real music")
    counts = {d: sum(r["dataset"] == d for r in rows) for d in sorted(datasets)}
    print(f"{args.split}: {len(rows):,} items, fake={labels.sum():,}; {counts}", flush=True)

    out = FEATS / f"mert_{args.tag}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    emb_path, done_path, man_path = out / "emb.npy", out / "done.npy", out / "manifest.json"
    manifest = [{"path": r["path"], "dataset": r["dataset"], "role": r["role"],
                 "MUSIC_FAKE": int(r["role"] in FAKE_ROLES)} for r in rows]
    if man_path.exists():
        old = json.loads(man_path.read_text(encoding="utf-8"))
        if old != manifest:
            raise SystemExit(f"{out} already belongs to a different selection; use another --tag")
    else:
        man_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if emb_path.exists() and done_path.exists():
        emb = np.lib.format.open_memmap(emb_path, mode="r+")
        done = np.load(done_path)
        if emb.shape != (len(rows), 768) or done.shape != (len(rows),):
            raise SystemExit(f"invalid resume cache in {out}")
    else:
        emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32,
                                        shape=(len(rows), 768))
        emb[:] = 0
        done = np.zeros(len(rows), dtype=np.uint8)
        np.save(done_path, done)

    # A CUDA-context failure poisons subsequent CUDA calls.  Older cache
    # versions marked every later item done with an all-zero embedding, which
    # can make a superficially "complete" cache unusable.  Permit exactly
    # those rows to be requeued without discarding successful work.
    if args.retry_zero:
        bad = (done == 1) & (~np.isfinite(emb).all(axis=1) |
                             (np.abs(emb).sum(axis=1) == 0))
        if bad.any():
            done[bad] = 0
            np.save(done_path, done)
            print(f"requeued {int(bad.sum()):,} failed zero embeddings", flush=True)

    remaining = np.flatnonzero(done == 0)
    if not len(remaining):
        print(f"already complete: {out}")
        return 0
    t0 = time.time()
    mert = AutoModel.from_pretrained(REPO, trust_remote_code=True).to(device).eval()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(REPO, trust_remote_code=True)
    demucs = get_model("htdemucs").cpu().eval()
    print(f"loaded models in {time.time()-t0:.1f}s; resuming {len(remaining):,} items", flush=True)
    if args.max_items > 0:
        remaining = remaining[:args.max_items]
    t1 = time.time()
    for n, i in enumerate(remaining, 1):
        row = rows[int(i)]
        try:
            x, sr = sf.read(str(INTERIM / row["path"]), dtype="float32", always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != INPUT_SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=INPUT_SR)
            if args.crop_sec > 0:
                # 앞부분은 인트로라 반주 성격이 약하다. 가운데를 쓴다.
                n = int(args.crop_sec * INPUT_SR)
                if x.size > n:
                    s0 = (x.size - n) // 2
                    x = x[s0:s0 + n]
            x = instrumental(np.asarray(x, np.float32), demucs, torch, torchaudio,
                             apply_model, device)
            x = librosa.resample(x, orig_sr=INPUT_SR, target_sr=MERT_SR)[:int(MAX_SEC * MERT_SR)]
            inp = extractor(x, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                emb[i] = mert(inp["input_values"].to(device)).last_hidden_state.mean(1)[0].float().cpu().numpy()
            done[i] = 1
            emb.flush(); np.save(done_path, done)
        except Exception as exc:
            # CUDA errors poison the context.  Do not turn every following
            # item into a completed zero vector; stop and resume after the GPU
            # is clear.  Successful rows have already been flushed.
            if "cuda" in str(exc).lower() or "cudnn" in str(exc).lower():
                emb.flush(); np.save(done_path, done)
                raise RuntimeError(
                    f"CUDA failed at {row['path']}; cache is resumable. "
                    "Retry after the GPU is free.") from exc
            # A genuinely unreadable audio file is kept as a zero vector and
            # excluded by the trainer; --retry-zero can revisit it explicitly.
            done[i] = 1
            emb[i] = 0
            emb.flush(); np.save(done_path, done)
            print(f"skip {row['path']}: {type(exc).__name__}: {exc}", flush=True)
        if n % 25 == 0 or n == len(remaining):
            elapsed = time.time() - t1
            print(f"  {n:,}/{len(remaining):,}; {elapsed/n:.2f}s/item; "
                  f"ETA {(len(remaining)-n)*elapsed/n/60:.1f} min", flush=True)
    left = int((np.load(done_path) == 0).sum())
    if left:
        print(f"chunk done: {len(remaining):,} items ({time.time()-t1:.0f}s); {left:,} left in {out}")
        return 0
    print(f"complete: {out} ({time.time()-t1:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
