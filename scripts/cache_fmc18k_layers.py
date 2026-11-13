"""Stream FakeMusicCaps 18K from 7z into leakage-safe MERT layer caches.

The archive expands to more than the available data-junction space, so audio
members are decoded in memory and immediately passed through the same
HTDemucs -> MERT preprocessing used by the submission path.  No extracted
audio is retained.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from py7zr.io import Py7zIO, WriterFactory

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "external" / "raw" / "fakemusiccaps" / "FakeMusicCaps_18k.7z"
FEATS = ROOT / "data" / "external" / "feats"
GENERATOR_MAP = {
    "audioldm2": ("fmc-audioldm2", "train"),
    "MusicGen_medium": ("fmc-musicgen", "train"),
    "musicldm": ("fmc-musicldm", "train"),
    "mustango": ("fmc-mustango", "val"),
    "stable_audio_open": ("fmc-stableaudio", "val"),
}
NAME_RE = re.compile(
    r"^(?P<caption>\d+)_(?P<generator>"
    r"audioldm2|MusicGen_medium|musicldm|mustango|stable_audio_open)\.wav$"
)
CAPTION_VAL_FRAC = 0.30
INPUT_SR, MERT_SR, CROP_SEC = 16000, 24000, 12.0


class CudaContextLost(RuntimeError):
    """Raised to abort the archive pass once the CUDA context is unusable."""


def split_for(caption_id: str, generator_side: str) -> str | None:
    value = int(hashlib.sha1(caption_id.encode("utf-8")).hexdigest()[:8], 16)
    caption_side = "val" if value / 0xFFFFFFFF < CAPTION_VAL_FRAC else "train"
    return generator_side if caption_side == generator_side else None


def archive_rows(z) -> dict[str, list[dict[str, object]]]:
    rows = {"train": [], "val": []}
    for info in z.list():
        name = Path(info.filename).name
        match = NAME_RE.fullmatch(name)
        if match is None:
            continue
        caption_id = match.group("caption")
        generator = match.group("generator")
        domain, generator_side = GENERATOR_MAP[generator]
        split = split_for(caption_id, generator_side)
        if split is None:
            continue
        rows[split].append({
            "id": f"{caption_id}_{generator}",
            "caption_id": caption_id,
            "archive_member": info.filename,
            "MUSIC_FAKE": 1,
            "domain": domain,
            "generator": generator,
        })
    for split in rows:
        rows[split].sort(key=lambda row: str(row["archive_member"]))
    train_ids = {str(row["caption_id"]) for row in rows["train"]}
    val_ids = {str(row["caption_id"]) for row in rows["val"]}
    if train_ids & val_ids:
        raise RuntimeError("caption id leakage between streamed caches")
    return rows


def prepare_cache(split: str, rows: list[dict[str, object]]):
    folder = FEATS / f"mlay_fmc18_{split}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    emb_path, done_path = folder / "emb.npy", folder / "done.npy"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing != rows:
            raise RuntimeError(f"cache manifest mismatch: {folder}")
        emb = np.lib.format.open_memmap(emb_path, mode="r+")
        done = np.load(done_path)
    else:
        manifest.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        emb = np.lib.format.open_memmap(
            emb_path, mode="w+", dtype=np.float16, shape=(len(rows), 13, 768)
        )
        emb[:] = 0
        done = np.zeros(len(rows), dtype=np.uint8)
        np.save(done_path, done)
    if emb.shape != (len(rows), 13, 768) or done.shape != (len(rows),):
        raise RuntimeError(f"cache shape mismatch: {folder}")
    return folder, emb, done


class MemberWriter(Py7zIO):
    def __init__(self, filename: str, callback):
        self.filename = filename
        self.callback = callback
        self.data = bytearray()
        self.processed = False

    def write(self, value: bytes | bytearray) -> int:
        self.data.extend(value)
        return len(value)

    def read(self, size: int | None = None) -> bytes:
        return b""

    def seek(self, offset: int, whence: int = 0) -> int:
        return len(self.data)

    def size(self) -> int:
        return len(self.data)

    def flush(self) -> None:
        self.close()

    def close(self) -> None:
        if not self.processed:
            self.processed = True
            self.callback(self.filename, bytes(self.data))
            self.data.clear()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not ARCHIVE.is_file():
        raise SystemExit(f"missing archive: {ARCHIVE}")
    import py7zr

    with py7zr.SevenZipFile(ARCHIVE, "r") as z:
        rows = archive_rows(z)
    caches = {split: prepare_cache(split, rows[split]) for split in rows}
    by_member = {
        str(row["archive_member"]): (split, index)
        for split, split_rows in rows.items()
        for index, row in enumerate(split_rows)
    }
    pending = sum(
        int((cache[2] == 0).sum()) for cache in caches.values()
    )
    print("stream rows", {split: len(rows[split]) for split in rows},
          "pending", pending, flush=True)
    if not pending:
        return 0

    import librosa
    import soundfile as sf
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    sys.path.insert(0, str(ROOT / "scripts"))
    from cache_music_stems import instrumental

    torch.backends.cudnn.enabled = False
    dev = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    mert = AutoModel.from_pretrained(
        str(ROOT / "submit_hybrid" / "model" / "mert"),
        trust_remote_code=True,
        local_files_only=True,
    ).to(dev).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(
        str(ROOT / "submit_hybrid" / "model" / "mert"),
        trust_remote_code=True,
        local_files_only=True,
    )
    # Keep HTDemucs weights on the CPU exactly as cache_music_stems.py does.
    # apply_model still runs its chunks on ``dev``; holding a second full model
    # resident in VRAM alongside MERT is what pushed this 10GB card to the
    # illegal-memory-access failure that voided a whole archive pass.
    demucs = get_model("htdemucs").cpu().eval()
    count, t0 = 0, time.time()

    def process(filename: str, payload: bytes) -> None:
        nonlocal count
        target = by_member.get(filename)
        if target is None:
            return
        split, index = target
        folder, emb, done = caches[split]
        if done[index]:
            return
        try:
            x, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != INPUT_SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=INPUT_SR)
            n = int(CROP_SEC * INPUT_SR)
            if x.size > n:
                start = (x.size - n) // 2
                x = x[start:start + n]
            stem = instrumental(x.astype(np.float32), demucs, torch,
                                torchaudio, apply_model, dev)
            y = librosa.resample(stem, orig_sr=INPUT_SR, target_sr=MERT_SR)
            inp = fe(y, sampling_rate=MERT_SR, return_tensors="pt")
            with torch.inference_mode():
                hidden = mert(
                    inp["input_values"].to(dev), output_hidden_states=True
                ).hidden_states
                emb[index] = torch.stack(
                    [layer.mean(1)[0] for layer in hidden]
                ).float().cpu().numpy().astype(np.float16)
            done[index] = 1
            count += 1
            if count % 25 == 0:
                emb.flush()
                np.save(folder / "done.npy", done)
                print(f"{count}/{pending} {(time.time()-t0)/count:.2f}s/item",
                      flush=True)
        except Exception as exc:
            print(f"skip {filename}: {type(exc).__name__}: {exc}", flush=True)
            # A CUDA context failure poisons every later CUDA call, so the
            # remaining members would all "skip" and the pass would end having
            # cached nothing.  Persist what succeeded and stop immediately;
            # done.npy makes the next launch resume from here.
            if isinstance(exc, RuntimeError) and "CUDA" in str(exc):
                for cache_folder, cache_emb, cache_done in caches.values():
                    cache_emb.flush()
                    np.save(cache_folder / "done.npy", cache_done)
                raise CudaContextLost(filename) from exc

    class Factory(WriterFactory):
        def create(self, filename: str) -> Py7zIO:
            return MemberWriter(filename, process)

    aborted = False
    try:
        with py7zr.SevenZipFile(ARCHIVE, "r") as z:
            z.extractall(factory=Factory())
    except CudaContextLost as exc:
        aborted = True
        print(f"aborted after CUDA context loss at {exc}", flush=True)
    for folder, emb, done in caches.values():
        emb.flush()
        np.save(folder / "done.npy", done)
    left = sum(int((cache[2] == 0).sum()) for cache in caches.values())
    if left == 0 and not aborted:
        print("complete", flush=True)
        return 0
    print(f"remaining {left}", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
