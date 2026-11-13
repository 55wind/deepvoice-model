"""Build a leakage-safe cache manifest from the FakeMusicCaps 18K subset.

The five generators reuse the same MusicCaps captions.  Split by canonical
caption id first, then keep only the generator-side/caption-side combinations
assigned to the same split:

    train generators: audioldm2, MusicGen_medium, musicldm
    validation generators: mustango, stable_audio_open

The discarded cross-combinations are intentional; retaining them would put
the same caption in both training and validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "data" / "external" / "raw" / "fakemusiccaps" / "FakeMusicCaps_18k"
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


def caption_side(caption_id: str) -> str:
    value = int(hashlib.sha1(caption_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if value / 0xFFFFFFFF < CAPTION_VAL_FRAC else "train"


def build() -> tuple[dict[str, list[dict[str, object]]], int]:
    if not ARCHIVE_DIR.is_dir():
        raise SystemExit(f"missing extracted archive: {ARCHIVE_DIR}")
    rows: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    excluded = 0
    for path in sorted(ARCHIVE_DIR.glob("*.wav")):
        match = NAME_RE.fullmatch(path.name)
        if match is None:
            raise SystemExit(f"unexpected archive member: {path.name}")
        caption_id = match.group("caption")
        generator = match.group("generator")
        domain, generator_side = GENERATOR_MAP[generator]
        if caption_side(caption_id) != generator_side:
            excluded += 1
            continue
        rows[generator_side].append({
            "id": f"{caption_id}_{generator}",
            "caption_id": caption_id,
            "path": str(path.resolve()),
            "MUSIC_FAKE": 1,
            "domain": domain,
            "generator": generator,
        })
    if len(rows["train"]) == 0 or len(rows["val"]) == 0:
        raise SystemExit("split produced no usable items")
    train_ids = {row["caption_id"] for row in rows["train"]}
    val_ids = {row["caption_id"] for row in rows["val"]}
    overlap = train_ids & val_ids
    if overlap:
        raise SystemExit(f"caption leakage: {len(overlap)} ids")
    return rows, excluded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "data" / "external" / "feats")
    args = parser.parse_args()
    result, excluded = build()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        out = args.out_dir / f"fmc18_items_{split}.json"
        out.write_text(json.dumps(result[split], ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"{split}: {len(result[split]):,} -> {out}")
    print(f"excluded cross-combinations: {excluded:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
