"""FMA 를 라이선스로 거르고 보컬 유무로 갈라 정규화한다.

두 가지를 풀어야 한다.

1. **ND 는 쓸 수 없다.** 주최측 답변의 단서가 "해당 라이선스 조건을 준수하는
   경우" 인데, NoDerivatives 는 파생물 생성 자체를 금지한다. 우리가 하는
   리샘플·자르기·믹스가 전부 파생물이라 준수가 불가능하다.
   fma_small 8,000곡 중 2,789곡(34.9%)이 ND 다. 빼면 5,211곡이 남는다.

2. **보컬 유무 주석이 없다.** MUSAN 은 ANNOTATIONS 에 Y/N 이 있지만 FMA 는 없다.
   PANNs 로 음성 존재를 판정해 가른다 — 대회 베이스라인이 쓰는 그 모델이고,
   `component_labels.json` 의 voice 클래스 집합을 그대로 쓴다.

       음성 있음  →  RV  (진짜 노래)
       음성 없음  →  RM  (진짜 반주)

왜 필요한가
  SONICS 로 가짜 노래 5,000곡을 확보했는데 진짜 노래는 MUSAN 226곡뿐이라
  22:1 이다. 이대로 학습하면 "보컬 있으면 가짜" 지름길이 생긴다 — 같은 구조의
  실패를 이미 두 번 했다(재합성 쌍, 반주만 있는 ACE-Step).

PANNs 는 CPU 로 돌린다. GPU 는 세 프로젝트가 공유해 조율 비용이 크고, 이 작업은
급하지 않다. `--device cuda` 로 바꿀 수 있지만 그때는 GPU 잠금을 잡을 것.

    python scripts/prepare_fma.py --workers 6
    python scripts/prepare_fma.py --dry-run     # 라이선스 분포만

라이선스: 트랙별로 다르다. 매니페스트에 트랙별 라이선스를 그대로 적어
2차 평가(10/05) 자료에 쓸 수 있게 한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
SRC = Path("E:/dacon236749_data/raw/fma-small/extracted")
TRACKS_CSV = Path("E:/dacon236749_data/raw/fma-metadata/extracted/"
                  "fma_metadata/tracks.csv")
PANNS_DIR = Path("E:/dacon236749_data/raw/dacon-open/baseline/model/panns")

TARGET_SR = 16_000
PANNS_SR = 32_000
SEG = 64_600
VOICE_TH = 0.30         # PANNs 음성 확률이 이 값을 넘으면 노래로 본다
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]
ATTR = "Free Music Archive (FMA), Defferrard et al."

ND_PAT = ("noderiv", "no derivative")


def usable_licenses() -> dict[int, str]:
    """track_id → 라이선스 문자열. ND 는 빼고 돌려준다."""
    import pandas as pd
    t = pd.read_csv(TRACKS_CSV, index_col=0, header=[0, 1], low_memory=False)
    lic = t[("track", "license")].fillna("")
    keep: dict[int, str] = {}
    dropped = 0
    for tid, L in lic.items():
        low = str(L).lower()
        if not low.strip():
            dropped += 1
            continue
        if any(p in low for p in ND_PAT):
            dropped += 1
            continue
        keep[int(tid)] = str(L)
    print(f"tracks.csv {len(lic):,}곡 중 사용 가능 {len(keep):,}곡 "
          f"(ND·미상 {dropped:,}곡 제외)")
    return keep


def load_panns(device: str):
    from panns_inference import AudioTagging, labels
    tgt = Path.home() / "panns_data" / "class_labels_indices.csv"
    tgt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PANNS_DIR / "class_labels_indices.csv", tgt)
    model = AudioTagging(checkpoint_path=str(PANNS_DIR / "Cnn14_mAP=0.431.pth"),
                         device=device)
    groups = json.loads((PANNS_DIR / "component_labels.json").read_text(encoding="utf-8"))
    idx = {l: i for i, l in enumerate(labels)}
    return model, [idx[l] for l in groups["voice"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not SRC.is_dir():
        sys.exit(f"{SRC} 가 없다. 다운로드·압축해제를 먼저 끝낼 것")
    keep = usable_licenses()

    files = sorted(SRC.rglob("*.mp3"))
    picked: list[tuple[Path, str]] = []
    for p in files:
        try:
            tid = int(p.stem)
        except ValueError:
            continue
        L = keep.get(tid)
        if L:
            picked.append((p, L))
    print(f"mp3 {len(files):,}개 중 라이선스 통과 {len(picked):,}개")
    if args.limit:
        picked = picked[:args.limit]
    if args.dry_run:
        for p, L in picked[:5]:
            print(f"  {p.name}  {L[:60]}")
        return 0

    import librosa
    import soundfile as sf
    model, voice_idx = load_panns(args.device)
    print(f"PANNs 로드 ({args.device}) — 음성 존재로 RV/RM 을 가른다", flush=True)

    out_dir = INTERIM / "fma"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    skipped = 0
    for i, (p, L) in enumerate(picked, 1):
        try:
            wav, sr = librosa.load(str(p), sr=TARGET_SR, mono=True, dtype=np.float32)
        except Exception:
            skipped += 1
            continue
        if wav.size < 5 * TARGET_SR:
            skipped += 1
            continue
        peak = float(np.max(np.abs(wav)))
        if peak < 1e-4:
            skipped += 1
            continue

        seg = wav[:SEG] if wav.size >= SEG else np.tile(wav, SEG // wav.size + 1)[:SEG]
        s32 = librosa.resample(seg, orig_sr=TARGET_SR, target_sr=PANNS_SR,
                               res_type="soxr_hq")
        pred, _ = model.inference(s32[None, :])
        vp = float(pred[:, voice_idx].max())
        role = "RV" if vp > VOICE_TH else "RM"

        dst = out_dir / f"{p.stem}.flac"
        sf.write(str(dst), wav.astype(np.float32), TARGET_SR,
                 format="FLAC", subtype="PCM_16")
        rows.append({
            "path": f"fma/{dst.name}", "dataset": f"fma-{role.lower()}",
            "role": role, "license": f"{L} — {ATTR}",
            "tier": "B", "duration_s": round(len(wav) / TARGET_SR, 3),
            "orig_sr": TARGET_SR, "orig_channels": 1, "orig_format": "MP3",
        })
        if i % 200 == 0:
            nv = sum(1 for r in rows if r["role"] == "RV")
            print(f"  {i:,}/{len(picked):,}  (RV {nv:,} / RM {len(rows) - nv:,})",
                  flush=True)

    by_role: dict[str, list[dict]] = {}
    for r in rows:
        by_role.setdefault(r["role"], []).append(r)
    for role, rs in sorted(by_role.items()):
        name = f"fma-{role.lower()}"
        with (INTERIM / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rs)
        dur = sum(x["duration_s"] for x in rs) / 3600
        print(f"{name}: {len(rs):,}곡  {dur:.1f}시간  → {name}.csv")
    print(f"\n총 {len(rows):,}곡 (건너뜀 {skipped:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
