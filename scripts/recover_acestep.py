"""ACE-Step 이 `outputs/` 에 남긴 wav 를 회수해 데이터셋으로 만든다.

왜 필요한가
  generate_acestep.py 는 `pipe()` 가 (wav, sr) 튜플을 준다고 가정했지만
  ACE-Step 파이프라인은 **파일로 저장하고 경로를 반환**한다. 그래서 250곡
  전부가 후처리 예외로 잡혀 "0곡 생성(실패 250)" 으로 집계됐다.
  생성 자체는 성공했고 음악은 outputs/output_*.wav 에 그대로 있다.

  프롬프트·시드·길이는 나란히 저장된 *_input_params.json 에 들어 있어
  장르별 분포까지 그대로 복원할 수 있다.

    python scripts/recover_acestep.py

출력: <interim>/gen-acestep-music/*.flac + 매니페스트 (role=FM)
라이선스: ACE-Step v1 3.5B, Apache-2.0.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
SRC = ROOT / "outputs"
NAME = "gen-acestep-music"
TARGET_SR = 16_000
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]


def resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return x
    try:
        import soxr
        return soxr.resample(x, a, b).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(x, orig_sr=a, target_sr=b).astype(np.float32)


def main() -> int:
    dst = INTERIM / NAME
    dst.mkdir(parents=True, exist_ok=True)
    wavs = sorted(SRC.glob("output_*.wav"))
    if not wavs:
        sys.exit(f"{SRC} 에 회수할 wav 가 없다")
    print(f"{len(wavs)}개 회수 → {dst}")

    rows, skipped = [], 0
    genres: dict[str, int] = {}
    for i, w in enumerate(wavs):
        meta = w.with_name(w.stem + "_input_params.json")
        prompt = ""
        if meta.is_file():
            try:
                prompt = json.loads(meta.read_text(encoding="utf-8")).get("prompt", "")
            except Exception:
                pass
        try:
            x, sr = sf.read(str(w), dtype="float32", always_2d=False)
        except Exception:
            skipped += 1
            continue
        x = np.asarray(x)
        ch = 1 if x.ndim == 1 else x.shape[1]
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = resample(x, int(sr), TARGET_SR)
        peak = float(np.max(np.abs(x)))
        if peak < 1e-4 or len(x) < TARGET_SR:      # 무음·너무 짧은 것은 버린다
            skipped += 1
            continue
        x = (x / peak * 0.95).astype(np.float32)

        name = f"acestep_{i:05d}.flac"
        sf.write(str(dst / name), x, TARGET_SR, format="FLAC", subtype="PCM_16")
        rows.append({
            "path": f"{NAME}/{name}", "dataset": NAME, "role": "FM",
            "license": "Apache-2.0 (ACE-Step v1 3.5B)", "tier": "A",
            "duration_s": round(len(x) / TARGET_SR, 3), "orig_sr": int(sr),
            "orig_channels": ch, "orig_format": "WAV",
        })
        genres[prompt] = genres.get(prompt, 0) + 1

    with (INTERIM / f"{NAME}.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    dur = sum(r["duration_s"] for r in rows)
    print(f"\n{len(rows)}곡 회수 (건너뜀 {skipped}), 총 {dur / 60:.1f}분")
    print("장르별:")
    for g, c in sorted(genres.items()):
        print(f"  {c:3d}  {g}")
    print(f"  → {INTERIM / (NAME + '.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
