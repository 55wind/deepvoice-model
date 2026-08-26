"""실제 음성을 보코더로 재합성해 가짜(FS) 샘플을 만든다.

왜 이 방식인가
  평가셋은 한국어 전화채널이 섞여 있는데 공개된 한국어 딥보이스 데이터가 없다.
  TTS 로 만들려 했으나 한국어 g2p(g2pkk / g2pk2)가 전부 MeCab-ko(eunjeon)를
  요구하고 Windows 에서 휠 빌드가 실패한다.

  보코더 재합성은 텍스트도 g2p 도 필요 없다. 실제 오디오를 mel 로 바꿔 다시
  파형으로 만들면 **내용·화자·채널이 원본과 완전히 같고 합성 아티팩트만 다른**
  가짜가 나온다. WaveFake 가 만들어진 방식이 이것이고, 안티스푸핑에서
  'vocoded real' 은 표준적인 hard negative 다.

    python scripts/generate_vocoded.py --limit 200
    python scripts/generate_vocoded.py --source aihub-counsel-voice --limit 2000

중요: 레벨을 원본에 맞춘다
  vocos 출력은 원본보다 조용하다 (실측 RMS 0.0126 → 0.0036). 그대로 두면
  "조용하면 가짜"라는 지름길을 학습한다. 생성 시점에 RMS 를 맞춰 이 단서를 없앤다.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")

TARGET_SR = 16_000
VOCODER_SR = 24_000
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]

VOCODERS = {
    # 이름: (HF repo, 라이선스)  — 전부 permissive 여야 한다
    "vocos": ("charactr/vocos-mel-24khz", "MIT"),
}


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="aihub-counsel-voice",
                    help="interim 아래의 원본 데이터셋 이름")
    ap.add_argument("--vocoder", default="vocos", choices=sorted(VOCODERS))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()

    src_dir = INTERIM / args.source
    if not src_dir.is_dir():
        sys.exit(f"{src_dir} 가 없다. 먼저 normalize_audio.py 를 돌릴 것")
    files = sorted(src_dir.rglob("*.flac"))[: args.limit]
    if not files:
        sys.exit(f"{src_dir} 에 flac 이 없다")

    repo, lic = VOCODERS[args.vocoder]
    name = args.out_name or f"gen-{args.vocoder}-{args.source}"
    dst_dir = INTERIM / name
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(f"보코더 {args.vocoder} ({repo}, {lic})")
    print(f"원본 {len(files)}개 @ {src_dir}")
    t0 = time.time()

    import torch
    from vocos import Vocos

    voc = Vocos.from_pretrained(repo)
    voc.eval()
    print(f"모델 로드 {time.time() - t0:.1f}s")

    rows, failed = [], 0
    t1 = time.time()
    for i, src in enumerate(files, 1):
        try:
            wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
            wav = np.asarray(wav)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            src_rms = rms(wav)
            if src_rms < 1e-5:
                continue

            x = torch.from_numpy(resample(wav, sr, VOCODER_SR))[None]
            with torch.inference_mode():
                y = voc.decode(voc.feature_extractor(x))
            out = resample(y[0].numpy().astype(np.float32), VOCODER_SR, TARGET_SR)

            # 레벨을 원본에 맞춘다. 안 맞추면 "조용하면 가짜"가 학습된다.
            out_rms = rms(out)
            if out_rms > 1e-9:
                out = out * (src_rms / out_rms)
            peak = float(np.max(np.abs(out))) or 1.0
            if peak > 0.99:
                out = out / peak * 0.99

            dst = dst_dir / src.name
            sf.write(str(dst), out.astype(np.float32), TARGET_SR,
                     format="FLAC", subtype="PCM_16")
            rows.append({
                "path": f"{name}/{dst.name}",
                "dataset": name,
                "role": "FS",                      # 가짜 음성
                "license": f"{lic} (vocoder) + AIHub-NIA (source audio)",
                "tier": "A",
                "duration_s": round(len(out) / TARGET_SR, 3),
                "orig_sr": TARGET_SR,
                "orig_channels": 1,
                "orig_format": "FLAC",
            })
        except Exception:
            failed += 1
            if failed <= 3:
                print("  실패:", traceback.format_exc(limit=1).strip().splitlines()[-1])
        if i % 50 == 0:
            print(f"  {i}/{len(files)}  ({(time.time() - t1) / i:.2f}s/파일)", flush=True)

    manifest = INTERIM / f"{name}.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    hours = sum(r["duration_s"] for r in rows) / 3600
    print(f"\n{len(rows):,}개 생성 / {hours:.2f}시간  (실패 {failed})")
    print(f"  오디오: {dst_dir}")
    print(f"  매니페스트: {manifest}")
    print("  → scripts/normalize_audio.py --aggregate 로 pool_manifest 갱신")
    return 0


if __name__ == "__main__":
    sys.exit(main())
