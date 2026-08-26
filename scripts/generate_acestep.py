"""ACE-Step 으로 **진짜 생성** AI 음악을 만든다 (Apache-2.0).

왜 필요한가
  지금까지 만든 가짜는 전부 **재합성**이다 (실제 오디오 → mel/코드 → 파형).
  재합성물은 원본의 운율·화성·타이밍을 그대로 물려받고 파형 합성 단계만 다르다.

  평가셋의 가짜는 **생성**이다. 텍스트·프롬프트에서 만들어지고 원본 오디오가 없다.
  구조부터 미세구조까지 전부 모델이 만든다. 우리 재합성 가짜는 실제 딥페이크보다
  체계적으로 쉬운 문제일 가능성이 크고, 그것이 지금 데이터의 가장 큰 한계다.

    python scripts/generate_acestep.py --n 300
    python scripts/generate_acestep.py --n 50 --seconds 20 --dry-run

출력: <interim>/gen-acestep-music/*.flac + 매니페스트 (role=FM)

라이선스: ACE-Step v1 3.5B 는 Apache-2.0. 비상업 제한이 없어 이 대회에 쓸 수 있다
(docs/data_strategy.md §4 판정 기준 통과).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")
MODEL_DIR = Path("E:/dacon236749_data/models/ace-step-v1-3.5b")

TARGET_SR = 16_000
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]

# 평가셋이 무엇을 담고 있을지 모르므로 장르를 넓게 흩뿌린다.
# 보컬은 넣지 않는다 — 보컬은 음성 성분이라 FM(무보컬 음악) 라벨이 깨진다.
GENRES = [
    "korean traditional gugak, instrumental",
    "k-pop instrumental, no vocals",
    "lo-fi hip hop beat, instrumental",
    "orchestral strings, cinematic",
    "jazz piano trio, instrumental",
    "acoustic guitar folk, instrumental",
    "electronic synthwave, instrumental",
    "ambient pad texture",
    "rock band instrumental, guitar riff",
    "classical piano solo",
    "funk bass groove, instrumental",
    "trap beat, 808 drums, instrumental",
]
NEGATIVE = "vocals, singing, voice, speech, lyrics"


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
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=27)
    ap.add_argument("--out-name", default="gen-acestep-music")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not MODEL_DIR.is_dir():
        sys.exit(f"{MODEL_DIR} 가 없다. ACE-Step 다운로드를 먼저 끝낼 것")

    dst = INTERIM / args.out_name
    dst.mkdir(parents=True, exist_ok=True)
    print(f"ACE-Step (Apache-2.0) → {dst}")
    print(f"{args.n}개 x {args.seconds}초, 장르 {len(GENRES)}종, 보컬 제외")
    if args.dry_run:
        for g in GENRES[:5]:
            print(f"  프롬프트 예: {g}")
        return 0

    try:
        from acestep.pipeline_ace_step import ACEStepPipeline
    except ImportError:
        print("acestep 패키지가 없다.  pip install acestep", file=sys.stderr)
        print("설치가 어려우면 diffusers 경유 로딩을 검토할 것", file=sys.stderr)
        return 1

    t0 = time.time()
    pipe = ACEStepPipeline(checkpoint_dir=str(MODEL_DIR), dtype="bfloat16",
                           torch_compile=False)
    print(f"모델 로드 {time.time() - t0:.1f}s")

    rng = np.random.default_rng(0)
    rows, failed = [], 0
    t1 = time.time()
    for i in range(args.n):
        genre = GENRES[i % len(GENRES)]
        try:
            out = pipe(prompt=genre, lyrics="", audio_duration=args.seconds,
                       infer_step=args.steps, guidance_scale=15.0,
                       manual_seeds=str(int(rng.integers(0, 2**31))))
            wav, sr = out if isinstance(out, tuple) else (out, 44100)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=0) if wav.shape[0] <= 2 else wav.mean(axis=1)
            w16 = resample(wav, int(sr), TARGET_SR)
            peak = float(np.max(np.abs(w16))) or 1.0
            w16 = (w16 / peak * 0.95).astype(np.float32)

            import soundfile as sf
            name = f"acestep_{i:05d}.flac"
            sf.write(str(dst / name), w16, TARGET_SR, format="FLAC", subtype="PCM_16")
            rows.append({
                "path": f"{args.out_name}/{name}", "dataset": args.out_name,
                "role": "FM", "license": "Apache-2.0 (ACE-Step v1 3.5B)", "tier": "A",
                "duration_s": round(len(w16) / TARGET_SR, 3), "orig_sr": TARGET_SR,
                "orig_channels": 1, "orig_format": "FLAC",
            })
        except Exception:
            failed += 1
            if failed <= 3:
                print(traceback.format_exc(limit=2))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{args.n}  ({(time.time() - t1) / (i + 1):.1f}s/곡)", flush=True)

    manifest = INTERIM / f"{args.out_name}.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)}곡 생성 (실패 {failed}) → {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
