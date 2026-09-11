"""MusicGen 으로 **검증 전용** AI 반주를 만든다.

왜 두 번째 생성기가 필요한가 (2026-09-08)
  음악 축(ADS 의 30%)의 홀드아웃에 구멍이 있었다.

      FS 음성   asv15/asv-train5   →  asv4-hold/unseen    서로 다르다
      FV 노래   sonics-suno        →  sonics-udio         서로 다르다
      FM 반주   gen-acestep-music  →  gen-acestep-music   **같다**

  반주 생성기가 ACE-Step 하나뿐이라 2,250곡을 만들어도 "아는 생성기"를
  평가하게 된다. 평가셋의 가짜는 우리가 본 적 없는 생성기로 만들어졌다.

      ACE-Step   학습 전용   Apache-2.0
      MusicGen   검증 전용   CC-BY-NC-4.0   ← 이 스크립트

  구조가 다르다. ACE-Step 은 확산(diffusion) + DCAE, MusicGen 은 EnCodec 토큰의
  자기회귀 트랜스포머다. 아티팩트 성질이 달라 홀드아웃으로 의미가 있다.

  **검증용 생성기는 학습에 절대 넣지 않는다.** 한 번 섞으면 그 시점부터 로컬
  숫자가 리더보드와 무관해진다 — 지난 여섯 번이 그랬다.

라이선스
  CC-BY-NC-4.0(비상업). 주최측이 2026-09-04 에 "최소 비영리 목적으로의 사용이
  허용된 경우" 모든 방법론을 쓸 수 있다고 확인했다. docs/sources.md 에 기록.

보컬을 넣지 않는다
  규정상 보컬은 **음성** 성분이다. FM 은 "보컬 없는 반주·악기음" 이어야 한다.
  MusicGen 은 원래 가사를 못 부르지만 사람 목소리 비슷한 소리를 낼 수 있어
  프롬프트에서 명시적으로 배제한다.

    python scripts/generate_musicgen.py --n 500
    python scripts/generate_musicgen.py --n 4 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
HF_HOME = _EXT / "hf-cache"

REPO = "facebook/musicgen-medium"
TARGET_SR = 16_000
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]

# ACE-Step 쪽 장르와 겹치게 둔다. 장르가 달라서 생기는 차이가 아니라
# **생성기가 달라서** 생기는 차이를 재야 하기 때문이다.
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
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out-name", default="gen-musicgen-music")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dst = INTERIM / args.out_name
    dst.mkdir(parents=True, exist_ok=True)
    print(f"MusicGen ({REPO}, CC-BY-NC-4.0) → {dst}")
    print(f"{args.n}개 x {args.seconds}초, 장르 {len(GENRES)}종, role=FM (검증 전용)")
    if args.dry_run:
        for g in GENRES[:5]:
            print(f"  프롬프트 예: {g}")
        return 0

    import os
    # setdefault 를 쓰면 안 된다. 시스템에 이미 HF_HOME 이 있으면(이 머신은
    # E:\ORCA\models\hf 로 잡혀 있다) 무시되고, 어제 받아둔 12 GB 를 못 찾아
    # **처음부터 다시 받는다**. 2026-09-09 에 실제로 그렇게 됐다.
    # 우리가 받아둔 캐시가 있으면 그쪽을 강제한다.
    if (HF_HOME / "hub").is_dir():
        os.environ["HF_HOME"] = str(HF_HOME)
    print(f"HF_HOME={os.environ.get('HF_HOME')}", flush=True)
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    # 이 카드는 cuDNN 으로 conv1d 를 터뜨린다(2026-09-01 이후 계속).
    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"

    # 이미 만든 것은 건너뛴다. 이 카드는 지속 부하에서 예고 없이 죽는다.
    todo = [i for i in range(args.n)
            if not (dst / f"musicgen_{i:05d}.flac").is_file()]
    print(f"이미 있는 것 {args.n - len(todo)}곡, 만들 것 {len(todo)}곡", flush=True)
    if not todo:
        print("전부 있다.")
        return 0

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(REPO)
    model = MusicgenForConditionalGeneration.from_pretrained(
        REPO, dtype=torch.float16).to(device).eval()
    sr = model.config.audio_encoder.sampling_rate
    # MusicGen 은 초당 50 토큰을 낸다(EnCodec 32kHz 프레임률).
    max_new = int(args.seconds * 50)
    print(f"모델 로드 {time.time() - t0:.1f}s   출력 {sr}Hz  "
          f"토큰 {max_new}  device={device}", flush=True)

    made, failed, t1 = 0, 0, time.time()
    for s in range(0, len(todo), args.batch):
        idx = todo[s:s + args.batch]
        prompts = [GENRES[i % len(GENRES)] for i in idx]
        try:
            inp = proc(text=prompts, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                # do_sample=True 라야 같은 프롬프트에서 다른 곡이 나온다.
                # 그리디면 장르당 한 곡씩 12곡만 만들고 나머지는 복제가 된다.
                out = model.generate(**inp, do_sample=True, guidance_scale=3.0,
                                     max_new_tokens=max_new)
            for j, i in enumerate(idx):
                w = out[j, 0].float().cpu().numpy()
                w16 = resample(w, int(sr), TARGET_SR)
                peak = float(np.max(np.abs(w16))) or 1.0
                w16 = (w16 / peak * 0.95).astype(np.float32)
                sf.write(str(dst / f"musicgen_{i:05d}.flac"), w16, TARGET_SR,
                         format="FLAC", subtype="PCM_16")
                made += 1
        except Exception:
            failed += len(idx)
            if failed <= 8:
                print(traceback.format_exc(limit=2))
        if made and (s // max(args.batch, 1)) % 5 == 0:
            el = time.time() - t1
            print(f"  {made}/{len(todo)}  ({el / made:.1f}s/곡, "
                  f"남은 {(len(todo) - made) * el / made / 60:.0f}분)", flush=True)

    # 매니페스트는 디스크에 있는 것 전부로 다시 만든다(이어받기 대응).
    rows = []
    for p in sorted(dst.glob("musicgen_*.flac")):
        try:
            info = sf.info(str(p))
        except Exception:
            continue
        rows.append({
            "path": f"{args.out_name}/{p.name}", "dataset": args.out_name,
            "role": "FM", "license": f"CC-BY-NC-4.0 ({REPO})", "tier": "C",
            "duration_s": round(info.frames / info.samplerate, 3),
            "orig_sr": TARGET_SR, "orig_channels": 1, "orig_format": "FLAC",
        })
    manifest = INTERIM / f"{args.out_name}.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n이번에 {made}곡 (실패 {failed}), 전체 {len(rows)}곡 → {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
