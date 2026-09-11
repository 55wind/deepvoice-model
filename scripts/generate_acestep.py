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
# 보컬 있는 AI 노래(role=FV)용. 평가셋의 가짜 음악은 반주가 아니라 **노래**일
# 가능성이 크다 — Suno·Udio 류가 만드는 것이 그렇다. 첫 250곡을 `no vocals` 로
# 만든 것이 실제 음악 EER 0.566(무작위보다 나쁨)의 원인 중 하나로 보인다.
VOCAL_GENRES = [
    "k-pop ballad with female vocals",
    "korean indie pop, male vocals, acoustic",
    "r&b soul with smooth vocals",
    "pop rock anthem, powerful vocals",
    "hip hop track with rap vocals",
    "folk singer songwriter, gentle vocals",
    "electronic dance pop, female vocals",
    "jazz standard with crooner vocals",
    "gospel choir, layered harmonies",
    "city pop, retro vocals",
    "trot style korean vocals",
    "musical theatre style vocals",
]

# 저작권 문제를 피하려고 직접 쓴 무의미한 가사를 쓴다. 실제 가사를 넣지 않는다.
_NL = chr(10)

# 저작권 문제를 피하려고 직접 쓴 가사를 쓴다. 실제 노래 가사를 넣지 않는다.
# ACE-Step 은 [verse]/[chorus] 태그를 인식한다.
LYRICS = [_NL.join(lines) for lines in (
    ("[verse]", "morning light across the river",
     "walking slow the city wakes",
     "[chorus]", "hold the moment let it linger",
     "every step a road we make"),
    ("[verse]", "paper lanterns in the alley",
     "quiet rain on empty streets",
     "[chorus]", "carry on and don't look over",
     "find the rhythm find the beat"),
    ("[verse]", "비 내리는 창가에 서서",
     "지나간 날들을 떠올려",
     "[chorus]", "다시 걸어갈 수 있을까",
     "오늘도 나는 여기 있어"),
    ("[verse]", "numbers falling off the ceiling",
     "something humming in the wire",
     "[chorus]", "turn it up and keep on moving",
     "nothing left but open sky"),
)]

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
    ap.add_argument("--with-vocals", action="store_true",
                    help="보컬 있는 노래를 만든다. role=FV 로 기록한다")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not MODEL_DIR.is_dir():
        sys.exit(f"{MODEL_DIR} 가 없다. ACE-Step 다운로드를 먼저 끝낼 것")

    genres = VOCAL_GENRES if args.with_vocals else GENRES
    role = "FV" if args.with_vocals else "FM"

    dst = INTERIM / args.out_name
    dst.mkdir(parents=True, exist_ok=True)
    raw_dir = dst / "_raw"                       # 파이프라인이 써 넣을 원본 wav
    raw_dir.mkdir(exist_ok=True)
    print(f"ACE-Step (Apache-2.0) → {dst}")
    print(f"{args.n}개 x {args.seconds}초, 장르 {len(genres)}종, "
          f"{'보컬 포함' if args.with_vocals else '보컬 제외'}, role={role}")
    if args.dry_run:
        for g in genres[:5]:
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

    # 이미 만든 것은 건너뛴다 (2026-09-07 추가)
    #   이 카드는 지속 부하 30~40분이면 예고 없이 죽는다(GPU 상실 4회). 2시간
    #   넘는 작업을 이어받기 없이 돌릴 수 없다. 게다가 이름이 인덱스 고정이라
    #   그냥 다시 돌리면 **기존 250곡을 덮어쓴다.**
    #   장르·가사는 인덱스로 정해지고 seed 는 인덱스 순서의 RNG 로 정해지므로,
    #   건너뛰더라도 i 번째 곡의 내용은 항상 같다.
    rng = np.random.default_rng(0)
    seeds = [int(rng.integers(0, 2**31)) for _ in range(args.n)]
    todo = [i for i in range(args.n)
            if not (dst / f"acestep_{i:05d}.flac").is_file()]
    print(f"이미 있는 것 {args.n - len(todo)}곡, 만들 것 {len(todo)}곡  "
          f"(예상 {len(todo) * 5 / 3600:.1f}시간)", flush=True)
    if not todo:
        print("전부 있다. recover_acestep.py 로 매니페스트만 다시 만들 것")
        return 0

    rows, failed = [], 0
    t1 = time.time()
    for k, i in enumerate(todo, 1):
        genre = genres[i % len(genres)]
        lyric = LYRICS[i % len(LYRICS)] if args.with_vocals else ""
        try:
            # ACE-Step 은 파형이 아니라 **저장된 경로 목록**을 돌려준다
            # (`return output_paths + [input_params_json]`). 파형을 기대하면
            # 매 곡이 예외로 잡혀 "0곡 생성(실패 N)" 이 된다. save_path 를
            # 직접 주고 그 파일을 다시 읽는다.
            tmp = raw_dir / f"raw_{i:05d}.wav"
            pipe(prompt=genre, lyrics=lyric, audio_duration=args.seconds,
                 infer_step=args.steps, guidance_scale=15.0,
                 save_path=str(tmp),
                 manual_seeds=str(seeds[i]))
            import soundfile as sf
            wav, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            w16 = resample(wav, int(sr), TARGET_SR)
            peak = float(np.max(np.abs(w16))) or 1.0
            w16 = (w16 / peak * 0.95).astype(np.float32)

            name = f"acestep_{i:05d}.flac"
            sf.write(str(dst / name), w16, TARGET_SR, format="FLAC", subtype="PCM_16")
            rows.append({
                "path": f"{args.out_name}/{name}", "dataset": args.out_name,
                "role": role, "license": "Apache-2.0 (ACE-Step v1 3.5B)", "tier": "A",
                "duration_s": round(len(w16) / TARGET_SR, 3), "orig_sr": int(sr),
                "orig_channels": 1, "orig_format": "FLAC",
            })
        except Exception:
            failed += 1
            if failed <= 3:
                print(traceback.format_exc(limit=2))
        if k % 10 == 0:
            el = time.time() - t1
            print(f"  {k}/{len(todo)}  ({el / k:.1f}s/곡, "
                  f"남은 {(len(todo) - k) * el / k / 60:.0f}분)", flush=True)

    # 매니페스트는 **디스크에 있는 것 전부**로 다시 만든다. 이번 실행분만 쓰면
    # 이어받기로 돌릴 때마다 앞서 만든 곡들이 목록에서 사라진다.
    manifest = INTERIM / f"{args.out_name}.csv"
    import soundfile as sf
    allrows = []
    for p in sorted(dst.glob("acestep_*.flac")):
        try:
            info = sf.info(str(p))
        except Exception:
            continue                      # 크래시 순간에 잘린 파일은 버린다
        allrows.append({
            "path": f"{args.out_name}/{p.name}", "dataset": args.out_name,
            "role": role, "license": "Apache-2.0 (ACE-Step v1 3.5B)", "tier": "A",
            "duration_s": round(info.frames / info.samplerate, 3),
            "orig_sr": TARGET_SR, "orig_channels": 1, "orig_format": "FLAC",
        })
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(allrows)
    print(f"\n이번에 {len(rows)}곡 생성 (실패 {failed}), "
          f"전체 {len(allrows)}곡 → {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
