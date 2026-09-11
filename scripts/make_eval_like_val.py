"""검증셋을 **평가셋과 같은 모양**으로 변형한다.

왜 필요한가
  로컬 검증과 리더보드가 계속 어긋난다. 같은 DF-Arena 를 두 곳에 돌린 값이다.

      축        로컬     실제      방향
      음성      0.098    0.218     로컬이 낙관적
      음악      0.570    0.411     로컬이 비관적   ← 부호가 반대다
      파일      0.290    0.320

  오차가 한 방향도 아니라 보정으로 못 메운다. **재는 대상 자체가 다르다.**
  그래서 자체 모델을 세 번 학습해 세 번 다 리더보드에서 무너졌다
  (음악 EER 0.566 / 0.609 / 0.493, 마지막 것은 로컬 0.024 였다).

  로컬이 실제를 맞히게 되면 하루 3회 제약에서 풀려난다. 그게 이 스크립트의 목적이다.

무엇이 다른가 (COMPETITION.md 의 평가 데이터 규격)

      총 1,200개, 파일당 4초~1분, 전부 16 kHz
      확장자는 MP3 / WAV / FLAC 등 혼합
      일부 샘플에 **전화채널** 오디오 포함 (협대역, 코덱 열화)

  길이(4~60초)와 16 kHz 는 이미 맞다. 어긋나는 건 두 가지다.

      1. 우리 검증셋은 900개 **전부 무손실 FLAC** 이다. 평가셋에 MP3 가 섞여
         있으면 그 압축 아티팩트가 판별을 흐린다. 무손실로만 재니 로컬 음성
         EER 이 낙관적으로 나온다.
      2. 전화채널이 하나도 없다. 협대역(300~3400Hz)에 코덱 열화까지 겹치면
         anti-spoofing 이 크게 어려워진다.

라벨은 건드리지 않는다
  규정상 **성분을 새로 생성하지 않는 후처리는 REAL 을 REAL 로 둔다.** 컨테이너
  변환도 전화채널 열화도 후처리라 라벨이 바뀌지 않는다. 라벨 CSV 를 그대로 복사한다.

  (이 원칙을 놓쳐서 재합성물을 FAKE 로 학습시켰고, 음악 축이 무작위보다 나빴다.)

    python scripts/make_eval_like_val.py --variant mix    # 컨테이너만 섞는다
    python scripts/make_eval_like_val.py --variant eval   # + 전화채널 15%

둘을 따로 만드는 이유는 **어느 요소가 격차를 만드는지** 나누어 보기 위해서다.
한꺼번에 바꾸면 수렴해도 무엇 덕분인지 모른다.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
GENERATED = (_EXT / "generated") if _EXT.exists() else (ROOT / "data" / "generated")

SR = 16_000
TEL_SR = 8_000
TEL_LOW, TEL_HIGH = 300.0, 3400.0     # 전화망 통과대역
MP3_RATES = (64, 96, 128, 192)        # 평가셋 비트레이트를 모르니 흩뿌린다
TEL_RATES = (32, 48)                  # 전화채널은 더 낮게


def encode_mp3(wav: np.ndarray, bitrate: int, sr: int = SR) -> bytes:
    import lameenc

    enc = lameenc.Encoder()
    enc.set_bit_rate(bitrate)
    enc.set_in_sample_rate(sr)
    enc.set_channels(1)
    enc.set_quality(2)
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return enc.encode(pcm) + enc.flush()


def mp3_roundtrip(wav: np.ndarray, bitrate: int, tmp: Path) -> np.ndarray:
    """MP3 로 굽고 되읽는다. 인코더 패딩으로 길이가 조금 늘어난다(정상)."""
    import soundfile as sf

    tmp.write_bytes(encode_mp3(wav, bitrate))
    back, _ = sf.read(str(tmp), dtype="float32")
    return back


def telephone(wav: np.ndarray, rng: np.random.Generator, tmp: Path) -> np.ndarray:
    """협대역 + 코덱 열화. 실제 G.711/AMR 은 없으니 근사한다.

    16k → 대역제한 → 8k → 저비트레이트 MP3 왕복 → 16k 순으로,
    실제 전화망이 신호를 깎는 순서를 따른다.
    """
    import librosa
    import soundfile as sf
    from scipy.signal import butter, sosfilt

    sos = butter(4, [TEL_LOW, TEL_HIGH], btype="band", fs=SR, output="sos")
    x = sosfilt(sos, wav).astype(np.float32)
    x = librosa.resample(x, orig_sr=SR, target_sr=TEL_SR, res_type="soxr_hq")

    tmp.write_bytes(encode_mp3(x, int(rng.choice(TEL_RATES)), sr=TEL_SR))
    x, _ = sf.read(str(tmp), dtype="float32")

    x = librosa.resample(x, orig_sr=TEL_SR, target_sr=SR, res_type="soxr_hq")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1e-6:
        x = x * (0.95 / peak)
    return x.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["mix", "eval"],
                    help="mix=컨테이너만 섞는다, eval=거기에 전화채널 15%")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tel-rate", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import soundfile as sf

    src_dir = GENERATED / args.split
    src_csv = GENERATED / f"{args.split}_labels.csv"
    if not src_dir.is_dir() or not src_csv.is_file():
        sys.exit(f"{src_dir} 또는 {src_csv.name} 가 없다")

    out_name = f"{args.split}_{args.variant}"
    out_dir = GENERATED / out_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    tmp = out_dir / "_tmp.bin"
    rng = np.random.default_rng(args.seed)
    files = sorted(src_dir.glob("*.flac"))
    print(f"{len(files):,}개 → {out_name}  (variant={args.variant})", flush=True)

    tally = {"mp3": 0, "wav": 0, "flac": 0, "tel": 0}
    for i, p in enumerate(files, 1):
        wav, sr = sf.read(str(p), dtype="float32")
        assert sr == SR, f"{p.name} 이 {sr}Hz 다"

        is_tel = args.variant == "eval" and rng.random() < args.tel_rate
        if is_tel:
            wav = telephone(wav, rng, tmp)
            tally["tel"] += 1
            # 전화채널은 이미 저비트레이트 코덱을 지났다. 컨테이너는 흔한 대로 섞는다.

        kind = rng.choice(["mp3", "wav", "flac"], p=[0.40, 0.30, 0.30])
        dst = out_dir / f"{p.stem}.{kind}"
        if kind == "mp3":
            dst.write_bytes(encode_mp3(wav, int(rng.choice(MP3_RATES))))
        elif kind == "wav":
            sf.write(str(dst), wav, SR, format="WAV", subtype="PCM_16")
        else:
            sf.write(str(dst), wav, SR, format="FLAC", subtype="PCM_16")
        tally[kind] += 1

        if i % 150 == 0:
            print(f"  {i:,}/{len(files):,}", flush=True)

    tmp.unlink(missing_ok=True)
    shutil.copy2(src_csv, GENERATED / f"{out_name}_labels.csv")

    print(f"\n{out_name}: MP3 {tally['mp3']:,} / WAV {tally['wav']:,} / "
          f"FLAC {tally['flac']:,}"
          + (f" / 전화채널 {tally['tel']:,}" if tally["tel"] else ""))
    print(f"라벨: {out_name}_labels.csv (원본 그대로 — 후처리는 라벨을 바꾸지 않는다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
