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

# 재합성 생성기. 전부 permissive 라이선스여야 한다 (docs/data_strategy.md §4).
#   kind: "vocos"   mel 보코더
#         "encodec" 신경 코덱 (인코드→양자화→디코드)
GENERATORS = {
    "vocos": dict(kind="vocos", repo="charactr/vocos-mel-24khz",
                  sr=24_000, license="MIT",
                  note="mel 보코더. 음성 학습"),
    # MusicGen 은 EnCodec 토큰을 생성한 뒤 EnCodec 으로 디코드한다.
    # 따라서 EnCodec 재합성은 실제 AI 음악/음성과 **최종단 아티팩트를 공유**한다.
    "encodec24": dict(kind="encodec", repo="encodec_model_24khz",
                      sr=24_000, license="MIT", bandwidth=6.0, channels=1,
                      note="EnCodec 음성 코덱 (모노)"),
    # 신경망이 아닌 반복적 위상 복원. 아티팩트 계열이 완전히 달라
    # '학습에 없던 아키텍처'로 검증하기에 좋고 다운로드가 필요 없다.
    "griffinlim": dict(kind="griffinlim", repo="librosa.griffinlim",
                       sr=16_000, license="ISC (librosa)", n_iter=32,
                       note="Griffin-Lim 위상 복원 (비신경망)"),
    "encodec24_1k5": dict(kind="encodec", repo="encodec_model_24khz",
                          sr=24_000, license="MIT", bandwidth=1.5, channels=1,
                          note="EnCodec 음성 1.5kbps (강한 양자화)"),
    "encodec24_3k": dict(kind="encodec", repo="encodec_model_24khz",
                         sr=24_000, license="MIT", bandwidth=3.0, channels=1,
                         note="EnCodec 음성 3kbps"),
    "encodec24_12k": dict(kind="encodec", repo="encodec_model_24khz",
                          sr=24_000, license="MIT", bandwidth=12.0, channels=1,
                          note="EnCodec 음성 12kbps (약한 양자화)"),
    "encodec48_3k": dict(kind="encodec", repo="encodec_model_48khz",
                         sr=48_000, license="MIT", bandwidth=3.0, channels=2,
                         note="EnCodec 음악 3kbps"),
    "encodec48_12k": dict(kind="encodec", repo="encodec_model_48khz",
                          sr=48_000, license="MIT", bandwidth=12.0, channels=2,
                          note="EnCodec 음악 12kbps"),
    "encodec48": dict(kind="encodec", repo="encodec_model_48khz",
                      sr=48_000, license="MIT", bandwidth=6.0, channels=2,
                      note="EnCodec **음악** 코덱 (스테레오). 생성음악의 최종단"),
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
    ap.add_argument("--generator", "--vocoder", dest="generator",
                    default="vocos", choices=sorted(GENERATORS))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--role", choices=["FS", "FM", "FV"], default=None,
                    help="가짜의 역할. 생략하면 원본 이름으로 추정하지만, "
                         "추정이 틀리면 가짜 음악을 가짜 음성으로 학습시키게 된다. "
                         "명시하는 것을 권장한다.")
    args = ap.parse_args()

    src_dir = INTERIM / args.source
    if not src_dir.is_dir():
        sys.exit(f"{src_dir} 가 없다. 먼저 normalize_audio.py 를 돌릴 것")
    files = sorted(src_dir.rglob("*.flac"))[: args.limit]
    if not files:
        sys.exit(f"{src_dir} 에 flac 이 없다")

    cfg = GENERATORS[args.generator]
    repo, lic, gsr = cfg["repo"], cfg["license"], cfg["sr"]
    name = args.out_name or f"gen-{args.generator}-{args.source}"
    dst_dir = INTERIM / name
    dst_dir.mkdir(parents=True, exist_ok=True)

    role = args.role or ("FM" if any(k in args.source
                                     for k in ("gugak", "kpop", "music")) else "FS")
    print(f"역할: {role} ({'가짜 음악' if role == 'FM' else '가짜 음성'})")
    print(f"생성기 {args.generator} ({repo}, {lic}, {gsr}Hz) — {cfg['note']}")
    print(f"원본 {len(files)}개 @ {src_dir}")
    t0 = time.time()

    import torch

    if cfg["kind"] == "griffinlim":
        import librosa

        n_fft, hop = 1024, 256

        def resynth(x: torch.Tensor) -> np.ndarray:
            w = x[0].numpy()
            S = np.abs(librosa.stft(w, n_fft=n_fft, hop_length=hop))
            return librosa.griffinlim(S, n_iter=cfg["n_iter"],
                                      hop_length=hop, n_fft=n_fft)

        model = None
    elif cfg["kind"] == "vocos":
        from vocos import Vocos
        model = Vocos.from_pretrained(repo)
        model.eval()

        def resynth(x: torch.Tensor) -> np.ndarray:
            with torch.inference_mode():
                return model.decode(model.feature_extractor(x))[0].numpy()
    else:
        from encodec import EncodecModel
        model = getattr(EncodecModel, repo)()
        model.set_target_bandwidth(cfg["bandwidth"])
        model.eval()
        ch = cfg.get("channels", 1)

        def resynth(x: torch.Tensor) -> np.ndarray:
            # 인코드 → 양자화 → 디코드. 생성 모델의 최종단과 같은 경로다.
            # 48kHz 모델은 스테레오 입력을 받으므로 모노를 복제해 넣고 평균으로 되돌린다.
            xin = x.repeat(ch, 1) if ch > 1 else x
            with torch.inference_mode():
                y = model.decode(model.encode(xin[None]))
            return y[0].mean(0).numpy()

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

            x = torch.from_numpy(resample(wav, sr, gsr))[None]
            out = resample(resynth(x).astype(np.float32), gsr, TARGET_SR)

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
                "role": role,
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
