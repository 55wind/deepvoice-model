"""실제 오디오에 **규정이 REAL 이라고 못 박은 후처리**를 입힌다.

왜 이게 필요한가 (2026-09-01 진단 + 09-02 가설)

  DF-Arena 는 가짜를 놓치지 않는다. 어떤 조건에서도 0.95 이상으로 잡는다.
  오류는 전부 **진짜를 가짜라고 하는 데서** 나온다.

      가짜  asv4-hold        0.9700      진짜  proc-resynth-rs  0.9605  ←
      가짜  sonics-fv-va     0.9693      진짜  asvspoof-real    0.0387

  음성 EER 0.218 이라는 것은 평가셋 진짜의 22% 가 가짜보다 높은 점수를 받는다는
  뜻이다. 그런 진짜는 우리가 잰 것 중 후처리된 오디오 하나뿐이다.

  그런데 우리가 REAL 로 학습시킨 후처리는 **보코더 재합성**(vocos / EnCodec /
  Griffin-Lim)이었다. 규정 문구는 다르다.

      실제 원천 오디오에 **품질 개선 · 잡음 제거 · 음량 조정** 등
      성분을 새로 생성하지 않는 후처리만 적용된 경우는 REAL

  보코더 재합성은 코덱 왕복이지 잡음 제거가 아니다. 아티팩트의 종류가 다르다.
  로컬에서 0.9605 → 0.1218 로 완벽히 고쳤는데 리더보드에서 0.011 밖에 못 얻은
  것이 이걸로 설명된다 — **고친 후처리가 평가셋에 있는 후처리가 아니었다.**

  그래서 규정 문구 그대로 만든다. 전부 기존 성분을 다듬을 뿐 새로 생성하지 않는다.

      denoise    스펙트럴 서브트랙션 (조용한 프레임에서 잡음 추정 후 감산)
      wiener     위너 필터
      gate       노이즈 게이트
      loudness   RMS / 피크 정규화
      compress   다이내믹 레인지 압축 + 리미터
      eq         셸빙 + 피킹 EQ
      highpass   저역 제거 (럼블 컷)
      deess      치찰음 감쇠

  전부 numpy / scipy / librosa 로만 구현한다. 새 의존성을 넣지 않는다 —
  평가 서버에서 돌 코드가 아니라 학습 데이터 생성용이지만, 재현성 때문에도
  기본 스택 안에서 끝내는 게 낫다.

라벨
  **REAL 이다.** 이게 이 스크립트의 요점이다. 가짜를 만드는 게 아니라
  "이런 것도 진짜다" 를 모델에게 가르칠 재료를 만든다.

    python scripts/generate_postproc.py --source aihub-counsel-voice --limit 1200
    python scripts/generate_postproc.py --source aihub-kpop-loop --role RM --limit 1200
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

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")

SR = 16_000
N_FFT, HOP = 1024, 256


# --------------------------------------------------------------- 후처리 종류
# 전부 **기존 성분을 다듬기만** 한다. 새 성분을 만들지 않는다.

def _stft(x):
    import librosa
    return librosa.stft(x, n_fft=N_FFT, hop_length=HOP)


def _istft(S, n):
    import librosa
    return librosa.istft(S, hop_length=HOP, n_fft=N_FFT, length=n)


def denoise(x, rng):
    """스펙트럴 서브트랙션. 에너지가 낮은 10% 프레임을 잡음으로 보고 뺀다."""
    S = _stft(x)
    mag, phase = np.abs(S), np.angle(S)
    frame_e = mag.mean(axis=0)
    quiet = mag[:, frame_e <= np.quantile(frame_e, 0.10)]
    if quiet.size == 0:
        return x
    noise = quiet.mean(axis=1, keepdims=True)
    alpha = float(rng.uniform(1.0, 2.5))          # 과감산 계수
    floor = float(rng.uniform(0.02, 0.15))        # 스펙트럴 플로어
    out = np.maximum(mag - alpha * noise, floor * mag)
    return _istft(out * np.exp(1j * phase), x.size)


def wiener(x, rng):
    """위너 필터. 사후 SNR 로 이득을 만든다."""
    S = _stft(x)
    mag, phase = np.abs(S), np.angle(S)
    frame_e = mag.mean(axis=0)
    quiet = mag[:, frame_e <= np.quantile(frame_e, 0.10)]
    if quiet.size == 0:
        return x
    npow = (quiet ** 2).mean(axis=1, keepdims=True) + 1e-12
    snr = np.maximum((mag ** 2) / npow - 1.0, 0.0)
    gain = snr / (1.0 + snr)
    gain = np.clip(gain, float(rng.uniform(0.05, 0.2)), 1.0)
    return _istft(mag * gain * np.exp(1j * phase), x.size)


def gate(x, rng):
    """노이즈 게이트. 문턱 아래 구간을 부드럽게 눌러 무음으로 만든다."""
    win = int(0.02 * SR)
    pad = (-x.size) % win
    f = np.pad(x, (0, pad)).reshape(-1, win)
    e = np.sqrt((f ** 2).mean(axis=1) + 1e-12)
    th = float(rng.uniform(1.5, 4.0)) * np.quantile(e, 0.10)
    g = (e > th).astype(np.float32)
    # 급격한 게이팅은 클릭을 만든다. 이동평균으로 눕힌다.
    k = np.ones(3) / 3.0
    g = np.convolve(g, k, mode="same")
    return (f * g[:, None]).reshape(-1)[: x.size]


def loudness(x, rng):
    """음량 조정. RMS 를 목표치로 맞추고 필요하면 피크를 제한한다."""
    target = float(rng.uniform(0.03, 0.15))
    cur = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    y = x * (target / cur)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y


def compress(x, rng):
    """다이내믹 레인지 압축. 포락선을 따라 큰 부분만 눌러 평탄하게 만든다."""
    ratio = float(rng.uniform(2.0, 6.0))
    th = float(rng.uniform(0.05, 0.2))
    env = np.abs(x)
    win = max(1, int(0.005 * SR))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    over = env > th
    g = np.ones_like(x)
    g[over] = (th + (env[over] - th) / ratio) / (env[over] + 1e-12)
    y = x * g
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y * (0.95 / peak) if peak > 0.95 else y


def eq(x, rng):
    """셸빙 + 피킹 EQ. 대역별 이득만 바꾼다."""
    from scipy.signal import butter, sosfilt

    y = x.astype(np.float32)
    # 저역 셸프
    fc = float(rng.uniform(80, 300))
    sos = butter(2, fc, btype="low", fs=SR, output="sos")
    y = y + (float(rng.uniform(-0.5, 0.6))) * sosfilt(sos, y)
    # 고역 셸프
    fc = float(rng.uniform(3000, 6500))
    sos = butter(2, fc, btype="high", fs=SR, output="sos")
    y = y + (float(rng.uniform(-0.4, 0.8))) * sosfilt(sos, y)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return (y * (0.95 / peak) if peak > 0.95 else y).astype(np.float32)


def highpass(x, rng):
    """럼블 컷. 저역 잡음을 자른다."""
    from scipy.signal import butter, sosfilt
    fc = float(rng.uniform(60, 200))
    sos = butter(4, fc, btype="high", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def deess(x, rng):
    """치찰음 감쇠. 5~8kHz 가 셀 때만 그 대역을 누른다."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, [5000, min(7900, SR // 2 - 100)], btype="band",
                 fs=SR, output="sos")
    s = sosfilt(sos, x)
    env = np.convolve(np.abs(s), np.ones(int(0.01 * SR)) / int(0.01 * SR),
                      mode="same")
    th = float(rng.uniform(1.5, 3.0)) * np.median(env + 1e-12)
    red = float(rng.uniform(0.3, 0.7))
    g = np.where(env > th, red, 1.0)
    return (x - s + s * g).astype(np.float32)


OPS = {"denoise": denoise, "wiener": wiener, "gate": gate,
       "loudness": loudness, "compress": compress, "eq": eq,
       "highpass": highpass, "deess": deess}


def apply_chain(x, rng, n_ops: int) -> tuple[np.ndarray, str]:
    """실제 후처리는 하나만 걸리지 않는다. 1~3개를 이어 붙인다."""
    names = list(OPS)
    k = int(rng.integers(1, n_ops + 1))
    chosen = rng.choice(names, size=k, replace=False).tolist()
    y = x.astype(np.float32)
    for nm in chosen:
        try:
            y = np.nan_to_num(OPS[nm](y, rng), nan=0.0,
                              posinf=0.0, neginf=0.0).astype(np.float32)
        except Exception:
            continue
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y, "+".join(chosen)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="interim 아래 데이터셋 이름")
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--role", default=None,
                    help="RS 실제음성 | RM 실제음악 | RV 실제노래. "
                         "생략하면 원본 이름으로 추정한다")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--max-ops", type=int, default=3)
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    src_dir = INTERIM / args.source
    if not src_dir.is_dir():
        sys.exit(f"{src_dir} 가 없다. normalize_audio.py 를 먼저 돌릴 것")
    files = sorted(src_dir.rglob("*.flac"))[: args.limit]
    if not files:
        sys.exit(f"{src_dir} 에 flac 이 없다")

    role = args.role or ("RM" if any(k in args.source
                                     for k in ("gugak", "kpop", "music", "fma"))
                         else "RS")
    name = args.out_name or f"proc-real-{args.source}"
    dst_dir = INTERIM / name
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(f"역할: {role}  — **라벨은 REAL 이다**", flush=True)
    print(f"규정: 품질 개선·잡음 제거·음량 조정 등 성분을 새로 생성하지 않는 후처리",
          flush=True)
    print(f"원본 {len(files):,}개 @ {src_dir}", flush=True)

    rng = np.random.default_rng(args.seed)
    rows, t0, tally = [], time.time(), {}
    for i, p in enumerate(files, 1):
        try:
            a, sr = sf.read(str(p), dtype="float32", always_2d=False)
            a = np.asarray(a)
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr != SR:
                import librosa
                a = librosa.resample(a, orig_sr=sr, target_sr=SR,
                                     res_type="soxr_hq")
            y, chain = apply_chain(a, rng, args.max_ops)
            if not np.isfinite(y).all() or y.size == 0:
                continue
            out = dst_dir / f"{i:05d}.flac"
            sf.write(str(out), y, SR, format="FLAC", subtype="PCM_16")
            tally[chain] = tally.get(chain, 0) + 1
            rows.append({
                "path": f"{name}/{out.name}", "dataset": name, "role": role,
                "license": "AIHub-NIA (source) + 후처리만",
                "tier": "A", "duration_s": round(y.size / SR, 3),
                "orig_sr": SR, "orig_channels": 1, "orig_format": "FLAC",
                "chain": chain,
            })
        except Exception:
            print(f"  {p.name} 실패\n{traceback.format_exc()}", flush=True)
        if i % 200 == 0:
            print(f"  {i:,}/{len(files):,}  ({time.time() - t0:.0f}s)", flush=True)

    man = INTERIM / f"{name}.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows):,}개 생성 → {dst_dir}")
    print(f"매니페스트 → {man.name}")
    print("자주 나온 조합:")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {k:34s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
