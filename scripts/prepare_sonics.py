"""SONICS 의 Suno 생성곡을 골라 정규화한다 (role=FV).

왜 필요한가
  음악 축(총점 27%)에서 우리 모델은 실제 평가셋 EER **0.566** 이다. 무작위(0.5)
  보다 나쁘다. 원인은 학습에 쓴 가짜 음악이 실제와 다르기 때문이다.

      1차: 재합성(vocos/EnCodec/Griffin-Lim) — 진짜와 같은 곡의 쌍이라
           보코더 판별만 배웠다. 리더보드 전이 0.
      2차: ACE-Step 을 `no vocals` 로 300곡 — 반주만 있는 가짜라
           보컬 있는 AI 노래를 못 잡았다.

  SONICS 는 **실제 Suno 출력**이다. 흉내가 아니라 원본이고, part_01 하나가
  약 4,900곡(곡당 4분, 약 330시간)으로 자체 생성 300곡(100분)의 200배다.

핵심 주의
  가짜 노래만 대량으로 넣으면 "보컬과 반주가 한 파일에 있으면 가짜" 라는 지름길이
  생긴다. **MUSAN 의 RV(진짜 노래)와 반드시 짝을 맞춰 구성할 것.**
  `scripts/prepare_musan.py` 가 그 짝을 만든다.

곡이 4분이라 그대로 쓰면 한 곡이 학습을 지배한다. 앞머리를 잘라내고(도입부는
무음·페이드인이 많다) 정해진 길이만 취한다.

    python scripts/prepare_sonics.py --workers 6
    python scripts/prepare_sonics.py --dry-run        # 압축 안 풀고 목록만

라이선스: CC-BY-NC-4.0 (SONICS, Rahman et al., arXiv 2408.14080).
2026-08-29 주최측 답변으로 NC 사용이 허용됐다 — docs/license_inquiry.md 참고.
"""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
SRC = Path("E:/dacon236749_data/raw/sonics/extracted/fake_songs")

TARGET_SR = 16_000
NAME = "sonics-fv"
SKIP_HEAD_S = 20.0      # 도입부는 무음·페이드인이 많다
TAKE_S = 30.0           # 곡당 취할 길이
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]
ATTR = "SONICS: Synthetic Or Not (CC BY-NC 4.0), Rahman et al., arXiv 2408.14080"


def resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return x
    try:
        import soxr
        return soxr.resample(x, a, b).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(x, orig_sr=a, target_sr=b).astype(np.float32)


def extract(zips: list[Path], dst: Path, limit: int) -> list[Path]:
    """zip 안의 mp3 를 풀어 놓는다. 이미 있으면 건너뛴다."""
    dst.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".mp3")]
            print(f"  {zp.name}: mp3 {len(names):,}개")
            for n in names:
                if limit and len(out) >= limit:
                    return out
                target = dst / Path(n).name
                if not target.is_file():
                    with z.open(n) as src, target.open("wb") as f:
                        f.write(src.read())
                out.append(target)
    return out


def convert(job: tuple[str, str]) -> dict | None:
    src, stem = job
    import soundfile as sf
    try:
        import librosa
        wav, sr = librosa.load(src, sr=None, mono=True, dtype=np.float32,
                               offset=SKIP_HEAD_S, duration=TAKE_S)
    except Exception:
        return None
    wav = np.asarray(wav)
    if wav.size < 5 * (sr or TARGET_SR):        # 5초도 안 되면 버린다
        return None
    orig_sr = int(sr)
    if orig_sr != TARGET_SR:
        wav = resample(wav, orig_sr, TARGET_SR)
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None

    out_dir = INTERIM / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{stem}.flac"
    sf.write(str(dst), wav.astype(np.float32), TARGET_SR,
             format="FLAC", subtype="PCM_16")
    return {
        "path": f"{NAME}/{stem}.flac", "dataset": NAME, "role": "FV",
        "license": f"CC-BY-NC-4.0 — {ATTR}", "tier": "B",
        "duration_s": round(len(wav) / TARGET_SR, 3),
        "orig_sr": orig_sr, "orig_channels": 1, "orig_format": "MP3",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="곡 수 상한")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(SRC.rglob("*.mp3"))
    if not files:
        sys.exit(f"{SRC} 에 mp3 가 없다. 다운로드·압축해제를 먼저 끝낼 것")
    if args.limit:
        files = files[:args.limit]
    print(f"mp3 {len(files):,}곡  ({SRC})")
    if args.dry_run:
        for f in files[:5]:
            print(f"  예: {f.name}")
        return 0

    jobs = [(str(p), p.stem) for p in files]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(convert, jobs, chunksize=8), 1):
            if r:
                rows.append(r)
            if i % 200 == 0:
                print(f"  {i:,}/{len(jobs):,}", flush=True)

    with (INTERIM / f"{NAME}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    dur = sum(r["duration_s"] for r in rows) / 3600
    print(f"\n{NAME}: {len(rows):,}곡  {dur:.1f}시간  (실패·제외 {len(jobs) - len(rows):,})")
    print(f"  → {INTERIM / (NAME + '.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
