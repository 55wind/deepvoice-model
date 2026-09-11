"""MUSAN 을 역할별로 갈라 정규화한다.

왜 전용 스크립트인가
  `configs/datasets.yaml` 에서 musan 의 role 은 [RS, RM, NOISE] 다. 한 아카이브
  안에 speech / music / noise 가 섞여 있어서, 디렉토리별로 역할을 달리 줘야 한다.

  더 중요한 것은 **music/*/ANNOTATIONS 에 곡별 보컬 유무가 적혀 있다**는 점이다.
  이걸로 진짜 음악을 둘로 가른다.

      보컬 있음  →  RV  (진짜 노래: 보컬+반주 한 파일)
      보컬 없음  →  RM  (진짜 반주)

왜 RV 가 필요한가
  SONICS 로 **가짜 노래**(Suno 생성곡)를 대량 확보하는데, 진짜 노래가 없으면
  모델이 "보컬과 반주가 한 파일에 있으면 가짜" 라는 지름길을 배운다.
  같은 실수를 이미 두 번 했다.

      1차: 재합성 가짜가 진짜와 같은 곡의 쌍  → 보코더 판별만 배움 (전이 0)
      2차: ACE-Step 을 `no vocals` 로 생성    → 실제 음악 EER 0.566 (무작위보다 나쁨)

  AI Hub K-pop 의 `Vocal&Melody` 카테고리는 이름과 달리 클라리넷이고 32개뿐이라
  RV 를 채우지 못한다. MUSAN 이 유일한 공급원이다.

    python scripts/prepare_musan.py --workers 6
    python scripts/prepare_musan.py --dry-run      # 주석만 읽고 분포 확인

라이선스: MUSAN 은 CC BY 4.0 (OpenSLR SLR17, Snyder et al.). tier A.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
SRC = Path("E:/dacon236749_data/raw/musan/extracted")

TARGET_SR = 16_000
MIN_SEC = 1.0
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]
ATTR = "MUSAN corpus (CC BY 4.0), Snyder et al., OpenSLR SLR17"

# 셋으로 나눈다. noise 는 지금 레시피에 역할이 없어 건너뛴다
# (나중에 증강용으로 쓸 수 있어 매니페스트만 남긴다).
SUBSETS = {"speech": "RS", "music": None, "noise": "NOISE"}
# 이 배포본에는 noise/ 가 없다 (music/ speech/ 만). 없으면 건너뛴다.


def resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return x
    try:
        import soxr
        return soxr.resample(x, a, b).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(x, orig_sr=a, target_sr=b).astype(np.float32)


def read_vocal_map(music_root: Path) -> dict[str, bool]:
    """music/*/ANNOTATIONS 에서 파일별 보컬 유무를 읽는다.

    형식이 배포본마다 조금씩 다르므로 공백으로 나눈 뒤 Y/N 토큰을 찾는다.
    첫 필드는 파일 ID (예: music-fma-0000).
    """
    vocal: dict[str, bool] = {}
    for ann in sorted(music_root.rglob("ANNOTATIONS")):
        for line in ann.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            flag = None
            for tok in parts[1:]:
                t = tok.strip().upper()
                if t in ("Y", "N", "YES", "NO"):
                    flag = t.startswith("Y")
                    break
            if flag is not None:
                vocal[parts[0]] = flag
    return vocal


def convert(job: tuple[str, str, str]) -> dict | None:
    src, rel, role = job
    import soundfile as sf
    p = Path(src)
    try:
        info = sf.info(str(p))
        wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:
        return None
    wav = np.asarray(wav)
    ch = 1 if wav.ndim == 1 else wav.shape[1]
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != TARGET_SR:
        wav = resample(wav, int(sr), TARGET_SR)
    if len(wav) < MIN_SEC * TARGET_SR:
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return None

    dst = INTERIM / "musan" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), wav.astype(np.float32), TARGET_SR,
             format="FLAC", subtype="PCM_16")
    return {
        "path": f"musan/{rel}", "dataset": "musan", "role": role,
        "license": f"CC-BY-4.0 — {ATTR}", "tier": "A",
        "duration_s": round(len(wav) / TARGET_SR, 3),
        "orig_sr": int(sr), "orig_channels": ch,
        "orig_format": info.format if hasattr(info, "format") else p.suffix[1:].upper(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="역할당 상한 (점검용)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = SRC / "musan" if (SRC / "musan").is_dir() else SRC
    if not root.is_dir():
        sys.exit(f"{root} 가 없다. 압축을 먼저 풀 것")

    vocal = read_vocal_map(root / "music")
    print(f"보컬 주석 {len(vocal)}곡  (보컬 있음 {sum(vocal.values())} / "
          f"없음 {len(vocal) - sum(vocal.values())})")

    jobs: list[tuple[str, str, str]] = []
    counts: dict[str, int] = {}
    for sub, fixed_role in SUBSETS.items():
        d = root / sub
        if not d.is_dir():
            print(f"  {sub}/ 없음 — 건너뜀")
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in AUDIO_EXTS:
                continue
            if fixed_role is None:                    # music: 주석으로 가른다
                role = "RV" if vocal.get(p.stem, False) else "RM"
            else:
                role = fixed_role
            if args.limit and counts.get(role, 0) >= args.limit:
                continue
            counts[role] = counts.get(role, 0) + 1
            jobs.append((str(p), f"{sub}/{p.stem}.flac", role))

    print("역할별 개수:")
    for r, c in sorted(counts.items()):
        print(f"  {r:<6} {c:>6,}")
    if args.dry_run:
        return 0

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(convert, jobs, chunksize=16), 1):
            if r:
                rows.append(r)
            if i % 500 == 0:
                print(f"  {i:,}/{len(jobs):,}", flush=True)

    # 역할별로 매니페스트를 나눠 쓴다. compose_dataset 은 dataset 단위로 고르므로
    # 역할이 섞이면 --fake-datasets 로 홀드아웃을 걸 수 없다.
    by_role: dict[str, list[dict]] = {}
    for r in rows:
        by_role.setdefault(r["role"], []).append(r)
    for role, rs in sorted(by_role.items()):
        name = f"musan-{role.lower()}"
        for r in rs:
            r["dataset"] = name
        with (INTERIM / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rs)
        dur = sum(x["duration_s"] for x in rs) / 3600
        print(f"{name}: {len(rs):,}개  {dur:.1f}시간  → {name}.csv")

    print(f"\n총 {len(rows):,}개 (실패·제외 {len(jobs) - len(rows):,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
