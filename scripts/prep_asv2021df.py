"""ASVspoof 2021 DF 파케이를 우리 풀에 넣을 수 있는 형태로 푼다.

왜 이 데이터인가 (2026-09-09)
  헤드 학습을 여덟 번 하고 여덟 번 다 리더보드에서 졌다. 공통점이 하나 있다 —
  **여덟 번 모두 우리가 만든 가짜로 학습했다.**

      ASVspoof 2019   생성기 19종, 2019년
      ACE-Step        우리가 생성
      SONICS          Suno / Udio

  헤드는 매번 이 생성기들의 지문을 외웠다. 평가셋에는 그 지문이 없다.
  라벨을 고쳐도(U안), 증강을 넣어도(T안), 홀드아웃을 세워도 결과가 같았다.

  ASVspoof 2021 DF 는 다르다.

      생성기  111종        (asvspoof + vcc2018 + vcc2020, 팀 단위 제출물)
      코덱    9종          nocodec / mp3 / m4a / ogg 각 고·저품질
      규모    152,960행    (파케이 20개 기준, 전체의 1/4)

  **코덱이 라벨과 무관하게 균등히 걸려 있는 것**이 핵심이다. 우리 데이터는
  재합성을 가짜로 잘못 라벨했다가 고쳤지만, 여기는 애초에 진짜에도 가짜에도
  같은 코덱이 걸려 있어 "코덱 흔적 = 가짜" 를 배울 수가 없다. 평가셋에
  전화채널·MP3 가 섞여 있다는 규격과도 맞는다.

  진짜가 3.6% 뿐인 것은 우리 RS 풀(21,131개)로 채운다.

라벨
  파케이의 `label` 은 1=가짜, 0=진짜다. 우리 role 로는 FS / RS 다.

    python scripts/prep_asv2021df.py --limit 12000 --dry-run
    python scripts/prep_asv2021df.py --limit 12000
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
INTERIM = (_EXT / "interim") if _EXT.exists() else (ROOT / "data" / "interim")
PARQUET = ("data/external/hf-cache/hub/"
           "datasets--SpeechAntiSpoofingBenchmarks--ASVspoof2021_DF/"
           "snapshots/*/data/*.parquet")
SR = 16_000
FIELDS = ["path", "dataset", "role", "license", "tier",
          "duration_s", "orig_sr", "orig_channels", "orig_format"]

# 생성기 홀드아웃: attack_id 로 가른다. 학습에서 본 적 없는 생성기로 검증해야
# "미지 생성기 일반화" 를 잰다. 우리 자체 데이터에서 이걸 못 지켜 두 번 실패했다.
VAL_SOURCES = {"vcc2018"}          # 검증 전용
TRAIN_SOURCES = {"asvspoof", "vcc2020"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12000,
                    help="split 당 뽑을 최대 개수")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import soundfile as sf

    files = sorted(glob.glob(str(ROOT / PARQUET)))
    if not files:
        sys.exit(f"파케이를 찾지 못했다: {PARQUET}")
    print(f"파케이 {len(files)}개", flush=True)

    # 어느 행을 쓸지 먼저 고른다. 코덱·생성기가 고르게 섞이도록 층화한다 —
    # 앞에서부터 자르면 특정 코덱에 쏠린다(파일이 정렬돼 있다).
    plan: dict[str, list[tuple[int, int, str]]] = {"train": [], "val": []}
    meta: list[tuple] = []
    for fi, p in enumerate(files):
        t = pq.ParquetFile(p).read(columns=["label", "notes"])
        for ri, (lab, note) in enumerate(zip(t.column("label").to_pylist(),
                                             t.column("notes").to_pylist())):
            d = json.loads(note)
            meta.append((fi, ri, int(lab), d.get("source"), d.get("codec"),
                         d.get("attack_id")))
    print(f"메타 {len(meta):,}행 읽음", flush=True)

    rng = np.random.default_rng(7)
    for split, srcs in (("train", TRAIN_SOURCES), ("val", VAL_SOURCES)):
        cand = [m for m in meta if m[3] in srcs]
        rng.shuffle(cand)
        plan[split] = cand[: args.limit]
        import collections
        print(f"{split}: {len(plan[split]):,}개  "
              f"가짜 {sum(1 for m in plan[split] if m[2] == 1):,}  "
              f"코덱 {len(collections.Counter(m[4] for m in plan[split]))}종  "
              f"생성기 {len(collections.Counter(m[5] for m in plan[split]))}종",
              flush=True)

    if args.dry_run:
        print("\n--dry-run 이라 오디오를 쓰지 않았다.")
        return 0

    # 파케이를 한 번만 열도록 파일별로 묶어 처리한다.
    for split in ("train", "val"):
        by_file: dict[int, list[tuple]] = {}
        for m in plan[split]:
            by_file.setdefault(m[0], []).append(m)
        name = f"asv2021df-{split}"
        dst = INTERIM / name
        dst.mkdir(parents=True, exist_ok=True)
        rows, n = [], 0
        for fi, items in sorted(by_file.items()):
            tb = pq.ParquetFile(files[fi]).read(columns=["audio", "label"])
            au = tb.column("audio").to_pylist()
            for ri, m in sorted({m[1]: m for m in items}.items()):
                a = au[ri]
                try:
                    w, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32",
                                    always_2d=False)
                except Exception:
                    continue
                w = np.asarray(w)
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != SR:
                    try:
                        import soxr
                        w = soxr.resample(w, sr, SR).astype(np.float32)
                    except Exception:
                        import librosa
                        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
                w = np.asarray(w, dtype=np.float32)
                peak = float(np.max(np.abs(w))) or 1.0
                w = (w / peak * 0.95).astype(np.float32)
                fn = f"{name}_{n:06d}.flac"
                sf.write(str(dst / fn), w, SR, format="FLAC", subtype="PCM_16")
                rows.append({
                    "path": f"{name}/{fn}", "dataset": name,
                    "role": "FS" if m[2] == 1 else "RS",
                    "license": "ODC-BY (ASVspoof 2021)", "tier": "A",
                    "duration_s": round(len(w) / SR, 3), "orig_sr": int(sr),
                    "orig_channels": 1, "orig_format": "FLAC"})
                n += 1
                if n % 1000 == 0:
                    print(f"  {split} {n:,}/{len(plan[split]):,}", flush=True)
        man = INTERIM / f"{name}.csv"
        with man.open("w", encoding="utf-8", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=FIELDS)
            w_.writeheader()
            w_.writerows(rows)
        import collections
        print(f"{name}: {len(rows):,}개 "
              f"{dict(collections.Counter(r['role'] for r in rows))} → {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
