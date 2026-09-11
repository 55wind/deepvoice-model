"""부분 합성 학습셋을 만든다. DF-Arena 가 **아예 못 하는 것**을 가르치기 위해서다.

왜 (2026-09-02 측정)
```
전체가 가짜 (통짜 ElevenLabs)   EER 0.0100
22.7초 중 1~3초만 가짜          EER 0.4000      40배
```
  겹쳐 훑어도 0.38 이 한계다. 분할 문제가 아니라 **4.04초 창에 가짜가 일부만
  들어 있으면 모델이 반응하지 않는 것**이다. 통짜 발화로만 학습됐기 때문이다.

  평가셋 음성 EER 0.218 은 가짜의 절반쯤이 부분 합성이면 그대로 설명된다
  (0.218 ≈ 0.47×0.010 + 0.53×0.40). 주관이 국립과학수사연구원인 것도 같은 방향이다.

**창 단위 라벨이 핵심이다**
  파일에 가짜 구간이 있어도, 그 구간이 안 걸린 창은 **진짜**다. 파일 라벨을 모든
  창에 그대로 주면 모델이 진짜 창을 가짜로 배운다 — 오경보를 새로 만드는 셈이다.

  창 안에 들어온 가짜 비율로 라벨을 정한다.

      겹친 비율 >= FAKE_TH      가짜
      겹친 비율 <= REAL_TH      진짜
      그 사이                   버린다 (경계가 모호해 학습을 흐린다)

구성
  바탕(진짜)  KsponSpeech 한국어 + ASVspoof bonafide 영어
  삽입(가짜)  ElevenLabs TTS(최신) + ASVspoof 공격(2019)
              두 세대를 섞어야 한쪽에만 맞춰지지 않는다
  삽입 길이   0.7~3.5초, 파일당 1~2군데
  음량        주변에 맞춘다. 안 맞추면 '조용하면 가짜' 를 배운다

  홀드아웃: train 은 ASVspoof train 공격(A01~A06), val 은 eval 공격(A07~A19)과
  ElevenLabs 를 쓴다. 생성기가 겹치지 않는다.

    python scripts/make_partial.py --split train --n 1500
    python scripts/make_partial.py --split val   --n 400
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
KSPON = DATA / "aihub" / "aihub-korean-speech" / "10.한국어음성" / "eval"
ELEVEN = DATA / "raw" / "elevenlabs" / "elevenlabs_dataset.zip"
PARQUET = DATA / "raw" / "asvspoof2019-hf" / "data"
OUT = DATA / "generated"

SR, SEG = 16_000, 64_600
FAKE_TH, REAL_TH = 0.35, 0.02      # 창 안 가짜 비율 기준


def load_kspon(n: int, rng) -> list[np.ndarray]:
    files = sorted(KSPON.rglob("*.pcm"))
    pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
    out = []
    for i in pick:
        raw = files[int(i)].read_bytes()
        a = np.frombuffer(raw[:len(raw) // 2 * 2],
                          dtype="<i2").astype(np.float32) / 32768.0
        if a.size > SR // 2:
            out.append(a)
    return out


def load_eleven(n: int, rng) -> list[np.ndarray]:
    import librosa
    import soundfile as sf

    z = zipfile.ZipFile(ELEVEN)
    names = [m for m in z.namelist() if m.lower().endswith(".wav")]
    pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
    out = []
    for i in pick:
        a, sr = sf.read(io.BytesIO(z.read(names[int(i)])), dtype="float32",
                        always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr != SR:
            a = librosa.resample(a, orig_sr=SR if sr == SR else sr,
                                 target_sr=SR, res_type="soxr_hq")
        if a.size > SR:
            out.append(a)
    return out


def load_asv(split: str, want_spoof: bool, n: int, rng) -> list[np.ndarray]:
    import pyarrow.parquet as pq
    import soundfile as sf

    t = pq.read_table(PARQUET / f"{split}-00000-of-00001.parquet",
                      columns=["system_id"])
    sids = t.column("system_id").to_pylist()
    idx = [i for i, s in enumerate(sids)
           if (s != "-") == want_spoof]
    pick = sorted(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist())
    col = pq.read_table(PARQUET / f"{split}-00000-of-00001.parquet",
                        columns=["audio"]).column("audio")
    out = []
    for i in pick:
        a, _ = sf.read(io.BytesIO(col[i].as_py()["bytes"]), dtype="float32",
                       always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if a.size > SR // 2:
            out.append(a)
    return out


def level(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    rx = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    rr = float(np.sqrt(np.mean(ref ** 2) + 1e-12))
    return (x * (rr / rx)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--hop", type=int, default=SEG // 2)
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import soundfile as sf

    rng = np.random.default_rng(args.seed + (0 if args.split == "train" else 7))
    name = f"partial_{args.split}"
    dst = OUT / name
    dst.mkdir(parents=True, exist_ok=True)

    print(f"바탕 자료 적재…", flush=True)
    base_ko = load_kspon(args.n * 6, rng)
    # 홀드아웃: train 은 A01~A06(train 스플릿), val 은 A07~A19(test 스플릿)
    asv_split = "train" if args.split == "train" else "test"
    base_en = load_asv(asv_split, False, args.n * 2, rng)
    ins_asv = load_asv(asv_split, True, args.n * 2, rng)
    ins_el = load_eleven(args.n, rng) if args.split == "val" else []
    if args.split == "train":
        # train 에도 최신 TTS 를 절반 넣되 val 과 겹치지 않게 뒤쪽을 쓴다
        allel = load_eleven(args.n * 2, rng)
        ins_el = allel[len(allel) // 2:]
    print(f"  한국어 {len(base_ko)} / 영어진짜 {len(base_en)} / "
          f"ASV공격 {len(ins_asv)} / ElevenLabs {len(ins_el)}", flush=True)

    rows, bi_ko, bi_en = [], 0, 0
    t0 = time.time()
    for k in range(args.n):
        # 바탕 만들기: 한국어 이어붙이기 또는 영어 이어붙이기
        use_ko = rng.random() < 0.6
        src = base_ko if use_ko else base_en
        bi = bi_ko if use_ko else bi_en
        want = int(rng.uniform(8, 30) * SR)
        chunks, got = [], 0
        while got < want and bi < len(src):
            c = src[bi]; bi += 1
            chunks.append(c); got += c.size
        if use_ko:
            bi_ko = bi
        else:
            bi_en = bi
        if got < 6 * SR:
            continue
        base = np.concatenate(chunks)[:want]

        is_fake_file = rng.random() < 0.55
        mask = np.zeros(base.size, dtype=bool)
        y = base.copy()
        kinds = []
        if is_fake_file:
            for _ in range(int(rng.integers(1, 3))):
                pool = ins_el if (ins_el and rng.random() < 0.5) else ins_asv
                if not pool:
                    continue
                f = pool[int(rng.integers(len(pool)))]
                d = int(rng.uniform(0.7, 3.5) * SR)
                if f.size < d:
                    f = np.tile(f, d // f.size + 1)
                s0 = int(rng.integers(0, max(1, f.size - d)))
                pos = int(rng.integers(0, max(1, y.size - d)))
                y[pos:pos + d] = level(f[s0:s0 + d], base[pos:pos + d])
                mask[pos:pos + d] = True
                kinds.append("el" if pool is ins_el else "asv")
            if not mask.any():
                is_fake_file = False

        tid = f"{name.upper()}_{k:06d}"
        sf.write(str(dst / f"{tid}.flac"), y, SR, format="FLAC",
                 subtype="PCM_16")

        # 창 단위 라벨. 파일 라벨을 그대로 뿌리지 않는다.
        last = max(0, y.size - SEG)
        for s in list(range(0, last + 1, args.hop)) + ([last] if last % args.hop else []):
            frac = float(mask[s:s + SEG].mean()) if mask.any() else 0.0
            if FAKE_TH > frac > REAL_TH:
                continue                       # 애매한 창은 버린다
            rows.append({"ID": tid, "start": int(s),
                         "SEG_FAKE": 1 if frac >= FAKE_TH else 0,
                         "FILE_FAKE": int(is_fake_file),
                         "frac": round(frac, 4),
                         "lang": "ko" if use_ko else "en",
                         "ins": "+".join(kinds) or "-",
                         "dur_s": round(y.size / SR, 2)})
        if (k + 1) % 200 == 0:
            print(f"  {k + 1:,}/{args.n:,}  ({time.time() - t0:.0f}s)", flush=True)

    man = OUT / f"{name}_windows.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    nf = sum(r["SEG_FAKE"] for r in rows)
    files = len({r["ID"] for r in rows})
    print(f"\n{files:,}파일 / 창 {len(rows):,}개  "
          f"가짜창 {nf:,} ({nf / len(rows):.1%}) / 진짜창 {len(rows) - nf:,}")
    print(f"→ {dst}")
    print(f"→ {man.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
