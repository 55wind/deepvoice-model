"""DF-Arena 의 SSL 앞단을 **한 번만** 돌려 conformer 입력을 디스크에 캐시한다.

왜 이렇게 하나
  DF-Arena 1B 는 이렇게 생겼다.

      ssl_model  Wav2Vec2 XLS-R 1B   ~965M   ← 얼린다
      attn_scores + fc0              ~2.6K   ← 얼린다 (층별 가중치)
      first_bn + selu                        ← 학습
      conformer  4 encoders          185.3M  ← 학습. 실제 분류기다

  앞의 두 덩어리를 얼리면 conformer 입력(`fullfeature`, 201x1280)까지가 **상수**다.
  한 번 계산해서 저장해두면 그 다음부터 GPU 가 필요 없다.

  이게 왜 중요하냐면 **이 카드는 30분 넘게 물고 있으면 튄다**. 2026-09-01 에
  "CUDA error: unknown error" 를 두 번 봤고 두 번째는 단독 실행이었다. 학습을
  몇 시간 돌리는 구조는 이 카드에서 성립하지 않는다. 무거운 GPU 작업을 한 번의
  이어받기 가능한 추출로 몰아넣고, 그 뒤 학습은 캐시만 읽는다.

  덤으로 **제로샷 기준선이 공짜다.** 같은 캐시에 사전학습 conformer 를 그대로
  돌리면 그게 제로샷이다. 파인튜닝과 완전히 같은 입력으로 비교된다.

생성기 홀드아웃
  ASVspoof2019 LA 는 공격 집합이 겹치지 않게 설계돼 있다.

      train / validation   A01~A06   (6종)
      test                 A07~A19   (13종)

  자체 모델을 세 번 학습해 세 번 다 리더보드에서 무너진 이유가 **검증셋에 미지의
  생성기가 없었다는 것**이다. 학습에 안 쓴 13종으로만 검증한다.

라벨 주의
  이 HF 데이터셋은 key 0 = bonafide, 1 = spoof 다.
  DF-Arena config 는 label2id {"bonafide": 1, "spoof": 0} 으로 **반대**다.
  여기서는 DF-Arena 쪽에 맞춘다 — 저장하는 라벨은 spoof=0, bonafide=1.

    python scripts/cache_ssl_feats.py                 # 기본 부분표집
    python scripts/cache_ssl_feats.py --shard-size 250
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
PARQUET = DATA / "raw" / "asvspoof2019-hf" / "data"
MODEL_DIR = DATA / "raw" / "dacon-open" / "baseline" / "model"
DF_DIR = MODEL_DIR / "df_arena_1b"
OUT = DATA / "feats" / "asvspoof_min"

SR = 16_000
SEG = 64_600          # eval_baseline.py 와 같은 값. 4.0375초
T_FRAMES = 201        # wav2vec2 스트라이드 320 기준
D_EMB = 1280

# 학습에 쓸 공격(A01~A06)과 검증에만 쓸 공격(A07~A19). 겹치지 않는다.
TRAIN_SPLIT, HOLD_SPLIT = "train", "test"


def extract_segment(a: np.ndarray) -> np.ndarray:
    """맨 앞 한 구간. 짧으면 되풀이해 채운다(eval_baseline 과 같은 규칙)."""
    if a.size < SEG:
        return np.tile(a, SEG // a.size + 1)[:SEG].astype(np.float32)
    return a[:SEG].astype(np.float32, copy=False)


def build_manifest(args) -> list[dict]:
    """어떤 파일을 캐시할지 먼저 정한다. 추출 도중에 목록이 바뀌면 이어받기가 깨진다."""
    import pyarrow.parquet as pq

    rng = np.random.default_rng(args.seed)
    man: list[dict] = []
    plan = [(TRAIN_SPLIT, "train", args.train_bona, args.train_per_attack),
            (HOLD_SPLIT, "holdout", args.hold_bona, args.hold_per_attack)]

    for split, role, n_bona, n_per in plan:
        t = pq.read_table(PARQUET / f"{split}-00000-of-00001.parquet",
                          columns=["audio_file_name", "system_id", "key"])
        names = t.column("audio_file_name").to_pylist()
        sids = t.column("system_id").to_pylist()

        by: dict[str, list[int]] = {}
        for i, sid in enumerate(sids):
            by.setdefault(sid, []).append(i)

        for sid, idxs in sorted(by.items()):
            want = n_bona if sid == "-" else n_per
            take = idxs if len(idxs) <= want else \
                rng.choice(idxs, size=want, replace=False).tolist()
            for i in sorted(take):
                man.append({
                    "split": split, "role": role, "row": int(i),
                    "name": names[i], "attack": sid,
                    # DF-Arena 규약에 맞춘다: spoof=0, bonafide=1
                    "label": 1 if sid == "-" else 0,
                })

    man.sort(key=lambda r: (r["split"], r["row"]))
    return man


def load_backbone(device):
    import torch

    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing
    import os
    cwd = Path.cwd()
    os.chdir(DF_DIR)
    try:
        m = DF_Arena_1B_Antispoofing.from_pretrained(
            str(DF_DIR), local_files_only=True, low_cpu_mem_usage=True)
    finally:
        os.chdir(cwd)
    return m.to(device).eval().backbone


def full_feature(bb, x):
    """backbone.forward 를 conformer 직전까지만 따라간다.

    first_bn 은 **적용하지 않는다** — 학습 대상이라 캐시에 구워 넣으면 안 된다.
    """
    import torch

    with torch.inference_mode():
        out = bb.ssl_model(x.unsqueeze(0))
        y0, full = bb.get_attenF1D(out.hidden_states)   # (B,L,D), (B,L,T,D)
        y0 = bb.sig(bb.fc0(y0))
        y0 = y0.view(y0.shape[0], y0.shape[1], y0.shape[2], -1)
        full = torch.sum(full * y0, dim=1)              # (B,T,D)
    return full


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--train-bona", type=int, default=2580)
    ap.add_argument("--train-per-attack", type=int, default=1000)
    ap.add_argument("--hold-bona", type=int, default=2000)
    ap.add_argument("--hold-per-attack", type=int, default=200)
    ap.add_argument("--seed", type=int, default=311)
    ap.add_argument("--cudnn", dest="no_cudnn", action="store_false",
                    help="cuDNN 을 쓴다(기본은 끔)")
    ap.set_defaults(no_cudnn=True)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    import pyarrow.parquet as pq

    # CPU 를 묶는다. 물리 8코어에서 torch 기본값(intra-op 8 + interop 8)이면
    # WDDM 드라이버 스레드가 굶어 GPU 명령이 타임아웃한다 → "CUDA error:
    # unknown error". 2026-09-01 에 세 번 봤다.
    _th = int(os.environ.get("OMP_NUM_THREADS") or 0)
    if _th > 0:
        torch.set_num_threads(_th)
        try:
            torch.set_num_interop_threads(_th)
        except RuntimeError:
            pass
        print(f"CPU 스레드 {_th} 로 제한", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"

    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        print(f"기존 목록 사용: {len(man):,}개", flush=True)
    else:
        man = build_manifest(args)
        man_path.write_text(json.dumps(man), encoding="utf-8")
        print(f"목록 작성: {len(man):,}개 → {man_path.name}", flush=True)

    n_sh = (len(man) + args.shard_size - 1) // args.shard_size
    todo = [k for k in range(n_sh) if not (OUT / f"shard_{k:04d}.done").is_file()]
    gb = len(man) * T_FRAMES * D_EMB * 2 / 1024**3
    print(f"샤드 {n_sh}개 중 {len(todo)}개 남음  (예상 {gb:.1f} GB)", flush=True)
    if not todo:
        print("이미 전부 있다")
        return 0

    # cuDNN 을 끈다. 2026-09-01 에 wav2vec2 의 conv1d 프론트엔드에서
    # CUDNN_STATUS_EXECUTION_FAILED 가 되풀이됐다. 이 카드는 디스플레이에 물려
    # 있고 크롬·디스코드가 이용률 50% 를 쓰는 중이라 경합이 있다. conv 는 전체
    # 연산의 작은 부분(나머지는 트랜스포머 행렬곱)이라 네이티브 구현으로
    # 우회해도 속도 손실이 작다.
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
        print("cuDNN 끔 — conv 를 네이티브로 돌린다", flush=True)
    else:
        torch.backends.cudnn.benchmark = False

    device = args.device if torch.cuda.is_available() else "cpu"
    bb = load_backbone(device)
    print(f"backbone 로드 완료 device={device}", flush=True)

    # 오디오 열은 무겁다(test 만 4.5GB). 통째로 들고 있지 말고 **쓸 행만** 남긴다.
    # 부분표집이 13k 안팎이라 이러면 1GB 아래로 떨어진다.
    audio_cache: dict[str, dict[int, bytes]] = {}

    def audio_bytes(split: str, row: int) -> bytes:
        if split not in audio_cache:
            want = sorted({r["row"] for r in man if r["split"] == split})
            print(f"  {split} 오디오 {len(want):,}행 적재…", flush=True)
            col = pq.read_table(PARQUET / f"{split}-00000-of-00001.parquet",
                                columns=["audio"]).column("audio")
            audio_cache[split] = {i: col[i].as_py()["bytes"] for i in want}
        return audio_cache[split][row]

    t0 = time.time()
    for j, k in enumerate(todo, 1):
        lo, hi = k * args.shard_size, min((k + 1) * args.shard_size, len(man))
        rows = man[lo:hi]
        buf = np.zeros((len(rows), T_FRAMES, D_EMB), dtype=np.float16)

        for i, r in enumerate(rows):
            raw = audio_bytes(r["split"], r["row"])
            a, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            a = np.asarray(a)
            if a.ndim > 1:
                a = a.mean(axis=1)
            assert sr == SR, f"{r['name']} 이 {sr}Hz 다"
            x = torch.from_numpy(extract_segment(a)).to(device)
            f = full_feature(bb, x)[0]                 # (T,D)
            buf[i] = f.detach().to(torch.float16).cpu().numpy()

        np.save(OUT / f"shard_{k:04d}.npy", buf)
        (OUT / f"shard_{k:04d}.done").write_text("ok", encoding="utf-8")
        el = time.time() - t0
        left = (len(todo) - j) * el / j / 60
        print(f"  샤드 {k:04d} 저장 ({j}/{len(todo)}, 남은 {left:.0f}분)", flush=True)

    print(f"완료 — {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
