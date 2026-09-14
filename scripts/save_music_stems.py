"""음악 반주 스템(demucs, 가운데 12초)을 **디스크에 한 번만** 저장한다.

왜 (2026-09-14)
  음악 헤드 v2 는 검증 EER 0.2137 로 목표(0.15)에 못 미쳤다. 다음은 표현을
  바꿔 보는 것(MERT 층별, MERT-330M, 통계 풀링)인데, 지금 캐시는 MERT-95M
  마지막 층 평균만 저장해서 **표현을 바꿀 때마다 demucs 를 다시 돈다**(곡당 약
  1.2초, 4,000곡이면 80분). 스템을 저장해 두면 표현 시험은 회당 10~15분이다.

무엇을 저장하는가
  이미 검증된 v2 선택을 그대로 쓴다 — 비교가 공정해야 한다.
      mert_song_music_v2_train      2,400  (Suno · FMC 3종 / FMA연주 · K-pop · MUSAN)
      mert_song_music_v2_val        1,100  (Udio · FMC 2종 / FMA노래 · K-pop · 국악)
      mert_song_music_v2fma_train     277  (사람 노래, 검증과 겹치지 않음)
      mert_song_music_v2musan_train   226  (사람 노래)

  전처리는 scripts/cache_music_stems.py 의 instrumental() 과 같다.

GPU 가 불안정하다(이틀간 전원 차단 7회). --max-items 로 끊고, CUDA 오류가 나면
그 자리에서 멈춘다. 이미 저장된 파일은 건너뛴다.

    python scripts/save_music_stems.py --max-items 300
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
FEATS = ROOT / "data" / "external" / "feats"
OUT = INTERIM / "stems12"
SOURCES = [("song_music_v2", "train"), ("song_music_v2", "val"),
           ("song_music_v2fma", "train"), ("song_music_v2musan", "train")]
SR, CROP = 16000, 12.0


def build_manifest():
    rows = []
    for tag, split in SOURCES:
        man = json.loads((FEATS / f"mert_{tag}_{split}" / "manifest.json").read_text(encoding="utf-8"))
        for r in man:
            stem = OUT / split / r["dataset"] / (Path(r["path"]).stem + ".flac")
            rows.append({"path": r["path"], "dataset": r["dataset"], "role": r["role"],
                         "MUSIC_FAKE": int(r["MUSIC_FAKE"]), "split": split,
                         "stem": str(stem.relative_to(INTERIM)).replace("\\", "/")})
    paths = [r["stem"] for r in rows]
    if len(set(paths)) != len(paths):
        sys.exit("스템 경로가 겹친다 — 파일명 충돌")
    tr = {r["path"] for r in rows if r["split"] == "train"}
    va = {r["path"] for r in rows if r["split"] == "val"}
    if tr & va:
        sys.exit(f"학습·검증 원본이 {len(tr & va)}개 겹친다")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args()

    rows = build_manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    def settled(r):
        # 읽을 수 없는 원본은 .fail 표식을 남겨 **완료로 친다**. 안 그러면 묶음
        # 실행기가 영원히 "남은 1개" 를 돌린다.
        d = INTERIM / r["stem"]
        return d.is_file() or d.with_suffix(".fail").is_file()
    todo = [r for r in rows if not settled(r)]
    print(f"스템 {len(rows):,}개 중 남은 {len(todo):,}개", flush=True)
    if not todo:
        print("complete")
        return 0
    if a.max_items:
        todo = todo[:a.max_items]

    import librosa
    import soundfile as sf
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    spec = importlib.util.spec_from_file_location("cms", ROOT / "scripts" / "cache_music_stems.py")
    cms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cms)

    torch.backends.cudnn.enabled = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dm = get_model("htdemucs").cpu().eval()
    t0 = time.time()
    for n, r in enumerate(todo, 1):
        try:
            x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32", always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            k = int(CROP * SR)
            if x.size > k:
                s0 = (x.size - k) // 2
                x = x[s0:s0 + k]
            inst = cms.instrumental(np.asarray(x, np.float32), dm, torch, torchaudio,
                                    apply_model, dev)
            dst = INTERIM / r["stem"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dst), inst.astype(np.float32), SR, format="FLAC")
        except Exception as exc:
            if "cuda" in str(exc).lower():
                print(f"CUDA 오류로 중단: {r['path']} — {exc}", flush=True)
                return 1
            print(f"skip {r['path']}: {type(exc).__name__}: {exc}", flush=True)
            f = (INTERIM / r["stem"]).with_suffix(".fail")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        if n % 50 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)}  {el/n:.2f}s/곡", flush=True)
    left = sum(not settled(r) for r in rows)
    print(f"chunk done; 남은 {left}" if left else "complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
