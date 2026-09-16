"""음악 헤드 v6 용 **후처리 증강** 오디오를 만든다 (CPU 전용).

왜 (2026-09-17)
  학습 구성을 보면 가짜는 21개 생성기 4,298개인데 **진짜는 5개 도메인 1,503개**이고
  압축된 진짜가 하나도 없다. 평가셋은 확장자가 MP3/WAV/FLAC 혼합이고, 규정은
  "후처리만 적용된 경우는 REAL" 이다. 지금 모델은 "낯설면 가짜" 를 배우기 좋은 구성이다.

  진짜에 MP3/OGG 를 입혀 **압축된 진짜도 진짜**라고 배우게 한다. 동시에 가짜 일부에도
  같은 코덱을 입힌다 — 안 그러면 모델이 "코덱 흔적 = 진짜" 라는 반대 지름길을 판다.

  라벨은 원본과 같다. 후처리는 라벨을 바꾸지 않는다(대회 규정).

    python scripts/render_codec_aug.py --real-var 2 --fake-n 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
FEATS, INTERIM = EXT / "feats", EXT / "interim"
DEST = INTERIM / "codec_aug"
SR = 16000
# (이름, 포맷, compression_level)  — libsndfile 로 낸다. ffmpeg 이 이 머신에 없다.
VARIANTS = [("mp3hi", "MP3", 0.0), ("mp3lo", "MP3", 0.9), ("ogg", "OGG", 0.4)]
REAL_SRC = ["mert_song_music_v2_train", "mert_song_music_v2fma_train",
            "mert_song_music_v2musan_train"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-var", type=int, default=2, help="진짜 1곡당 변형 개수")
    ap.add_argument("--fake-n", type=int, default=1000, help="코덱을 입힐 가짜 곡 수")
    ap.add_argument("--seed", type=int, default=2026917)
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    rng = np.random.default_rng(a.seed)
    tmp = Path(tempfile.mkdtemp())
    DEST.mkdir(parents=True, exist_ok=True)

    def codec(x, fmt, lvl):
        p = tmp / ("t.mp3" if fmt == "MP3" else "t.ogg")
        sf.write(str(p), x, SR, format=fmt, compression_level=lvl)
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        y = np.asarray(y, np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y if sr == SR else librosa.resample(y, orig_sr=sr, target_sr=SR)

    def load(p):
        q = Path(p)
        x, sr = sf.read(str(q if q.is_absolute() else INTERIM / q),
                        dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = (x if sr == SR else librosa.resample(x, orig_sr=sr, target_sr=SR)).astype(np.float32)
        keep = 30 * SR                      # 학습은 가운데 12초만 쓴다. 통곡 인코딩은 낭비다
        if x.size > keep:
            s0 = (x.size - keep) // 2
            x = x[s0:s0 + keep]
        return x

    items = []
    # --- 진짜 쪽 ---
    real = []
    for d in REAL_SRC:
        for r in json.loads((FEATS / d / "manifest.json").read_text(encoding="utf-8")):
            if int(r.get("MUSIC_FAKE", 0)) == 0:
                real.append(r)
    print(f"진짜 원본 {len(real):,}곡 x 변형 {a.real_var}")
    # --- 가짜 쪽 ---
    fake = [r for r in json.loads((FEATS / "mitem_v5_train_ai" / "manifest.json")
                                  .read_text(encoding="utf-8"))]
    fake = [fake[i] for i in rng.permutation(len(fake))[: a.fake_n]]
    print(f"가짜 원본 {len(fake):,}곡 x 변형 1")

    plan = ([(r, 0) for r in real] * 1)
    todo = []
    for r in real:
        for v in rng.permutation(len(VARIANTS))[: a.real_var]:
            todo.append((r, int(v), 0))
    for r in fake:
        todo.append((r, int(rng.integers(0, len(VARIANTS))), 1))
    print(f"렌더 대상 {len(todo):,}개", flush=True)

    ok = fail = 0
    for k, (r, vi, lab) in enumerate(todo, 1):
        name, fmt, lvl = VARIANTS[vi]
        src = r.get("path") or r.get("id")
        stem = Path(str(src)).stem[-50:]
        out = DEST / f"{name}_{lab}_{stem}_{k:05d}.flac"
        if out.exists():
            ok += 1
            continue
        try:
            x = load(src)
            if x.size < SR:
                raise ValueError("1초 미만")
            y = codec(x, fmt, lvl)
            sf.write(str(out), y, SR, format="FLAC")
            items.append({"id": out.stem, "path": str(out), "MUSIC_FAKE": int(lab),
                          "domain": f"codec-{name}", "speech": None, "level_db": None})
            ok += 1
        except Exception:
            fail += 1
        if k % 250 == 0:
            print(f"  {k}/{len(todo)}  성공 {ok} 실패 {fail}", flush=True)
            (FEATS / "items_v6_codec.json").write_text(
                json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (FEATS / "items_v6_codec.json").write_text(
        json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"완료 성공 {ok:,} 실패 {fail:,} -> items_v6_codec.json ({len(items):,}개)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
