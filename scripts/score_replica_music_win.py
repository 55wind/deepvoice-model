"""음악 헤드를 **창 단위로** 걸고 창별 음악 존재 확률을 같이 저장한다.

왜 (2026-09-18)
  음악 헤드는 반주 스템의 **가운데 12초만** 한 번 본다(crop_sec=12). 음악이 어디
  있는지는 안 본다. r2 에서 갈라보니
      진짜 음악이 말 **다음에** 나오는(순차) 파일   오탐 33.8%
      진짜 음악이 말 **밑에** 깔린(동시) 파일       오탐  2.9%
  순차 파일의 가운데는 말 구간에 걸리기 쉽고, 거기 반주 스템은 **분리 찌꺼기**다.
  공식 설명에 순차 혼합이 평가셋에 있다고 적혀 있다.

  음성 축의 유일한 LB 상승(KK안)이 "존재 확률로 창 가중" 이었다. 같은 걸 음악에 건다.
  창별 점수와 존재 확률을 저장해두면 집계 방식 비교는 CPU 로 끝난다.

    python scripts/score_replica_music_win.py --tag r2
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
WIN, HOP = 12.0, 4.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r2")
    a = ap.parse_args()

    import librosa
    import soundfile as sf
    import torch

    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    SR = S.AUDIO_SAMPLE_RATE

    rep = ROOT / "data" / "external" / "interim" / "replica" / a.tag
    files = sorted((rep / "audio").glob("*.flac"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panns, vidx, midx = S.load_panns_model(device)
    mert = S.MertMusicModel(device)
    print(f"{a.tag}: {len(files):,}개  PANNs·MERT 로드 완료 ({device})", flush=True)

    out_path = rep / "music_win.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0, done = time.time(), 0
    for k, p in enumerate(files, 1):
        if p.stem in out:
            continue
        raw = S.load_audio(p)
        # PANNs 4.04초 창별 음악 확률 (predict_presence_windows 와 같은 창)
        starts = list(S.get_segment_starts(raw.size))
        segs = [librosa.resample(S.extract_segment(raw, s0), orig_sr=SR,
                                 target_sr=S.PANNS_SAMPLE_RATE, res_type="soxr_hq") for s0 in starts]
        pred, _ = panns.inference(np.stack(segs))
        mw = pred[:, midx].max(axis=1).astype(float)
        seg_c = np.array([s0 / SR + S.SEGMENT_SECONDS / 2 for s0 in starts]) if hasattr(S, "SEGMENT_SECONDS") \
            else np.array([s0 / SR + 2.02 for s0 in starts])
        stem, _ = sf.read(str(rep / "stems" / f"{p.stem}_m.flac"), dtype="float32", always_2d=False)
        stem = np.asarray(stem, np.float32)
        n = int(WIN * SR)
        if stem.size <= n:
            wins = [(0, stem.size)]
        else:
            wins = [(s, s + n) for s in range(0, stem.size - n + 1, int(HOP * SR))]
            if wins[-1][1] < stem.size:
                wins.append((stem.size - n, stem.size))
        ws, wp = [], []
        for s, e in wins:
            v = mert.music_fake(stem[s:e])
            ws.append(np.nan if v is None else float(v))
            c = (seg_c >= s / SR) & (seg_c <= e / SR)
            wp.append(float(mw[c].mean()) if c.any() else float(mw.max()))
        out[p.stem] = {"center": mert.music_fake(stem), "ws": ws, "wp": wp,
                       "mw": mw.tolist(), "dur": raw.size / SR}
        done += 1
        if done % 100 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(files)}  {el/done:.2f}s/파일  남은 {el/done*(len(files)-k)/60:.0f}분", flush=True)
            out_path.write_text(json.dumps(out), encoding="utf-8")
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"완료 {len(out):,}개 -> {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
