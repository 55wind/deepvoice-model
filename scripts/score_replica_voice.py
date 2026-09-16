"""복제본 채점 2단계 — **음성 축만**. 캐시된 스템을 읽어 창별 점수를 덤프한다.

왜 (2026-09-16)
  운영진 답변 Q2·Q3: "일부 구간이라도 FAKE 면 해당 성분은 FAKE".
  지금 제출은 창 점수를 presence 가중 **평균**한다. 10개 창 중 1개만 TTS 면
  평균이 10배로 희석한다. 그 파일의 정답은 1 이다.

  창별 점수를 그대로 저장해두면 집계 방식(평균·상위분위수·max·top-k)을
  **GPU 없이 numpy 로** 전부 비교할 수 있다. GPU 는 이 한 번만 쓴다.

  1단계(cache_replica_stems.py)가 먼저 돌아야 한다.

  제출 script.py 의 RAW_VOICE_WHEN_NO_MUSIC 을 그대로 따른다 — 음악이 없으면
  분리 스템이 아니라 원본을 넣는다. 조건이 다르면 비교가 무의미하다.

    python scripts/score_replica_voice.py --tag r2 --limit 0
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import soundfile as sf
    import torch

    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)

    rep = ROOT / "data" / "external" / "interim" / "replica" / a.tag
    stems = rep / "stems"
    meta = json.loads((rep / "stem_meta.json").read_text(encoding="utf-8"))
    files = sorted((rep / "audio").glob("*.flac"))
    if a.limit:
        files = files[: a.limit]
    print(f"{a.tag}: {len(files):,}개", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_model, fake_index = S.load_df_arena_model(device)
    antidf = S.AntiDeepfakeModel(device)
    pool = S.VoicePoolHead(df_model.backbone, antidf, device)
    if pool.model is None:
        sys.exit("음성 헤드 로드 실패")
    print("DF-Arena · AntiDeepfake · 음성 헤드 로드 완료", flush=True)

    out_path = rep / "voice_dump.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0, done = time.time(), 0
    for k, p in enumerate(files, 1):
        if p.stem in out:
            continue
        m = meta[p.stem]
        # 제출과 같은 입력 선택
        if S.RAW_VOICE_WHEN_NO_MUSIC and m["mp"] <= S.PRESENCE_TH:
            va = S.load_audio(p)
        else:
            va, _ = sf.read(str(stems / f"{p.stem}_v.flac"), dtype="float32", always_2d=False)
            va = np.asarray(va, np.float32)
        sw = pool.fake_windows(va)
        emb = pool.fake(va)                      # 임베딩 평균 경로(II·JJ안)
        out[p.stem] = {"sw": None if sw is None else np.asarray(sw, float).tolist(),
                       "pw": m["vw"], "emb": None if emb is None else float(emb),
                       "vp": m["vp"], "mp": m["mp"]}
        done += 1
        if done % 25 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(files)}  {el/done:.2f}s/파일  "
                  f"남은 {el/done*(len(files)-k)/60:.0f}분", flush=True)
            out_path.write_text(json.dumps(out), encoding="utf-8")
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"완료 {len(out):,}개 → {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
