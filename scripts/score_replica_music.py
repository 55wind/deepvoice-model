"""복제본 채점 3단계 — **음악 축만**. 캐시된 반주 스템으로 헤드·ArtifactNet 을 각각 덤프.

왜 (2026-09-16)
  평가셋 음악 EER 0.4029 — 세 축 중 제일 나쁘고 ADS 가중치는 0.3 이다.
  지금 제출(mert_stem_an)은 **v5 헤드 + ArtifactNet 혼합** 두 변경이 한 덩어리다.
  둘을 따로 저장해 어느 쪽이 기여하는지 CPU 에서 가른다.

  ArtifactNet 은 코덱 아티팩트 탐지기다. 대회 규정은 "후처리만 적용된 것은 REAL"
  이므로 재인코딩된 진짜 음원을 FAKE 로 뒤집을 위험이 있다. 그걸 직접 잰다.
  제출과 같은 조건(음성 존재 <= 0.5 인 파일에만 적용)을 그대로 따른다.

  1단계가 먼저 돌아야 한다.

    python scripts/score_replica_music.py --tag r2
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
    mert = S.MertMusicModel(device)
    artifact = S.ArtifactNetMusic()
    sonics = S.SonicsMusicModel(device)
    print("MERT v5 · ArtifactNet · SONICS 로드 완료", flush=True)

    out_path = rep / "music_dump.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0, done = time.time(), 0
    for k, p in enumerate(files, 1):
        if p.stem in out:
            continue
        m = meta[p.stem]
        ma, _ = sf.read(str(stems / f"{p.stem}_m.flac"), dtype="float32", always_2d=False)
        ma = np.asarray(ma, np.float32)
        head = mert.music_fake(ma)                       # 반주 스템 + v5 헤드
        raw = S.load_audio(p)
        an = artifact.music_fake(raw) if m["vp"] <= S.PRESENCE_TH else None
        son = sonics.music_fake(raw) if (m["vp"] > S.PRESENCE_TH
                                         and m["mp"] > S.PRESENCE_TH) else None
        out[p.stem] = {"head": None if head is None else float(head),
                       "an": None if an is None else float(an),
                       "sonics": None if son is None else float(son),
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
