"""배경음악 겹침 세트에서 **현재 음악 경로**가 버티는지 — 배포 함수 그대로.

KK안 음악 경로: demucs 반주 스템 -> 가운데 12초 -> MERT 반주 헤드 v2.
음량 단계(단독 / 0 / -10 / -20 dB)별로 음악 EER 과 PANNs 음악 존재 확률을 잰다.
EER 이 음량이 낮아질수록 0.40 근처로 무너지면 평가셋 음악 축 0.4029 의 설명이 된다.

    python scripts/check_bgm_music.py
"""
from __future__ import annotations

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
BGM = ROOT / "data" / "external" / "interim" / "bgmtest"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s); s, y = s[ok], y[ok]
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def main() -> int:
    import torch
    spec = importlib.util.spec_from_file_location("sub", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); sys.modules["sub"] = S; spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((BGM / "meta.json").read_text(encoding="utf-8"))
    panns, vi, mi = S.load_panns_model(dev)
    dm = S.load_htdemucs_model()
    mert = S.MertMusicModel(dev)
    if mert.model is None:
        sys.exit("음악 헤드 로드 실패")
    y = np.array([m["MUSIC_FAKE"] for m in meta]); kind = np.array([m["kind"] for m in meta])
    res = {}
    t0 = time.time()
    for level in ("solo", "db0", "db-10", "db-20"):
        sc, mp = [], []
        for m in meta:
            path = str(BGM / level / f"{m['id']}.flac")
            try:
                audio = S.load_audio(path)
                mp.append(S.predict_presence(panns, vi, mi, audio)[1])
                _, music = S.separate_voice_and_music(path, dm, dev)
                sc.append(mert.music_fake(music))
            except Exception as exc:
                if "cuda" in str(exc).lower():
                    print(f"CUDA 오류로 중단: {path} — {exc}"); return 1
                sc.append(float("nan")); mp.append(float("nan"))
        res[level] = (np.array(sc, float), np.array(mp, float))
        print(f"  {level} 끝 ({time.time()-t0:.0f}s)", flush=True)

    song = np.isin(kind, ["ai_song", "real_song"])
    print(f"\n{'음량':8s} {'음악EER':>8s} {'노래끼리':>8s} {'연주끼리':>8s}  {'음악존재 중앙':>10s}  "
          f"{'AI 적발':>7s} {'진짜 오탐':>8s}")
    for level, (sc, mp) in res.items():
        print(f"{level:8s} {eer(sc, y):8.4f} {eer(sc[song], y[song]):8.4f} {eer(sc[~song], y[~song]):8.4f}  "
              f"{np.nanmedian(mp):10.3f}  {np.nanmean(sc[y==1] > 0.5):7.1%} {np.nanmean(sc[y==0] > 0.5):8.1%}")
    print("\n리더보드 음악 축 실측 0.4029")
    (BGM / "scores.json").write_text(json.dumps({k: [list(map(float, v[0])), list(map(float, v[1]))]
                                                 for k, v in res.items()}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
