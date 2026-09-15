"""전화채널을 입힌 한국어 음성에서 음성·파일 점수가 버티는지 — 배포 함수 그대로.

scripts/make_tel_testset.py 가 만든 clean / tel 두 벌(각 400개)을 KK안과 같은 경로로
통과시킨다: PANNs 창별 존재 -> demucs 보컬 스템 -> 음성 헤드 창별 점수 가중평균.

보는 것
  음성 EER            clean 대 tel
  가짜 적발률(P>0.5)   전화채널 가짜를 여전히 가짜로 부르나
  진짜 오탐률          전화채널을 입힌 스튜디오 진짜를 가짜로 부르나
  묶음별 중앙 P(가짜)

    python scripts/check_tel_voice.py
"""
from __future__ import annotations

import gc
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
TEL = ROOT / "data" / "external" / "interim" / "teltest"
CACHE = TEL / "cache"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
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
    meta = json.loads((TEL / "meta.json").read_text(encoding="utf-8"))
    CACHE.mkdir(exist_ok=True)
    items = [(v, m) for v in ("clean", "tel") for m in meta]

    t0 = time.time()
    panns, vi, mi = S.load_panns_model(dev)
    dm = S.load_htdemucs_model()
    for k, (v, m) in enumerate(items):
        f = CACHE / f"{v}_{m['id']}.npz"
        if f.exists():
            continue
        path = str(TEL / v / f"{m['id']}.flac")
        try:
            audio = S.load_audio(path)
            _, _, vw = S.predict_presence_windows(panns, vi, mi, audio)
            voice, _ = S.separate_voice_and_music(path, dm, dev)
            np.savez(f, vw=vw, voice=voice.astype(np.float32))
        except Exception as exc:
            if "cuda" in str(exc).lower():
                print(f"CUDA 오류로 중단: {path} — {exc}"); return 1
            raise
        if (k + 1) % 100 == 0:
            print(f"  분리 {k+1}/{len(items)}  {(time.time()-t0)/(k+1):.1f}s", flush=True)
    del panns, dm; gc.collect(); torch.cuda.empty_cache()

    df, _ = S.load_df_arena_model(dev)
    antidf = S.AntiDeepfakeModel(dev)
    vh = S.VoicePoolHead(df.backbone, antidf, dev)
    P = {"clean": [], "tel": []}
    for k, (v, m) in enumerate(items):
        z = np.load(CACHE / f"{v}_{m['id']}.npz")
        sw = vh.fake_windows(z["voice"]); pw = z["vw"]
        n = min(len(sw), len(pw)); sw, pw = sw[:n], pw[:n]
        P[v].append(float((sw * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(sw.mean()))
        if (k + 1) % 100 == 0:
            print(f"  음성 {k+1}/{len(items)}", flush=True)

    y = np.array([m["VOICE_FAKE"] for m in meta]); g = np.array([m["group"] for m in meta])
    print(f"\n{'':22s} {'clean':>8s} {'tel':>8s}")
    print(f"{'음성 EER':22s} {eer(P['clean'], y):8.4f} {eer(P['tel'], y):8.4f}")
    for name in ("fake_tts", "real_studio", "real_phone"):
        k = g == name
        c, t = np.array(P["clean"])[k], np.array(P["tel"])[k]
        lab = "가짜 적발" if name == "fake_tts" else "진짜 오탐"
        print(f"{name:12s} {lab:8s}  {(c > 0.5).mean():7.1%}  {(t > 0.5).mean():7.1%}   "
              f"중앙 {np.median(c):.4f} -> {np.median(t):.4f}")
    (TEL / "scores.json").write_text(json.dumps(P), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
