"""음성 점수 집계 방식 회귀 시험 — **배포 함수 그대로** 쓴다.

  embed_mean       VoicePoolHead.fake()           (II·JJ안)
  presence_wmean   fake_windows() x predict_presence_windows() 가중평균 (KK안)

세트
  A 깨끗한 한국어 말소리만 (검증 쪽): 상담음성 100 · Zeroth 50 · Kspon 50 진짜 /
    MLAAD 안 본 TTS 4종 100 가짜. 평가셋엔 말소리만 있는 파일도 있으니 여기서
    **나빠지면 안 된다.**
  B 순차 혼합 240개 (scripts/make_seq_testset.py) — 개선이 재현되는지.

패스를 둘로 나눈다(PANNs·demucs -> DF-Arena·AntiDeepfake). 분리 결과는 캐시한다.

    python scripts/check_voice_agg.py
"""
from __future__ import annotations

import csv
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
INTERIM = ROOT / "data" / "external" / "interim"
SEQ = INTERIM / "seqtest"
CACHE = INTERIM / "voiceagg_cache"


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
    CACHE.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(914)
    rows = list(csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8")))
    def take(pred, n):
        g = [r for r in rows if pred(r)]
        return [g[i] for i in rng.permutation(len(g))[:n]]
    A = (take(lambda r: r["dataset"] == "aihub-counsel-voice", 100) +
         take(lambda r: r["dataset"] == "zeroth-korean", 50) +
         take(lambda r: r["dataset"] == "aihub-korean-speech", 50) +
         take(lambda r: r["dataset"].startswith("mlaad-ko-"), 100))
    items = [("A", str(INTERIM / r["path"]), int(r["role"] == "FS"), r["dataset"]) for r in A]
    meta = json.loads((SEQ / "meta.json").read_text(encoding="utf-8"))
    items += [("B", str(SEQ / "seq" / f"{m['id']}.flac"), m["VOICE_FAKE"], m["kind"]) for m in meta]
    print(f"A {len(A)}  B {len(meta)}", flush=True)

    t0 = time.time()
    panns, vi, mi = S.load_panns_model(dev)
    dm = S.load_htdemucs_model()
    for k, (_, path, _, _) in enumerate(items):
        f = CACHE / f"{k:04d}.npz"
        if f.exists():
            continue
        audio = S.load_audio(path)
        _, _, vw = S.predict_presence_windows(panns, vi, mi, audio)
        voice, _ = S.separate_voice_and_music(path, dm, dev)
        np.savez(f, vw=vw, voice=voice.astype(np.float32))
        if (k + 1) % 60 == 0:
            print(f"  분리 {k+1}/{len(items)}  {(time.time()-t0)/(k+1):.1f}s", flush=True)
    del panns, dm; gc.collect(); torch.cuda.empty_cache()

    df, _ = S.load_df_arena_model(dev)
    antidf = S.AntiDeepfakeModel(dev)
    vh = S.VoicePoolHead(df.backbone, antidf, dev)
    old, new = [], []
    t1 = time.time()
    for k, _ in enumerate(items):
        z = np.load(CACHE / f"{k:04d}.npz")
        voice, vw = z["voice"], z["vw"]
        old.append(vh.fake(voice))
        sw = vh.fake_windows(voice)
        n = min(len(sw), len(vw))
        sw, pw = sw[:n], vw[:n]
        new.append(float((sw * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(sw.mean()))
        if (k + 1) % 60 == 0:
            print(f"  음성 {k+1}/{len(items)}  {(time.time()-t1)/(k+1):.2f}s", flush=True)

    old, new = np.array(old, float), np.array(new, float)
    grp = np.array([i[0] for i in items]); y = np.array([i[2] for i in items]); ds = np.array([i[3] for i in items])
    print(f"\n{'세트':28s} {'n':>4s}  {'embed_mean':>10s}  {'presence_wmean':>14s}")
    for name, m in (("A 깨끗한 한국어 말소리", grp == "A"), ("B 순차 혼합 전체", grp == "B"),
                    ("B 말+연주", (grp == "B") & np.isin(ds, ["ai_inst", "real_inst"])),
                    ("B 말+노래", (grp == "B") & np.isin(ds, ["ai_song", "real_song"]))):
        print(f"{name:28s} {int(m.sum()):4d}  {eer(old[m], y[m]):10.4f}  {eer(new[m], y[m]):14.4f}")
    print(f"\nA 진짜 오탐(P>0.5)  embed_mean {(old[(grp=='A')&(y==0)]>0.5).mean():.1%}  "
          f"presence_wmean {(new[(grp=='A')&(y==0)]>0.5).mean():.1%}")
    print(f"A 가짜 적발(P>0.5)  embed_mean {(old[(grp=='A')&(y==1)]>0.5).mean():.1%}  "
          f"presence_wmean {(new[(grp=='A')&(y==1)]>0.5).mean():.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
