"""ArtifactNet 이 **말소리가 섞인** 음악에서도 버티는지 (CPU).

v2val(음악만) 에서는 RMS 0.05 로 맞추면 EER 0.1810, 반주 헤드와 평균하면 0.1429 였다.
평가셋 음악 파일의 상당수는 말소리가 섞여 있다(구조 역산상 음악 존재 700 중 400 이 혼합).
scripts/make_bgm_testset.py 의 160곡 x (단독 · 0 · -10 · -20 dB) 로 확인한다.

    python scripts/check_artifactnet_bgm.py --rms 0.05 --max-seg 3
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
BGM = ROOT / "data" / "external" / "interim" / "bgmtest"
ONNX = ROOT / "data" / "external" / "models" / "artifactnet" / "artifactnet_v94_full.onnx"
SR, SR_AN, SEG = 16000, 44100, 4


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int); ok = np.isfinite(s); s, y = s[ok], y[ok]
    o = np.argsort(-s, kind="mergesort"); t = y[o]; nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr))); return float((fnr[i] + fpr[i]) / 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rms", type=float, default=0.05)
    ap.add_argument("--max-seg", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import librosa, soundfile as sf, onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    meta = json.loads((BGM / "meta.json").read_text(encoding="utf-8"))
    y = np.array([m["MUSIC_FAKE"] for m in meta]); kind = np.array([m["kind"] for m in meta])
    n = SEG * SR_AN
    out = {}
    t0 = time.time()
    for level in ("solo", "db0", "db-10", "db-20"):
        sc = []
        for m in meta:
            x, sr = sf.read(str(BGM / level / f"{m['id']}.flac"), dtype="float32", always_2d=False)
            x = np.asarray(x); x = x.mean(axis=1) if x.ndim > 1 else x
            z = librosa.resample(x, orig_sr=sr, target_sr=SR_AN).astype(np.float32)
            if z.size < n:
                z = np.tile(z, n // z.size + 1)
            ps = []
            for s0 in list(range(0, z.size - n + 1, n))[: a.max_seg]:
                seg = z[s0:s0 + n]
                r = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                if r < 1e-5:
                    continue
                seg = (seg * (a.rms / r)).astype(np.float32)
                ps.append(float(np.ravel(sess.run(None, {iname: seg[None]})[0])[0]))
            ps = np.array(ps, float)
            sc.append(float(np.nanmedian(ps)) if np.isfinite(ps).any() else np.nan)
        out[level] = np.array(sc)
        print(f"  {level} 끝 {(time.time()-t0)/60:.1f}분", flush=True)
    songs = np.isin(kind, ["ai_song", "real_song"])
    print(f"\n{'음량':8s} {'EER':>7s} {'노래':>7s} {'연주':>7s}  {'AI적발':>7s} {'진짜오탐':>8s}  (v2: .325/.363/.363/.375)")
    for k, s in out.items():
        print(f"{k:8s} {eer(s,y):7.4f} {eer(s[songs],y[songs]):7.4f} {eer(s[~songs],y[~songs]):7.4f}  "
              f"{np.nanmean(s[y==1]>0.5):7.1%} {np.nanmean(s[y==0]>0.5):8.1%}")
    (BGM / f"artifactnet_rms{a.rms}.json").write_text(json.dumps({k: list(map(float, v)) for k, v in out.items()}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
