"""말소리를 뗀 **반주 스템**에 ArtifactNet 을 걸면 겹침 파일에서도 사는지.

원곡에 그대로 걸면 말소리가 코덱 흔적을 덮어 -20dB 겹침에서 EER 0.5125 였다.
제출 경로는 이미 demucs 반주 스템을 만든다. 논문도 demucs 분리 후 F1 0.96 을 보고한다.

demucs(GPU) -> 반주 스템 -> 44.1kHz -> 조각 RMS 0.05 -> ArtifactNet(CPU)
비교 대상은 같은 세트의 반주 헤드 v2 점수(bgmtest/scores.json).

    python scripts/check_artifactnet_stem.py --max-seg 3
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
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
    import librosa, onnxruntime as ort, torch
    spec = importlib.util.spec_from_file_location("sub", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); sys.modules["sub"] = S; spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm = S.load_htdemucs_model()
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    cache = BGM / "stems"; cache.mkdir(exist_ok=True)
    meta = json.loads((BGM / "meta.json").read_text(encoding="utf-8"))
    y = np.array([m["MUSIC_FAKE"] for m in meta]); kind = np.array([m["kind"] for m in meta])
    n = SEG * SR_AN
    out = {}
    t0 = time.time()
    for level in ("solo", "db0", "db-10", "db-20"):
        sc = []
        for m in meta:
            f = cache / f"{level}_{m['id']}.npy"
            if f.exists():
                stem = np.load(f)
            else:
                path = str(BGM / level / f"{m['id']}.flac")
                _, stem = S.separate_voice_and_music(path, dm, dev)
                stem = np.asarray(stem, np.float32); np.save(f, stem)
            z = librosa.resample(stem, orig_sr=SR, target_sr=SR_AN).astype(np.float32)
            if z.size < n:
                z = np.tile(z, n // z.size + 1)
            ps = []
            for s0 in list(range(0, z.size - n + 1, n))[: a.max_seg]:
                seg = z[s0:s0 + n]
                r = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                if r < 1e-5:
                    continue
                ps.append(float(np.ravel(sess.run(None, {iname: (seg * (a.rms / r)).astype(np.float32)[None]})[0])[0]))
            ps = np.array(ps, float)
            sc.append(float(np.nanmedian(ps)) if np.isfinite(ps).any() else np.nan)
        out[level] = np.array(sc)
        print(f"  {level} 끝 {(time.time()-t0)/60:.1f}분", flush=True)

    v2 = json.loads((BGM / "scores.json").read_text(encoding="utf-8"))
    songs = np.isin(kind, ["ai_song", "real_song"])
    print(f"\n{'음량':8s} {'스템AN':>7s} {'원곡AN':>7s} {'v2':>7s} {'평균(스템AN+v2)':>15s}  {'노래':>7s} {'연주':>7s}")
    raw = json.loads((BGM / "artifactnet_rms0.05.json").read_text(encoding="utf-8"))
    for k, s in out.items():
        v = np.array(v2[k][0], float); r0 = np.array(raw[k], float)
        sf_ = np.where(np.isfinite(s), s, 0.5); comb = (sf_ + v) / 2
        print(f"{k:8s} {eer(s,y):7.4f} {eer(r0,y):7.4f} {eer(v,y):7.4f} {eer(comb,y):15.4f}  "
              f"{eer(comb[songs],y[songs]):7.4f} {eer(comb[~songs],y[~songs]):7.4f}")
    (BGM / f"artifactnet_stem_rms{a.rms}.json").write_text(json.dumps({k: list(map(float, v)) for k, v in out.items()}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
