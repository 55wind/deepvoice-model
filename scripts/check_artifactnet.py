"""ArtifactNet(ONNX, CC BY-NC 4.0)이 **16 kHz 로 떨어진 음원**에서도 AI 음악을 잡는지 (CPU).

왜 (2026-09-16)
  ArtifactNet 은 신경망 코덱(RVQ) 복원 흔적을 잡아 **처음 보는 생성기 22종**에서 F1 0.98,
  demucs 분리 후에도 0.96 이라고 보고한다. 그런데 입력이 44.1 kHz 전대역이고 논문이
  "낮은 표본율에서는 흔적이 약해진다" 를 한계로 적었다. 평가셋은 **16 kHz 로 표준화**
  돼 있다. 이 모델을 쓸지는 16 kHz 입력에서 버티느냐로 정해진다.

  우리 풀(interim)은 전부 16 kHz 로 정규화돼 있어 평가셋과 조건이 같다.

세트 — v2 검증 목록(학습에 안 쓴 쪽)
  AI    Udio(SONICS) · FMC mustango · stableaudio
  진짜  FMA 노래(보컬) · K-pop 루프 · 국악
  --stem 이면 제출 경로처럼 demucs 반주 스템에 건다(느리다, 여기선 기본 끔).

    python scripts/check_artifactnet.py --n 400
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
ONNX = EXT / "models" / "artifactnet" / "artifactnet_v94_full.onnx"
SR_IN, SR_AN, SEG = 16000, 44100, 4


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s); s, y = s[ok], y[ok]
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seg", type=int, default=6)
    ap.add_argument("--rms", type=float, default=0.0,
                    help="조각마다 RMS 를 이 값으로 맞춘다. 0=원래 음량. "
                         "모델이 음량에 극도로 민감하다(같은 조각 RMS 0.10 -> 0.92, 0.02 -> 0.0007) "
                         "그리고 원래 음량이 크면 nan 이 난다(2026-09-16 실측)")
    ap.add_argument("--out-tag", default="")
    a = ap.parse_args()

    import librosa
    import onnxruntime as ort
    import soundfile as sf

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"입력 {iname} {sess.get_inputs()[0].shape} → 출력 {sess.get_outputs()[0].shape}")

    man = json.loads((EXT / "feats" / "mert_song_music_v2_val" / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(916)
    by = {}
    for r in man:
        by.setdefault(r["dataset"], []).append(r)
    per = max(1, a.n // len(by))
    pick = [g[i] for g in by.values() for i in rng.permutation(len(g))[:per]]
    print(f"표본 {len(pick)}: " + ", ".join(f"{k} {min(per, len(v))}" for k, v in by.items()), flush=True)

    scores, seg_med = [], []
    t0 = time.time()
    for k, r in enumerate(pick, 1):
        x, sr = sf.read(str(EXT / "interim" / r["path"]), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR_IN:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR_IN)
        y = librosa.resample(x, orig_sr=SR_IN, target_sr=SR_AN).astype(np.float32)
        n = SEG * SR_AN
        if y.size < n:
            y = np.tile(y, n // y.size + 1)
        starts = list(range(0, y.size - n + 1, n))[: a.max_seg]
        ps = []
        for s0 in starts:
            seg = y[s0:s0 + n]
            if a.rms > 0:
                r = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                if r < 1e-5:
                    continue
                seg = seg * (a.rms / r)
            ps.append(float(np.ravel(sess.run(None, {iname: seg.astype(np.float32)[None]})[0])[0]))
        ps = np.array(ps, float)
        scores.append(float(np.nanmedian(ps)) if np.isfinite(ps).any() else float("nan"))
        if k % 50 == 0:
            print(f"  {k}/{len(pick)}  {(time.time()-t0)/k:.2f}s/곡", flush=True)

    s = np.array(scores); yv = np.array([r["MUSIC_FAKE"] for r in pick]); ds = np.array([r["dataset"] for r in pick])
    print(f"\nArtifactNet 16kHz 입력  EER {eer(s, yv):.4f}   (반주 헤드 v2 같은 검증 0.2137)")
    for d in sorted(set(ds)):
        m = ds == d
        print(f"  {d:26s} {'AI' if yv[m][0] else '진짜':4s} {int(m.sum()):4d}  중앙 {np.nanmedian(s[m]):.4f}  P>0.5 {(s[m] > 0.5).mean():5.1%}")
    songs = np.isin(ds, ["sonics-fv", "fma-rv"])
    print(f"  노래끼리 {eer(s[songs], yv[songs]):.4f}   연주끼리 {eer(s[~songs], yv[~songs]):.4f}")
    (EXT / "feats" / f"artifactnet_v2val{a.out_tag}.json").write_text(
        json.dumps([{"path": r["path"], "score": float(v)} for r, v in zip(pick, s)]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
