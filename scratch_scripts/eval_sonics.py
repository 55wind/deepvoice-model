"""SONICS SpecTTTra 를 우리 검증셋에 제로샷으로 돌린다.

주의: 이 수치는 채택 근거가 아니다(로컬 검증은 12회 틀렸다). 모델이 제대로
돌아가는지, 그리고 **학습에서 못 본 생성기**에도 반응하는지만 본다.
"""
import argparse, csv, json, os, sys, time
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, os.path.abspath("vendor/sonics_src"))
from sonics.models.hf_model import HFAudioClassifier

SR = 16000
ROOT = "data/external/generated"


def eer(s, y):
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def find(split, i):
    d = os.path.join(ROOT, split)
    for ext in (".flac", ".wav", ".mp3", ".ogg"):
        p = os.path.join(d, i + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val4")
    ap.add_argument("--repo", default="awsaf49/sonics-spectttra-alpha-120s")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.backends.cudnn.enabled = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = HFAudioClassifier.from_pretrained(a.repo).to(dev).eval()
    print(f"{a.repo}  {sum(p.numel() for p in m.parameters())/1e6:.1f}M", flush=True)

    rows = list(csv.DictReader(open(f"{ROOT}/{a.split}_labels.csv", encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    sc, t0 = np.full(len(rows), np.nan), time.time()
    for k, r in enumerate(rows):
        try:
            x, sr = sf.read(find(a.split, r["ID"]), dtype="float32", always_2d=False)
            x = np.asarray(x)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            x = x[: int(a.max_sec * SR)].astype(np.float32)
            if x.size < SR:
                x = np.tile(x, int(SR / max(x.size, 1)) + 1)[:SR]
            with torch.inference_mode():
                o = m(torch.from_numpy(x)[None].to(dev))
            sc[k] = float(torch.sigmoid(o).flatten()[0])
        except Exception as e:
            print(f"  건너뜀 {r['ID']}: {type(e).__name__}: {e}", flush=True)
        if (k + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(rows)}  {el/(k+1)*1000:.0f}ms/개  "
                  f"남은 {(len(rows)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    ok = ~np.isnan(sc)
    src = np.array([(r.get("music_dataset") or r.get("voice_dataset") or "-") for r in rows])
    mp = np.array([r["MUSIC_PRESENT"] == "1" for r in rows])
    mf = np.array([int(r["MUSIC_FAKE"]) for r in rows])
    ff = np.array([int(r["FILE_FAKE"]) for r in rows])

    sel = ok & mp
    print(f"\n음악 존재 {sel.sum()}개  음악 EER {eer(sc[sel], mf[sel]):.4f}   (현재 실제 0.3796)")
    print(f"전체 {ok.sum()}개      파일 EER {eer(sc[ok], ff[ok]):.4f}   (현재 실제 0.3117)")

    # 생성기별 — SONICS 는 suno/udio 로 학습됐다. acestep 은 **못 본 생성기**다.
    print(f"\n{'출처':28s} {'라벨':5s} {'n':>5s}  중앙 P(AI)")
    for d in sorted(set(src[sel]), key=lambda z: -np.median(sc[sel & (src == z)])):
        s2 = sel & (src == d)
        print(f"{d:28s} {'가짜' if mf[s2][0] else '진짜':5s} {int(s2.sum()):5d}  "
              f"{np.median(sc[s2]):.4f}")

    for hold in ("gen-acestep-music-val", "gen-acestep-music", "sonics-udio"):
        s3 = sel & ((src == hold) | (mf == 0))
        if (src == hold).sum():
            print(f"\n{hold} 만 가짜로: EER {eer(sc[s3], mf[s3]):.4f}  (n={int(s3.sum())})")

    if a.out:
        json.dump({r["ID"]: (None if np.isnan(sc[i]) else sc[i])
                   for i, r in enumerate(rows)}, open(a.out, "w"))
        print("저장", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
