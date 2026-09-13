"""새 음성 헤드가 **demucs 보컬 스템**을 거쳐도 살아남는지 잰다.

왜 (2026-09-13)
  제출본은 음악이 있는 파일에서 보컬 스템을 떼어 음성 축에 넣는다.
  그런데 헤드는 **분리를 거치지 않은 원본 음성**으로 학습했다(풀의 FS/RS 는
  원래 반주가 없다).

      학습 입력   원본 음성            -> DF/AD -> 헤드
      추론 입력   demucs 보컬 스템     -> DF/AD -> 헤드   <- 분리 아티팩트가 낀다

  음악 축에서 같은 불일치를 놓쳐 한 번 무너졌다(check_stem_shift.py).
  RAW_VOICE_WHEN_NO_MUSIC 덕에 음악이 없는 파일은 원본을 쓰므로, 문제가 되는
  것은 **노래·혼합음 파일**이다.

무엇을 재는가
  같은 파일을 (원본) 과 (demucs 보컬 스템) 두 경로로 통과시켜 비교한다.

      EER(원본)  vs  EER(스템)      얼마나 나빠지는가
      점수 상관계수                  순서가 보존되는가

  차이가 작으면 재학습이 필요 없다. 크면 스템으로 다시 캐시해야 한다.

    python scripts/check_voice_stem.py --n 300
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
MODELS = ROOT / "models"
SUBMIT = ROOT / "submit_hybrid" / "script.py"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--roles", default="FV,RV",
                    help="노래가 기본. 말소리는 FS,RS")
    ap.add_argument("--head", default="voice_pool.pt")
    ap.add_argument("--seed", type=int, default=912)
    a = ap.parse_args()

    import importlib.util
    import soundfile as sf
    import librosa
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    spec = importlib.util.spec_from_file_location("sub_hybrid", SUBMIT)
    S = importlib.util.module_from_spec(spec)
    sys.modules["sub_hybrid"] = S
    spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roles = [r.strip() for r in a.roles.split(",")]
    fake_role = roles[0]
    rows = [r for r in csv.DictReader((INTERIM / "pool_val.csv").open(encoding="utf-8"))
            if r["role"] in roles
            and (r["role"] in ("FS", "RS") or r["dataset"].startswith("ctrsvdd-"))]
    rng = np.random.default_rng(a.seed)
    fk = [r for r in rows if r["role"] == fake_role]
    rl = [r for r in rows if r["role"] != fake_role]
    pick = ([fk[i] for i in rng.permutation(len(fk))[:a.n // 2]] +
            [rl[i] for i in rng.permutation(len(rl))[:a.n // 2]])
    y = np.array([1 if r["role"] == fake_role else 0 for r in pick])
    print(f"표본 {len(pick)}개 (가짜 {int(y.sum())} / 진짜 {int((1-y).sum())})",
          flush=True)

    df, fi = S.load_df_arena_model(dev)
    antidf = S.AntiDeepfakeModel(dev)
    head = S.VoicePoolHead(df.backbone, antidf, dev, MODELS / a.head)
    if head.model is None:
        sys.exit("헤드를 못 읽었다")
    dm = get_model("htdemucs").cpu().eval()

    raw, stem = [], []
    t0 = time.time()
    for k, r in enumerate(pick):
        x, sr = sf.read(str(INTERIM / r["path"]), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        raw.append(head.fake(x))
        w = torch.from_numpy(x)[None].repeat(dm.audio_channels, 1)
        w = torchaudio.functional.resample(w, 16000, dm.samplerate)
        m, sd = w.mean(), w.std()
        with torch.inference_mode():
            src = apply_model(dm, ((w - m) / sd)[None], device=dev, shifts=0,
                              split=True, overlap=0.25, progress=False)[0]
        src = src * sd + m
        voc = src[list(dm.sources).index("vocals")].mean(0, keepdim=True)
        voc = torchaudio.functional.resample(voc, dm.samplerate, 16000)[0]
        stem.append(head.fake(voc.cpu().numpy()))
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(pick)}  {el/(k+1):.2f}s/개  "
                  f"남은 {(len(pick)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    raw = np.array([v if v is not None else np.nan for v in raw])
    stem = np.array([v if v is not None else np.nan for v in stem])
    ok = np.isfinite(raw) & np.isfinite(stem)
    raw, stem, y = raw[ok], stem[ok], y[ok]
    print(f"\n{'경로':10s} {'EER':>8s}   {'가짜 중앙':>10s} {'진짜 중앙':>10s}")
    print(f"{'원본':10s} {eer(raw, y):8.4f}   {np.median(raw[y==1]):10.4f} "
          f"{np.median(raw[y==0]):10.4f}")
    print(f"{'보컬 스템':10s} {eer(stem, y):8.4f}   {np.median(stem[y==1]):10.4f} "
          f"{np.median(stem[y==0]):10.4f}")
    print(f"\n두 점수 상관계수 {np.corrcoef(raw, stem)[0,1]:.4f}")
    d = eer(stem, y) - eer(raw, y)
    print(f"스템으로 갈 때 EER 변화 {d:+.4f}")
    print("\n판정:", "스템에서도 유지된다 — 재학습 불필요"
          if d < 0.03 else "스템에서 무너진다 — 스템으로 다시 캐시해 학습해야 한다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
