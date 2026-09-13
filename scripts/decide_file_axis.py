"""파일 축(가중치 0.5)의 결합식을 **캐시된 점수로** 고른다. GPU 불필요.

왜 (2026-09-13)
  파일 축은 `max(df_tuned, noisy-OR)` 이다. df_tuned 는 옛 깨진 데이터로
  학습한 헤드다. max() 는 점수를 **올리기만** 하므로, df_tuned 가 진짜 파일에
  높은 점수를 주면 그만큼 손해다. 리더보드 실측은 df_tuned 단독 0.2959 이고
  규칙 게이트 단독 0.3200 이라 당시엔 df_tuned 가 나았지만, 새 헤드가
  들어온 뒤에도 그런지는 **재 본 적이 없다.**

  단일 역할 파일(말소리만·노래만)에서는 규정상

      voice_present ~ 1,  music_present ~ 0   ->   noisy-OR ~ voice_fake

  이므로 PANNs 없이도 비교가 성립한다. 평가셋에도 음성 전용·음악 전용 파일이
  있으니 부분집합 측정으로 정당하다.

무엇을 비교하는가
      nor            새 음성 헤드만 (noisy-OR 의 단일역할 극한)
      tuned          df_tuned 단독
      max(t, nor)    현재 FILE_SOURCE="tuned_or"
      mean(t, nor)   평균
  가장 낮은 EER 을 고른다.

    python scripts/decide_file_axis.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "external" / "feats"
MODELS = ROOT / "models"


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    t = y[o]
    nf, nr = int(t.sum()), int((1 - t).sum())
    fnr = 1.0 - np.cumsum(t) / nf
    fpr = np.cumsum(1 - t) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="voice,song")
    ap.add_argument("--head", default="voice_pool.pt")
    a = ap.parse_args()

    import torch
    import torch.nn as nn

    ck = torch.load(str(MODELS / a.head), map_location="cpu", weights_only=False)
    feat = ck.get("feat", "both")
    mu = np.asarray(ck["mu"], np.float32)
    sd = np.asarray(ck["sd"], np.float32)
    hidden = int(ck["state"]["0.weight"].shape[0])
    head = nn.Sequential(nn.Linear(mu.shape[-1], hidden), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(hidden, 2))
    head.load_state_dict(ck["state"])
    head.eval()
    print(f"헤드 {a.head} (검증 EER {ck.get('eer'):.4f}, 특징 {feat})")

    rows = []
    for tag in [t.strip() for t in a.tags.split(",")]:
        d = FEATS / f"{tag}_val"
        if not (d / "zeroshot.npy").is_file():
            print(f"  {tag}: 캐시 없음 — 건너뜀")
            continue
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        X = {"df": np.load(d / "emb_df.npy"),
             "ad": np.load(d / "emb_ad.npy")}
        Xf = (X["df"] if feat == "df" else X["ad"] if feat == "ad"
              else np.concatenate([X["df"], X["ad"]], axis=1))
        zs = np.load(d / "zeroshot.npy")
        keep = np.abs(Xf).sum(axis=1) > 0
        with torch.inference_mode():
            z = torch.from_numpy((Xf[keep] - mu) / sd).float()
            p = torch.softmax(head(z), dim=-1)[:, 1].numpy()
        y = np.array([int(r["VOICE_FAKE"]) for r in man])[keep]
        rows.append((tag, p, zs[keep], y))
        print(f"  {tag}: {int(keep.sum()):,}개")

    if not rows:
        sys.exit("캐시가 없다")
    tags = [r[0] for r in rows]
    p = np.concatenate([r[1] for r in rows])
    zs = np.concatenate([r[2] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    kd = np.concatenate([np.array([r[0]] * len(r[3])) for r in rows])
    tuned = zs[:, 4]                     # tuned_mean

    cands = {
        "nor (새 헤드만)": p,
        "tuned 단독": tuned,
        "max(tuned, nor)  = 현재": np.maximum(tuned, p),
        "mean(tuned, nor)": 0.5 * (tuned + p),
        "max 0.5*tuned, nor": np.maximum(0.5 * tuned, p),
    }
    groups = [("전체", np.ones(len(y), bool))] + \
             [(t, kd == t) for t in tags if (kd == t).any()]
    print(f"\n{'결합식':26s} " + "  ".join(f"{g[0]:>9s}" for g in groups))
    best, bname = 1.0, ""
    for nm, v in cands.items():
        es = [eer(v[m], y[m]) for _, m in groups]
        print(f"{nm:26s} " + "  ".join(f"{e:9.4f}" for e in es))
        if es[0] < best:
            best, bname = es[0], nm
    print(f"\n-> 고른다: {bname}  (전체 EER {best:.4f})")
    print("리더보드 실측 현재 파일 EER 0.2959 (df_tuned 단독 0.2959 / 규칙 0.3200)")
    print("주의: 이 수치는 **단일 역할 파일** 부분집합이다. 음성·음악이 섞인")
    print("      파일에서는 presence 가 1 이 아니라 noisy-OR 가 달라진다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
