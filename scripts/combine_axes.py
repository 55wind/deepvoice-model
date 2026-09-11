"""베이스라인(DF-Arena)과 우리 음악 모델을 **축별로** 합쳐 본다.

측정으로 확인된 것 (scripts/eval_baseline.py, 검증 800개)

    DF-Arena   voice EER 0.098   music EER 0.570   ← 음악은 무작위보다 나쁘다
    우리 log-mel                  music EER 0.133

  베이스라인은 speech anti-spoofing 을 반주 스템에 그대로 쓴다. 총점 27% 축이
  도메인 밖 추론이고, 실제로 무작위(0.5)보다 나쁜 값을 낸다 — 단순히 모르는 게
  아니라 체계적으로 거꾸로 맞힌다는 뜻이다.

  두 모델의 원시 점수가 모두 캐싱돼 있으므로 재추론 없이 조합을 잴 수 있다.

    python scripts/combine_axes.py

라이선스: DF-Arena 1B 는 비상업. 이 스크립트는 측정 전용이다.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_EXT = ROOT / "data" / "external"
GENERATED = (_EXT / "generated") if _EXT.exists() else (ROOT / "data" / "generated")
CACHE = (_EXT / "features") if _EXT.exists() else (ROOT / "data" / "features")
MODELS = ROOT / "models"

TARGETS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]
SEGS = 4


def our_predictions(n_files: int) -> np.ndarray:
    """캐싱된 log-mel 특징으로 우리 모델의 5개 확률을 낸다."""
    import torch
    import torch.nn as nn

    X = np.load(CACHE / f"val_mel80_s4.npy")
    ck = torch.load(MODELS / "head_mel_acestep_val.pt", map_location="cpu",
                    weights_only=False)
    n_mels = int(ck["n_mels"])
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 5),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X = (X - float(ck["mu"])) / float(ck["sd"])

    outs = []
    with torch.inference_mode():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256]).unsqueeze(1)
            outs.append(model(xb).float().numpy())
    p = np.concatenate(outs)
    # 추론과 동일하게 로짓을 평균한 뒤 sigmoid
    p = p.reshape(n_files, SEGS, -1).mean(axis=1)
    return 1.0 / (1.0 + np.exp(-p))


def score(y, file_p, voice_p, music_p, vp, mp, label: str):
    from deepvoice.metrics import competition_score
    r = competition_score(
        file_fake_true=y[:, 0], file_fake_pred=np.clip(file_p, 0, 1),
        voice_fake_true=y[:, 1], voice_fake_pred=voice_p,
        music_fake_true=y[:, 2], music_fake_pred=music_p,
        voice_present_true=y[:, 3], voice_present_pred=vp,
        music_present_true=y[:, 4], music_present_pred=mp,
    ).as_dict()
    print(f"{label:<34} {r['ads']:>7.4f} {r['file_eer']:>7.3f} "
          f"{r['voice_eer']:>7.3f} {r['music_eer']:>7.3f}")
    return r


def main() -> int:
    raw = json.loads((CACHE / "baseline_raw_val_800.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((GENERATED / "val_labels.csv").open(encoding="utf-8")))
    rows = rows[:len(raw["vf"])]
    y = np.array([[int(r[t]) for t in TARGETS] for r in rows], dtype=np.float32)

    vp = np.asarray(raw["vp"])
    mp = np.asarray(raw["mp"])
    vf_df = np.array([max(s) for s in raw["vf"]])       # DF-Arena 음성 (max 집계)
    mf_df = np.array([max(s) for s in raw["mf"]])       # DF-Arena 음악
    vf_df_mean = np.array([np.mean(s) for s in raw["vf"]])

    ours = our_predictions(len(rows))
    mf_ours = ours[:, 2]
    vf_ours = ours[:, 1]

    print(f"{'구성':<34} {'ADS':>7} {'file':>7} {'voice':>7} {'music':>7}")
    print("-" * 68)

    score(y, np.maximum(vp * vf_df, mp * mf_df), vf_df, mf_df, vp, mp,
          "베이스라인 그대로")
    score(y, np.maximum(vp * vf_ours, mp * mf_ours), vf_ours, mf_ours, vp, mp,
          "우리 모델 그대로")
    score(y, np.maximum(vp * vf_df, mp * mf_ours), vf_df, mf_ours, vp, mp,
          "음성=DF / 음악=우리")
    score(y, np.maximum(vp * vf_df_mean, mp * mf_ours), vf_df_mean, mf_ours, vp, mp,
          "음성=DF(평균집계) / 음악=우리")
    score(y, np.maximum(vp * vf_df, mp * np.maximum(mf_ours, mf_df)),
          vf_df, np.maximum(mf_ours, mf_df), vp, mp,
          "음악 = max(우리, DF)")
    score(y, np.maximum(vp * vf_df, mp * (mf_ours + mf_df) / 2),
          vf_df, (mf_ours + mf_df) / 2, vp, mp,
          "음악 = 평균(우리, DF)")

    print("\n참고 — DF-Arena 음악 점수의 방향")
    fake = y[:, 2] == 1
    music_here = y[:, 4] == 1
    print(f"  음악 있는 파일 {int(music_here.sum())}개 중 가짜 {int((fake & music_here).sum())}개")
    print(f"  DF 음악점수 평균: 진짜 {mf_df[music_here & ~fake].mean():.3f} / "
          f"가짜 {mf_df[music_here & fake].mean():.3f}")
    print(f"  우리 음악점수 평균: 진짜 {mf_ours[music_here & ~fake].mean():.3f} / "
          f"가짜 {mf_ours[music_here & fake].mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
