"""음성 헤드가 **합성 흔적**을 보는지 **채널**을 보는지 가른다.

왜 (2026-09-13)
  한국어만으로 음성 헤드를 학습했더니 안 본 TTS 4종에서 검증 EER 0.0001 이
  나왔다. 제로샷 DF-Arena 가 0.1081 인 과제에서 0.2M 헤드가 0.0001 이면
  합성 흔적을 배운 것이 아니다.

      가짜 FS   MLAAD ko 12종      원본 22,050Hz WAV
      진짜 RS   aihub-counsel      원본 **8,000Hz** WAV

  16kHz 로 맞춰도 전화채널은 4kHz 위가 비어 있다. 스펙트럼 경계 하나로 갈린다.
  "한국어면 진짜" 지름길을 닫았더니 "전화채널이면 진짜" 로 옮겨간 것이다.
  평가셋 설명에 "일부 샘플에는 전화채널 오디오가 포함" 이라고 적혀 있으니
  **전화채널 딥보이스를 전부 진짜로 부른다.** 최악의 방향이다.

무엇을 재는가
  학습에 한 번도 안 쓴 코퍼스로 네 칸을 채워 교차표를 만든다.

                    광대역(16kHz)        협대역(8kHz 기원)
      가짜        asvspoof/asv2021df        (외부에 없음)
      진짜        asvspoof-real             aihub-counsel

  헤드가 합성 흔적을 본다면 광대역 진짜를 **진짜로** 부른다. 채널을 본다면
  광대역이라는 이유로 **가짜라고** 부른다. 그 칸이 판정을 가른다.

    python scripts/check_channel_shortcut.py --head voice_speech_only.pt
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="voice_speech_only.pt")
    ap.add_argument("--tag", default="xchan")
    a = ap.parse_args()

    import torch
    import torch.nn as nn

    ck = torch.load(str(MODELS / a.head), map_location="cpu", weights_only=False)
    feat = ck.get("feat", "both")
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
    hidden = int(ck["state"]["0.weight"].shape[0])
    head = nn.Sequential(nn.Linear(mu.shape[-1], hidden), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(hidden, 2))
    head.load_state_dict(ck["state"]); head.eval()
    print(f"헤드 {a.head} (자기 검증 EER {ck.get('eer'):.4f}, 특징 {feat})")

    d = FEATS / f"{a.tag}_val"
    if not (d / "zeroshot.npy").is_file():
        sys.exit(f"{d} 가 없다. 먼저 cache_voice_pool.py --datasets ... --tag {a.tag}")
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    X = {"df": np.load(d / "emb_df.npy"), "ad": np.load(d / "emb_ad.npy")}
    Xf = (X["df"] if feat == "df" else X["ad"] if feat == "ad"
          else np.concatenate([X["df"], X["ad"]], axis=1))
    zs = np.load(d / "zeroshot.npy")
    keep = np.abs(Xf).sum(axis=1) > 0
    with torch.inference_mode():
        p = torch.softmax(head(torch.from_numpy((Xf[keep] - mu) / sd).float()),
                          dim=-1)[:, 1].numpy()
    y = np.array([int(r["VOICE_FAKE"]) for r in man])[keep]
    ds = np.array([r["dataset"] for r in man])[keep]
    zs = zs[keep]

    print(f"\n{'출처':30s} {'라벨':5s} {'n':>6s}  중앙 P(가짜)  제로샷df  "
          f"P>0.5 비율")
    for dn in sorted(set(ds), key=lambda z: -np.median(p[ds == z])):
        m = ds == dn
        print(f"{dn:30s} {'가짜' if y[m][0] else '진짜':5s} {int(m.sum()):6d}  "
              f"{np.median(p[m]):11.4f}  {np.nanmedian(zs[m,0]):7.4f}  "
              f"{(p[m] > 0.5).mean():9.1%}")

    wb_real = (y == 0)
    if wb_real.any():
        fpr = float((p[wb_real] > 0.5).mean())
        print(f"\n광대역 **진짜** 를 가짜라고 부른 비율 {fpr:.1%}")
        print(f"제로샷 df 로 같은 것을 재면 "
              f"{float((zs[wb_real,0] > 0.5).mean()):.1%}")
        print("\n판정:", "채널이 아니라 합성 흔적을 본다"
              if fpr < 0.20 else
              "**채널 지름길이다 — 이 헤드는 올리면 안 된다**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
