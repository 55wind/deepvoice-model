"""음악 헤드 관문 — 로컬 시험장에서 여러 헤드를 나란히 잰다 (CPU, 캐시된 층 특징만 씀).

왜 (2026-09-19)
  LB 4개 점(S > O > R > Q)의 순서를 거의 맞힌 건 **처음 보는 생성기 EER** 하나였다(4 중 3).
  r2 는 학습된 헤드 비교에서는 틀렸다. 그래서 주 기준은 미지 생성기, 나머지는 참고.
  ArtifactBench 홀드아웃 4종을 학습에 넣은 뒤로는 **YuE 만** 미지로 남는다
  (r3 unseen 150곡 중 51곡, 출처는 시드 복원 + 오디오 상호상관 1.0 으로 확인 — unseen_gen.json).

    python scripts/gate_music_heads.py music_S_best music_L4_concat
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data" / "external" / "interim" / "replica"
sys.path.insert(0, str(ROOT / "scripts"))
from check_voice_agg_replica import eer   # noqa: E402


def mk(name):
    import torch
    import torch.nn as nn
    ck = torch.load(ROOT / "models" / f"{name}.pt", weights_only=False); p = ck.get("pool") or "v5"
    h = nn.Sequential(nn.Linear(13 * 768 if p == "concat" else 768, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
    h.load_state_dict(ck["state"]); h.eval()
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)

    def f(X):
        if p == "v5":
            Z = (X[:, 12] - mu) / sd
        else:
            Z = (X - mu) / sd
            Z = {"last": Z[:, 12], "mean": Z.mean(1), "concat": Z.reshape(len(Z), -1),
                 "wsum": (np.asarray(ck.get("layer_w"), np.float32)[None, :, None] * Z).sum(1)}[p]
        with torch.no_grad():
            return torch.softmax(h(torch.from_numpy(Z.astype(np.float32))), -1)[:, 1].numpy()
    return f


def main() -> int:
    names = sys.argv[1:] or ["music_S_best"]
    X3 = np.load(R / "r3/mert_layers.npy"); ids3 = json.loads((R / "r3/mert_layers_ids.json").read_text(encoding="utf-8"))
    m3 = {m["id"]: m for m in json.loads((R / "r3/meta.json").read_text(encoding="utf-8"))}
    gen = json.loads((R / "r3/unseen_gen.json").read_text(encoding="utf-8"))
    grp = np.array([m3[i]["group"] for i in ids3]); real = grp == "real"
    yue = np.array([gen.get(i) == "ab-mom-yue" for i in ids3])
    other_un = (grp == "unseen") & ~yue
    y3 = (~real).astype(int)
    X2 = np.load(R / "r2/mert_layers.npy"); ids2 = json.loads((R / "r2/mert_layers_ids.json").read_text(encoding="utf-8"))
    m2 = {m["id"]: m for m in json.loads((R / "r2/meta.json").read_text(encoding="utf-8"))}
    MP = np.array([m2[i]["MUSIC_PRESENT"] == 1 for i in ids2]); y2 = np.array([m2[i]["MUSIC_FAKE"] for i in ids2])
    X4 = np.load(R / "r4/mert_layers_raw.npy"); m4 = json.loads((R / "r4/meta.json").read_text(encoding="utf-8"))
    g4 = np.array([m["group"] for m in m4]); v4 = np.array([m["variant"] for m in m4])
    w4 = ((g4 != "ai_song") & (v4 == "mp3lo")) | ((g4 == "ai_song") & (v4 == "orig"))
    print(f"{'헤드':20s} {'YuE(미지)':>9s} {'YuE적발':>7s} | {'chirp·udio':>10s} {'r3본':>6s} {'r2음악':>7s} {'r4MP3':>6s} {'r3오탐':>6s}")
    for n in names:
        f = mk(n); s3, s2, s4 = f(X3), f(X2), f(X4)
        e_y = eer(s3[yue | real], y3[yue | real]); e_o = eer(s3[other_un | real], y3[other_un | real])
        e_s = eer(s3[(grp == "seen") | real], y3[(grp == "seen") | real])
        print(f"{n:20s} {e_y:9.4f} {np.mean(s3[yue] > 0.5):7.1%} | {e_o:10.4f} {e_s:6.4f} "
              f"{eer(s2[MP], y2[MP]):7.4f} {eer(s4[w4], (g4[w4] == 'ai_song').astype(int)):6.4f} {np.mean(s3[real] > 0.5):6.1%}")
    print("\n주 기준 = YuE(미지). chirp·udio 는 L4 에서는 학습에 들어가 '본 것'이 된다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
