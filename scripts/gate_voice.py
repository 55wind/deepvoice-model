"""음성 관문 채점 — replica/v1(안 본 한국어 TTS 4종 + 평가셋 조건)에서 헤드들을 비교한다.

제출 경로와 같은 입력으로 뽑은 창별 특징(voiceL_*.npy)에 헤드를 얹고 presence_wmean 으로 모은다.
현재 제출 헤드를 같은 특징으로 다시 채점한 값이 기준선이다.

    python scripts/gate_voice.py v1 voice_ko_song voice_L_mean
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_voice_agg_replica import eer   # noqa: E402


def main() -> int:
    import torch, torch.nn as nn
    tag = sys.argv[1] if len(sys.argv) > 1 else "v1"
    names = [x for x in sys.argv[2:]]
    REP = ROOT / "data/external/interim/replica" / tag
    D = np.load(REP / "voiceL_df.npy").astype(np.float32)
    A = np.load(REP / "voiceL_ad.npy").astype(np.float32)
    ix = json.loads((REP / "voiceL_index.json").read_text(encoding="utf-8"))
    ids, off = ix["ids"], ix["off"]
    meta = {m["id"]: m for m in json.loads((REP / "meta.json").read_text(encoding="utf-8"))}
    sm = json.loads((REP / "stem_meta.json").read_text(encoding="utf-8"))

    def win(path):
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        din = ck["state"]["0.weight"].shape[1]
        h = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
        h.load_state_dict(ck["state"]); h.eval()
        if "ad_pool" in ck:
            a = (A - ck["mu_ad"]) / ck["sd_ad"]; p = ck["ad_pool"]
            z = {"last": a[:, -1], "mean": a.mean(1), "concat": a.reshape(len(a), -1),
                 "wsum": (ck["layer_w"][None, :, None] * a).sum(1)}[p]
            X = np.concatenate([(D - ck["mu_df"]) / ck["sd_df"], z], 1)
        else:
            X = (np.concatenate([D, A[:, -1]], 1) - np.asarray(ck["mu"])) / np.asarray(ck["sd"])
        with torch.no_grad():
            return torch.softmax(h(torch.from_numpy(X.astype(np.float32))), -1)[:, 1].numpy()

    def agg(sw):
        out = []
        for k, i in enumerate(ids):
            s = sw[off[k]:off[k + 1]]; pw = np.asarray(sm[i]["vw"], float)
            n = min(s.size, pw.size); s, pw = s[:n], pw[:n]
            out.append(float((s * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(s.mean()))
        return np.array(out)

    y = np.array([meta[i]["VOICE_FAKE"] for i in ids])
    tel = np.array([meta[i]["tel"] for i in ids]); mp3 = np.array([meta[i]["mp3"] for i in ids])
    mix = np.array([meta[i]["MUSIC_PRESENT"] == 1 for i in ids])
    part = np.array(["partial" in meta[i]["how"] for i in ids])
    real = y == 0
    sub = [("전체", np.ones(len(y), bool)), ("전화채널", tel), ("MP3", mp3),
           ("음악겹침", mix), ("부분생성", part | real), ("깨끗", ~tel & ~mp3 & ~mix)]
    print(f"v1 관문: {len(y)}개 (가짜 {int(y.sum())})  — 학습에 안 쓴 TTS 4종\n")
    print(f"{'헤드':22s} " + " ".join(f"{n:>8s}" for n, _ in sub) + f" {'진짜오탐':>8s}")
    for name in ["submit_hybrid/model/voice_pool.pt"] + [f"models/{n}.pt" for n in names]:
        v = agg(win(name))
        cells = " ".join(f"{eer(v[m], y[m]):8.4f}" if len(set(y[m])) > 1 else f"{'-':>8s}" for _, m in sub)
        label = "현재 제출" if name.startswith("submit_hybrid") else Path(name).stem
        print(f"{label:22s} {cells} {np.mean(v[real] > 0.5):8.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
