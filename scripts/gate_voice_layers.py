"""음성 층 헤드 판정 — r2 음성 EER · 파일 EER(음악은 S 헤드). 현재 제출 헤드와 나란히.

현재 제출 헤드(voice_pool.pt)를 같은 창 특징으로 다시 채점해 voice_dump.json 의 창 점수와
맞는지(회귀)부터 찍는다. 안 맞으면 특징 추출이 제출 경로와 다르다는 뜻이라 판정 무효.

    python scripts/gate_voice_layers.py voice_L_last voice_L_concat ...
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
_TAG = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("voice_") else "r2"
REP = ROOT / "data" / "external" / "interim" / "replica" / _TAG
sys.path.insert(0, str(ROOT / "scripts"))
from check_voice_agg_replica import eer          # noqa: E402
from gate_music_heads import mk as music_head    # noqa: E402


def main() -> int:
    import torch, torch.nn as nn
    Dw = np.load(REP / "voiceL_df.npy").astype(np.float32); Aw = np.load(REP / "voiceL_ad.npy").astype(np.float32)
    ix = json.loads((REP / "voiceL_index.json").read_text(encoding="utf-8")); ids, off = ix["ids"], ix["off"]
    meta = {m["id"]: m for m in json.loads((REP / "meta.json").read_text(encoding="utf-8"))}
    V = json.loads((REP / "voice_dump.json").read_text(encoding="utf-8"))

    def win_scores(path):
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        din = ck["state"]["0.weight"].shape[1]
        h = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)); h.load_state_dict(ck["state"]); h.eval()
        if "ad_pool" in ck:
            A = (Aw - ck["mu_ad"]) / ck["sd_ad"]; p = ck["ad_pool"]
            z = {"last": A[:, -1], "mean": A.mean(1), "concat": A.reshape(len(A), -1),
                 "wsum": (ck["layer_w"][None, :, None] * A).sum(1)}[p]
            X = np.concatenate([(Dw - ck["mu_df"]) / ck["sd_df"], z], 1)
        else:                                            # 현재 제출 헤드: [df, ad 마지막층] 한 덩어리 정규화
            X = (np.concatenate([Dw, Aw[:, -1]], 1) - np.asarray(ck["mu"])) / np.asarray(ck["sd"])
        with torch.no_grad():
            return torch.softmax(h(torch.from_numpy(X.astype(np.float32))), -1)[:, 1].numpy()

    def agg(sw):
        out = []
        for k, i in enumerate(ids):
            s = sw[off[k]:off[k + 1]]; pw = np.asarray(V[i]["pw"], float); n = min(s.size, pw.size)
            s, pw = s[:n], pw[:n]
            out.append(float((s * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(s.mean()))
        return np.array(out)

    cur = win_scores("submit_hybrid/model/voice_pool.pt")
    ref = np.concatenate([np.asarray(V[i]["sw"], float)[: off[k + 1] - off[k]] for k, i in enumerate(ids)])
    print(f"회귀: 현재 헤드 창 점수 최대 차이 {np.max(np.abs(cur[:ref.size] - ref)):.2e} (작아야 판정 유효)")
    X2 = np.load(REP / "mert_layers.npy"); m_ids = json.loads((REP / "mert_layers_ids.json").read_text(encoding="utf-8"))
    ms = dict(zip(m_ids, music_head("music_S_best")(X2)))
    mus = np.array([ms[i] for i in ids]); vp = np.array([V[i]["vp"] for i in ids]); mp = np.array([V[i]["mp"] for i in ids])
    g = lambda s, p: np.where(p > 0.5, s, p * s)
    VP = np.array([meta[i]["VOICE_PRESENT"] == 1 for i in ids]); yV = np.array([meta[i]["VOICE_FAKE"] for i in ids])
    yF = np.array([meta[i]["FILE_FAKE"] for i in ids]); part = np.array(["partial" in meta[i]["how"] for i in ids])
    tel = np.array([meta[i]["tel"] for i in ids])
    print(f"\n{'헤드':22s} {'r2음성':>7s} {'부분생성':>8s} {'전화채널':>8s} {'r2파일':>7s} {'음성오탐':>8s}")
    for name in ["현재 제출(voice_pool)"] + [x for x in sys.argv[1:] if x.startswith("voice_")]:
        sw = cur if name.startswith("현재") else win_scores(f"models/{name}.pt")
        v = agg(sw); F = 1 - (1 - g(v, vp)) * (1 - g(mus, mp)); r = VP & (yV == 0)
        ep = eer(v[VP & (part | (yV == 0))], yV[VP & (part | (yV == 0))])
        et = eer(v[VP & tel], yV[VP & tel]) if (VP & tel & (yV == 1)).any() else float("nan")
        print(f"{name:22s} {eer(v[VP], yV[VP]):7.4f} {ep:8.4f} {et:8.4f} {eer(F, yF):7.4f} {np.mean(v[r] > 0.5):8.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
