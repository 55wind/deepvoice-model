"""음성 헤드 **앙상블** 관문 — v1(안 본 한국어 TTS + 평가셋 조건)과 r2(파일 축)를 한 번에.

제출 구조와 같다: 기본 헤드(voice_pool_ko) 가중 0.5 + 후보 헤드들 평균 0.5, 창 단위 평균 후
presence_wmean. r2 파일 EER 은 음악 S 헤드 + 순차 구간 수정(Y)과 noisy_or 로 계산한다.

    python scripts/gate_voice_ens.py X=voice_bal_s912,...,voice_bal_s5 ML=voice_ml_s912,...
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
from check_voice_agg_replica import eer      # noqa: E402
from gate_music_heads import mk              # noqa: E402


def main() -> int:
    import torch, torch.nn as nn
    groups = {"기본만": []}
    for arg in sys.argv[1:]:
        k, v = arg.split("=", 1)
        groups[k] = [x for x in v.split(",") if x]
    for tag in ("v1", "r2"):
        R = ROOT / "data/external/interim/replica" / tag
        D = np.load(R / "voiceL_df.npy").astype(np.float32); A = np.load(R / "voiceL_ad.npy").astype(np.float32)
        ix = json.loads((R / "voiceL_index.json").read_text(encoding="utf-8")); ids, off = ix["ids"], ix["off"]
        meta = {m["id"]: m for m in json.loads((R / "meta.json").read_text(encoding="utf-8"))}
        sm = json.loads((R / "stem_meta.json").read_text(encoding="utf-8"))

        def wp(name):
            ck = torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu", weights_only=False)
            h = nn.Sequential(nn.Linear(ck["state"]["0.weight"].shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
            h.load_state_dict(ck["state"]); h.eval()
            X = (np.concatenate([D, A[:, -1]], 1) - np.asarray(ck["mu"])) / np.asarray(ck["sd"])
            with torch.no_grad():
                return torch.softmax(h(torch.from_numpy(X.astype(np.float32))), -1)[:, 1].numpy()

        def agg(sw):
            out = []
            for k, i in enumerate(ids):
                s = sw[off[k]:off[k + 1]]; pw = np.asarray(sm[i]["vw"], float); n = min(s.size, pw.size); s, pw = s[:n], pw[:n]
                out.append(float((s * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(s.mean()))
            return np.array(out)

        base = wp("voice_pool_ko")
        y = np.array([meta[i]["VOICE_FAKE"] for i in ids]); VP = np.array([meta[i]["VOICE_PRESENT"] == 1 for i in ids])
        real = VP & (y == 0); tel = np.array([bool(meta[i].get("tel")) for i in ids])
        print(f"\n=== {tag} ===")
        if tag == "r2":
            X2 = np.load(R / "mert_layers.npy"); mids = json.loads((R / "mert_layers_ids.json").read_text(encoding="utf-8"))
            f = mk("music_S_best"); ru = np.load(R / "music_region_used.npy")
            mus = dict(zip(mids, np.where(ru, f(np.load(R / "music_region_layers.npy").astype(np.float32)), f(X2))))
            m = np.array([mus[i] for i in ids]); vp = np.array([sm[i]["vp"] for i in ids]); mp = np.array([sm[i]["mp"] for i in ids])
            g = lambda s, p: np.where(p > 0.5, s, p * s); yF = np.array([meta[i]["FILE_FAKE"] for i in ids])
            song = VP & np.array([meta[i]["how"] == "ai_song" for i in ids])
            print(f"{'':30s} {'음성':>7s} {'노래보컬':>8s} {'파일':>7s} {'오탐':>6s}")
        else:
            print(f"{'':30s} {'전체':>7s} {'전화':>7s} {'오탐':>6s}")
        for gname, heads in groups.items():
            for mode in (("반반",) if heads else ("",)):
                sw = base if not heads else 0.5 * base + 0.5 * np.mean([wp(h) for h in heads], 0)
                v = agg(sw); label = f"{gname}{'('+mode+')' if mode else ''}"
                if tag == "r2":
                    F = 1 - (1 - g(v, vp)) * (1 - g(m, mp)); ss = song | real
                    print(f"{label:30s} {eer(v[VP], y[VP]):7.4f} {eer(v[ss], y[ss]):8.4f} {eer(F, yF):7.4f} {np.mean(v[real] > 0.5):6.1%}")
                else:
                    print(f"{label:30s} {eer(v, y):7.4f} {eer(v[tel], y[tel]):7.4f} {np.mean(v[real] > 0.5):6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
