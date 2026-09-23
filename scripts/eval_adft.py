"""미세조정한 AntiDeepfake 를 v1·r2 관문에 건다 — 단독, 그리고 X 앙상블과 섞어서.

입력은 제출 경로와 같다: 음악 존재 <= 0.5 면 원본, 아니면 분리 보컬 스템, 창은 전부.
창별 P(가짜)를 voiceL_index.json 과 같은 순서로 저장해 X 앙상블과 창 단위로 섞는다.

    python scripts/eval_adft.py            # models/ad_ft.pt
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    import soundfile as sf
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2Model
    from check_voice_agg_replica import eer
    from gate_music_heads import mk

    name = sys.argv[1] if len(sys.argv) > 1 else "ad_ft"
    spec = importlib.util.spec_from_file_location("s", ROOT / "submit_hybrid/script.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda")
    st = torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu", weights_only=False)
    ssl = Wav2Vec2Model.from_pretrained(str(S.ANTIDF_DIR), local_files_only=True)
    ssl.load_state_dict(st["ssl"]); ssl = ssl.to(dev).eval()
    head = nn.Linear(st["head"]["weight"].shape[1], 2); head.load_state_dict(st["head"]); head = head.to(dev).eval()
    print(f"{name}: epoch {st['epoch']}", flush=True)

    for tag in ("v1", "r2"):
        R = ROOT / "data/external/interim/replica" / tag
        ix = json.loads((R / "voiceL_index.json").read_text(encoding="utf-8")); ids, off = ix["ids"], ix["off"]
        meta = {m["id"]: m for m in json.loads((R / "meta.json").read_text(encoding="utf-8"))}
        sm = json.loads((R / "stem_meta.json").read_text(encoding="utf-8"))
        ft = np.zeros(off[-1], np.float32)
        for k, i in enumerate(ids):
            if S.RAW_VOICE_WHEN_NO_MUSIC and sm[i]["mp"] <= S.PRESENCE_TH:
                a = S.load_audio(R / "audio" / f"{i}.flac")
            else:
                a, _ = sf.read(str(R / "stems" / f"{i}_v.flac"), dtype="float32", always_2d=False)
                a = np.asarray(a, np.float32)
            segs = np.stack([S.extract_segment(a, s0) for s0 in S.get_segment_starts(a.size)])
            ps = []
            for j in range(0, len(segs), 8):
                with torch.inference_mode():
                    h = ssl(torch.from_numpy(segs[j:j + 8]).to(dev)).last_hidden_state.mean(1)
                    ps.append(torch.softmax(head(h.float()), -1)[:, 1].cpu().numpy())
            p = np.concatenate(ps); n = off[k + 1] - off[k]
            ft[off[k]:off[k + 1]] = p[:n] if p.size >= n else np.pad(p, (0, n - p.size), mode="edge")
        np.save(R / f"{name}_win.npy", ft)

        D = np.load(R / "voiceL_df.npy").astype(np.float32); A = np.load(R / "voiceL_ad.npy").astype(np.float32)

        def wp(n_):
            ck = torch.load(ROOT / "models" / f"{n_}.pt", map_location="cpu", weights_only=False)
            h = nn.Sequential(nn.Linear(ck["state"]["0.weight"].shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
            h.load_state_dict(ck["state"]); h.eval()
            X = (np.concatenate([D, A[:, -1]], 1) - np.asarray(ck["mu"])) / np.asarray(ck["sd"])
            with torch.no_grad():
                return torch.softmax(h(torch.from_numpy(X.astype(np.float32))), -1)[:, 1].numpy()

        x_ens = 0.5 * wp("voice_pool_ko") + 0.5 * np.mean([wp(f"voice_bal_s{s}") for s in (912, 1, 2, 3, 4, 5)], 0)

        def agg(sw):
            out = []
            for k, i in enumerate(ids):
                s = sw[off[k]:off[k + 1]]; pw = np.asarray(sm[i]["vw"], float); n = min(s.size, pw.size); s, pw = s[:n], pw[:n]
                out.append(float((s * pw).sum() / pw.sum()) if pw.sum() > 1e-3 else float(s.mean()))
            return np.array(out)

        y = np.array([meta[i]["VOICE_FAKE"] for i in ids]); VP = np.array([meta[i]["VOICE_PRESENT"] == 1 for i in ids])
        real = VP & (y == 0)
        C = {"Y 음성 앙상블(현재)": agg(x_ens), "미세조정 단독": agg(ft),
             "Y + 미세조정 반반": agg(0.5 * x_ens + 0.5 * ft), "Y 2/3 + 미세조정 1/3": agg(2 / 3 * x_ens + 1 / 3 * ft)}
        print(f"\n=== {tag} ===")
        if tag == "r2":
            X2 = np.load(R / "mert_layers.npy"); mids = json.loads((R / "mert_layers_ids.json").read_text(encoding="utf-8"))
            f = mk("music_S_best"); ru = np.load(R / "music_region_used.npy")
            mus = dict(zip(mids, np.where(ru, f(np.load(R / "music_region_layers.npy").astype(np.float32)), f(X2))))
            m = np.array([mus[i] for i in ids]); vp = np.array([sm[i]["vp"] for i in ids]); mp = np.array([sm[i]["mp"] for i in ids])
            g = lambda s, p: np.where(p > 0.5, s, p * s); yF = np.array([meta[i]["FILE_FAKE"] for i in ids])
            song = VP & np.array([meta[i]["how"] == "ai_song" for i in ids]); ss = song | real
            print(f"{'':24s} {'음성':>7s} {'노래보컬':>8s} {'파일':>7s} {'오탐':>6s}")
            for k_, v in C.items():
                F = 1 - (1 - g(v, vp)) * (1 - g(m, mp))
                print(f"{k_:24s} {eer(v[VP], y[VP]):7.4f} {eer(v[ss], y[ss]):8.4f} {eer(F, yF):7.4f} {np.mean(v[real] > 0.5):6.1%}")
        else:
            tel = np.array([bool(meta[i].get("tel")) for i in ids]); mix = np.array([meta[i]["MUSIC_PRESENT"] == 1 for i in ids])
            part = np.array(["partial" in meta[i]["how"] for i in ids])
            print(f"{'':24s} {'전체':>7s} {'전화':>7s} {'음악겹침':>8s} {'부분생성':>8s} {'오탐':>6s}")
            for k_, v in C.items():
                pp = part | real
                print(f"{k_:24s} {eer(v, y):7.4f} {eer(v[tel], y[tel]):7.4f} {eer(v[mix], y[mix]):8.4f} {eer(v[pp], y[pp]):8.4f} {np.mean(v[real] > 0.5):6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
