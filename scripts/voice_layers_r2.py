"""r2 음성 입력의 **창별** DF 특징 + AntiDeepfake 전 층 특징 (음성 층 헤드 판정용).

제출 경로와 같은 입력: 음악 존재 <= 0.5 면 원본, 아니면 분리 보컬 스템. 창은 전부
(MAX_VOICE_WIN=0). 창별 헤드 점수 -> presence_wmean 으로 모으는 건 판정 스크립트가 한다.

    python scripts/voice_layers_r2.py
"""
from __future__ import annotations
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "data" / "external" / "interim" / "replica" / "r2"


def main() -> int:
    import torch, soundfile as sf
    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda")
    df, _ = S.load_df_arena_model(dev); bb = df.backbone
    ad = S.AntiDeepfakeModel(dev)
    meta = json.loads((REP / "stem_meta.json").read_text(encoding="utf-8"))
    files = sorted((REP / "audio").glob("*.flac"))
    D, A, off, ids = [], [], [0], []
    t0 = time.time()
    for k, p in enumerate(files):
        m = meta[p.stem]
        if S.RAW_VOICE_WHEN_NO_MUSIC and m["mp"] <= S.PRESENCE_TH:
            va = S.load_audio(p)
        else:
            va, _ = sf.read(str(REP / "stems" / f"{p.stem}_v.flac"), dtype="float32", always_2d=False)
            va = np.asarray(va, np.float32)
        segs = np.stack([S.extract_segment(va, s0) for s0 in S.get_segment_starts(va.size)])
        for j in range(0, len(segs), 4):
            x = torch.from_numpy(segs[j:j + 4]).to(dev)
            with torch.inference_mode():
                D.append(S.df_shared_feature(bb, x).float().mean(dim=1).cpu().numpy().astype(np.float16))
                hs = ad.ssl(x, output_hidden_states=True).hidden_states
                A.append(torch.stack([h.mean(dim=1) for h in hs], 1).float().cpu().numpy().astype(np.float16))
        off.append(off[-1] + len(segs)); ids.append(p.stem)
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(files)}  {(time.time()-t0)/(k+1):.2f}s/파일", flush=True)
    np.save(REP / "voiceL_df.npy", np.concatenate(D)); np.save(REP / "voiceL_ad.npy", np.concatenate(A))
    (REP / "voiceL_index.json").write_text(json.dumps({"ids": ids, "off": off}), encoding="utf-8")
    print(f"완료 창 {off[-1]:,}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
