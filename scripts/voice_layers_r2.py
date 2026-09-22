"""r2 음성 입력의 **창별** DF 특징 + AntiDeepfake 전 층 특징 (음성 층 헤드 판정용).

제출 경로와 같은 입력: 음악 존재 <= 0.5 면 원본, 아니면 분리 보컬 스템. 창은 전부
(MAX_VOICE_WIN=0). 창별 헤드 점수 -> presence_wmean 으로 모으는 건 판정 스크립트가 한다.

    python scripts/voice_layers_r2.py
"""
from __future__ import annotations
import gc, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
_TAG = sys.argv[1] if len(sys.argv) > 1 else "r2"
REP = ROOT / "data" / "external" / "interim" / "replica" / _TAG


def main() -> int:
    import torch, soundfile as sf
    spec = importlib.util.spec_from_file_location("subm", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda")
    meta = json.loads((REP / "stem_meta.json").read_text(encoding="utf-8"))
    files = sorted((REP / "audio").glob("*.flac"))

    def segments_for(p: Path) -> np.ndarray:
        m = meta[p.stem]
        if S.RAW_VOICE_WHEN_NO_MUSIC and m["mp"] <= S.PRESENCE_TH:
            va = S.load_audio(p)
        else:
            va, _ = sf.read(str(REP / "stems" / f"{p.stem}_v.flac"), dtype="float32", always_2d=False)
            va = np.asarray(va, np.float32)
        return np.stack([S.extract_segment(va, s0) for s0 in S.get_segment_starts(va.size)])

    df_path = REP / "voiceL_df.npy"
    ad_path = REP / "voiceL_ad.npy"
    partial_index = REP / "voiceL_index.partial.json"
    final_index = REP / "voiceL_index.json"

    # Loading both large SSL models together peaked near 9.7 GiB and made the
    # GPU-sharing guard kill this job.  Extract them in separate resumable passes.
    if df_path.exists() and partial_index.exists():
        layout = json.loads(partial_index.read_text(encoding="utf-8"))
        print(f"DF 특징 재사용: {df_path.name}", flush=True)
    else:
        df, _ = S.load_df_arena_model(dev)
        bb = df.backbone
        D, off, ids = [], [0], []
        t0 = time.time()
        for k, p in enumerate(files):
            segs = segments_for(p)
            for j in range(0, len(segs), 4):
                x = torch.from_numpy(segs[j:j + 4]).to(dev)
                with torch.inference_mode():
                    z = S.df_shared_feature(bb, x).float().mean(dim=1)
                D.append(z.cpu().numpy().astype(np.float16))
            off.append(off[-1] + len(segs)); ids.append(p.stem)
            if (k + 1) % 200 == 0:
                print(f"  DF {k+1}/{len(files)}  {(time.time()-t0)/(k+1):.2f}s/파일", flush=True)
        layout = {"ids": ids, "off": off}
        np.save(df_path, np.concatenate(D))
        partial_index.write_text(json.dumps(layout), encoding="utf-8")
        print(f"DF 특징 완료: 창 {off[-1]:,}개", flush=True)
        del D, bb, df
        gc.collect(); torch.cuda.empty_cache()

    if not ad_path.exists():
        ad = S.AntiDeepfakeModel(dev)
        A, off, ids = [], [0], []
        t0 = time.time()
        for k, p in enumerate(files):
            segs = segments_for(p)
            for j in range(0, len(segs), 4):
                x = torch.from_numpy(segs[j:j + 4]).to(dev)
                with torch.inference_mode():
                    hs = ad.ssl(x, output_hidden_states=True).hidden_states
                    z = torch.stack([h.mean(dim=1) for h in hs], 1).float()
                A.append(z.cpu().numpy().astype(np.float16))
            off.append(off[-1] + len(segs)); ids.append(p.stem)
            if (k + 1) % 200 == 0:
                print(f"  AD {k+1}/{len(files)}  {(time.time()-t0)/(k+1):.2f}s/파일", flush=True)
        if ids != layout["ids"] or off != layout["off"]:
            sys.exit("DF/AntiDeepfake 창 배치 불일치")
        np.save(ad_path, np.concatenate(A))
        print(f"AntiDeepfake 특징 완료: 창 {off[-1]:,}개", flush=True)

    nwin = int(layout["off"][-1])
    if np.load(df_path, mmap_mode="r").shape[0] != nwin or np.load(ad_path, mmap_mode="r").shape[0] != nwin:
        sys.exit("r2 특징 행 수와 인덱스 불일치")
    final_index.write_text(json.dumps(layout), encoding="utf-8")
    print(f"완료 창 {nwin:,}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
