"""미세조정용 반주 스템을 디스크에 렌더링한다 (추론과 같은 전처리).

왜 (2026-09-22): 백본 미세조정은 오디오가 필요한데 기존 캐시는 MERT 특징만 남겼다.
cache_music_items.py 와 같은 경로(말소리 겹침 -> 가운데 12초 -> HTDemucs 반주)를 쓴다.
16 kHz FLAC 으로 저장하고, 학습기가 24 kHz 로 올려 MERT 에 넣는다.

    python scripts/render_music_stems.py --items <items.json> --tag v2_train --max-items 50
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "external" / "feats"
OUT = ROOT / "data" / "external" / "interim" / "ftstems"
SR, CROP, SPEECH_RMS = 16000, 12.0, 10 ** (-23 / 20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args()
    import torch, torchaudio, soundfile as sf
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    spec = importlib.util.spec_from_file_location("cms", ROOT / "scripts" / "cache_music_stems.py")
    cms = importlib.util.module_from_spec(spec); spec.loader.exec_module(cms)
    spec2 = importlib.util.spec_from_file_location("cmi", ROOT / "scripts" / "cache_music_items.py")
    cmi = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(cmi)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dm = get_model("htdemucs").cpu().eval()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    d = OUT / a.tag; d.mkdir(parents=True, exist_ok=True)
    todo = [(i, it) for i, it in enumerate(items) if not (d / f"{i:06d}.flac").exists()]
    if a.max_items:
        todo = todo[:a.max_items]
    print(f"{a.tag}: 전체 {len(items):,} 남은 {len(todo):,}", flush=True)
    t0, n = time.time(), 0
    for i, it in todo:
        try:
            m = cmi.load16(it["path"]); k = int(CROP * SR)
            if it.get("speech"):
                s = cmi.load16(it["speech"])
                if s.size < k:
                    s = np.tile(s, k // s.size + 1)
                s = s[:k] * (SPEECH_RMS / cmi.rms(s[:k]))
                if m.size < k:
                    m = np.tile(m, k // m.size + 1)
                s0 = (m.size - k) // 2; m = m[s0:s0 + k]
                x = s + m * (SPEECH_RMS * 10 ** (float(it["level_db"]) / 20) / cmi.rms(m))
                pk = float(np.max(np.abs(x)))
                x = x * (0.99 / pk) if pk > 0.99 else x
            else:
                x = m
                if x.size > k:
                    s0 = (x.size - k) // 2; x = x[s0:s0 + k]
            stem = cms.instrumental(np.asarray(x, np.float32), dm, torch, torchaudio, apply_model, dev)
            sf.write(str(d / f"{i:06d}.flac"), np.asarray(stem, np.float32), SR, format="FLAC")
            n += 1
        except Exception as e:
            print(f"  건너뜀 {i}: {type(e).__name__} {e}", flush=True)
        if n and n % 50 == 0:
            print(f"  {n}/{len(todo)}  {(time.time()-t0)/n:.2f}s/개", flush=True)
    print(f"완료 {n:,} ({(time.time()-t0)/max(n,1):.2f}s/개)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
