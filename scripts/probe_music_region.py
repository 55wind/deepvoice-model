"""순차 혼합 대응 탐침 — "음악만 있는 구간"의 **원본**을 음악 헤드에 넣으면 어떻게 되나.

왜 (2026-09-23)
  음악 헤드는 분리된 반주 스템의 가운데 12초만 본다. 말 다음에 음악이 나오는 순차 파일에서
  그 12초가 말 구간에 걸리면 헤드가 보는 건 음악이 아니라 **말을 떼어낸 분리 찌꺼기**다.
  r2 에서 진짜 음악 순차 파일의 오탐이 33.8% 였다(동시 2.9%). 평가셋 설명에 순차 혼합이 명시돼 있다.

  PANNs 4초 창에서 음악>0.5·말<0.5 인 연속 구간을 찾아(최대 12초) 그 구간 **원본**을 쓴다.
  그런 구간이 없으면 지금 방식(스템 가운데 12초) 그대로. MERT 13층 평균을 저장해 CPU 로 비교한다.

    python scripts/probe_music_region.py r2
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import torch, librosa
    tag = sys.argv[1] if len(sys.argv) > 1 else "r2"
    R = ROOT / "data/external/interim/replica" / tag
    spec = importlib.util.spec_from_file_location("s", ROOT / "submit_hybrid/script.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    dev = torch.device("cuda")
    panns, vidx, midx = S.load_panns_model(dev)
    M = S.MertMusicModel(dev)
    files = sorted((R / "audio").glob("*.flac"))
    feats = np.zeros((len(files), 13, 768), np.float16); used = np.zeros(len(files), bool); info = {}
    for k, p in enumerate(files):
        a = S.load_audio(p)
        starts = list(S.get_segment_starts(a.size))
        segs = [librosa.resample(S.extract_segment(a, s0), orig_sr=S.AUDIO_SAMPLE_RATE,
                                 target_sr=S.PANNS_SAMPLE_RATE, res_type="soxr_hq") for s0 in starts]
        pr, _ = panns.inference(np.stack(segs))
        mw, vw = pr[:, midx].max(1), pr[:, vidx].max(1)
        ok = (mw > 0.5) & (vw < 0.5)
        best, cur, bs = 0, 0, -1
        for j, o in enumerate(ok):                    # 가장 긴 연속 "음악만" 구간
            cur = cur + 1 if o else 0
            if cur > best:
                best, bs = cur, j - cur + 1
        if best == 0 or ok.all():                      # 구간 없음, 또는 전부 음악만(=음악 단독) → 해당 없음
            info[p.stem] = None
            continue
        s0 = starts[bs]; e0 = min(a.size, starts[bs + best - 1] + int(4.04 * S.AUDIO_SAMPLE_RATE))
        seg = a[s0:e0]
        y = librosa.resample(seg, orig_sr=S.AUDIO_SAMPLE_RATE, target_sr=M.sr)
        n = int(12 * M.sr)
        if y.size > n:
            c = (y.size - n) // 2; y = y[c:c + n]
        inp = M.fe(y, sampling_rate=M.sr, return_tensors="pt")
        with torch.inference_mode():
            hs = M.ssl(inp["input_values"].to(dev), output_hidden_states=True).hidden_states
        feats[k] = torch.stack([h.mean(1)[0] for h in hs]).float().cpu().numpy()
        used[k] = True; info[p.stem] = [int(s0), int(e0)]
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(files)}  대체 {int(used.sum())}", flush=True)
    np.save(R / "music_region_layers.npy", feats); np.save(R / "music_region_used.npy", used)
    (R / "music_region_ids.json").write_text(json.dumps([p.stem for p in files]), encoding="utf-8")
    print(f"완료: {len(files)} 중 {int(used.sum())} 개 파일에 '음악만' 구간 원본 사용")
    return 0


if __name__ == "__main__":
    sys.exit(main())
