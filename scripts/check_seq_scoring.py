"""순차 혼합 파일에서 **현재 점수 방식 대 구간별 방식**을 잰다 (측정 전용).

scripts/make_seq_testset.py 가 만든 240개(음악 4종 x 60)를 제출 스크립트와
**같은 부품**으로 통과시킨다 — demucs 분리, PANNs 존재 판별, 음악 헤드 v2
(model/music_mert.pt), 한국어 음성 헤드(model/voice_pool.pt).

음악 점수 방식
  현재(JJ)       반주 스템 가운데 12초 -> MERT 헤드
  앞 30초        반주 스템 앞 30초 -> MERT 헤드 (II안 이전 방식)
  구간 최대      반주 스템을 12초 창(6초 겹침)으로 나눠 창마다 점수.
                 원본 창의 PANNs 음악 존재 > 0.5 인 창만 골라 최대값
  구간 가중평균  같은 창 점수를 음악 존재 확률로 가중평균
  (비교) 단독    같은 음악 구간만 담은 파일에 현재 방식 — 순차 구조 없을 때의 상한

음성 점수 방식
  현재(II·JJ)    보컬 스템 전체 창의 임베딩 평균 -> 헤드
  구간 최대      4.04초 창마다 헤드, PANNs 음성 존재 > 0.5 인 창의 최대값
  구간 가중평균  음성 존재 확률 가중평균

GPU 메모리를 넘기지 않으려고 음악 패스(demucs·PANNs·MERT)와 음성 패스(DF-Arena·
AntiDeepfake)를 나눠 돌리고, 사이에 모델을 내린다.

    python scripts/check_seq_scoring.py
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data" / "external" / "interim" / "seqtest"
CACHE = SEQ / "stems"
MWIN, MHOP = 12.0, 6.0


def eer(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s); s, y = s[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); t = y[o]
    nf, nr = t.sum(), (1 - t).sum()
    fnr, fpr = 1 - np.cumsum(t) / nf, np.cumsum(1 - t) / nr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fnr[i] + fpr[i]) / 2)


def main() -> int:
    import librosa
    import torch

    spec = importlib.util.spec_from_file_location("sub", ROOT / "submit_hybrid" / "script.py")
    S = importlib.util.module_from_spec(spec); sys.modules["sub"] = S; spec.loader.exec_module(S)
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((SEQ / "meta.json").read_text(encoding="utf-8"))
    CACHE.mkdir(exist_ok=True)
    sr = S.AUDIO_SAMPLE_RATE

    def presence_windows(panns, vi, mi, audio, win_samples, hop_samples):
        """창 단위 (음성, 음악) 존재 확률. 창 안을 4.04초로 잘라 PANNs 최대값."""
        starts = list(range(0, max(1, audio.size - win_samples) + 1, hop_samples))
        if audio.size > win_samples and starts[-1] != audio.size - win_samples:
            starts.append(audio.size - win_samples)
        out = []
        for s0 in starts:
            w = audio[s0:s0 + win_samples]
            vp, mp = S.predict_presence(panns, vi, mi, w)
            out.append((s0, vp, mp))
        return out

    # ---------------- 음악 패스 ----------------
    t0 = time.time()
    panns, vi, mi = S.load_panns_model(dev)
    dm = S.load_htdemucs_model()
    mert = S.MertMusicModel(dev)
    if mert.model is None:
        sys.exit("음악 헤드 로드 실패")
    print(f"음악 패스 모델 로드 {time.time()-t0:.0f}s  crop_sec={mert.crop_sec}", flush=True)
    M = {k: [] for k in ("현재(가운데12초)", "앞30초", "구간최대", "구간가중평균", "단독(상한)")}
    vwin_pres = []
    for n, r in enumerate(meta, 1):
        path = SEQ / "seq" / f"{r['id']}.flac"
        stem_f = CACHE / f"{r['id']}.npz"
        try:
            audio = S.load_audio(str(path))
            if stem_f.exists():
                z = np.load(stem_f); voice, music = z["voice"], z["music"]
            else:
                voice, music = S.separate_voice_and_music(str(path), dm, dev)
                np.savez(stem_f, voice=voice.astype(np.float32), music=music.astype(np.float32))
            crop = mert.crop_sec
            M["현재(가운데12초)"].append(mert.music_fake(music))
            mert.crop_sec = 0.0
            M["앞30초"].append(mert.music_fake(music))
            mert.crop_sec = crop
            ws, hs = int(MWIN * sr), int(MHOP * sr)
            pw = presence_windows(panns, vi, mi, audio, ws, hs)
            sc = np.array([mert.music_fake(music[s0:s0 + ws]) for s0, _, _ in pw], float)
            mp = np.array([p[2] for p in pw])
            sel = mp > S.PRESENCE_TH
            M["구간최대"].append(float(sc[sel].max()) if sel.any() else float(sc.max()))
            M["구간가중평균"].append(float((sc * mp).sum() / max(mp.sum(), 1e-6)))
            solo = S.load_audio(str(SEQ / "solo" / f"{r['id']}.flac"))
            _, solo_music = S.separate_voice_and_music(str(SEQ / "solo" / f"{r['id']}.flac"), dm, dev)
            M["단독(상한)"].append(mert.music_fake(solo_music))
            # 음성 패스용 4.04초 창 존재 확률
            vw = S.SEGMENT_SAMPLES
            vwin_pres.append([(s0, vp) for s0, vp, _ in presence_windows(panns, vi, mi, audio, vw, vw)])
        except Exception as exc:
            if "cuda" in str(exc).lower():
                print(f"CUDA 오류로 중단: {r['id']} — {exc}"); return 1
            print(f"skip {r['id']}: {type(exc).__name__}: {exc}")
            for k in M:
                M[k] += [float("nan")] * (n - len(M[k]))
            vwin_pres += [[]] * (n - len(vwin_pres))
        if n % 40 == 0:
            print(f"  음악 {n}/{len(meta)}  {(time.time()-t0)/n:.1f}s/파일", flush=True)

    del panns, dm, mert
    gc.collect(); torch.cuda.empty_cache()

    # ---------------- 음성 패스 ----------------
    t1 = time.time()
    df, fi = S.load_df_arena_model(dev)
    antidf = S.AntiDeepfakeModel(dev)
    vh = S.VoicePoolHead(df.backbone, antidf, dev)
    if vh.model is None:
        sys.exit("음성 헤드 로드 실패")
    print(f"음성 패스 모델 로드 {time.time()-t1:.0f}s", flush=True)
    V = {k: [] for k in ("현재(전체평균)", "구간최대", "구간가중평균")}
    for n, (r, pres) in enumerate(zip(meta, vwin_pres), 1):
        try:
            voice = np.load(CACHE / f"{r['id']}.npz")["voice"]
            V["현재(전체평균)"].append(vh.fake(voice))
            ws = S.SEGMENT_SAMPLES
            sc = np.array([vh.fake(voice[s0:s0 + ws]) if voice[s0:s0 + ws].size >= ws // 4 else np.nan
                           for s0, _ in pres], float)
            vp = np.array([p for _, p in pres])
            ok = np.isfinite(sc)
            sel = ok & (vp > S.PRESENCE_TH)
            V["구간최대"].append(float(sc[sel].max()) if sel.any() else float(np.nanmax(sc)))
            V["구간가중평균"].append(float(np.nansum(sc * vp) / max(vp[ok].sum(), 1e-6)))
        except Exception as exc:
            if "cuda" in str(exc).lower():
                print(f"CUDA 오류로 중단: {r['id']} — {exc}"); return 1
            print(f"skip {r['id']}: {type(exc).__name__}: {exc}")
            for k in V:
                V[k] += [float("nan")] * (n - len(V[k]))
        if n % 40 == 0:
            print(f"  음성 {n}/{len(meta)}  {(time.time()-t1)/n:.1f}s/파일", flush=True)

    ym = np.array([r["MUSIC_FAKE"] for r in meta]); yv = np.array([r["VOICE_FAKE"] for r in meta])
    kind = np.array([r["kind"] for r in meta])
    song = np.isin(kind, ["ai_song", "real_song"]); inst = ~song
    sf_ = np.array([r["speech_first"] for r in meta])

    print("\n=== 음악 축 EER (240개, 순차 파일) ===")
    print(f"{'방식':16s} {'전체':>7s} {'노래끼리':>8s} {'연주끼리':>8s} {'말먼저':>7s} {'음악먼저':>8s}")
    for k, v in M.items():
        v = np.array(v, float)
        print(f"{k:16s} {eer(v, ym):7.4f} {eer(v[song], ym[song]):8.4f} {eer(v[inst], ym[inst]):8.4f} "
              f"{eer(v[sf_], ym[sf_]):7.4f} {eer(v[~sf_], ym[~sf_]):8.4f}")

    print("\n=== 음성 축 EER (240개; 보컬 AI 여부 포함) ===")
    print(f"{'방식':16s} {'전체':>7s} {'연주파일만':>9s} {'노래파일만':>9s}")
    for k, v in V.items():
        v = np.array(v, float)
        print(f"{k:16s} {eer(v, yv):7.4f} {eer(v[inst], yv[inst]):9.4f} {eer(v[song], yv[song]):9.4f}")

    (SEQ / "scores.json").write_text(json.dumps({"music": {k: list(map(float, v)) for k, v in M.items()},
                                                 "voice": {k: list(map(float, v)) for k, v in V.items()}},
                                                ensure_ascii=False), encoding="utf-8")
    print(f"\n저장 {SEQ / 'scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
