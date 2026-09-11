"""**부분 합성**을 잡는지 보고, 구간 분할을 어떻게 해야 하는지 정한다.

왜 이 가설인가 (2026-09-02)
  오늘 일곱 가지를 단일 요인으로 재서 전부 기각했다.

      조합식 / 헤드 파인튜닝 / 언어 / 전화채널·MP3 / 규정형 후처리 /
      구조 다른 앙상블 / 최신 TTS(ElevenLabs EER 0.0100)

  깨끗한 조건에서 DF-Arena 는 전부 훌륭한데 평가셋은 0.218 이다.
  남은 단서는 둘이다.

    1. 크게 나빠진 유일한 조건이 **섞임**이다.
       ASVspoof 깨끗 0.010  →  음악과 섞은 뒤 0.0685  (7배)

    2. M안이 `FULL_AGG` 를 max→mean 으로 바꿔서 **졌다**(−0.0086).
       평균이 지고 최대가 이긴다는 것은 **가짜 증거가 일부 구간에 몰려 있다**는 뜻이다.

  주관이 국립과학수사연구원인 것도 같은 방향이다. 법과학이 다루는 것은 통짜
  합성물이 아니라 **실제 녹음에 합성 구간을 끼워 넣은 파일**이다. 우리 검증셋에는
  그런 샘플이 하나도 없어서 지금까지 보이지 않았다.

무엇을 재는가
  진짜 녹음(KsponSpeech, 한국어)을 이어 붙여 15~30초를 만들고, 그중 1~3초를
  최신 TTS(ElevenLabs)로 갈아 끼운다. 라벨은 FAKE 다 — 성분이 새로 생성됐다.
  대조군은 같은 녹음을 그대로 둔 REAL 이다.

  **DF-Arena 입력은 64,600 샘플 고정**이라 창을 줄일 수 없다. 대신 hop 을 줄여
  촘촘히 훑는다. 1~3초짜리 삽입은 4.04초 창에 부분적으로만 담기므로, 겹치지 않으면
  경계에 걸려 희석된다.

      hop 64600  겹침 없음      지금 방식
      hop 32300  50% 겹침
      hop 16150  75% 겹침

  집계는 mean / max / p90 을 같이 본다.

    python scripts/probe_partial.py --n 100
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
KSPON = DATA / "aihub" / "aihub-korean-speech" / "10.한국어음성" / "eval"
ELEVEN = DATA / "raw" / "elevenlabs" / "elevenlabs_dataset.zip"

SR, SEG = 16_000, 64_600
SILENCE_RMS = 1e-5


def eer(scores: np.ndarray, is_fake: np.ndarray) -> float:
    o = np.argsort(-scores, kind="mergesort")
    y = is_fake[o]
    nf, nr = int(y.sum()), int((1 - y).sum())
    if nf == 0 or nr == 0:
        return float("nan")
    frr = 1.0 - np.cumsum(y) / nf
    far = np.cumsum(1 - y) / nr
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def starts(n: int, hop: int) -> list[int]:
    if n <= SEG:
        return [0]
    last = n - SEG
    st = list(range(0, last + 1, hop))
    if st[-1] != last:
        st.append(last)
    return st


def load_kspon(n: int, rng) -> list[np.ndarray]:
    files = sorted(KSPON.rglob("*.pcm"))
    pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
    out = []
    for i in pick:
        raw = files[int(i)].read_bytes()
        a = np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        if a.size > SR // 2:
            out.append(a)
    return out


def load_eleven(n: int, rng) -> list[np.ndarray]:
    import librosa
    import soundfile as sf

    z = zipfile.ZipFile(ELEVEN)
    names = [m for m in z.namelist() if m.lower().endswith(".wav")]
    pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
    out = []
    for i in pick:
        a, sr = sf.read(io.BytesIO(z.read(names[int(i)])), dtype="float32",
                        always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr != SR:
            a = librosa.resample(a, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        if a.size > SR:
            out.append(a)
    return out


def match_level(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """삽입 구간의 음량을 주변에 맞춘다. 안 맞추면 '조용하면 가짜' 같은
    엉뚱한 단서를 만들어 실험이 무의미해진다."""
    rx = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    rr = float(np.sqrt(np.mean(ref ** 2) + 1e-12))
    return x * (rr / rx)


def build(n: int, rng) -> tuple[list, list]:
    """(진짜 원본, 부분합성본) 쌍을 만든다. 같은 바탕이라 비교가 공정하다."""
    base_src = load_kspon(n * 8, rng)
    fake_src = load_eleven(n * 2, rng)
    reals, fakes = [], []
    bi = 0
    for _ in range(n):
        # 15~30초가 되도록 이어 붙인다
        want = int(rng.uniform(15, 30) * SR)
        chunks = []
        got = 0
        while got < want and bi < len(base_src):
            c = base_src[bi]; bi += 1
            chunks.append(c); got += c.size
        if got < 8 * SR:
            break
        base = np.concatenate(chunks)[:want]
        reals.append(base.copy())

        # 1~3초를 TTS 로 갈아 끼운다
        d = int(rng.uniform(1.0, 3.0) * SR)
        f = fake_src[int(rng.integers(len(fake_src)))]
        if f.size < d:
            f = np.tile(f, d // f.size + 1)
        s0 = int(rng.integers(0, max(1, f.size - d)))
        clip = f[s0:s0 + d]
        pos = int(rng.integers(0, max(1, base.size - d)))
        y = base.copy()
        y[pos:pos + d] = match_level(clip, base[pos:pos + d])
        fakes.append(y)
    return reals, fakes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import torch
    import importlib.util

    torch.backends.cudnn.enabled = False
    spec = importlib.util.spec_from_file_location(
        "dp", ROOT / "scripts" / "domain_probe.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)

    rng = np.random.default_rng(args.seed)
    print("부분 합성 자료 만드는 중…", flush=True)
    reals, fakes = build(args.n, rng)
    print(f"진짜 {len(reals)}개 / 부분합성 {len(fakes)}개  "
          f"(평균 {np.mean([r.size for r in reals]) / SR:.1f}초, 삽입 1~3초)",
          flush=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    model, spoof_idx = dp.load_model(device)

    def seg_scores(a: np.ndarray, hop: int) -> np.ndarray:
        out = []
        for s in starts(a.size, hop):
            w = a[s:s + SEG]
            if w.size < SEG:
                w = np.pad(w, (0, SEG - w.size))
            if float(np.sqrt(np.mean(w ** 2))) < SILENCE_RMS:
                out.append(0.0)
                continue
            x = torch.from_numpy(w.astype(np.float32)).to(device)
            with torch.inference_mode():
                p = torch.softmax(model(input_values=x)["logits"].float(), dim=-1)
            out.append(float(p[0, spoof_idx]))
        return np.asarray(out)

    hops = [SEG, SEG // 2, SEG // 4]
    y = np.r_[np.zeros(len(reals)), np.ones(len(fakes))]
    t0 = time.time()
    res = {}
    for hop in hops:
        segs = [seg_scores(a, hop) for a in reals + fakes]
        for agg, fn in [("mean", np.mean), ("max", np.max),
                        ("p90", lambda v: np.quantile(v, 0.90))]:
            res[(hop, agg)] = eer(np.array([fn(s) for s in segs]), y)
        nseg = int(np.mean([len(s) for s in segs]))
        print(f"  hop {hop:6d} ({SEG // hop}배 겹침, 파일당 {nseg}구간)  "
              f"({time.time() - t0:.0f}s)", flush=True)

    print(f"\n{'hop':>8s} {'겹침':>6s}   mean     max      p90")
    for hop in hops:
        ov = f"{100 - 100 * hop // SEG}%"
        print(f"{hop:8d} {ov:>6s}   {res[(hop,'mean')]:.4f}   "
              f"{res[(hop,'max')]:.4f}   {res[(hop,'p90')]:.4f}")

    best = min(res, key=res.get)
    print(f"\n최고: hop {best[0]} / {best[1]}  EER {res[best]:.4f}")
    print(f"지금 방식(hop {SEG} / mean): EER {res[(SEG,'mean')]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
