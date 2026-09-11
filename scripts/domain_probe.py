"""DF-Arena 가 **어느 축에서 무너지는지** 통제된 비교로 찾는다.

배경 (2026-09-01)
  제로샷 홀드아웃 EER 0.0124 — 미지의 공격 13종을 1.24% 로 잡는다. 거의 완벽하다.
  그런데 대회 평가셋 음성 EER 은 0.218 이다. 18배 차이다.

  **모델이 약한 게 아니라 도메인이 다르다.** ASVspoof 에서 파인튜닝해봐야
  0.0124 → 0.01 이라 얻을 게 없다. 무엇이 0.0124 를 0.218 로 만드는지를 찾아야 한다.

설계
  같은 오디오에 변수 하나씩만 바꾼다. 검증셋을 통째로 바꾸는 것과 달리
  무엇 때문인지 갈라 볼 수 있다.

      진짜(REAL)                         가짜(FAKE)
      asv_bona      영어·깨끗            asv_spoof      영어·깨끗
      asv_bona_tel  영어·전화채널        asv_spoof_tel  영어·전화채널
      asv_bona_mp3  영어·MP3             asv_spoof_mp3  영어·MP3
      kspon         한국어·깨끗
      ktel          한국어·전화채널(실제)

  **한국어 가짜가 없어도 언어 효과를 잰다.** DF-Arena 가 내는 건 P(가짜)다.
  한국어 진짜 음성에 높은 가짜 점수를 준다면 그것만으로 EER 이 오른다.
  한쪽(진짜)만 봐도 도메인 이동이 드러난다.

  전화채널·MP3 는 make_eval_like_val.py 의 변환을 그대로 쓴다.
  ktel 은 AI Hub 상담 음성(KtelSpeech) — 시뮬레이션이 아닌 **실제** 협대역이다.

    python scripts/domain_probe.py --n 500
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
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
PARQUET = DATA / "raw" / "asvspoof2019-hf" / "data"
MODEL_DIR = DATA / "raw" / "dacon-open" / "baseline" / "model"
DF_DIR = MODEL_DIR / "df_arena_1b"
KSPON = DATA / "aihub" / "aihub-korean-speech" / "10.한국어음성" / "eval"
KTEL = DATA / "aihub" / "aihub-counsel-voice" / "상담 음성" / "Validation"
OUT = ROOT / "docs" / "domain_probe.json"

SR = 16_000
SEG = 64_600
SILENCE_RMS = 1e-5


def _mev():
    """make_eval_like_val.py 의 전화채널·MP3 변환을 재사용한다(중복 구현 금지)."""
    spec = importlib.util.spec_from_file_location(
        "mev", ROOT / "scripts" / "make_eval_like_val.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def eer(scores: np.ndarray, is_fake: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = is_fake[order]
    n_f, n_r = int(y.sum()), int((1 - y).sum())
    if n_f == 0 or n_r == 0:
        return float("nan")
    frr = 1.0 - np.cumsum(y) / n_f
    far = np.cumsum(1 - y) / n_r
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def seg_of(a: np.ndarray) -> np.ndarray:
    if a.size < SEG:
        return np.tile(a, SEG // a.size + 1)[:SEG].astype(np.float32)
    return a[:SEG].astype(np.float32, copy=False)


# ---------------------------------------------------------------- 소스별 적재

def load_asvspoof(n_bona: int, n_spoof: int, seed: int):
    """홀드아웃 공격(A07~A19)과 bonafide 를 가져온다. 학습에 안 쓴 것들이다."""
    import pyarrow.parquet as pq
    import soundfile as sf

    t = pq.read_table(PARQUET / "test-00000-of-00001.parquet",
                      columns=["system_id"])
    sids = t.column("system_id").to_pylist()
    rng = np.random.default_rng(seed)
    bona = [i for i, s in enumerate(sids) if s == "-"]
    spoof = [i for i, s in enumerate(sids) if s != "-"]
    pick = sorted(rng.choice(bona, min(n_bona, len(bona)), replace=False).tolist()
                  + rng.choice(spoof, min(n_spoof, len(spoof)), replace=False).tolist())

    col = pq.read_table(PARQUET / "test-00000-of-00001.parquet",
                        columns=["audio"]).column("audio")
    out = []
    for i in pick:
        a, sr = sf.read(io.BytesIO(col[i].as_py()["bytes"]),
                        dtype="float32", always_2d=False)
        a = np.asarray(a)
        if a.ndim > 1:
            a = a.mean(axis=1)
        out.append((a, 0 if sids[i] == "-" else 1))       # 1=가짜
    return out


def load_kspon(n: int, seed: int):
    """KsponSpeech. raw .pcm 16bit LE mono 16k 다."""
    files = sorted(KSPON.rglob("*.pcm"))
    if not files:
        return []
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), min(n, len(files)), replace=False)
    out = []
    for i in sorted(pick):
        raw = files[i].read_bytes()
        # 헤더 없는 raw 라 홀수 바이트로 끝나는 파일이 있다. 짝수로 잘라낸다.
        a = np.frombuffer(raw[:len(raw) // 2 * 2],
                          dtype="<i2").astype(np.float32) / 32768.0
        out.append((a, 0))
    return out


def load_ktel(n: int, seed: int):
    """AI Hub 상담 음성. zip 을 풀지 않고 안에서 바로 읽는다(101GB 라 풀 수 없다)."""
    import soundfile as sf

    zips = sorted(KTEL.glob("[[]원천[]]*wav*.zip"))
    if not zips:
        return []
    out = []
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(zips[0]) as z:
        names = [m for m in z.namelist() if m.lower().endswith(".wav")]
        if not names:
            return []
        pick = rng.choice(len(names), min(n, len(names)), replace=False)
        for i in sorted(pick):
            try:
                a, sr = sf.read(io.BytesIO(z.read(names[i])),
                                dtype="float32", always_2d=False)
            except Exception:
                continue
            a = np.asarray(a)
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr != SR:
                import librosa
                a = librosa.resample(a, orig_sr=sr, target_sr=SR,
                                     res_type="soxr_hq")
            out.append((a, 0))
    return out


# ---------------------------------------------------------------- 점수내기

def load_model(device):
    import os
    import torch

    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing
    cwd = Path.cwd()
    os.chdir(DF_DIR)
    try:
        m = DF_Arena_1B_Antispoofing.from_pretrained(
            str(DF_DIR), local_files_only=True, low_cpu_mem_usage=True)
    finally:
        os.chdir(cwd)
    return m.to(device).eval(), int(m.config.label2id["spoof"])


def score(model, spoof_idx, items, device, transform=None, rng=None, tmp=None):
    """맨 앞 한 구간의 P(가짜). transform 이 있으면 먼저 입힌다."""
    import torch

    out = np.zeros(len(items))
    for i, (a, _) in enumerate(items):
        w = transform(a, rng, tmp) if transform is not None else a
        if float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < SILENCE_RMS:
            out[i] = 0.0
            continue
        x = torch.from_numpy(seg_of(w)).to(device)
        with torch.inference_mode():
            p = torch.softmax(model(input_values=x)["logits"].float(), dim=-1)
        out[i] = float(p[0, spoof_idx])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="조건당 표본 수")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=311)
    args = ap.parse_args()

    import torch

    # cuDNN 은 이 카드에서 conv1d 를 터뜨린다(2026-09-01). 끄면 안정적이다.
    torch.backends.cudnn.enabled = False
    device = args.device if torch.cuda.is_available() else "cpu"

    mev = _mev()
    tmp = ROOT / "_probe_tmp.bin"
    rng = np.random.default_rng(args.seed)

    def tel(a, r, t):
        return mev.telephone(a.astype(np.float32), r, t)

    def mp3(a, r, t):
        import soundfile as sf
        t.write_bytes(mev.encode_mp3(a.astype(np.float32), 96))
        b, _ = sf.read(str(t), dtype="float32")
        return np.asarray(b)

    print("자료 적재…", flush=True)
    asv = load_asvspoof(args.n, args.n, args.seed)
    kspon = load_kspon(args.n, args.seed)
    ktel = load_ktel(args.n, args.seed)
    print(f"  ASVspoof {len(asv)}  KsponSpeech {len(kspon)}  KtelSpeech {len(ktel)}",
          flush=True)

    model, spoof_idx = load_model(device)
    print(f"모델 적재 완료 (spoof 인덱스 {spoof_idx})", flush=True)

    y_asv = np.array([lab for _, lab in asv])
    res, t0 = {}, time.time()

    for name, items, tf in [
        ("asv_clean", asv, None),
        ("asv_tel", asv, tel),
        ("asv_mp3", asv, mp3),
        ("kspon", kspon, None),
        ("ktel", ktel, None),
    ]:
        if not items:
            print(f"{name}: 자료 없음 — 건너뛴다", flush=True)
            continue
        s = score(model, spoof_idx, items, device, tf, rng, tmp)
        rec = {"n": len(items),
               "p_median": float(np.median(s)),
               "p_q90": float(np.quantile(s, 0.90))}
        if name.startswith("asv"):
            rec["eer"] = eer(s, y_asv)
            rec["real_median"] = float(np.median(s[y_asv == 0]))
            rec["fake_median"] = float(np.median(s[y_asv == 1]))
        res[name] = rec
        print(f"{name:10s} {json.dumps(rec, ensure_ascii=False)}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    tmp.unlink(missing_ok=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 읽는 법 ===")
    base = res.get("asv_clean", {}).get("eer")
    if base is not None:
        for k in ("asv_tel", "asv_mp3"):
            if k in res:
                print(f"{k:10s} EER {res[k]['eer']:.4f}  (깨끗할 때 {base:.4f})")
    rm = res.get("asv_clean", {}).get("real_median")
    if rm is not None:
        for k in ("kspon", "ktel"):
            if k in res:
                print(f"{k:10s} 진짜인데 P(가짜) 중앙 {res[k]['p_median']:.4f}  "
                      f"(영어 진짜 {rm:.4f})")
    print(f"\n→ {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
