"""공식 베이스라인을 **우리 검증셋에** 돌려 축별 EER 과 결합식을 측정한다.

왜 하나
  자체 학습 3회(v3/v4/v5)가 전부 공짜 베이스라인(ADS 0.65775)보다 0.10 이상 낮았다.
  베이스라인을 대체하려던 전제가 틀렸다. 이제 **어디가 약한지**를 재고 거기를 채운다.

  코드를 읽어 찾은 의심 지점 두 곳:

  1. FILE_FAKE = max(vp*vf, mp*mf) — 총점 45% 축인데 fake 확률에 presence 확률을
     곱한다. PANNs presence 는 클래스 확률의 max 라 보정된 값이 아니다. EER 은 전체
     파일 순위로 재므로 presence 의 불확실성이 fake 순위에 섞여 들어간다.
  2. 음악 축 — DF-Arena 는 speech anti-spoofing 인데 반주 스템에 그대로 쓴다.
     총점 27% 가 도메인 밖 추론이다.

  결합식 교체는 생성기 아티팩트를 학습하는 게 아니라 **순위 구조**를 고치는 일이라,
  로컬이 평가셋과 달라도 결론이 전이될 가능성이 높다. (v5 에서 확인된 대로 학습된
  것은 전이되지 않았다.)

  원시 점수를 캐싱하므로 결합식 실험은 재추론 없이 반복할 수 있다.

    python scripts/eval_baseline.py --split val --limit 300     # 추론 + 캐시
    python scripts/eval_baseline.py --split val --ablate-only   # 캐시로 결합식만

라이선스: DF-Arena 1B 는 비상업이다. 이 스크립트는 **측정 전용**이며 제출물이
아니다. 제출에 쓸지는 주최측 문의(docs/license_inquiry.md) 답변에 따른다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_EXT = ROOT / "data" / "external"
GENERATED = (_EXT / "generated") if _EXT.exists() else (ROOT / "data" / "generated")


def find_track(split: str, track_id: str) -> Path:
    """평가셋처럼 컨테이너가 섞여 있어도 찾는다.

    make_eval_like_val.py 가 만든 변형본은 한 디렉토리 안에 MP3/WAV/FLAC 이
    섞여 있다. 확장자를 하드코딩하면 그 검증셋을 못 읽는다.
    """
    base = GENERATED / split / track_id
    for ext in (".flac", ".mp3", ".wav"):
        p = base.with_suffix(ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"{base}.{{flac,mp3,wav}} 중 아무것도 없다")
CACHE = (_EXT / "features") if _EXT.exists() else (ROOT / "data" / "features")

BASELINE = Path("E:/dacon236749_data/raw/dacon-open/baseline")
MODEL_DIR = BASELINE / "model"
DF_DIR = MODEL_DIR / "df_arena_1b"
PANNS_DIR = MODEL_DIR / "panns"
HTDEMUCS_DIR = MODEL_DIR / "htdemucs"

SR = 16_000
PANNS_SR = 32_000
SEG = 64_600
SILENCE_RMS = 1e-5
TARGETS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]


# --------------------------------------------------------------------------
# 베이스라인과 동일한 구간 분할
# --------------------------------------------------------------------------

def segment_starts(n: int) -> list[int]:
    if n <= SEG:
        return [0]
    last = n - SEG
    starts = list(range(0, last + 1, SEG))
    if starts[-1] != last:
        starts.append(last)
    return starts


def extract_segment(a: np.ndarray, start: int) -> np.ndarray:
    if a.size < SEG:
        return np.tile(a, SEG // a.size + 1)[:SEG].astype(np.float32)
    return a[start:start + SEG].astype(np.float32, copy=False)


def load_track_compat(path: Path, channels: int, samplerate: int):
    """demucs 4.1 에서 사라진 load_track 을 대신한다.

    원본은 오디오를 모델의 샘플레이트·채널수로 맞춰 (C, T) 텐서로 준다.
    버전을 되돌리는 대신 같은 동작을 직접 만든다 — 오디오 로드일 뿐이다.
    """
    import librosa
    import torch
    w, _ = librosa.load(str(path), sr=samplerate, mono=False, dtype=np.float32)
    w = np.atleast_2d(np.asarray(w, dtype=np.float32))
    if w.shape[0] == 1 and channels > 1:
        w = np.repeat(w, channels, axis=0)
    elif w.shape[0] > channels:
        w = w[:channels]
    return torch.from_numpy(np.ascontiguousarray(w))


# --------------------------------------------------------------------------
# 세 모델
# --------------------------------------------------------------------------

def load_panns(device):
    import shutil
    from panns_inference import AudioTagging, labels
    tgt = Path.home() / "panns_data" / "class_labels_indices.csv"
    tgt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PANNS_DIR / "class_labels_indices.csv", tgt)
    model = AudioTagging(checkpoint_path=str(PANNS_DIR / "Cnn14_mAP=0.431.pth"),
                         device=device)
    groups = json.loads((PANNS_DIR / "component_labels.json").read_text(encoding="utf-8"))
    idx = {label: i for i, label in enumerate(labels)}
    return model, [idx[l] for l in groups["voice"]], [idx[l] for l in groups["music"]]


def presence(model, vi, mi, audio):
    import librosa
    segs = []
    for s in segment_starts(audio.size):
        seg = extract_segment(audio, s)
        segs.append(librosa.resample(seg, orig_sr=SR, target_sr=PANNS_SR,
                                     res_type="soxr_hq"))
    pred, _ = model.inference(np.stack(segs))
    return float(pred[:, vi].max()), float(pred[:, mi].max())


def load_htdemucs():
    import torch
    from demucs.pretrained import get_model
    orig = torch.load

    def trusted(*a, **k):
        k.setdefault("weights_only", False)
        return orig(*a, **k)

    torch.load = trusted
    try:
        m = get_model("htdemucs", repo=HTDEMUCS_DIR)
    finally:
        torch.load = orig
    return m.cpu().eval()


def separate(path: Path, model, device):
    import torch
    import torchaudio
    from demucs.apply import apply_model
    wav = load_track_compat(path, model.audio_channels, model.samplerate).float()
    mono = wav.mean(0)
    mu, sd = mono.mean(), mono.std()
    if float(sd) < 1e-8:
        n = max(1, round(wav.shape[-1] * SR / model.samplerate))
        z = np.zeros(n, dtype=np.float32)
        return z, z.copy()
    with torch.inference_mode():
        src = apply_model(model, ((wav - mu) / sd)[None], device=device,
                          shifts=0, split=True, overlap=0.25, progress=False)[0]
    src = src * sd + mu
    vi = model.sources.index("vocals")
    voice = src[vi].mean(0, keepdim=True)
    music = torch.stack([src[i] for i, s in enumerate(model.sources)
                         if s != "vocals"]).sum(0).mean(0, keepdim=True)

    def to16k(t):
        return torchaudio.functional.resample(
            t, model.samplerate, SR)[0].cpu().numpy().astype(np.float32)

    return to16k(voice), to16k(music)


def load_df_arena(device):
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


def fake_scores(model, spoof_idx, audio, device) -> list[float]:
    """구간별 점수를 **전부** 돌려준다.

    베이스라인은 max 만 쓴다. max/평균/분위수 중 무엇이 나은지 재려면 원시값이 있어야 한다.
    """
    import torch
    if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
        return [0.0]
    out = []
    for s in segment_starts(audio.size):
        x = torch.from_numpy(extract_segment(audio, s)).to(device)
        with torch.inference_mode():
            p = torch.softmax(model(input_values=x)["logits"].float(), dim=-1)
        out.append(float(p[0, spoof_idx]))
    return out


# --------------------------------------------------------------------------
# 결합식 실험
# --------------------------------------------------------------------------

def agg(scores: list[float], how: str) -> float:
    a = np.asarray(scores, dtype=np.float64)
    return {"max": a.max(), "mean": a.mean(),
            "p75": np.quantile(a, 0.75), "p90": np.quantile(a, 0.90)}[how]


RULES = {
    "baseline  max(vp*vf, mp*mf)": lambda vf, mf, vp, mp: np.maximum(vp * vf, mp * mf),
    "presence 제거  max(vf, mf)": lambda vf, mf, vp, mp: np.maximum(vf, mf),
    "하드 게이트": lambda vf, mf, vp, mp: np.maximum(
        np.where(vp > 0.5, vf, 0.0), np.where(mp > 0.5, mf, 0.0)),
    "noisy-OR": lambda vf, mf, vp, mp: 1 - (1 - vp * vf) * (1 - mp * mf),
    "presence 가중 평균": lambda vf, mf, vp, mp: (vp * vf + mp * mf) / (vp + mp + 1e-9),
}


def report(y, vf, mf, vp, mp, title: str):
    from deepvoice.metrics import competition_score
    print(f"\n{title}")
    print(f"{'결합식':<28} {'ADS':>7} {'file':>7} {'voice':>7} {'music':>7}")
    best = None
    for name, fn in RULES.items():
        file_p = np.clip(fn(vf, mf, vp, mp), 0, 1)
        r = competition_score(
            file_fake_true=y[:, 0], file_fake_pred=file_p,
            voice_fake_true=y[:, 1], voice_fake_pred=vf,
            music_fake_true=y[:, 2], music_fake_pred=mf,
            voice_present_true=y[:, 3], voice_present_pred=vp,
            music_present_true=y[:, 4], music_present_pred=mp,
        ).as_dict()
        print(f"{name:<28} {r['ads']:>7.4f} {r['file_eer']:>7.3f} "
              f"{r['voice_eer']:>7.3f} {r['music_eer']:>7.3f}")
        if best is None or r["ads"] > best[1]:
            best = (name, r["ads"])
    print(f"  최고: {best[0]}  ADS {best[1]:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="0 이면 전부")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ablate-only", action="store_true",
                    help="추론 없이 캐시로 결합식만 비교한다")
    args = ap.parse_args()

    rows = list(csv.DictReader(
        (GENERATED / f"{args.split}_labels.csv").open(encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    y = np.array([[int(r[t]) for t in TARGETS] for r in rows], dtype=np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    raw_path = CACHE / f"baseline_raw_{args.split}_{len(rows)}.json"

    if args.ablate_only or raw_path.is_file():
        if not raw_path.is_file():
            sys.exit(f"{raw_path} 가 없다. --ablate-only 없이 먼저 돌릴 것")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        print(f"캐시 사용: {raw_path.name}  {len(raw['vf'])}개")
    else:
        import soundfile as sf
        import torch

        # CPU 를 묶는다. 이 기계는 물리 8코어인데 torch 기본값이 intra-op 8 +
        # interop 8 이라 혼자 다 먹는다. WDDM 에서 GPU 명령 처리는 CPU 쪽 드라이버
        # 스레드가 하므로, CPU 가 포화되면 명령이 타임아웃하고 그게
        # "CUDA error: unknown error" 로 나온다(2026-09-01 세 번 관측).
        # cuDNN 을 끈다. 오늘 세 번 본 "CUDA error: unknown error" 는 특징추출
        # 에서 난 CUDNN_STATUS_EXECUTION_FAILED 와 같은 뿌리로 보인다. 끄고
        # 돌린 추출은 53샤드를 실패 0회로 통과했다. 켠 채로는 4샤드가 한계였다.
        torch.backends.cudnn.enabled = False

        _th = int(os.environ.get("OMP_NUM_THREADS") or 0)
        if _th > 0:
            torch.set_num_threads(_th)
            try:
                torch.set_num_interop_threads(_th)
            except RuntimeError:
                pass            # 이미 병렬 작업이 시작됐으면 못 바꾼다. 무시한다
            print(f"CPU 스레드 {_th} 로 제한", flush=True)

        device = args.device if torch.cuda.is_available() else "cpu"
        print(f"device={device}  {len(rows)}개 추론", flush=True)

        # 중간 저장. DF-Arena 를 900개에 30분 연속으로 돌리면 이 카드에서
        # "CUDA error: unknown error" 로 드라이버가 튄다(2026-09-01 두 번 재현.
        # 단독 실행이었으므로 다른 작업과의 경합이 아니다). 한 번 죽으면 컨텍스트가
        # 못 쓰게 되어 프로세스를 새로 띄워야 한다. 그러니 25개마다 저장하고
        # 다시 돌리면 그 지점부터 잇는다.
        part_path = CACHE / f"baseline_raw_{args.split}_{len(rows)}.partial.json"
        ids = [r["ID"] for r in rows]
        part = {}
        if part_path.is_file():
            try:
                cand = json.loads(part_path.read_text(encoding="utf-8"))
                if cand.get("ids") == ids:
                    part = cand
                else:
                    print("중간파일이 다른 목록이다 — 버린다", flush=True)
            except json.JSONDecodeError:
                print("중간파일이 깨졌다 — 버린다", flush=True)

        t0 = time.time()
        if len(part.get("vp", [])) == len(rows):
            vps, mps = part["vp"], part["mp"]
            print(f"presence 캐시 사용 ({len(vps)}개)", flush=True)
        else:
            pm, vi, mi = load_panns(device)
            vps, mps = [], []
            for i, r in enumerate(rows, 1):
                a, _ = sf.read(str(find_track(args.split, r["ID"])),
                               dtype="float32", always_2d=False)
                a = np.asarray(a)
                if a.ndim > 1:
                    a = a.mean(axis=1)
                v, m = presence(pm, vi, mi, a)
                vps.append(v)
                mps.append(m)
                if i % 100 == 0:
                    print(f"  presence {i}/{len(rows)}", flush=True)
            del pm
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"presence {time.time() - t0:.0f}s", flush=True)
            part = {"ids": ids, "vp": vps, "mp": mps, "vf": [], "mf": []}
            part_path.write_text(json.dumps(part), encoding="utf-8")

        t1 = time.time()
        df, spoof = load_df_arena(device)
        hd = load_htdemucs()
        vf_seg = list(part.get("vf", []))
        mf_seg = list(part.get("mf", []))
        done = min(len(vf_seg), len(mf_seg))
        vf_seg, mf_seg = vf_seg[:done], mf_seg[:done]
        if done:
            print(f"이어서 진행 — {done}/{len(rows)} 부터", flush=True)
        for i, r in enumerate(rows[done:], done + 1):
            p = find_track(args.split, r["ID"])
            va, ma = separate(p, hd, device)
            vf_seg.append(fake_scores(df, spoof, va, device))
            mf_seg.append(fake_scores(df, spoof, ma, device))
            if i % 25 == 0:
                part["vf"], part["mf"] = vf_seg, mf_seg
                part_path.write_text(json.dumps(part), encoding="utf-8")
                el = time.time() - t1
                per = el / max(i - done, 1)
                left = (len(rows) - i) * per / 60
                print(f"  분리+판별 {i}/{len(rows)}  "
                      f"({per:.2f}s/파일, 남은 {left:.0f}분)", flush=True)
        raw = {"ids": ids, "vp": vps, "mp": mps, "vf": vf_seg, "mf": mf_seg}
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
        part_path.unlink(missing_ok=True)
        print(f"원시 점수 저장 → {raw_path.name}  ({time.time() - t1:.0f}s)")

    vp = np.asarray(raw["vp"])
    mp = np.asarray(raw["mp"])
    print(f"\npresence 분포: vp 중앙 {np.median(vp):.3f} / mp 중앙 {np.median(mp):.3f}")
    print(f"  vp<0.5 인 파일 {int((vp < 0.5).sum())}개, mp<0.5 {int((mp < 0.5).sum())}개")

    for how in ("max", "mean", "p90"):
        vf = np.array([agg(s, how) for s in raw["vf"]])
        mf = np.array([agg(s, how) for s in raw["mf"]])
        report(y[:len(vf)], vf, mf, vp, mp, f"=== 구간 집계 = {how} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
