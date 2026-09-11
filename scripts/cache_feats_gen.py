"""우리가 만든 합성 데이터셋(train/val)의 conformer 입력을 캐시한다.

왜 ASVspoof 용과 따로 두나
  `cache_ssl_feats.py` 는 ASVspoof 파케이 전용이고 파일당 한 구간만 뽑는다.
  여기는 우리 검증셋이라 컨테이너가 섞여 있고(MP3/WAV/FLAC), 길이가 4~60초라
  파일당 여러 구간이 나오며, 라벨이 축별로 세 개다.

무엇을 노리는가 (2026-09-01 진단)
  출처별 P(가짜) 중앙값을 재보니 문제가 뒤집혀 있었다.

      가짜  asv4-hold           0.9796    잘 잡는다
      가짜  gen-acestep-vocal   0.9575    잘 잡는다
      가짜  sonics-fv-va        0.9557    잘 잡는다
      진짜  proc-resynth-rs     0.9374    ← 후처리한 **진짜**를 가짜라 한다
      진짜  musan-rv (실제 노래) 0.7570
      진짜  (음성 없는 파일)      0.7176
      진짜  asvspoof-real       0.1101

  가짜를 놓치는 게 아니라 **진짜를 가짜라고 한다.** 음성 EER 0.1467 중 0.087 이
  이 오경보에서 나온다(후처리·실제노래·무음성을 빼면 0.0594).

  그러니 학습 목표는 탐지력 향상이 아니라 **오경보 감소**다. REAL 쪽에 후처리
  재합성·실제 노래·음성+음악 혼합을 충분히 넣고 경계를 다시 긋는다.

생성기 홀드아웃
  train 과 val 은 생성기가 겹치지 않게 이미 구성돼 있다.

      train   asv15-train / sonics-fv-tr / gen-acestep-music
      val     asv4-hold   / sonics-fv-va / gen-acestep-vocal

구간 표집
  파일당 최대 4구간을 고르게 뽑는다. 전부 뽑으면 5.8만 구간(30GB, GPU 1.8시간)이라
  과하다. 제로샷 기준선도 **같은 표집**으로 다시 재므로 비교는 공정하다.

    python scripts/cache_feats_gen.py --split train
    python scripts/cache_feats_gen.py --split val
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

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
GENERATED = DATA / "generated"
MODEL_DIR = DATA / "raw" / "dacon-open" / "baseline" / "model"
DF_DIR = MODEL_DIR / "df_arena_1b"
HTDEMUCS_DIR = MODEL_DIR / "htdemucs"

SR = 16_000
SEG = 64_600
T_FRAMES, D_EMB = 201, 1280
SILENCE_RMS = 1e-5

KEEP = ("VOICE_FAKE", "MUSIC_FAKE", "FILE_FAKE", "VOICE_PRESENT",
        "MUSIC_PRESENT", "recipe", "voice_dataset", "music_dataset")


def find_track(split: str, tid: str) -> Path:
    """평가셋처럼 컨테이너가 섞여 있어도 찾는다(val_mix/val_eval 대응)."""
    base = GENERATED / split / tid
    for ext in (".flac", ".mp3", ".wav"):
        p = base.with_suffix(ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"{base}.{{flac,mp3,wav}} 중 아무것도 없다")


def seg_starts(n: int, cap: int) -> list[int]:
    """구간 시작점. cap 개를 넘으면 고르게 솎는다(앞뒤 치우침 없이)."""
    if n <= SEG:
        return [0]
    last = n - SEG
    starts = list(range(0, last + 1, SEG))
    if starts[-1] != last:
        starts.append(last)
    if len(starts) <= cap:
        return starts
    idx = np.linspace(0, len(starts) - 1, cap).round().astype(int)
    return [starts[i] for i in sorted(set(idx.tolist()))]


def extract(a: np.ndarray, s: int) -> np.ndarray:
    if a.size < SEG:
        return np.tile(a, SEG // a.size + 1)[:SEG].astype(np.float32)
    return a[s:s + SEG].astype(np.float32, copy=False)


def build_manifest(split: str, cap: int) -> list[dict]:
    import soundfile as sf

    csv_path = GENERATED / f"{split}_labels.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    man = []
    for r in rows:
        p = find_track(split, r["ID"])
        n = sf.info(str(p)).frames
        for j, s in enumerate(seg_starts(n, cap)):
            man.append({"ID": r["ID"], "seg": j, "start": int(s),
                        **{k: r.get(k, "") for k in KEEP}})
    return man


def load_htdemucs():
    """eval_baseline.py 와 **같은 방식**으로 불러야 스템 분포가 일치한다."""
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


def separate_voice(path: Path, model, device) -> np.ndarray:
    """보컬 스템만 돌려준다. 반주는 안 쓴다 — 음악 축은 원본 혼합음이 더 나았다
    (df 스템 0.419 vs df_full 0.411, 제출로 확인)."""
    import librosa
    import torch
    import torchaudio
    from demucs.apply import apply_model

    # eval_baseline.load_track_compat 과 같은 동작. demucs 4.1 에서 load_track 이
    # 사라져 직접 만든 것이고, 여기서 다르게 읽으면 스템 분포가 어긋난다.
    w, _ = librosa.load(str(path), sr=model.samplerate, mono=False,
                        dtype=np.float32)
    w = np.atleast_2d(np.asarray(w, dtype=np.float32))
    if w.shape[0] == 1 and model.audio_channels > 1:
        w = np.repeat(w, model.audio_channels, axis=0)
    elif w.shape[0] > model.audio_channels:
        w = w[:model.audio_channels]
    wav = torch.from_numpy(np.ascontiguousarray(w)).float()
    mono = wav.mean(0)
    mu, sd = mono.mean(), mono.std()
    if float(sd) < 1e-8:
        n = max(1, round(wav.shape[-1] * SR / model.samplerate))
        return np.zeros(n, dtype=np.float32)
    with torch.inference_mode():
        src = apply_model(model, ((wav - mu) / sd)[None], device=device,
                          shifts=0, split=True, overlap=0.25, progress=False)[0]
    src = src * sd + mu
    voice = src[model.sources.index("vocals")].mean(0, keepdim=True)
    return torchaudio.functional.resample(
        voice, model.samplerate, SR)[0].cpu().numpy().astype(np.float32)


def load_backbone(device):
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
    return m.to(device).eval().backbone


def full_feature(bb, x):
    """conformer 직전까지. first_bn 은 학습 대상이라 굽지 않는다."""
    import torch

    with torch.inference_mode():
        out = bb.ssl_model(x.unsqueeze(0))
        y0, full = bb.get_attenF1D(out.hidden_states)
        y0 = bb.sig(bb.fc0(y0))
        y0 = y0.view(y0.shape[0], y0.shape[1], y0.shape[2], -1)
        full = torch.sum(full * y0, dim=1)
    return full


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--max-seg", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stem", default="full", choices=["full", "voice"],
                    help="full=원본 혼합음, voice=HTDemucs 로 분리한 보컬 스템")
    ap.add_argument("--cudnn", dest="no_cudnn", action="store_false")
    ap.set_defaults(no_cudnn=True)
    args = ap.parse_args()

    import soundfile as sf
    import torch

    _th = int(os.environ.get("OMP_NUM_THREADS") or 0)
    if _th > 0:
        torch.set_num_threads(_th)
        try:
            torch.set_num_interop_threads(_th)
        except RuntimeError:
            pass

    suffix = "" if args.stem == "full" else f"_{args.stem}"
    out_dir = DATA / "feats" / f"gen_{args.split}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"

    # 목록은 스템과 무관하다 — 구간 시작점은 원본 길이로 정해지기 때문이다.
    # full 쪽 목록이 있으면 그대로 재사용해 헤더 읽기(6,900파일)를 건너뛴다.
    shared = DATA / "feats" / f"gen_{args.split}" / "manifest.json"
    if not man_path.is_file() and shared.is_file():
        man_path.write_text(shared.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"full 쪽 목록 재사용 → {man_path}", flush=True)

    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        print(f"기존 목록 사용: {len(man):,} 구간", flush=True)
    else:
        print("목록 작성 중(길이를 읽는다)…", flush=True)
        man = build_manifest(args.split, args.max_seg)
        man_path.write_text(json.dumps(man), encoding="utf-8")
        print(f"목록 작성: {len(man):,} 구간 "
              f"({len({r['ID'] for r in man}):,} 파일)", flush=True)

    # 샤드 크기를 못 바꾸게 잠근다. 번호가 크기에 따라 달라지므로 도중에 바꾸면
    # 250행 기준 shard_0080 자리에 50행 기준 데이터(목록 4000~4050번)가 들어간다.
    # 2026-09-02 에 실제로 그렇게 캐시가 깨졌다 — 학습하면 라벨이 통째로 어긋난다.
    size_lock = out_dir / "shard_size.txt"
    if size_lock.is_file():
        locked = int(size_lock.read_text(encoding="utf-8").strip())
        if locked != args.shard_size:
            sys.exit(f"이 캐시는 샤드 크기 {locked} 로 만들어졌다. "
                     f"--shard-size {locked} 로 돌리거나 {out_dir} 를 비울 것 "
                     f"(지금 값 {args.shard_size})")
    else:
        size_lock.write_text(str(args.shard_size), encoding="utf-8")

    n_sh = (len(man) + args.shard_size - 1) // args.shard_size
    todo = [k for k in range(n_sh) if not (out_dir / f"shard_{k:04d}.done").is_file()]
    gb = len(man) * T_FRAMES * D_EMB * 2 / 1024 ** 3
    print(f"샤드 {n_sh}개 중 {len(todo)}개 남음  (예상 {gb:.1f} GB)", flush=True)
    if not todo:
        print("이미 전부 있다")
        return 0

    # cuDNN 은 이 카드에서 conv1d 를 터뜨린다(2026-09-01). 끄면 안정적이다.
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
        print("cuDNN 끔", flush=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    bb = load_backbone(device)
    hd = load_htdemucs() if args.stem == "voice" else None
    print(f"backbone 로드 완료 device={device} stem={args.stem}", flush=True)

    cur_id, cur_a = None, None            # 같은 파일의 구간들은 한 번만 읽는다
    t0 = time.time()
    for j, k in enumerate(todo, 1):
        lo, hi = k * args.shard_size, min((k + 1) * args.shard_size, len(man))
        rows = man[lo:hi]
        buf = np.zeros((len(rows), T_FRAMES, D_EMB), dtype=np.float16)

        for i, r in enumerate(rows):
            if r["ID"] != cur_id:
                track = find_track(args.split, r["ID"])
                if hd is not None:
                    # 분리는 파일당 한 번. 구간마다 하면 4배 든다.
                    a = separate_voice(track, hd, device)
                else:
                    a, sr = sf.read(str(track), dtype="float32", always_2d=False)
                    a = np.asarray(a)
                    if a.ndim > 1:
                        a = a.mean(axis=1)
                cur_id, cur_a = r["ID"], a
            w = extract(cur_a, r["start"])
            if float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < SILENCE_RMS:
                continue                  # 무음 구간은 0 으로 둔다
            x = torch.from_numpy(w).to(device)
            buf[i] = full_feature(bb, x)[0].detach().to(torch.float16).cpu().numpy()

        np.save(out_dir / f"shard_{k:04d}.npy", buf)
        (out_dir / f"shard_{k:04d}.done").write_text("ok", encoding="utf-8")
        el = time.time() - t0
        print(f"  샤드 {k:04d} 저장 ({j}/{len(todo)}, "
              f"남은 {(len(todo) - j) * el / j / 60:.0f}분)", flush=True)

    print(f"완료 — {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
