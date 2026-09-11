"""DF-Arena 가 **최신 TTS** 를 잡는지 본다. 오늘 남은 마지막 가설이다.

배경 (2026-09-02)
  하루 종일 "진짜를 가짜라 하는" 오경보 쪽을 고쳤고, 전부 축당 0.01 이었다.
  그리고 오늘 소거된 목록은 이렇다.

      조합식 튜닝        소진
      헤드 파인튜닝      0.008 / 0.011 / ~0.001
      언어(한국어)       원인 아님 (오히려 더 잘 잡는다)
      전화채널·MP3       원인 아님
      규정형 후처리      DF-Arena 를 안 속인다
      구조 다른 앙상블   AASIST 단독 0.3922, 결합은 전부 더 나쁨

  한 번도 시험 안 한 것이 남았다 — **가짜 쪽**이다.

      우리 검증셋의 가짜 음성
        asv4-hold           ASVspoof2019 공격 (2019년 기술)
        sonics-fv-va        AI 노래
        gen-acestep-vocal   AI 노래

  최신 TTS 가 하나도 없다. 2026년 대회의 가짜가 2019년 공격일 리 없다.
  제로샷 음성복제(ElevenLabs, Gemini, Cartesia, Higgs, Index-TTS ...)는
  예전 탐지기를 무력화하는 것으로 알려져 있고, DF-Arena 도 AASIST 도 본 적이 없다.

  **이게 사실이면 오늘의 실패 전부가 설명된다.** 문제가 가짜 쪽인데 계속
  진짜 쪽을 고치고 있었으니 아무리 고쳐도 0.01 이었던 것이다.

자료
  MLAAD (mueller91/MLAAD, CC BY-NC 4.0). NC 는 2026-08-29 주최측 답변으로 허용됐다.
  32GB 전부가 아니라 생성기당 일부만 받아 잰다.

판정
  ASVspoof 홀드아웃에서 DF-Arena 는 EER 0.0124 다. 최신 TTS 에서도 그 정도면
  이 가설도 기각이고, 훨씬 나쁘면 원인을 찾은 것이다.

    python scripts/probe_mlaad.py --per-gen 25
"""

from __future__ import annotations

import argparse
import collections
import json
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
DEST = DATA / "raw" / "mlaad-sample"
REPO = "mueller91/MLAAD"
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


def fetch(per_gen: int, lang: str) -> dict[str, list[Path]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(REPO, files_metadata=True)
    names = [s.rfilename for s in info.siblings
             if s.rfilename.startswith(f"fake/{lang}/")]
    by = collections.defaultdict(list)
    for n in names:
        parts = n.split("/")
        if len(parts) > 3:
            by[parts[2]].append(n)

    DEST.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[Path]] = {}
    for gi, (gen, files) in enumerate(sorted(by.items()), 1):
        got = []
        for n in sorted(files)[:per_gen]:
            local = DEST / n
            if not local.is_file():
                try:
                    p = hf_hub_download(REPO, n, repo_type="dataset")
                    local.parent.mkdir(parents=True, exist_ok=True)
                    local.write_bytes(Path(p).read_bytes())
                except Exception:
                    continue
            got.append(local)
        if got:
            out[gen] = got
        print(f"  [{gi:2d}/{len(by)}] {gen:36s} {len(got):3d}개", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-gen", type=int, default=25)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    import librosa
    import importlib.util

    torch.backends.cudnn.enabled = False
    spec = importlib.util.spec_from_file_location(
        "dp", ROOT / "scripts" / "domain_probe.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)

    print(f"MLAAD {args.lang} 내려받기 (생성기당 {args.per_gen}개)", flush=True)
    groups = fetch(args.per_gen, args.lang)
    if not groups:
        sys.exit("받은 파일이 없다")

    device = args.device if torch.cuda.is_available() else "cpu"
    model, spoof_idx = dp.load_model(device)
    print(f"\nDF-Arena 로드 완료 device={device}", flush=True)

    # 기준이 될 진짜: ASVspoof bonafide (깨끗한 영어 말소리)
    real = dp.load_asvspoof(300, 0, 311)
    rs = dp.score(model, spoof_idx, real, device)
    print(f"기준 진짜(ASVspoof bonafide) {len(rs)}개  중앙 {np.median(rs):.4f}",
          flush=True)

    t0, rows = time.time(), []
    for gen, files in sorted(groups.items()):
        items = []
        for p in files:
            try:
                a, sr = sf.read(str(p), dtype="float32", always_2d=False)
            except Exception:
                continue
            a = np.asarray(a)
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr != SR:
                a = librosa.resample(a, orig_sr=sr, target_sr=SR,
                                     res_type="soxr_hq")
            items.append((a, 1))
        if not items:
            continue
        s = dp.score(model, spoof_idx, items, device)
        e = eer(np.r_[s, rs], np.r_[np.ones(len(s)), np.zeros(len(rs))])
        rows.append((gen, len(s), float(np.median(s)),
                     float(np.quantile(s, 0.25)), e))
        print(f"  {gen:36s} n={len(s):3d}  중앙 {np.median(s):.4f}  "
              f"EER {e:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: r[2])
    print(f"\n{'생성기':36s} {'n':>4s}  P(가짜)중앙   q25     EER")
    for gen, n, med, q25, e in rows:
        print(f"{gen:36s} {n:4d}   {med:.4f}   {q25:.4f}  {e:.4f}")

    allf = np.concatenate([np.full(n, m) for _, n, m, _, _ in rows]) if rows else np.array([])
    print(f"\n참고: ASVspoof 홀드아웃(2019년 공격) 제로샷 EER 0.0124")
    print(f"      최신 TTS 중앙 EER {np.median([r[4] for r in rows]):.4f}")
    out = ROOT / "docs" / "mlaad_probe.json"
    out.write_text(json.dumps(
        [{"gen": g, "n": n, "median": m, "q25": q, "eer": e}
         for g, n, m, q, e in rows], indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"→ {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
