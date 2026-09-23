"""음성 학습용 **평가셋 조건 증강** 오디오를 만든다.

왜 (2026-09-23)
  v1 관문에서 현재 헤드는 깨끗한 음성 0.0247 인데 부분생성 0.1667 · 음악겹침 0.1300 ·
  전화채널 0.1276 이다. 5~7배 차이다. 학습이 **깨끗한 MLAAD 원본만** 봤기 때문이다.
  평가셋은 전화채널·MP3·혼합·부분생성을 명시한다. 학습에 같은 조건을 넣는다.

  진짜에도 같은 조건을 똑같이 입힌다. 안 그러면 "전화채널=가짜" 지름길을 판다.
  학습 풀(pool_train)만 쓴다 — 검증 TTS 4종은 관문 전용이라 건드리지 않는다.

    python scripts/make_voice_aug.py --per 3
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys, tempfile
from pathlib import Path
import numpy as np
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
OUT = INTERIM / "voice_aug"
SR, RMS = 16000, 10 ** (-23 / 20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=3, help="가짜 1개당 만들 증강본 수")
    ap.add_argument("--real-per", type=int, default=1, help="진짜 1개당 (대칭용)")
    ap.add_argument("--real-n", type=int, default=6000, help="증강할 진짜 음성 수")
    ap.add_argument("--seed", type=int, default=20260923)
    ap.add_argument("--out-tag", default="", help="출력 폴더·매니페스트 접미사(기존 것을 덮지 않게)")
    ap.add_argument("--fake-manifest", default="",
                    help="가짜를 pool_train 의 한국어 MLAAD 대신 이 매니페스트(path 키)에서 고른다. "
                         "다국어 가짜 확장용(2026-09-23, 사용자 승인: 가짜 쪽만 다국어)")
    a = ap.parse_args()
    import librosa, soundfile as sf
    spec = importlib.util.spec_from_file_location("tel", ROOT / "scripts" / "make_tel_testset.py")
    tel = importlib.util.module_from_spec(spec); spec.loader.exec_module(tel)
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader((INTERIM / "pool_train.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r["path"])
    fake = [p for d, v in by.items() if d.startswith("mlaad-ko-") for p in v]
    if a.fake_manifest:
        fake = [r["path"] for r in json.loads(Path(a.fake_manifest).read_text(encoding="utf-8"))]
    real = by["aihub-counsel-voice"] + by["zeroth-korean"] + by["aihub-korean-speech"]
    music = by["fma-rm"] + by["aihub-kpop-loop"] + by.get("musan-rm", [])
    print(f"가짜 {len(fake):,} · 진짜 {len(real):,} · 음악 {len(music):,}")
    out = INTERIM / f"voice_aug{a.out_tag}"
    tmp = Path(tempfile.mkdtemp()); out.mkdir(parents=True, exist_ok=True)

    def load(path, lo=4.0, hi=25.0):
        x, sr = sf.read(str(INTERIM / path), dtype="float32", always_2d=False)
        x = np.asarray(x)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        n = int(rng.uniform(lo, hi) * SR)
        if x.size > n:
            s0 = int(rng.integers(0, x.size - n)); x = x[s0:s0 + n]
        return (x * (RMS / (float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9))).astype(np.float32)

    def mp3(x):
        p = tmp / "t.mp3"
        sf.write(str(p), x, SR, format="MP3", compression_level=float(rng.choice([0.0, 0.5, 0.9])))
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        y = np.asarray(y, np.float32)
        if y.ndim > 1:
            y = y.mean(1)
        return y if sr == SR else librosa.resample(y, orig_sr=sr, target_sr=SR)

    def augment(x, is_fake):
        """평가셋 조건을 무작위로 입힌다. 라벨은 바뀌지 않는다."""
        how = []
        if is_fake and rng.random() < 0.30:                      # 부분생성(규정 Q2)
            f = rng.uniform(0.15, 0.45)
            x = x[:max(int(x.size * f), SR)]
            need = max(int(x.size * (1 - f) / f), SR)
            r = load(rng.choice(real))
            if r.size < need:
                r = np.tile(r, need // r.size + 1)
            gap = np.zeros(int(rng.uniform(0.05, 0.4) * SR), np.float32)
            parts = [x, gap, r[:need]] if rng.random() < 0.5 else [r[:need], gap, x]
            x = np.concatenate(parts)[:60 * SR]; how.append("partial")
        if rng.random() < 0.45:                                  # 음악 겹침
            m = load(rng.choice(music), 4, 35)
            if rng.random() < 0.5:
                if m.size < x.size:
                    m = np.tile(m, x.size // m.size + 1)
                x = x + m[:x.size] * 10 ** (rng.uniform(-20, 0) / 20); how.append("concurrent")
            else:
                gap = np.zeros(int(rng.uniform(0.1, 1.0) * SR), np.float32)
                parts = [x, gap, m] if rng.random() < 0.5 else [m, gap, x]
                x = np.concatenate(parts)[:60 * SR]; how.append("sequential")
        if rng.random() < 0.30:
            x = tel.telephone(x); how.append("tel")
        if rng.random() < 0.35:
            x = mp3(x); how.append("mp3")
        pk = float(np.max(np.abs(x))) + 1e-9
        return (x * (0.99 / pk) if pk > 0.99 else x).astype(np.float32), "+".join(how)

    items, k = [], 0
    jobs = [(p, 1) for p in fake for _ in range(a.per)]
    rsel = [real[i] for i in rng.permutation(len(real))[:a.real_n]]
    jobs += [(p, 0) for p in rsel for _ in range(a.real_per)]
    print(f"만들 개수 {len(jobs):,} (가짜 {sum(1 for _, y in jobs if y)} · 진짜 {sum(1 for _, y in jobs if not y)})", flush=True)
    for src, lab in jobs:
        try:
            x, how = augment(load(src), bool(lab))
            if not how:                                          # 아무 조건도 안 걸렸으면 건너뛴다
                continue
            f = out / f"{k:06d}.flac"
            sf.write(str(f), x, SR, format="FLAC")
            items.append({"path": str(f.relative_to(INTERIM)).replace("\\", "/"),
                          "dataset": f"aug-{'fake' if lab else 'real'}", "role": "FS" if lab else "RS",
                          "how": how, "src": src})
            k += 1
        except Exception as e:
            print(f"  건너뜀 {src}: {type(e).__name__} {e}", flush=True)
        if k and k % 2000 == 0:
            print(f"  {k:,}/{len(jobs):,}", flush=True)
    (INTERIM / f"voice_aug{a.out_tag}_manifest.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"완료 {len(items):,} → {out}")
    print("  조건 분포:", dict(Counter(i["how"] for i in items).most_common(8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
