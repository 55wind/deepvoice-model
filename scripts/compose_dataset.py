"""원천 풀을 섞어 학습 샘플과 5개 라벨을 만든다.

docs/data_strategy.md §2 의 레시피 표를 그대로 구현한다. 라벨은 조합 규칙에서
결정되므로 사람이 붙일 것이 없다.

    python scripts/compose_dataset.py --n 5000 --split train
    python scripts/compose_dataset.py --n 1200 --split val --seed 7
    python scripts/compose_dataset.py --n 20 --split smoke --dry-run

출력
    <generated>/<split>/<ID>.flac
    <generated>/<split>_labels.csv    ID + 5개 라벨 + 출처 추적 컬럼

핵심 설계
  - **한쪽만 FAKE 인 혼합**(FS+RM, RS+FM)을 30% 이상 배정한다. 이게 없으면 모델이
    "음악이 있으면 진짜" 같은 지름길을 학습한다.
  - 혼합은 동시(overlap, SNR 랜덤)와 순차(concat) 둘 다 만든다.
    대회 설명이 "동시에 또는 순차적으로"라고 명시한다.
  - 길이는 평가 데이터와 같은 4초~1분.
  - 각 샘플이 어떤 데이터셋에서 나왔는지 기록한다. tier B(share-alike) 가 섞인
    샘플은 2차 평가 제출에서 빼야 하므로 `max_tier` 로 구분해 둔다.
  - split 간 원본 파일이 겹치지 않게 **파일 단위로 분할**한 뒤 뽑는다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL = ROOT / "data" / "external"
INTERIM = (_EXTERNAL / "interim") if _EXTERNAL.exists() else (ROOT / "data" / "interim")
GENERATED = (_EXTERNAL / "generated") if _EXTERNAL.exists() else (ROOT / "data" / "generated")
POOL = INTERIM / "pool_manifest.csv"
# --pool 로 pool_train.csv / pool_val.csv 를 직접 지정한다.
# 인자(--fake-datasets)로 거르는 방식은 한 번 잘못 주면 누수가 나고 조용히
# 넘어간다. make_holdout_split.py 의 강제 검사를 통과한 파일을 그대로 읽는
# 쪽이 구조적으로 안전하다. 26번 실패의 원인이 누수였다.
POOL_OVERRIDE = None

SR = 16_000
MIN_SEC, MAX_SEC = 4.0, 60.0

# (voice_role, music_role) -> 각 성분의 진위. None 은 그 성분이 없다는 뜻.
# weight 는 기본 배분 비율.
RECIPES = [
    # name              voice  music  v_fake m_fake weight
    ("RS",              "RS",  None,  0,     None,  0.10),
    ("FS",              "FS",  None,  1,     None,  0.10),
    ("RM",              None,  "RM",  None,  0,     0.08),
    ("FM",              None,  "FM",  None,  1,     0.08),
    ("RS+RM",           "RS",  "RM",  0,     0,     0.10),
    ("FS+RM",           "FS",  "RM",  1,     0,     0.16),   # 한쪽만 FAKE
    ("RS+FM",           "RS",  "FM",  0,     1,     0.16),   # 한쪽만 FAKE
    ("FS+FM",           "FS",  "FM",  1,     1,     0.10),
    ("RV",              "RV",  "RV",  0,     0,     0.06),   # 실제 노래: 보컬+반주 한 파일
    ("FV",              "FV",  "FV",  1,     1,     0.06),   # AI 노래
]

LABEL_FIELDS = ["ID", "FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE",
                "VOICE_PRESENT", "MUSIC_PRESENT"]
TRACE_FIELDS = ["recipe", "mix_mode", "snr_db", "duration_s",
                "voice_src", "music_src", "voice_dataset", "music_dataset",
                "max_tier", "container", "channel"]

# 평가셋 규격에 맞춘 채널·컨테이너 분포 (COMPETITION.md "평가 데이터")
#   "확장자는 MP3 / WAV / FLAC 등 혼합"
#   "일부 샘플에 전화채널 오디오 포함 (협대역, 코덱 열화)"
# 우리 검증셋은 900개 전부 FLAC, 전화채널 0개였다. 그래서 평가셋보다 훨씬
# 쉬웠고(제로샷 파일 EER 0.1856 vs 실제 0.320) 그 자로 여섯 번 판단했다.
CONTAINERS = [("flac", 0.34), ("wav", 0.33), ("mp3", 0.33)]
PHONE_FRAC = 0.15               # 전화채널로 만들 비율

# **채널 열화는 라벨을 바꾸지 않는다.** 규정: "성분을 새로 생성하지 않는
# 후처리만 적용된 경우는 REAL". 전화망을 거친 진짜 목소리는 여전히 진짜다.
# 이걸 가짜로 두면 모델이 "코덱 아티팩트 = 가짜" 를 배운다 — 2026-09-07 에
# 재합성 10,379개를 FAKE 로 준 것이 바로 그 실수였다.


def to_phone_channel(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """전화채널을 흉내낸다: 협대역(300~3400Hz) + 8k 왕복 + 약한 압축 왜곡."""
    from scipy import signal

    lo, hi = 300.0, min(3400.0, SR / 2 - 100.0)
    sos = signal.butter(4, [lo / (SR / 2), hi / (SR / 2)], btype="band",
                        output="sos")
    y = signal.sosfilt(sos, x.astype(np.float64))
    # 8kHz 로 내렸다 올린다 — 전화망의 표본화율이다.
    y = signal.resample_poly(y, 1, 2)
    y = signal.resample_poly(y, 2, 1)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    # μ-law 양자화(G.711). 코덱 열화의 지배적인 성분이다.
    mu = 255.0
    peak = float(np.max(np.abs(y))) or 1.0
    z = y / peak
    comp = np.sign(z) * np.log1p(mu * np.abs(z)) / np.log1p(mu)
    comp = np.round(comp * 127.0) / 127.0
    z = np.sign(comp) * ((1 + mu) ** np.abs(comp) - 1) / mu
    return (z * peak * float(rng.uniform(0.7, 1.0))).astype(np.float32)


def write_sample(path_noext: Path, wav: np.ndarray, container: str) -> str:
    """컨테이너별로 저장하고 실제 확장자를 돌려준다."""
    import soundfile as sf

    if container == "mp3":
        try:
            sf.write(str(path_noext.with_suffix(".mp3")), wav, SR, format="MP3")
            return "mp3"
        except Exception:
            container = "wav"       # libsndfile 이 MP3 쓰기를 못 하면 WAV 로
    if container == "wav":
        sf.write(str(path_noext.with_suffix(".wav")), wav, SR, subtype="PCM_16")
        return "wav"
    sf.write(str(path_noext.with_suffix(".flac")), wav, SR,
             format="FLAC", subtype="PCM_16")
    return "flac"


def load_pool(split_frac: dict[str, float], seed: int,
              fake_datasets: set[str] | None = None,
              real_datasets: set[str] | None = None) -> dict[str, list[dict]]:
    """role 별 파일 목록. 파일 단위로 split 을 갈라 누수를 막는다."""
    src = POOL_OVERRIDE or POOL
    if not src.is_file():
        sys.exit(f"{src} 가 없다. 먼저 `python scripts/normalize_audio.py --all`")
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    print(f"풀 원본: {src.name}  {len(rows):,}행")
    by_role: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        # 생성기 홀드아웃: 가짜(FS/FM)를 특정 생성기로만 제한한다.
        # 학습과 검증에 서로 다른 생성기를 지정해야 '미지의 생성기'에 대한
        # 일반화를 측정할 수 있다. 같은 생성기를 쓰면 지문을 외운 점수가 나온다.
        if fake_datasets is not None and str(r.get("role", "")).startswith("F"):
            if r["dataset"] not in fake_datasets:
                continue
        # 진짜도 제한할 수 있어야 한다. 진짜 음악이 6초짜리 악기 루프(AI Hub)로
        # 쏠려 있으면 "노래=가짜" 지름길이 생긴다 — 가짜 쪽만 노래로 채워지므로.
        if real_datasets is not None and str(r.get("role", "")).startswith("R"):
            if r["dataset"] not in real_datasets:
                continue
        try:
            if float(r["duration_s"] or 0) < 1.0:
                continue
        except ValueError:
            continue
        # role 은 콤마로 여러 개일 수 있다 (musan 은 RS,RM,NOISE).
        # 그 경우 경로에 들어 있는 하위 폴더명으로 실제 역할을 좁힌다.
        roles = [x.strip() for x in (r["role"] or "").split(",") if x.strip()]
        if len(roles) > 1:
            p = r["path"].lower()
            picked = None
            for role, key in (("RS", "/speech/"), ("RM", "/music/"), ("NOISE", "/noise/")):
                if key in p and role in roles:
                    picked = role
                    break
            roles = [picked] if picked else []
        for role in roles:
            by_role[role].append(r)
    return by_role


def assign_splits(by_role: dict[str, list[dict]], fracs: dict[str, float]) -> dict:
    """파일 경로 해시로 split 을 정한다. 같은 파일은 항상 같은 split 으로 간다."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    names = list(fracs)
    edges, acc = [], 0.0
    for n in names:
        acc += fracs[n]
        edges.append(acc)
    for role, items in by_role.items():
        for it in items:
            h = int(hashlib.sha1(it["path"].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            for n, e in zip(names, edges):
                if h <= e:
                    out[(role, n)].append(it)
                    break
    return out


def read_slice(path: Path, want: int, rng: np.random.Generator) -> np.ndarray:
    """want 샘플만큼 읽는다. 짧으면 이어붙이고, 길면 임의 구간을 자른다."""
    info = sf.info(str(path))
    n = info.frames
    if n >= want:
        start = int(rng.integers(0, n - want + 1))
        wav, _ = sf.read(str(path), start=start, frames=want, dtype="float32")
    else:
        wav, _ = sf.read(str(path), dtype="float32")
        reps = int(np.ceil(want / max(len(wav), 1)))
        wav = np.tile(wav, reps)[:want]
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) < want:
        wav = np.pad(wav, (0, want - len(wav)))
    return wav


def pick_readable(pool: list[dict], want: int, rng: np.random.Generator,
                  bad: set[str], tries: int = 12) -> tuple[dict, np.ndarray]:
    """풀에서 **읽히는** 파일을 뽑는다.

    깨진 FLAC 이 하나 섞여 있으면 5,000개 구성이 통째로 죽는다(실제로 죽었다).
    한 파일의 손상이 전체 작업을 멈추게 둘 이유가 없다. 실패한 경로는 bad 에
    기록해 다시 뽑지 않고, 다른 파일로 대체한다.
    """
    for _ in range(tries):
        it = pool[int(rng.integers(len(pool)))]
        if it["path"] in bad:
            continue
        try:
            return it, read_slice(INTERIM / it["path"], want, rng)
        except Exception:
            bad.add(it["path"])
    raise RuntimeError(f"읽을 수 있는 파일을 {tries}회 안에 찾지 못했다 "
                       f"(풀 {len(pool)}개, 손상 {len(bad)}개)")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def mix_overlap(a: np.ndarray, b: np.ndarray, snr_db: float) -> np.ndarray:
    """a 를 기준으로 b 를 snr_db 만큼 낮춰 더한다."""
    target = rms(a) / (10 ** (snr_db / 20))
    b = b * (target / rms(b))
    return a + b


def mix_concat(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """순차 배치. 어느 쪽이 먼저인지도 무작위."""
    if rng.random() < 0.5:
        a, b = b, a
    cut = int(len(a) * rng.uniform(0.3, 0.7))
    out = np.concatenate([a[:cut], b[cut:]])
    return out[: len(a)]


def normalize_peak(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    peak = float(np.max(np.abs(x))) or 1.0
    return (x / peak * rng.uniform(0.5, 0.95)).astype(np.float32)


def compose(n: int, split: str, seed: int, fracs: dict[str, float],
            dry_run: bool) -> int:
    """compose.fake_datasets 에 담긴 집합으로 가짜 생성기를 제한한다."""
    rng = np.random.default_rng(seed)
    by_role = load_pool(fracs, seed, compose.fake_datasets,
                        getattr(compose, "real_datasets", None))
    pools = assign_splits(by_role, fracs)

    # 생성기 홀드아웃일 때는 **생성기가 곧 분할 기준**이다. 가짜에까지 해시 분할을
    # 또 적용하면 남는 게 거의 없어진다 (실제로 val 의 FS 가 6개로 줄었다).
    # 진짜(RS/RM)는 그대로 해시 분할해 파일 누수를 막는다.
    if compose.fake_datasets:
        for role in ("FS", "FM", "FV"):
            if by_role.get(role):
                pools[(role, split)] = by_role[role]

    have = {r: len(pools.get((r, split), [])) for r in
            ("RS", "FS", "RM", "FM", "RV", "FV")}
    print(f"split={split} 사용 가능 원본: " +
          "  ".join(f"{k}={v:,}" for k, v in have.items()))

    # 가중치 덮어쓰기. 지정한 레시피만 남기고 그 비율로 배분한다.
    recipes = RECIPES
    ov = getattr(compose, "recipe_weights", None)
    if ov:
        recipes = [(r[0], r[1], r[2], r[3], r[4], ov[r[0]])
                   for r in RECIPES if r[0] in ov]
        missing = set(ov) - {r[0] for r in RECIPES}
        if missing:
            sys.exit(f"모르는 레시피 이름: {sorted(missing)}")
        print(f"레시피 가중치 덮어씀: {ov}")
    usable = [r for r in recipes
              if (r[1] is None or have.get(r[1])) and (r[2] is None or have.get(r[2]))]
    skipped = [r[0] for r in recipes if r not in usable]
    if skipped:
        print(f"원본이 없어 건너뛴 레시피: {', '.join(skipped)}")
    if not usable:
        sys.exit("쓸 수 있는 레시피가 없다. 원본을 먼저 확보할 것")

    # 축 하나가 통째로 비면 **멈춘다** (2026-09-07 추가)
    #   검증셋을 만들 때 FM 생성기를 지정하지 않아 FM/RS+FM/FS+FM 세 레시피가
    #   조용히 빠졌다. 로그 한 줄만 찍히고 실행은 성공했다. 그래서 음악 가짜가
    #   학습셋 40% / 검증셋 9% 인 채로 엿새를 갔고, 그 검증셋을 믿고 여섯 번
    #   제출해 여섯 번 다 졌다.
    #
    #   ADS 는 File 0.5 + Voice 0.2 + Music 0.3 이다. 어느 축이든 가짜 예시가
    #   없으면 그 축의 EER 은 잴 수 없는 값이 된다. 경고로는 부족하다.
    for axis, need in (("음성", "FS"), ("음악", "FM")):
        if any(r[0] == need or need in r[0].split("+") for r in usable):
            continue
        sys.exit(
            f"{axis} 축의 가짜({need}) 레시피가 하나도 없다. 이대로 만들면 "
            f"{axis} EER 을 잴 수 없는 데이터가 나온다.\n"
            f"  --fake-datasets 에 {need} 역할 데이터셋을 포함시킬 것 "
            f"(지금 사용 가능: {have.get(need, 0)}개)")

    w = np.array([r[5] for r in usable], dtype=float)
    w /= w.sum()
    print("레시피 배분: " + "  ".join(f"{r[0]}={p:.0%}" for r, p in zip(usable, w)))

    # 무작위 추출 대신 **층화 배분**을 쓴다. 다항추출은 n 이 작을 때 비율이 흔들리는데,
    # "한쪽만 FAKE 인 혼합 30% 이상" 같은 설계 의도는 우연에 맡길 게 아니다.
    counts_plan = np.floor(w * n).astype(int)
    for j in np.argsort(-(w * n - counts_plan))[: n - counts_plan.sum()]:
        counts_plan[j] += 1
    plan = np.repeat(np.arange(len(usable)), counts_plan)
    rng.shuffle(plan)

    if dry_run:
        print("계획 수량: " + "  ".join(
            f"{r[0]}={c}" for r, c in zip(usable, counts_plan)))
        return 0

    out_dir = GENERATED / split
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = GENERATED / f"{split}_labels.csv"

    tier_rank = {"A": 0, "B": 1, "C": 2}
    counts: dict[str, int] = defaultdict(int)

    with label_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS + TRACE_FIELDS)
        writer.writeheader()

        bad: set[str] = set()
        for i in range(n):
            name, v_role, m_role, v_fake, m_fake, _ = usable[plan[i]]
            dur = float(rng.uniform(MIN_SEC, MAX_SEC))
            want = int(dur * SR)

            v_item = m_item = None
            parts = []
            if v_role:
                v_item, w = pick_readable(pools[(v_role, split)], want, rng, bad)
                parts.append(("v", w))
            if m_role and not (v_role == m_role):     # RV/FV 는 한 파일에 둘 다 들어 있다
                m_item, w = pick_readable(pools[(m_role, split)], want, rng, bad)
                parts.append(("m", w))

            snr = ""
            mode = "single"
            if len(parts) == 2:
                if rng.random() < 0.75:
                    mode = "overlap"
                    snr = round(float(rng.uniform(-5, 20)), 2)
                    wav = mix_overlap(parts[0][1], parts[1][1], snr)
                else:
                    mode = "concat"
                    wav = mix_concat(parts[0][1], parts[1][1], rng)
            else:
                wav = parts[0][1]
            wav = normalize_peak(wav, rng)

            voice_present = int(v_role is not None)
            music_present = int(m_role is not None)
            vf = int(v_fake) if (voice_present and v_fake is not None) else 0
            mf = int(m_fake) if (music_present and m_fake is not None) else 0
            # 규정: 음성/음악 중 하나라도 FAKE 면 파일 전체가 FAKE.
            file_fake = int(max(vf * voice_present, mf * music_present))

            # 채널·컨테이너는 **혼합 후** 적용한다. 평가셋도 완성된 오디오가
            # 그 경로를 거친 것이지, 성분별로 다른 채널을 타지 않는다.
            channel = "clean"
            if rng.random() < getattr(compose, "phone_frac", PHONE_FRAC):
                wav = to_phone_channel(wav, rng)
                channel = "phone"
            sid = f"{split.upper()}_{i:06d}"
            cnames = [c for c, _ in CONTAINERS]
            cw = np.array([w for _, w in CONTAINERS], dtype=float)
            container = write_sample(
                out_dir / sid, wav,
                cnames[int(rng.choice(len(cnames), p=cw / cw.sum()))])

            tiers = [x["tier"] for x in (v_item, m_item) if x]
            max_tier = max(tiers, key=lambda t: tier_rank.get(t, 0)) if tiers else "A"

            writer.writerow({
                "ID": sid,
                "FILE_FAKE": file_fake, "VOICE_FAKE": vf, "MUSIC_FAKE": mf,
                "VOICE_PRESENT": voice_present, "MUSIC_PRESENT": music_present,
                "recipe": name, "mix_mode": mode, "snr_db": snr,
                "duration_s": round(len(wav) / SR, 3),
                "voice_src": v_item["path"] if v_item else "",
                "music_src": m_item["path"] if m_item else "",
                "voice_dataset": v_item["dataset"] if v_item else "",
                "music_dataset": m_item["dataset"] if m_item else "",
                "max_tier": max_tier,
                "container": container, "channel": channel,
            })
            counts[name] += 1
            if (i + 1) % 500 == 0:
                print(f"  {i + 1:,}/{n:,}", flush=True)

    print(f"\n{n:,}개 생성 → {out_dir}")
    print(f"라벨: {label_path}")
    for k in sorted(counts):
        print(f"  {k:<10} {counts[k]:>6,}")
    if bad:
        print(f"손상돼 건너뛴 원본 {len(bad)}개:")
        for b in sorted(bad)[:10]:
            print(f"  {b}")
    return 0


compose.fake_datasets = None   # main() 에서 채운다


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None,
                    help="pool_train.csv / pool_val.csv 를 직접 지정한다. "
                         "홀드아웃이 파일로 강제된다")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--dry-run", action="store_true", help="배분만 보고 생성은 안 한다")
    ap.add_argument("--fake-datasets", default=None,
                    help="가짜(FS/FM/FV)를 이 데이터셋들로만 제한. 콤마 구분. "
                         "생성기 홀드아웃 검증에 쓴다")
    ap.add_argument("--real-datasets", default=None,
                    help="진짜(RS/RM/RV)를 이 데이터셋들로만 제한. 콤마 구분. "
                         "진짜·가짜의 보컬 비율을 맞출 때 쓴다")
    ap.add_argument("--recipe-weights", default=None,
                    help="레시피 가중치를 덮어쓴다. 예: 'FV=0.34,RV=0.30,RM=0.18,FM=0.18'. "
                         "음악 축 전용 데이터를 만들 때 쓴다 — 기본 배분은 FV 가 6% 라 "
                         "SONICS 5,000곡 중 372개만 쓰인다")
    ap.add_argument("--phone-frac", type=float, default=PHONE_FRAC,
                    help="전화채널로 만들 비율. 평가셋에 '일부 포함'이라 "
                         "명시돼 있는데 우리 검증셋에는 0개였다. "
                         "라벨은 바뀌지 않는다 — 채널 열화는 후처리다")
    args = ap.parse_args()
    global POOL_OVERRIDE
    if args.pool:
        POOL_OVERRIDE = Path(args.pool)
    compose.fake_datasets = (
        {s.strip() for s in args.fake_datasets.split(",") if s.strip()}
        if args.fake_datasets else None)
    compose.real_datasets = (
        {s.strip() for s in args.real_datasets.split(",") if s.strip()}
        if args.real_datasets else None)
    if compose.real_datasets:
        print(f"진짜 제한: {sorted(compose.real_datasets)}")
    if compose.fake_datasets:
        print(f"가짜 생성기 제한: {sorted(compose.fake_datasets)}")
    compose.recipe_weights = None
    if args.recipe_weights:
        compose.recipe_weights = {
            k.strip(): float(v) for k, v in
            (kv.split("=") for kv in args.recipe_weights.split(",") if kv.strip())}
    compose.phone_frac = args.phone_frac
    print(f"전화채널 {args.phone_frac:.0%}  컨테이너 " +
          " ".join(f"{c}={w:.0%}" for c, w in CONTAINERS))

    tf = args.train_frac
    fracs = {"train": tf, "val": round(1 - tf, 4)}
    if args.split not in fracs:
        fracs = {args.split: 1.0}      # smoke 등 임의 split
    return compose(args.n, args.split, args.seed, fracs, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
