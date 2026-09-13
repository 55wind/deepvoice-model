"""풀을 학습/검증으로 **완전히 갈라 놓는다**.

왜 (2026-09-11, 185등)
  지금까지 검증셋이 리더보드를 12번 넘게 반대로 예측했다. 원인을 코드에서 확인했다.

      train5 vs val4 : 검증 가짜 원본의 29.0% 가 학습셋에 그대로 있었다
      train6 vs val6 : 31.8%   (acestep_00001.flac, acestep_00002.flac …)
      검증셋에 "학습에서 안 본 생성기" = **0개**

  `--fake-datasets` 옵션은 있었는데 강제되지 않았다. 그래서 같은 생성기가
  양쪽에 들어갔고, 로컬 EER 은 탐지 성능이 아니라 **암기량**을 쟀다.
  MERT 가 ACE-Step 에 중앙 1.000, 진짜 음악에 0.000 을 준 것이 그 증거다
  (로컬 0.0979 → 실제 0.3796).

무엇을 강제하는가
  1. 가짜 생성기는 학습·검증 중 **한쪽에만** 나온다.
  2. 원본 파일은 양쪽에 걸치지 않는다. 풀의 path 가 `dataset/파일` 이므로
     데이터셋을 가르면 파일도 자동으로 갈린다. 데이터셋을 쪼개 쓸 때는
     경로 해시로 가른다.
  3. **라벨이 애매한 것은 양쪽 모두에서 뺀다.** 보코더·뉴럴코덱 재합성이
     REAL 인지 FAKE 인지 대회가 답하지 않았다(토크 417333 미답변). 우리는
     REAL 로 단정했고(커밋 9596adf, 10,379개), 그 직후 음성 학습이 무너졌다
     (S안 로컬 0.0622 → 실제 0.3442). 단정하지 않는 것이 안전한 처리다.

    python scripts/make_holdout_split.py            # 계획 확인만
    python scripts/make_holdout_split.py --write    # pool_train/val.csv 생성
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "external" / "interim"
POOL = INTERIM / "pool_manifest.csv"

# 라벨이 애매해 양쪽에서 뺀다. 재합성·뉴럴코덱은 대회가 REAL 이라 하지 않았고
# 우리도 단정할 근거가 없다. 학계 관례(CodecFake)는 FAKE 로 본다.
AMBIGUOUS_PREFIX = ("gen-vocos-", "gen-encodec", "gen-griffinlim-", "proc-resynth-")

# --korean-only: 음성 축을 한국어로만 구성한다 (2026-09-12 사용자 결정).
#
# 왜 선택지가 생겼는가
#   우리 풀은 **한국어 = 진짜 100%, 가짜 = 영어 100%** 였다. 모델이 "합성 흔적"
#   대신 "언어" 를 배운다. MLAAD 한국어 12,000개와 KtelSpeech 16,254개를 넣어
#   한국어 안에서 진짜/가짜 균형은 맞췄지만, 영어 가짜 56,684개가 남아 있으면
#   전체로는 여전히 "영어면 가짜" 쪽으로 기운다.
#
#   두 해법이 있다.
#     (가) 언어별 2x2 균형        데이터가 많고 언어 불변성이 생긴다
#     (나) 한국어만               교란이 원천적으로 없다. 데이터는 절반
#
#   대회는 평가셋 언어를 **명시하지 않았다**(대회안내·평가·규칙·데이터 탭 전수 확인).
#   다만 주관이 국립과학수사연구원이고 주제가 보이스피싱, 참가 자격이 대한민국
#   국민이라 한국어일 정황이 강하다. 사용자가 (나)를 선택했다.
#
# 음악 축은 언어와 무관하므로 영향이 없다.
# 한국어 음성으로 인정하는 데이터셋. --korean-only 가 이 목록 밖의 RS/FS 를 뺀다.
#
# aihub-korean-speech(KsponSpeech)·zeroth-korean 을 2026-09-13 에 넣었다. 이유는
# 대역폭이다. 한국어 진짜가 상담음성(8,000Hz 전화채널) 하나뿐이면 가짜
# (MLAAD 22,050Hz)와 대역으로 갈려서 모델이 합성 흔적 대신 대역을 외운다.
# 이 둘은 16,000Hz 스튜디오라 16kHz 로 맞추면 MLAAD 와 **둘 다 전대역**이 되고
# 대역으로는 라벨을 가를 수 없게 된다. 한국어 범위를 벗어나지 않는 해법이다.
KOREAN_SPEECH = {"aihub-counsel-voice", "zeroth-korean", "aihub-korean-speech"}


def is_korean_speech(dataset: str) -> bool:
    return dataset in KOREAN_SPEECH or dataset.startswith("mlaad-ko-")

# 가짜 생성기 배분. **한쪽에만** 넣는다.
FAKE_TRAIN = {
    "asv2021df-train", "asv15-train", "asv-train5",
    "asvspoof-fake", "asvspoof-fake-seen", "asvspoof-fake-validation",
    "sonics-suno",            # Suno 계열 노래
    "gen-acestep-music", "gen-acestep-vocal",
    # MLAAD 한국어 TTS 8종을 학습으로. 나머지 4종은 검증 전용이다.
    # 계열은 같은 쪽으로 묶는다 — MOSS 1.7B/8B, Qwen3 0.6B/1.7B 를 갈라 놓으면
    # "같은 아키텍처를 검증에서 처음 본다" 가 거짓이 된다.
    "mlaad-ko-chatterbox-multilingual", "mlaad-ko-omnivoice",
    "mlaad-ko-moss-tts-1-7b", "mlaad-ko-moss-tts-8b",
    "mlaad-ko-qwen3-tts-12hz-0-6b-base", "mlaad-ko-qwen3-tts-12hz-1-7b-base",
    "mlaad-ko-bark", "mlaad-ko-xtts-v2",
    "ctrsvdd-a01a08-fake",    # CtrSVDD 공격 A01~A08 (가창)
    # FakeMusicCaps 텍스트→음악 3종을 학습으로. 나머지 2종은 검증 전용이다.
    # 다섯이 전부 MusicCaps 캡션 기반이라 **같은 파일명(YouTube ID)이 다섯에
    # 전부 있다.** 생성기로 가르면 같은 캡션이 양쪽에 걸리므로, 아래에서
    # 파일명 해시로 한 번 더 가른다(FMC_ID_SPLIT).
    "fmc-audioldm2", "fmc-musicgen", "fmc-musicldm",
}
FAKE_VAL = {
    "asv2021df-val", "asv4-hold", "asv-holdA06",
    "asvspoof-fake-unseen", "asvspoof-fake-test",
    "sonics-udio",            # Udio 계열 — 학습에 없다
    # MLAAD 한국어 TTS 4종을 검증 전용으로. **음성 축에 처음으로 진짜
    # 생성기 홀드아웃이 생긴다.** 지금까지 검증에 "학습에서 안 본 생성기" 는
    # 0개였다(HANDOFF 5.1). 넷 다 학습 8종과 계열이 겹치지 않는다.
    "mlaad-ko-fish-s2-pro", "mlaad-ko-higgs-audio-v2",
    "mlaad-ko-voxcpm2", "mlaad-ko-minimax-speech-02-turbo",
    # 텍스트→음악 2종을 검증 전용으로. 이 둘로 처음으로 음악 축을
    # **정직하게** 잴 수 있다. mustango 는 Tango 계열, stable_audio_open 은
    # 확산 기반이라 학습 3종(AudioLDM2·MusicGen·MusicLDM)과 구조가 다르다.
    "fmc-mustango", "fmc-stableaudio",
    # CtrSVDD 공격 A09~A14. 학습(A01~A08)과 겹치는 공격이 하나도 없다 —
    # 주최측(SVDD Challenge 2024)이 설계한 생성기 홀드아웃이다.
    "ctrsvdd-a09a14-fake",
}

# FakeMusicCaps 는 같은 MusicCaps 캡션을 다섯 생성기가 공유한다. 생성기로만
# 가르면 같은 캡션이 학습·검증 양쪽에 걸려 5.1 절과 같은 누수가 된다.
# 파일명(YouTube ID)을 해시해 **ID 단위로도** 가른다.
FMC_PREFIX = "fmc-"
FMC_VAL_FRAC = 0.30

# MLAAD 도 같은 이유로 ID 단위 격리를 건다. 검증 생성기가 4/12 이므로
# ID 쪽도 비슷한 비율로 잡아 버려지는 양을 줄인다.
MLAAD_VAL_FRAC = 0.33

# 데이터셋 이름이 아니라 **파일명**에 생성기가 들어 있는 것들. 이름으로는
# 양쪽에 걸쳐 보이지만 실제 생성기는 겹치지 않으므로 검사에서 제외한다.
#   sonics-fv/fake_03302_udio_0.flac  ->  udio (검증)
#   sonics-fv/fake_00871_suno_0.flac  ->  suno (학습)
SPLIT_BY_FILENAME = {"sonics-fv", "sonics-fv-tr", "sonics-fv-va", "sonics-fv-bal"}

# 진짜는 생성기 개념이 없다. 데이터셋 단위로 가르되, 큰 것은 경로 해시로 쪼갠다.
REAL_TRAIN = {"asvspoof-real", "asvspoof-real-validation", "musan-rs",
              "musan-rm", "musan-rv", "ctrsvdd-a01a08-real"}
REAL_VAL = {"asvspoof-real-test", "aihub-gugak-score-audio", "fma-rv",
            "ctrsvdd-a09a14-real"}
REAL_SPLIT_BY_HASH = {"aihub-counsel-voice", "fma-rm", "aihub-kpop-loop",
                      "zeroth-korean", "aihub-korean-speech"}
HASH_VAL_FRAC = 0.25


def side_by_hash(path: str) -> str:
    h = int(hashlib.sha1(path.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < HASH_VAL_FRAC else "train"


def assign(row, korean_only: bool = False) -> str:
    d = row["dataset"]
    if any(d.startswith(p) for p in AMBIGUOUS_PREFIX):
        return "excluded"
    # 음성(RS/FS)만 언어로 거른다. 음악·노래는 언어와 무관하다.
    if korean_only and row["role"] in ("RS", "FS") and not is_korean_speech(d):
        return "excluded"
    if d.startswith("sonics-fv"):
        # 풀에는 sonics-fv / -tr / -va / -bal 로 들어 있고 생성기 구분이
        # **파일명**에 있다 (fake_03302_udio_0.flac). 이름으로 가른다.
        #   suno -> 학습,  udio -> 검증.  SONICS 논문의 두 생성 서비스다.
        n = row["path"].rsplit("/", 1)[-1]
        if "udio" in n:
            return "val"
        if "suno" in n:
            return "train"
        return "excluded"
    if d.startswith("mlaad-ko-"):
        # 12종이 같은 M-AILABS 원본 문장을 일부 공유한다 — 고유 파일명 11,007개
        # 중 932개가 두 모델 이상에 나온다. 생성기로만 가르면 그 932개가 학습·
        # 검증 양쪽에 걸린다. FakeMusicCaps 와 같은 이중 격리를 건다.
        stem = row["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        h = int(hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        id_side = "val" if h < MLAAD_VAL_FRAC else "train"
        gen_side = "train" if d in FAKE_TRAIN else ("val" if d in FAKE_VAL else None)
        if gen_side is None:
            return "unassigned"
        return gen_side if id_side == gen_side else "excluded"
    if d.startswith(FMC_PREFIX):
        # 캡션(=파일명) 단위로 먼저 가른다. 그 다음 생성기 배분과 **둘 다**
        # 맞는 것만 남긴다 — 한쪽만 맞으면 버린다. 누수가 구조적으로 불가능해진다.
        stem = row["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        h = int(hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        id_side = "val" if h < FMC_VAL_FRAC else "train"
        gen_side = "train" if d in FAKE_TRAIN else ("val" if d in FAKE_VAL else None)
        if gen_side is None:
            return "unassigned"
        return gen_side if id_side == gen_side else "excluded"
    if d in FAKE_TRAIN or d in REAL_TRAIN:
        return "train"
    if d in FAKE_VAL or d in REAL_VAL:
        return "val"
    if d in REAL_SPLIT_BY_HASH:
        return side_by_hash(row["path"])
    return "unassigned"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--korean-only", action="store_true",
                    help="음성 축을 한국어로만 구성한다. 음악은 영향 없다")
    a = ap.parse_args()

    if not POOL.is_file():
        sys.exit(f"{POOL} 가 없다")
    rows = list(csv.DictReader(POOL.open(encoding="utf-8")))
    for r in rows:
        r["_side"] = assign(r, a.korean_only)

    by = Counter(r["_side"] for r in rows)
    print(f"풀 {len(rows):,}행 → " + "  ".join(f"{k} {v:,}" for k, v in by.most_common()))

    un = sorted({r["dataset"] for r in rows if r["_side"] == "unassigned"})
    if un:
        print(f"\n**배분 안 된 데이터셋 {len(un)}개** — 계획에 넣어야 한다:")
        for d in un:
            n = sum(1 for r in rows if r["dataset"] == d)
            role = next(r["role"] for r in rows if r["dataset"] == d)
            print(f"   {d:34s} {role:4s} {n:6,}")

    # --- 강제 검사 -----------------------------------------------------------
    fails = []
    tr_ds = {r["dataset"] for r in rows if r["_side"] == "train"}
    va_ds = {r["dataset"] for r in rows if r["_side"] == "val"}
    both = (tr_ds & va_ds) - REAL_SPLIT_BY_HASH - SPLIT_BY_FILENAME
    if both:
        fails.append(f"데이터셋이 양쪽에 있다: {sorted(both)}")
    tr_p = {r["path"] for r in rows if r["_side"] == "train"}
    va_p = {r["path"] for r in rows if r["_side"] == "val"}
    if tr_p & va_p:
        fails.append(f"원본 파일이 양쪽에 있다: {len(tr_p & va_p):,}개")
    FAKE_ROLES = {"FS", "FM", "FV"}
    tr_gen = {r["dataset"] for r in rows if r["_side"] == "train" and r["role"] in FAKE_ROLES}
    va_gen = {r["dataset"] for r in rows if r["_side"] == "val" and r["role"] in FAKE_ROLES}
    if tr_gen & va_gen - SPLIT_BY_FILENAME:
        fails.append(f"가짜 생성기가 양쪽에 있다: {sorted(tr_gen & va_gen - SPLIT_BY_FILENAME)}")

    print(f"\n학습 가짜 생성기 {len(tr_gen)}종: {sorted(tr_gen)}")
    print(f"검증 가짜 생성기 {len(va_gen)}종: {sorted(va_gen)}")

    # 역할별 커버리지 — 검증에 그 역할의 가짜가 없으면 그 축은 못 잰다
    print(f"\n{'역할':6s} {'학습':>8s} {'검증':>8s}   비고")
    for role in ("FS", "FM", "FV", "RS", "RM", "RV"):
        t = sum(1 for r in rows if r["_side"] == "train" and r["role"] == role)
        v = sum(1 for r in rows if r["_side"] == "val" and r["role"] == role)
        note = ""
        if role in FAKE_ROLES and v == 0:
            note = "← 검증에 없다. 이 축은 측정 불가"
        elif role == "FM":
            g = {r["dataset"] for r in rows if r["role"] == "FM"}
            note = f"생성기 {len(g)}종뿐 ({sorted(g)}) — 홀드아웃 불가"
        print(f"{role:6s} {t:8,} {v:8,}   {note}")

    if fails:
        print("\n**검사 실패**")
        for f in fails:
            print("   " + f)
        return 1
    print("\n검사 통과: 생성기·파일 모두 겹치지 않는다")

    if a.write:
        for side in ("train", "val"):
            out = INTERIM / f"pool_{side}.csv"
            sel = [r for r in rows if r["_side"] == side]
            cols = [c for c in rows[0] if c != "_side"]
            with out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in sel:
                    w.writerow({c: r[c] for c in cols})
            print(f"저장 {out}  {len(sel):,}행")
    return 0


if __name__ == "__main__":
    sys.exit(main())
