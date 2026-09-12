"""AI Hub 상담음성(KtelSpeech)에서 필요한 만큼만 뽑는다.

왜 (2026-09-12)
  MLAAD 한국어 가짜 12,000개를 넣으면서 언어 지름길은 닫혔다.

      진짜 음성 중 한국어   22.1%
      가짜 음성 중 한국어   17.5%   (전: 0.0%)

  그런데 **한국어 안에서는** 진짜 3,864 대 가짜 11,997 로 가짜가 3배다.
  이번엔 "한국어면 **가짜**" 라는 반대 방향 지름길이 생긴다. 한국어 진짜를
  가짜와 비슷한 규모로 맞춰야 한다.

  원본은 이미 받아 놓았다 — 상담음성 101GB, 원천 zip 9개, 한 zip 에 약 31만 개다.
  우리가 정규화한 것은 3,864개로 전체의 0.1% 였다. **만드는 것이 아니라
  이미 있는 것을 더 꺼내는 것이다.**

왜 이 데이터인가
  평가셋 규격과 가장 잘 맞는다.
    · 한국어              — 국과수 주최 한국어 대회
    · **전화 채널**        — 대회 설명 "일부 샘플에는 전화채널 오디오가 포함"
    · 보이스피싱 도메인     — 상담 통화

화자 격리
  경로가 `D60/J91/S00000001/0049.wav` 다. `S########` 가 세션(화자)이다.
  한 세션에서 몇 개만 뽑고 여러 zip 에 고르게 흩어야 화자 편중이 안 생긴다.
  세션 단위로 학습/검증을 가르는 것은 make_holdout_split.py 가 경로 해시로 한다.

라이선스
  AIHub-NIA. **국외 반출 금지** — 해외 클라우드 GPU 로 옮기면 위반이다.
  제3자 재배포 제한이 있으므로 2차 평가 자료 제출 시 별도 확인이 필요하다.

    python scripts/extract_ktelspeech.py --n 14000
    python scripts/extract_ktelspeech.py --n 14000 --per-session 3
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
AIHUB = ROOT / "data" / "external" / "aihub" / "aihub-counsel-voice"
# normalize_audio.py 의 source_dir 은 `raw/<name>/extracted` 를 **먼저** 찾는다.
# 그 폴더가 있으면 형제 폴더는 무시하므로, 여기에 바로 써야 새로 뽑은 것이
# 정규화에 잡힌다(2026-09-12 에 이것 때문에 12,626개가 누락됐다).
DEST = ROOT / "data" / "external" / "raw" / "aihub-counsel-voice" / "extracted"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=14000, help="총 몇 개를 뽑을지")
    ap.add_argument("--per-session", type=int, default=3,
                    help="세션(화자)당 최대 몇 개. 화자 편중을 막는다")
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    zips = sorted(str(p) for p in AIHUB.rglob("*.zip") if "wav" in p.name)
    if not zips:
        sys.exit(f"{AIHUB} 에 원천 zip 이 없다")
    print(f"원천 zip {len(zips)}개")

    rng = random.Random(a.seed)
    per_zip = a.n // len(zips) + 1
    picked = []

    for zp in zips:
        z = zipfile.ZipFile(zp)
        wavs = [i.filename for i in z.infolist()
                if i.filename.lower().endswith(".wav")]
        # 세션별로 모아 per-session 개까지만 쓴다
        by_sess = defaultdict(list)
        for f in wavs:
            parts = f.split("/")
            sess = parts[2] if len(parts) >= 3 else parts[0]
            by_sess[sess].append(f)
        sessions = sorted(by_sess)
        rng.shuffle(sessions)
        take = []
        for s in sessions:
            fs = by_sess[s]
            rng.shuffle(fs)
            take += fs[:a.per_session]
            if len(take) >= per_zip:
                break
        picked.append((zp, take[:per_zip]))
        print(f"  {Path(zp).name:46s} wav {len(wavs):7,}  세션 {len(by_sess):5,}  "
              f"뽑음 {len(take[:per_zip]):5,}")
        z.close()

    total = sum(len(t) for _, t in picked)
    print(f"\n총 {total:,}개 뽑는다 (목표 {a.n:,})")
    if a.dry_run:
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    done = 0
    for zp, names in picked:
        z = zipfile.ZipFile(zp)
        tag = Path(zp).stem.replace("[원천]", "")
        for n in names:
            out = DEST / tag / n.replace("/", "_")
            if out.is_file() and out.stat().st_size > 0:
                done += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as fin, out.open("wb") as fout:
                while True:
                    b = fin.read(1 << 20)
                    if not b:
                        break
                    fout.write(b)
            done += 1
            if done % 2000 == 0:
                print(f"  {done:,}/{total:,}", flush=True)
        z.close()
    print(f"\n완료 {done:,}개 → {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
