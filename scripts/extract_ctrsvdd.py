"""CtrSVDD(가창 딥페이크)에서 균형 잡힌 부분집합을 뽑는다.

왜 이 데이터인가 (2026-09-13)
  음성 축의 남은 구멍은 **노래 속 목소리**다. 지금 풀의 FV/RV 는

      가짜 FV   sonics-fv   (SONICS 데이터셋)
      진짜 RV   fma-rv · musan-rv  (완전히 다른 코퍼스)

  출처가 달라서 모델이 "목소리가 합성인가" 대신 "어느 코퍼스인가" 를 배운다.
  26번 실패의 핵심 원인과 같은 모양이다.

  CtrSVDD 는 **같은 가수·같은 코퍼스 안에서** bonafide 와 deepfake 가 갈린다.
  코퍼스 지름길이 구조적으로 없다.

홀드아웃이 이미 설계돼 있다
      train/dev  공격 A01~A08
      test       공격 A09~A14      <- 겹치는 공격이 하나도 없다
  주최측이 만든 생성기 홀드아웃이라 우리가 가를 필요가 없다.

언어
  일본어·중국어 가창이다(ofuton·kiritan·m4singer·kising). 한국어 가창
  딥페이크 데이터셋은 공개된 것이 없다. 말소리 축은 한국어 전용을 유지하고
  (MLAAD ko + AI Hub), 노래 축만 이걸 쓴다.

라이선스
  CtrSVDD (SVDD Challenge 2024) — 연구용. docs/sources.md 에 기록한다.

    python scripts/extract_ctrsvdd.py --n 6000
"""
from __future__ import annotations

import argparse
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "raw" / "ctrsvdd"
# 학습(A01~A08)과 검증(A09~A14)을 **다른 데이터셋 이름**으로 등록해야
# make_holdout_split.py 의 데이터셋 격리가 그대로 작동한다.
SPLITS = {"train_set": "ctrsvdd-a01a08", "test_set": "ctrsvdd-a09a14"}
PROTO = {"train_set": "train.txt", "test_set": "test.txt"}


def read_proto(path: Path):
    """utt -> (화자, 코퍼스, 공격, 라벨)

    형식: `<코퍼스> <화자ID> <발화ID> - <공격> <라벨>`
    p[0] 은 코퍼스(ofuton·kiritan·m4singer·kising) 이고 화자는 p[1] 이다.
    """
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 6:
            continue
        out[p[2]] = (p[1], p[0], p[4], p[5])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="split 당 총 개수")
    ap.add_argument("--seed", type=int, default=912)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    for zname, dsname in SPLITS.items():
        zp = SRC / f"{zname}.zip"
        proto = read_proto(SRC / PROTO[zname])
        z = zipfile.ZipFile(zp)
        names = [i.filename for i in z.infolist()
                 if i.filename.lower().endswith(".flac")]
        print(f"\n{zname}: flac {len(names):,}  프로토콜 {len(proto):,}")

        # (라벨, 공격, 가수) 로 묶어 고르게 뽑는다. 가수 편중을 막는다.
        groups = defaultdict(list)
        miss = 0
        for n in names:
            utt = Path(n).stem
            m = proto.get(utt)
            if m is None:
                miss += 1
                continue
            singer, corpus, attack, label = m
            key = (label, attack if label == "deepfake" else "-")
            groups[key].append((n, singer))
        if miss:
            print(f"  프로토콜에 없는 파일 {miss:,}개 건너뜀")

        bona = [k for k in groups if k[0] == "bonafide"]
        fake = [k for k in groups if k[0] == "deepfake"]
        half = a.n // 2
        picked = []
        # 진짜: 가수당 상한을 두고 섞는다
        bn = []
        for k in bona:
            bn += groups[k]
        by_s = defaultdict(list)
        for n, s in bn:
            by_s[s].append(n)
        per_singer = max(1, half // max(1, len(by_s)))
        for s in sorted(by_s):
            fs = by_s[s]
            rng.shuffle(fs)
            picked += [(f, "bonafide") for f in fs[:per_singer]]
        rng.shuffle(picked)
        picked = picked[:half]
        # 가짜: 공격별로 같은 수씩
        per_attack = max(1, half // max(1, len(fake)))
        fk = []
        for k in sorted(fake):
            fs = [n for n, _ in groups[k]]
            rng.shuffle(fs)
            fk += [(f, "deepfake") for f in fs[:per_attack]]
        rng.shuffle(fk)
        picked += fk[:half]
        print(f"  진짜 화자 {len(by_s)}명 x {per_singer}개  "
              f"공격 {len(fake)}종 x {per_attack}개  → 총 {len(picked):,}개")
        if a.dry_run:
            z.close()
            continue

        # 역할(FV/RV)이 데이터셋 단위라서 가짜·진짜를 **다른 데이터셋 이름**으로
        # 내보낸다. normalize_audio.py 는 raw/<name>/extracted 만 본다.
        dests = {"deepfake": ROOT / "data" / "external" / "raw" /
                 f"{dsname}-fake" / "extracted",
                 "bonafide": ROOT / "data" / "external" / "raw" /
                 f"{dsname}-real" / "extracted"}
        for d in dests.values():
            d.mkdir(parents=True, exist_ok=True)
        done = 0
        for n, label in picked:
            out = dests[label] / Path(n).name
            if out.is_file() and out.stat().st_size > 0:
                done += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as fin, out.open("wb") as fo:
                while True:
                    b = fin.read(1 << 20)
                    if not b:
                        break
                    fo.write(b)
            done += 1
            if done % 1000 == 0:
                print(f"  {done:,}/{len(picked):,}", flush=True)
        z.close()
        print(f"  완료 {done:,}개 → {dsname}-fake / {dsname}-real")
    return 0


if __name__ == "__main__":
    sys.exit(main())
