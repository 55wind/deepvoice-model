"""검증셋이 **평가셋 난이도를 재현하는지** 검사한다.

왜 이게 먼저인가 (2026-09-07)
  여섯 번 제출해 여섯 번 졌다. 매번 다른 가설이었지만 결과는 늘 같았다 —
  로컬이 좋아지고 리더보드가 나빠졌다. 가설이 여섯 번 다 틀렸다기보다
  **자가 고장 났다**고 보는 게 맞다.

      우리 검증셋   제로샷 파일 EER  0.1856
      실제 평가셋   제로샷 파일 EER  0.320

  15배 차이 나는 자로 0.01 단위 개선을 재고 있었다.

무엇을 기준으로 삼는가
  리더보드 역산으로 **이미 산 세 숫자**가 있다. 제출 세 번을 써서 축을 하나씩
  고정해 얻은 값이라 추정이 아니라 측정값이다.

      파일 0.320    음성 0.218    음악 0.411

  제로샷 DF-Arena 를 우리 검증셋에 돌렸을 때 이 셋이 **동시에** 재현되어야
  자를 믿을 수 있다. 하나를 맞추는 구성은 우연히 나올 수 있지만 셋을 동시에
  맞추기는 어렵다 — 그래서 이 기준이 쓸 만하다.

  음성·음악은 **존재하는 파일에서만** 잰다(COMPETITION.md 84행). 이걸 놓쳐서
  이틀 동안 900개 전부로 계산했다.

구성도 함께 본다
  숫자가 맞아도 구성이 규격과 다르면 우연이다. 규격(COMPETITION.md)은
  4초~1분, MP3/WAV/FLAC 혼합, 일부 전화채널, 1,200개다.

    python scripts/check_val_realism.py --split val
    python scripts/check_val_realism.py --split val --scores docs/zeroshot_val.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
GENERATED = DATA / "generated"

# 리더보드 역산으로 얻은 제로샷 DF-Arena 의 실제 EER. 추정이 아니라 측정값이다.
# 제출 세 번(N/O/R안)을 써서 축을 하나씩 고정해 산 숫자다.
TARGET = {"file": 0.320, "voice": 0.218, "music": 0.411}
TOL = 0.05                      # 이 안에 들어오면 맞은 것으로 본다


def eer(scores: np.ndarray, y: np.ndarray) -> float:
    """대회 공개 코드와 같은 방식. FAKE 가 양성(1)."""
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(-scores, kind="mergesort")
    yy = y[o]
    nf, nr = int(yy.sum()), int((1 - yy).sum())
    fnr = 1.0 - np.cumsum(yy) / nf
    fpr = np.cumsum(1 - yy) / nr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def report_composition(rows: list[dict]) -> None:
    n = len(rows)
    g = lambda k: np.array([int(r[k]) for r in rows])
    vp, mp = g("VOICE_PRESENT"), g("MUSIC_PRESENT")
    vf, mf, ff = g("VOICE_FAKE"), g("MUSIC_FAKE"), g("FILE_FAKE")
    dur = np.array([float(r["duration_s"]) for r in rows])

    print(f"\n구성  ({n:,}개, 평가셋은 1,200개)")
    print(f"  음성만 {int(((vp==1)&(mp==0)).sum()):5d}   "
          f"음악만 {int(((vp==0)&(mp==1)).sum()):5d}   "
          f"혼합 {int(((vp==1)&(mp==1)).sum()):5d}")
    print(f"  음성 존재 {int(vp.sum()):5d} 중 가짜 {vf[vp==1].mean():6.1%}")
    print(f"  음악 존재 {int(mp.sum()):5d} 중 가짜 {mf[mp==1].mean():6.1%}   "
          f"← 음악 축은 ADS 의 30%")
    print(f"  파일 가짜 {ff.mean():.1%}")

    bad = []
    if (dur < 4).any() or (dur > 60).any():
        bad.append(f"길이 규격 위반 {int(((dur<4)|(dur>60)).sum())}개")
    ext = collections.Counter()
    for r in rows:
        for e in (".flac", ".mp3", ".wav"):
            if (GENERATED / r["_split"] / (r["ID"] + e)).is_file():
                ext[e] += 1
                break
    print(f"  길이 중앙 {np.median(dur):.1f}s   컨테이너 {dict(ext)}")
    if len(ext) == 1:
        bad.append(f"컨테이너가 {list(ext)[0]} 하나뿐 (규격: MP3/WAV/FLAC 혼합)")
    if mf[mp == 1].mean() < 0.20:
        bad.append(f"음악 존재 파일 중 가짜가 {mf[mp==1].mean():.1%} 뿐 "
                   f"— 이 비율로는 음악 EER 이 불안정하다")

    print("\n  생성기")
    for axis, key, lab in (("가짜 음성", "voice_dataset", vf),
                           ("가짜 음악", "music_dataset", mf)):
        c = collections.Counter(r[key] or r["voice_dataset"]
                                for r, f in zip(rows, lab) if f)
        if not c:
            bad.append(f"{axis} 예시가 하나도 없다")
            print(f"    {axis:10s} (없음)")
            continue
        print(f"    {axis:10s} " + "  ".join(f"{k}={v}" for k, v in c.most_common(4)))
        if len(c) < 2:
            bad.append(f"{axis} 생성기가 1종뿐 — 미지 생성기 일반화를 못 잰다")

    if bad:
        print("\n  문제")
        for b in bad:
            print(f"    - {b}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--scores", default=None,
                    help='제로샷 점수 JSON {"ids":[...], "file":[...], '
                         '"voice":[...], "music":[...]}. 없으면 구성만 본다')
    args = ap.parse_args()

    p = GENERATED / f"{args.split}_labels.csv"
    if not p.is_file():
        sys.exit(f"{p} 가 없다")
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows:
        r["_split"] = args.split
    report_composition(rows)

    if not args.scores:
        print("\n--scores 를 주면 EER 재현 여부까지 검사한다.")
        return 0

    sc = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    # eval_baseline.py 의 캐시는 {ids, vp, mp, vf, mf} 로 저장된다.
    # 파일 축은 규정의 결합식으로 만든다 — 성분이 있어야 그 성분이 가짜일 수 있다.
    if "vf" in sc and "file" not in sc:
        # vf/mf 는 **구간별** 점수 리스트다. 제출 스크립트와 같은 방식으로
        # 집계해야 같은 EER 이 나온다 — 음성 mean, 음악·파일 max
        # (VOICE_AGG="mean", FULL_AGG="max", submit_hybrid/script.py).
        vf = np.array([float(np.mean(s)) if s else 0.0 for s in sc["vf"]])
        mf = np.array([float(np.max(s)) if s else 0.0 for s in sc["mf"]])
        vp_s, mp_s = np.asarray(sc["vp"]), np.asarray(sc["mp"])
        sc = {"ids": sc["ids"], "voice": vf, "music": mf,
              "file": np.maximum(vf * vp_s, mf * mp_s)}
    pos = {t: i for i, t in enumerate(sc["ids"])}
    idx = np.array([pos[r["ID"]] for r in rows])
    g = lambda k: np.array([int(r[k]) for r in rows])
    vp, mp = g("VOICE_PRESENT") == 1, g("MUSIC_PRESENT") == 1

    got = {
        "file": eer(np.asarray(sc["file"])[idx], g("FILE_FAKE")),
        # **존재하는 파일에서만** 잰다 (COMPETITION.md 84행)
        "voice": eer(np.asarray(sc["voice"])[idx][vp], g("VOICE_FAKE")[vp]),
        "music": eer(np.asarray(sc["music"])[idx][mp], g("MUSIC_FAKE")[mp]),
    }

    print(f"\n제로샷 EER 재현  (허용 오차 ±{TOL})")
    print(f"  {'축':6s} {'우리':>8s} {'실제':>8s} {'차이':>8s}   판정")
    ok = 0
    for k in ("file", "voice", "music"):
        d = got[k] - TARGET[k]
        hit = abs(d) <= TOL
        ok += hit
        print(f"  {k:6s} {got[k]:8.4f} {TARGET[k]:8.4f} {d:+8.4f}   "
              f"{'맞음' if hit else '틀림'}")

    print()
    if ok == 3:
        print("**세 축이 모두 맞는다. 이 검증셋을 믿고 로컬에서 실험해도 된다.**")
        return 0
    print(f"{ok}/3 만 맞는다. 이 자로 잰 개선은 리더보드로 옮겨가지 않는다.")
    print("구성을 고쳐 다시 잴 것 — 음악 가짜 비중, 생성기 다양성, "
          "컨테이너 혼합, 전화채널.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
