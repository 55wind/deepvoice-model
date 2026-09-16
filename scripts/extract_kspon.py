"""KsponSpeech(AI Hub 한국어 음성) 의 헤더 없는 PCM 을 FLAC 으로 바꾼다.

왜 (2026-09-13)
  한국어만으로 음성 헤드를 학습하면 대역폭 지름길이 생긴다.

      한국어 가짜   MLAAD ko 12종      22,050Hz  (전대역)
      한국어 진짜   AI Hub 상담음성     8,000Hz  (전화채널, 4kHz 위가 빈다)

  16kHz 로 맞춰도 경계가 남아서 모델이 합성 흔적이 아니라 대역을 외운다
  (HANDOFF 13.8: 광대역 진짜의 33% 를 가짜라고 불렀다).

  **한국어 스튜디오 진짜** 를 넣으면 한국어 안에서 이게 풀린다.
  KsponSpeech 는 16kHz 한국어 낭독/대화 음성이고, 16kHz 로 맞추면 MLAAD 와
  **둘 다 전대역**이 되어 대역으로는 라벨을 가를 수 없게 된다.

형식
  `.pcm` 은 헤더가 없다. KsponSpeech 규격은 16,000Hz · 16bit · mono ·
  little-endian 이다. soundfile 이 직접 못 읽으므로 여기서 FLAC 으로 바꾼다.

화자 격리
  파일명이 `KsponSpeech_E00001.pcm` 처럼 연속 번호라 화자 정보가 없다.
  학습/검증 분리는 make_holdout_split.py 가 경로 해시로 한다.

라이선스
  AIHub-NIA. **국외 반출 금지** — 해외 클라우드 GPU 로 옮기면 위반이다.

    python scripts/extract_kspon.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "aihub" / "aihub-korean-speech"
DEST = ROOT / "data" / "external" / "raw" / "aihub-korean-speech" / "extracted"
SR = 16000
MIN_SEC = 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 이면 전부")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import soundfile as sf

    files = sorted(SRC.rglob("*.pcm"))
    if not files:
        sys.exit(f"{SRC} 에 .pcm 이 없다")
    if a.n:
        files = files[:a.n]
    print(f"PCM {len(files):,}개 → {DEST}")
    if a.dry_run:
        print("예시:", [str(p.relative_to(SRC)) for p in files[:3]])
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    done = short = fail = 0
    for p in files:
        # 파일명은 ASCII 로만 만든다. 원본 폴더명에 한글이 들어 있어서 그대로 쓰면
        # 경로 인코딩이 도구마다 달라 깨진다(2026-09-16 에 5,346개를 다시 이름 바꿨다).
        rel = p.relative_to(SRC).as_posix()
        name = "kspon_" + re.sub(r"[^A-Za-z0-9._-]+", "_", rel.split("/", 1)[-1])[:-4].strip("_")
        out = DEST / f"{name}.flac"
        if out.is_file() and out.stat().st_size > 0:
            done += 1
            continue
        try:
            x = np.fromfile(p, dtype="<i2")
            if x.size < int(MIN_SEC * SR):
                short += 1
                continue
            sf.write(str(out), (x.astype(np.float32) / 32768.0), SR,
                     format="FLAC")
            done += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"  실패 {p.name}: {type(e).__name__} {e}")
        if done % 1000 == 0 and done:
            print(f"  {done:,}/{len(files):,}", flush=True)
    print(f"\n완료 {done:,}개 (너무짧음 {short} · 실패 {fail}) → {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
