"""로컬 검증셋에 대해 대회 산식으로 점수를 낸다.

리더보드는 하루 3회다. 로컬에서 같은 산식으로 먼저 재는 게 유일한 방법이다.

    python scripts/score_local.py --pred preds.csv --truth data/labels/val.csv

truth CSV 필요 컬럼:
    ID, FILE_FAKE, VOICE_FAKE, MUSIC_FAKE, VOICE_PRESENT, MUSIC_PRESENT   (0/1)

pred CSV는 제출 파일과 같은 형식:
    ID, FILE_FAKE_PROB, VOICE_FAKE_PROB, MUSIC_FAKE_PROB,
    VOICE_PRESENT_PROB, MUSIC_PRESENT_PROB
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Windows 콘솔(cp949)에서도 한글 로그가 깨지지 않도록 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepvoice.metrics import score_frames  # noqa: E402

TRUTH_COLUMNS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--json", action="store_true", help="JSON으로 출력")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    truth = pd.read_csv(args.truth)

    missing = [c for c in TRUTH_COLUMNS if c not in truth.columns]
    if missing:
        sys.exit(f"truth CSV에 컬럼이 없다: {missing}")

    result = score_frames(pred, truth)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(f"샘플 {len(truth)}개")
        print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
