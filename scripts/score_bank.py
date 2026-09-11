"""검증셋 전체에 대해 **모든 모델 점수**를 한 번에 뽑아 캐시한다.

왜 제출 스크립트를 그대로 불러 쓰는가
  결합기 학습에 쓰는 점수와 제출 때 쓰는 점수가 조금이라도 다르면 그게 다음
  실패가 된다. 지금까지 로컬↔리더보드가 12번 어긋난 이력이 있어서, 코드가
  두 벌 있는 상태를 만들지 않는다. submit_hybrid/script.py 를 파일 경로로
  import 해서 그 안의 ScoreBank 를 그대로 쓴다.

    python scripts/score_bank.py --split val4 --out docs/bank_val4.npz
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "external" / "generated"
SUBMIT = ROOT / "submit_hybrid"


def load_submit_module():
    """submit_hybrid/script.py 를 모듈로 읽는다. 그 안의 MODEL_DIR 기준으로
    가중치를 찾으므로 작업 디렉터리를 잠깐 옮긴다."""
    spec = importlib.util.spec_from_file_location("submit_script",
                                                  SUBMIT / "script.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["submit_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def find(split, i):
    for ext in (".flac", ".wav", ".mp3", ".ogg"):
        p = GEN / split / (i + ext)
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val4")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False        # 이 카드에서 conv1d 를 터뜨린다
    m = load_submit_module()
    m.SCORE_BATCH = a.batch
    dev = m.select_device(a.device)

    rows = list(csv.DictReader((GEN / f"{a.split}_labels.csv").open(encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    bank = m.ScoreBank(dev, batch=a.batch)

    X = np.full((len(rows), len(m.SCORE_NAMES)), np.nan, dtype=np.float32)
    t0 = time.time()
    for k, r in enumerate(rows):
        p = find(a.split, r["ID"])
        if p is None:
            print(f"  없음 {r['ID']}", flush=True)
            continue
        try:
            X[k], _ = bank.scores(p)
        except Exception as e:
            print(f"  실패 {r['ID']}: {type(e).__name__}: {e}", flush=True)
        if (k + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(rows)}  {el/(k+1):.2f}s/개  "
                  f"남은 {(len(rows)-k-1)*el/(k+1)/60:.1f}분", flush=True)

    out = Path(a.out or (ROOT / "docs" / f"bank_{a.split}.npz"))
    np.savez_compressed(out, X=X, names=np.array(m.SCORE_NAMES),
                        ids=np.array([r["ID"] for r in rows]))
    ok = int((~np.isnan(X[:, 0])).sum())
    print(f"\n저장 {out}   {ok}/{len(rows)}개 성공, {len(m.SCORE_NAMES)}개 점수")
    print(f"파일당 {(time.time()-t0)/max(len(rows),1):.2f}초 "
          f"→ 평가 1,200개 환산 {(time.time()-t0)/max(len(rows),1)*1200/60:.1f}분 "
          f"(한도 60분, 고정비 별도)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
