"""DF-Arena 체크포인트에서 **헤드 초기값만** 뽑아 작은 파일로 저장한다.

왜 (2026-09-07)
  `Head.build` 는 매번 `pytorch_model.bin`(5.0 GB)을 CPU 로 통째 읽어
  `backbone.first_bn.*` 와 `backbone.conformer.*` 만 골라 쓰고 버린다.
  그런데 파이썬은 그 5 GB 를 OS 에 곧바로 돌려주지 않는다. 학습 프로세스가
  시작부터 커밋 11 GB 를 물고 시작했고, 증강 캐시까지 mmap 하자 RAM 32 GB 를
  넘겨 학습이 두 번 강제 종료됐다.

  필요한 가중치는 185M 개, fp32 로 약 0.74 GB 다. 5 GB 를 읽는 일은 **한 번만**
  하고 끝내면 된다. 이 스크립트가 끝나면 프로세스가 죽으면서 5 GB 가 확실히
  반환된다.

    python scripts/export_head_init.py
"""

from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
_EXT = ROOT / "data" / "external"
DATA = _EXT if _EXT.exists() else (ROOT / "data")
DF_BIN = (DATA / "raw" / "dacon-open" / "baseline" / "model"
          / "df_arena_1b" / "pytorch_model.bin")
OUT = ROOT / "models" / "head_init.pt"
PREFIXES = ("backbone.first_bn.", "backbone.conformer.")


def main() -> int:
    import torch

    if OUT.is_file():
        print(f"이미 있다 — {OUT} ({OUT.stat().st_size / 1024 ** 3:.2f} GB)")
        return 0
    if not DF_BIN.is_file():
        sys.exit(f"{DF_BIN} 이 없다")

    print(f"읽는 중 {DF_BIN.stat().st_size / 1024 ** 3:.1f} GB …", flush=True)
    sd = torch.load(str(DF_BIN), map_location="cpu", weights_only=True)
    want = {k[len("backbone."):]: v for k, v in sd.items()
            if k.startswith(PREFIXES)}
    if not want:
        sys.exit("first_bn / conformer 키를 하나도 못 찾았다")
    n = sum(v.numel() for v in want.values())
    del sd

    OUT.parent.mkdir(exist_ok=True)
    torch.save(want, str(OUT))
    print(f"키 {len(want)}개  파라미터 {n / 1e6:.1f}M  →  {OUT} "
          f"({OUT.stat().st_size / 1024 ** 3:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
