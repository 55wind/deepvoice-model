"""학습을 **완주할 때까지** 다시 띄운다.

왜 필요한가 (2026-09-01~02)
  이 카드는 예고 없이 "CUDA error: unknown error" 로 튄다. 추출에서도, 학습에서도,
  단독 실행에서도 났다. cuDNN 을 끄니 추출은 안정됐지만 학습에서는 배치를 GPU 로
  옮기는 `.to(device)` 에서도 났다. 원인을 못 없애니 견디게 만든다.

  한 번 죽으면 CUDA 컨텍스트가 못 쓰게 되므로 **프로세스를 새로 띄워야** 한다.
  train_head_gen.py 가 epoch 마다 옵티마이저 상태까지 저장하니, 다시 띄우면
  다음 epoch 부터 이어간다. 크래시 비용이 epoch 하나로 줄어든다.

  bash 재시도 루프는 쓰지 않는다 — MSYS fork 가 부하 중에 0xC000026B 로 죽는다.
  파이썬 subprocess 는 윈도우 CreateProcess 를 그대로 써서 그 실패 모드가 없다.

    python scripts/retry_train.py --stem voice --target VOICE_FAKE --tag voice1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-try", type=int, default=12)
    ap.add_argument("--cooldown", type=int, default=40)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--script", default="scripts/train_head_gen.py",
                    help="돌릴 학습 스크립트")
    args, rest = ap.parse_known_args()

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = str(args.threads)

    for t in range(1, args.max_try + 1):
        say(f"시도 {t}/{args.max_try}")
        rc = subprocess.run(
            [str(PY), "-u", args.script, *rest],
            cwd=str(ROOT), env=env).returncode
        if rc == 0:
            say(f"완주 (시도 {t}회)")
            return 0
        say(f"실패 rc={rc}")
        if t < args.max_try:
            # 크래시 뒤에는 CUDA 재초기화 자체가 실패한다. 드라이버가 회복할
            # 시간을 준다 — 바로 다시 띄우면 무의미한 실패만 쌓인다.
            say(f"  {args.cooldown}초 쉰다")
            time.sleep(args.cooldown)
    say("모두 실패")
    return 1


if __name__ == "__main__":
    sys.exit(main())
