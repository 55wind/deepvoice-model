"""캘리브레이션 구동기. **bash 를 거치지 않는다.**

왜 파이썬으로 다시 쓰나 (2026-09-01)
  bash 재시도 루프가 이렇게 죽었다.

      [15:44:16] val_mix 시도 1 실패 — 진행 500/900. 다시 띄운다
      scripts/calibrate_val.sh: fork: retry: Resource temporarily unavailable
      dofork: child -1 ... exit code 0xC000026B   (STATUS_DLL_INIT_FAILED)

  이어받기 자체는 됐다(225 → 500). 막힌 건 **다음 프로세스를 띄우는 일**이다.
  MSYS 의 fork 흉내는 부모 주소공간을 복사하는 방식이라 시스템이 눌리면 먼저
  무너진다. 파이썬 subprocess 는 윈도우 CreateProcess 를 그대로 쓰므로 이
  실패 모드가 없다.

CPU 를 묶는 이유
  이 기계는 물리 8코어(논리 16)다. torch 기본값이 intra-op 8 + interop 8 이라
  혼자서 코어를 다 먹는다. Market 스윕이 같이 돌면 과구독이다.

  WDDM 에서 GPU 명령 처리는 **CPU 쪽 드라이버 스레드**가 한다. CPU 가 포화되면
  드라이버가 스케줄을 못 받아 명령이 타임아웃하고, 그게 "CUDA error: unknown
  error" 로 나온다. 오늘 세 번 본 그 오류다. 스레드를 묶고 우선순위를 낮추면
  드라이버와 셸이 숨 쉴 자리가 생긴다.

    python scripts/run_calib.py
    python scripts/run_calib.py --splits val_mix --threads 4
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOCK = Path("D:/ORCA/Market_Model/scripts/gpu_lock.py")
OWNER = "Deepvoice/calib"
PROG = re.compile(r"분리\+판별 (\d+)/(\d+)")


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class CpuWatch:
    """돌아가는 동안 CPU 최대치를 본다. 크래시가 CPU 포화와 겹치는지 확인하려는 것."""

    def __init__(self, period: float = 2.0):
        import psutil
        self.psutil, self.period = psutil, period
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = self.psutil.cpu_percent(interval=self.period)
            self.peak = max(self.peak, v)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()


def child_env(threads: int) -> dict:
    e = dict(os.environ)
    e.update({
        "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "NUMEXPR_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "TORCH_NUM_THREADS": str(threads),
    })
    return e


def run_split(split: str, threads: int, low_prio: bool) -> tuple[int, str]:
    """eval_baseline.py 를 한 번 돌린다. 로그는 덧붙인다(재시도 이력을 남긴다)."""
    import psutil

    log = ROOT / f"logs_calib_{split}.log"
    with log.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n===== 시도 시작 {time.strftime('%H:%M:%S')} =====\n")
        fh.flush()
        p = subprocess.Popen(
            [str(PY), "-u", "scripts/eval_baseline.py", "--split", split],
            cwd=str(ROOT), env=child_env(threads),
            stdout=fh, stderr=subprocess.STDOUT)
        if low_prio:
            try:
                psutil.Process(p.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except Exception as exc:            # 우선순위는 못 낮춰도 계속한다
                say(f"  우선순위 조정 실패({exc}) — 그대로 진행")
        rc = p.wait()

    tail = log.read_text(encoding="utf-8", errors="replace")
    m = PROG.findall(tail)
    return rc, (f"{m[-1][0]}/{m[-1][1]}" if m else "없음")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["val", "val_mix", "val_eval"])
    ap.add_argument("--threads", type=int, default=4,
                    help="자식 프로세스가 쓸 CPU 스레드. 물리 8코어라 4가 기본")
    ap.add_argument("--max-try", type=int, default=10)
    ap.add_argument("--vram", type=int, default=5000)
    ap.add_argument("--minutes", type=int, default=240)
    ap.add_argument("--wait", type=int, default=420)
    ap.add_argument("--normal-priority", action="store_true")
    args = ap.parse_args()

    say(f"CPU 스레드 {args.threads} 로 묶는다 "
        f"(우선순위 {'보통' if args.normal_priority else '낮음'})")

    acq = subprocess.run(
        [str(PY), str(LOCK), "acquire", "--owner", OWNER,
         "--vram", str(args.vram), "--minutes", str(args.minutes),
         "--pid", str(os.getpid()), "--wait", str(args.wait)],
        cwd=str(ROOT))
    if acq.returncode != 0:
        say("GPU 잠금을 잡지 못했다")
        return 1
    say("GPU 잠금 획득")

    fail = 0
    try:
        with CpuWatch() as watch:
            for split in args.splits:
                say(f"=== {split} ===")
                ok = False
                for t in range(1, args.max_try + 1):
                    rc, prog = run_split(split, args.threads,
                                         not args.normal_priority)
                    if rc == 0:
                        say(f"{split} 완료 (시도 {t}회, CPU 최대 {watch.peak:.0f}%)")
                        ok = True
                        break
                    say(f"{split} 시도 {t} 실패 rc={rc} — 진행 {prog}, "
                        f"CPU 최대 {watch.peak:.0f}%. 다시 띄운다")
                    watch.peak = 0.0
                if not ok:
                    fail = 1
                    say(f"{split} 는 {args.max_try}회 모두 실패했다")
    finally:
        subprocess.run([str(PY), str(LOCK), "release", "--owner", OWNER],
                       cwd=str(ROOT), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)

    say(f"완료 (실패 있음={fail})")
    return fail


if __name__ == "__main__":
    sys.exit(main())
