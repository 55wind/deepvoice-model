"""SSL 특징 추출 구동기. `run_calib.py` 와 같은 규율을 쓴다.

  * bash 를 거치지 않는다 — MSYS fork 가 부하 중에 0xC000026B 로 죽는다
  * CPU 스레드를 묶는다 — 물리 8코어에서 torch 가 16스레드를 잡으면 WDDM
    드라이버가 굶어 "CUDA error: unknown error" 가 난다
  * 자식을 낮은 우선순위로 돌린다
  * 죽으면 다시 띄운다 — cache_ssl_feats.py 가 샤드 단위로 이어받는다

    python scripts/run_cache.py
    python scripts/run_cache.py --threads 4 --max-try 20
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOCK = Path("D:/ORCA/Market_Model/scripts/gpu_lock.py")
OWNER = "Deepvoice/cache"
PROG = re.compile(r"샤드 (\d+) 저장 \((\d+)/(\d+)")


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-try", type=int, default=20)
    ap.add_argument("--vram", type=int, default=6500)
    ap.add_argument("--minutes", type=int, default=180)
    ap.add_argument("--wait", type=int, default=420)
    ap.add_argument("--normal-priority", action="store_true")
    ap.add_argument("--script", default="scripts/cache_ssl_feats.py",
                    help="돌릴 추출 스크립트")
    ap.add_argument("--log", default="logs_cache.log")
    ap.add_argument("--cooldown", type=int, default=45,
                    help="실패 뒤 드라이버 회복을 기다리는 초")
    args, rest = ap.parse_known_args()

    import psutil

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    if args.threads > 0:
        env.update({k: str(args.threads) for k in
                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
        say(f"CPU 스레드 {args.threads} 로 묶는다")
    else:
        say("CPU 스레드 제한 없음 (--threads 0)")
    acq = subprocess.run(
        [str(PY), str(LOCK), "acquire", "--owner", OWNER,
         "--vram", str(args.vram), "--minutes", str(args.minutes),
         "--pid", str(os.getpid()), "--wait", str(args.wait)], cwd=str(ROOT))
    if acq.returncode != 0:
        say("GPU 잠금을 잡지 못했다")
        return 1
    say("GPU 잠금 획득")

    log = ROOT / args.log
    rc = 1
    try:
        for t in range(1, args.max_try + 1):
            with log.open("a", encoding="utf-8", errors="replace") as fh:
                fh.write(f"\n===== 시도 {t} 시작 {time.strftime('%H:%M:%S')} =====\n")
                fh.flush()
                p = subprocess.Popen(
                    [str(PY), "-u", args.script, *rest],
                    cwd=str(ROOT), env=env,
                    stdout=fh, stderr=subprocess.STDOUT)
                if not args.normal_priority:
                    try:
                        psutil.Process(p.pid).nice(
                            psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    except Exception as exc:
                        say(f"  우선순위 조정 실패({exc}) — 그대로 진행")
                rc = p.wait()

            body = log.read_text(encoding="utf-8", errors="replace")
            m = PROG.findall(body)
            prog = f"{m[-1][1]}/{m[-1][2]} 샤드" if m else "없음"
            cpu = psutil.cpu_percent(interval=1.0)
            if rc == 0:
                say(f"추출 완료 (시도 {t}회, 진행 {prog})")
                break
            say(f"시도 {t} 실패 rc={rc} — 진행 {prog}, 지금 CPU {cpu:.0f}%")
            # 크래시 뒤에는 CUDA 재초기화 자체가 실패한다(2026-09-01 실측:
            # cudaGetDeviceCount() → "Error 1: invalid argument"). 드라이버가
            # 회복할 시간을 준다. 바로 다시 띄우면 무의미한 실패만 쌓인다.
            if t < args.max_try:
                say(f"  {args.cooldown}초 쉬었다 다시 띄운다")
                time.sleep(args.cooldown)
    finally:
        subprocess.run([str(PY), str(LOCK), "release", "--owner", OWNER],
                       cwd=str(ROOT), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    return rc


if __name__ == "__main__":
    sys.exit(main())
