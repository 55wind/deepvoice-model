#!/bin/sh
# 음성 층 헤드 전체 파이프라인 — 블랙박스가 GPU 를 놓으면 시작, 겹치면 즉시 중단 후 재대기.
PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
export PATH
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '\r '; }
waitfree() { while [ "$(mem)" -gt 4000 ]; do echo "$(date +%H:%M) GPU $(mem)MiB 사용 중 — 대기"; sleep 60; done; }
killpat() { powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*$1*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"; }
# $1=패턴 $2=한계MiB, 나머지=명령. 한계를 넘으면(남이 올라왔다) 끄고 1 을 돌려준다.
guarded() { pat=$1; lim=$2; shift 2; "$@" > logs_vL_step.log 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 10; if [ "$(mem)" -gt $lim ]; then echo "$(date +%H:%M) GPU $(mem)MiB 겹침 — 중단"; killpat "$pat"; sleep 5; return 1; fi; done
  wait $pid; rc=$?
  grep -vE "UserWarning|return torch|nnAudio" logs_vL_step.log | tail -2
  if [ $rc -ne 0 ]; then echo "$(date +%H:%M) $pat 실패 (exit $rc) — 60초 후 재시도"; fi
  return $rc; }
for ts in voice:train koreal:train voice:val koreal:val; do
  t=${ts%%:*}; s=${ts#*:}
  until [ -f data/external/feats/${t}_${s}/doneL.npy ] && $PY -c "import numpy as np,sys;sys.exit(0 if np.load('data/external/feats/${t}_${s}/doneL.npy').all() else 1)"; do
    waitfree
    guarded cache_voice_adlayers 8000 $PY -u scripts/cache_voice_adlayers.py --tag $t --split $s --max-items 1500 || sleep 60
  done
  echo "$(date +%H:%M) ${t}_${s} 층 캐시 완료"
done
until [ -f data/external/interim/replica/r2/voiceL_index.json ]; do
  waitfree
  guarded voice_layers_r2 8000 $PY -u scripts/voice_layers_r2.py || sleep 60
done
echo "$(date +%H:%M) r2 음성 창 특징 완료"
for p in last mean wsum concat; do $PY -u scripts/train_voice_layers.py --pool $p --out voice_L_$p.pt 2>&1 | grep -vE "UserWarning|return torch"; done
$PY scripts/gate_voice_layers.py voice_L_last voice_L_mean voice_L_wsum voice_L_concat 2>&1 | grep -vE "UserWarning|return torch"
echo "$(date +%H:%M) 끝"
