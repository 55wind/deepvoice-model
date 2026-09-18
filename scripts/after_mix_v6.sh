#!/bin/sh
# 겹침 캐싱이 끝나면: 코덱은 보류, v6(겹침만) 학습 -> r2·r3 재채점.
# 값이 큰 쪽(r2 의 "AI 음악 + 진짜 말" 0.4300)의 답을 먼저 받는다.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
R=data/external/interim/replica
until grep -q "\[cache mitem_v6_mix\] 완료" logs_run_v6.log 2>/dev/null; do sleep 20; done
echo "[after] 겹침 완료 $(date +%H:%M) — 코덱 캐싱 보류"
pkill -f run_v6.sh 2>/dev/null
sleep 5
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*mitem_v6_codec*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
sleep 5
echo "[train] $(date +%H:%M)"
$PY -u scripts/train_music_v4.py --add-train mitem_v6_mix --out models/music_v6.pt || exit 1
cp submit_hybrid/model/music_mert.pt models/music_mert_v5_backup.pt
cp models/music_v6.pt submit_hybrid/model/music_mert.pt
for t in r2 r3; do
  [ -f $R/$t/music_dump.json ] && [ ! -f $R/$t/music_dump_v5.json ] && mv $R/$t/music_dump.json $R/$t/music_dump_v5.json
  rm -f $R/$t/music_dump.json
  echo "[score $t] $(date +%H:%M)"
  $PY -u scripts/score_replica_music.py --tag $t || exit 1
  mv $R/$t/music_dump.json $R/$t/music_dump_v6.json
done
echo "[after] 끝 $(date +%H:%M)"
