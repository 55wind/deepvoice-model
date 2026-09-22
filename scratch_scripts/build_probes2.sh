#!/bin/bash
cd /d/ORCA/Deepvoice_Model
for pair in "voice_fake vf" "sonics_full son"; do
  set -- $pair
  sed -i "s/^MUSIC_COL_PROBE = None     #/MUSIC_COL_PROBE = \"$1\"  #/" submit_hybrid/script.py
  grep -n "^MUSIC_COL_PROBE" submit_hybrid/script.py | cut -c1-45
  .venv/Scripts/python.exe scripts/build_submit.py --src submit_hybrid -o data/external/packages/P_music_$2.zip 2>&1 | tail -1
  sed -i "s/^MUSIC_COL_PROBE = \"$1\"  #/MUSIC_COL_PROBE = None     #/" submit_hybrid/script.py
  unzip -p data/external/packages/P_music_$2.zip script.py | grep -n "^MUSIC_COL_PROBE" | cut -c1-45
done
echo "--- 작업본 ---"; grep -n "^MUSIC_COL_PROBE" submit_hybrid/script.py | cut -c1-45
for n in vf son; do
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r')" -gt 7000 ]; do sleep 15; done
  .venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/P_music_$n.zip --data submit_hybrid/data > logs_validate_P_$n.log 2>&1
  echo "P_music_$n 검증 종료 코드 $?"
  grep -a -E "  ok |FAIL|실패|제출 가능" logs_validate_P_$n.log | tail -3
done
