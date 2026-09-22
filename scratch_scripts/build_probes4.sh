#!/bin/bash
cd /d/ORCA/Deepvoice_Model
for pair in "mean_ms ms" "mean_msv msv"; do
  set -- $pair
  sed -i "s/^MUSIC_COL_PROBE = None     #/MUSIC_COL_PROBE = \"$1\"  #/" submit_hybrid/script.py
  .venv/Scripts/python.exe scripts/build_submit.py --src submit_hybrid -o data/external/packages/C_music_$2.zip 2>&1 | tail -1
  sed -i "s/^MUSIC_COL_PROBE = \"$1\"  #/MUSIC_COL_PROBE = None     #/" submit_hybrid/script.py
  echo "C_music_$2: $(unzip -p data/external/packages/C_music_$2.zip script.py | grep '^MUSIC_COL_PROBE' | cut -c1-40)"
done
echo "--- 작업본 ---"; grep -n "^MUSIC_COL_PROBE" submit_hybrid/script.py | cut -c1-45
until grep -a -q "ALL_DONE" logs_build_probes3.log; do sleep 15; done
for n in ms msv; do
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r')" -gt 7000 ]; do sleep 15; done
  .venv/Scripts/python.exe -u scripts/validate_submit.py data/external/packages/C_music_$n.zip --data submit_hybrid/data > logs_validate_C_$n.log 2>&1
  echo "C_music_$n 검증 종료 코드 $?"; grep -a -E "제출 가능|FAIL|실패" logs_validate_C_$n.log | tail -2
done
echo ALL_DONE4
