#!/usr/bin/env bash
# 분리 실행용 래퍼. PowerShell 의 bash -lc 로 긴 명령을 넘기면 즉사한다(실측).
# .sh 파일 하나를 실행하는 형태로만 띄운다.
cd /d/ORCA/Deepvoice_Model || exit 1
exec bash scripts/train_v2labels.sh > logs_train_v2labels.log 2> logs_train_v2labels.err
