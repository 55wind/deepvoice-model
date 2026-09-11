#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
export NAME="E:/dacon236749_data/packages/submit_O_tunedmusic.zip"
export OMP_NUM_THREADS=4
exec bash scripts/validate_gpu.sh > logs_validate_O.log 2> logs_validate_O.err
