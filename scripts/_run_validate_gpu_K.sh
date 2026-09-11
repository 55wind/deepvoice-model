#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
export NAME=submit_K_ourmusic_v2
exec bash scripts/validate_gpu.sh > logs_validate_K.log 2> logs_validate_K.err
