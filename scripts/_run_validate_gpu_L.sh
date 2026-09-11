#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
export NAME=submit_L_voiceonly
exec bash scripts/validate_gpu.sh > logs_validate_L.log 2> logs_validate_L.err
