#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
export NAME="D:/ORCA/Deepvoice_Model/submit_M_fullmean.zip"
exec bash scripts/validate_gpu.sh > logs_validate_M.log 2> logs_validate_M.err
