#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
exec bash scripts/calibrate_val.sh > logs_calib.log 2> logs_calib.err
