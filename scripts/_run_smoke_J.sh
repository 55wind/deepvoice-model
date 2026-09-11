#!/usr/bin/env bash
cd /d/ORCA/Deepvoice_Model || exit 1
export NAMES=submit_J_voiceconst
exec bash scripts/smoke_packages.sh > logs_smokeJ.log 2> logs_smokeJ.err
