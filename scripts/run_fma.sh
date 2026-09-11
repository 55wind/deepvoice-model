set -u
cd /d/ORCA/Deepvoice_Model
PYTHONUTF8=1 ./.venv/Scripts/python.exe scripts/prepare_fma.py --device cpu
