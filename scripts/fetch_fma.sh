set -u
cd /d/ORCA/Deepvoice_Model
PYTHONUTF8=1 ./.venv/Scripts/python.exe scripts/fetch_data.py --name fma-small --tier AB
