#!/usr/bin/env bash
# Build the Waits app for Linux (Built by Dyber) -> dist/Waits/Waits and dist/Waits-linux-x64.tar.gz
#   ./build.sh            # build into dist/Waits
#   ./build.sh --tar      # also make dist/Waits-linux-x64.tar.gz
# Needs .venv with torch (CPU) and requirements.txt installed:
#   python3 -m venv .venv && .venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
#   .venv/bin/pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
py=.venv/bin/python
"$py" -m pip install -q pyinstaller==6.22.3 "setuptools>=84.1.0"
"$py" -m PyInstaller packaging/waits.spec --noconfirm --distpath dist --workpath build/pyinstaller
# AGPL-3.0: the license and licensing terms ship next to the app
cp LICENSE LICENSING.md dist/Waits/
echo "Built dist/Waits/Waits"
if [[ "${1:-}" == "--tar" ]]; then
  tar -C dist -czf dist/Waits-linux-x64.tar.gz Waits
  echo "Packed dist/Waits-linux-x64.tar.gz"
fi
