#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python hw7.py "${1:-/workspace}" 2>&1 | tee training.log
