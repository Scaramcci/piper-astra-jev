#!/usr/bin/env bash
# Re-run the local acceptance suite with no network, device or API use.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
py=.venv/bin/python
"$py" -I -m pip check
"$py" -I -m unittest discover -s tests
"$py" -I scripts/check_env.py
out="out/vision-check-$(date +%Y%m%d-%H%M%S)"
"$py" -I scripts/check_dino.py out/vision/frame-{1..6}.png --out "$out"
"$py" -I -m piper_llm.rua --report "$out/report.json"
