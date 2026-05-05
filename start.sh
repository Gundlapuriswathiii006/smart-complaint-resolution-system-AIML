#!/bin/bash
# Start the Smart Complaint Resolution System Flask backend
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/smart-complaint-system:$PYTHONPATH"
python smart-complaint-system/app.py
