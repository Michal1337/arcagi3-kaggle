#!/usr/bin/env bash
# Download + unzip the ARC-AGI-3 competition data into data/ (needs kaggle CLI + accepted rules).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
kaggle competitions download -c arc-prize-2026-arc-agi-3 -p data
unzip -q -o data/arc-prize-2026-arc-agi-3.zip -d data
ls data/environment_files | wc -l | xargs echo "games:"
