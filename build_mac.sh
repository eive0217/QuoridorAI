#!/usr/bin/env bash
# Build a standalone macOS Mini Quoridor app from the local trained RL model.
set -euo pipefail

cd "$(dirname "$0")"

MODEL="models/mini_quoridor_rl_v3_last.pth"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script builds a macOS .app. Run it on a Mac." >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "Missing trained model: $MODEL" >&2
  echo "The .pth weights are local and not included in GitHub." >&2
  exit 1
fi

python -m pip install --upgrade pyinstaller

# macOS: the .app bundle includes Python/Pygame/PyTorch and the local weights.
# Do not use --onefile with --windowed for macOS bundles.
python -m PyInstaller \
  --noconfirm \
  --clean \
  --onedir \
  --windowed \
  --name MiniQuoridor \
  --add-data "$MODEL:models" \
  main.py

if [[ ! -d "dist/MiniQuoridor.app" ]]; then
  echo "Expected dist/MiniQuoridor.app was not produced." >&2
  exit 1
fi

# -y stores symbolic links correctly inside macOS .app bundles.
cd dist
rm -f MiniQuoridor-macOS.zip
/usr/bin/zip -q -r -y MiniQuoridor-macOS.zip MiniQuoridor.app
echo "Build complete: dist/MiniQuoridor-macOS.zip"
echo "Before publishing: test dist/MiniQuoridor.app by playing on your own Mac."
