#!/usr/bin/env bash
# run_overnight_colab.sh — Launch overnight pure-BioBrain learning with Google Drive checkpointing.
#
# In a Colab notebook cell, mount Google Drive first:
#   from google.colab import drive
#   drive.mount('/content/drive')
# Then run:
#   !bash /content/hai/scripts/run_overnight_colab.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -d "/content/drive/MyDrive" ]; then
  export BIO_CKPT_DIR="${BIO_CKPT_DIR:-/content/drive/MyDrive/BioBrain_Checkpoints}"
  mkdir -p "$BIO_CKPT_DIR"
  echo "Google Drive detected! Saving checkpoints every 10 min to: $BIO_CKPT_DIR"
  if [ -f "$BIO_CKPT_DIR/soul_memory.txt" ] && [ ! -f "soul/memory.txt" ]; then
    mkdir -p soul
    cp "$BIO_CKPT_DIR/soul_memory.txt" soul/memory.txt
    echo "Restored soul/memory.txt from Google Drive checkpoint."
  fi
else
  export BIO_CKPT_DIR="${BIO_CKPT_DIR:-$PWD/checkpoints}"
  mkdir -p "$BIO_CKPT_DIR"
  echo "Google Drive not mounted; saving checkpoints locally to: $BIO_CKPT_DIR"
fi

unset BIO_BROCA_MODEL
bash scripts/colab_serve.sh
