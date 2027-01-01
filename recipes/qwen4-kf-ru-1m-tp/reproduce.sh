#!/usr/bin/env bash
# Reproduce the qwen4-kf-ru-1m-tp build from public files (no Docker).
# Usage: reproduce.sh <target_dir> [lora_dir|none]
# Needs: hf CLI (huggingface_hub), python with torch + safetensors (the QEngine venv),
# and a GPU host whose driver has P2P (otherwise use --links host / FLASH_COMM=host).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
T=${1:-/var/lib/ollama/weights/qwen4-kf-ru-1m-tp}
LORA=${2:-"$SCRIPT_DIR/lora"}
mkdir -p "$T"
cd "$T"
# 1. Public A-KF checkpoint (Apache-2.0 base model; credit bpx03) and DFlash2 drafter
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir model
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
# 2. Optional language fix: merge an lm_head-only PEFT LoRA into the BF16 head
if [ "$LORA" != "none" ] && [ -d "$LORA" ]; then
  python "$SCRIPT_DIR/apply_lmhead_lora.py" model "$LORA"
else
  echo "LoRA skipped (base A-KF only)"
fi
echo "Built $T/model and $T/dflash2."
echo "Start: cd <QEngine checkout>; set -a; . $SCRIPT_DIR/final.env; set +a; QE_BASE=$T $SCRIPT_DIR/start.sh <logfile>"
