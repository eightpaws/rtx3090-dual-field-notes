#!/usr/bin/env bash
# Reproduce the qwen4-kf-ru-1m-tp build from public files (no Docker).
# Usage: reproduce.sh <target_dir> [ru|lora_dir]
# Needs: hf CLI (huggingface_hub), QEngine 2.7.3 source at /home/hermes/QEngine,
# and a GPU host whose driver has P2P (or set FLASH_COMM=host / --links host).
set -euo pipefail
T=${1:-/var/lib/ollama/weights/qwen4-kf-ru-1m-tp}
LORA=${2:-ru}
mkdir -p "$T"
cd "$T"
# 1. Public A-KF checkpoint (Apache-2.0 base model; credit bpx03) and DFlash2 drafter
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir model
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
# 2. Optional language fix: merge an lm_head-only PEFT LoRA into the BF16 head
if [ "$LORA" != "none" ] && [ -d "$LORA" ]; then
  python apply_lmhead_lora.py model "$LORA"
fi
echo "Built $T/model. Start: bin/start.sh <log> with bin/final.env exported."
