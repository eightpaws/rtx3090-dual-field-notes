#!/usr/bin/env bash
# Qwen4 final QE launcher. usage: qe_start_final.sh <log> [extra args...]
LOG=$1; shift
BASE=/var/lib/ollama/weights/qwen4-final
cd /home/hermes/QEngine || exit 1
export CUDA_VISIBLE_DEVICES=0,1
export PYTHON=/home/hermes/QEngine/.venv/bin/python
export FLASH_MAX_SEQS=${SEQS:-16}
export QE_SAMPLING_THINKING=${QE_SAMPLING_THINKING:-presence_penalty=1.5}
export QE_THINKING_BUDGET=${QE_THINKING_BUDGET:-low:8192,high:16384,xhigh:32768}
export FLASH_COMM=${FLASH_COMM:-p2p} QE_COMM=${FLASH_COMM:-p2p}
export QE_DECODE_COMM=${QE_DECODE_COMM:-p2p}
export QE_RUNSH_DEVICES=qe
exec ./server/run.sh --port ${QE_PORT:-8103} --model $BASE/model --served-name qwen4 --cards 0,1 --vision 1 --max-ctx 1048576 --split tp --kv-bits 4 --drafts $BASE/dflash2 --links p2p "$@" >> "$LOG" 2>&1
