#!/usr/bin/env bash
# Qwen4 QEngine launcher. usage: start.sh <logfile> [extra args...]
# Environment (see final.env): QE_PORT, SEQS, FLASH_COMM, QE_DECODE_COMM,
# QE_SAMPLING_THINKING, QE_THINKING_BUDGET, FLASH_WEIGHTS_COLD, FLASH_KV_ARCHIVE_GB,
# QE_PREFILL_FLAGS (long-prompt prefill profile, default below).
# Paths: QE_DIR (QEngine checkout), QE_BASE (dir with model/ and dflash2/), QE_PYTHON.
LOG=${1:?usage: start.sh <logfile> [extra args...]}
shift
BASE=${QE_BASE:-/var/lib/ollama/weights/qwen4-final}
QE_DIR=${QE_DIR:-/home/hermes/QEngine}
cd "$QE_DIR" || exit 1
mkdir -p "$(dirname "$LOG")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHON=${QE_PYTHON:-$QE_DIR/.venv/bin/python}
export FLASH_MAX_SEQS=${SEQS:-16}
export QE_SAMPLING_THINKING=${QE_SAMPLING_THINKING:-presence_penalty=1.5}
export QE_THINKING_BUDGET=${QE_THINKING_BUDGET:-low:8192,high:16384,xhigh:32768}
export FLASH_COMM=${FLASH_COMM:-p2p} QE_COMM=${FLASH_COMM:-p2p}
export QE_DECODE_COMM=${QE_DECODE_COMM:-p2p}
export QE_RUNSH_DEVICES=qe
PREFILL_FLAGS=${QE_PREFILL_FLAGS:---prefill-chunk 4096 --prefill-chunk-idle 8192 --burst-wait 20 --long-share 0.5}
exec ./server/run.sh --port "${QE_PORT:-8103}" --model "$BASE/model" --served-name qwen4 --cards 0,1 --vision 1 --max-ctx 1048576 --split tp --kv-bits 4 --drafts "$BASE/dflash2" --links p2p $PREFILL_FLAGS "$@" >> "$LOG" 2>&1
