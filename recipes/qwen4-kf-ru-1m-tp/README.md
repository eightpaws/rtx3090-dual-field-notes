# qwen4-kf-ru-1m-tp: QEngine 2.7.3 recipe for Qwen4-35B-A3B on two RTX 3090s without NVLink

Questions, flag fixes and rig reports: open a [Discussion](https://github.com/eightpaws/rtx3090-dual-field-notes/discussions) or an [issue](https://github.com/eightpaws/rtx3090-dual-field-notes/issues) in this repo, and quote the card number (3090D-29 / 3090D-30) or the recipe file you mean.

Recipe name, token by token:
- `qwen4`: Qwen/Qwen4-35B-A3B (Apache-2.0)
- `kf`: QEngine A-KF checkpoint, [bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine), the best quality/speed quant of the five measured in cards 3090D-16..20
- `ru`: optional Russian lm_head correction (ru-fix PEFT LoRA, r=1, alpha=1, target_modules=["lm_head"], 0.5 MB), merged into `lm_head.weight` BF16 (lm_head = bf16(fp32(lm_head) + B@A)); every other tensor stays A-KF byte-for-byte. Without it the recipe is `qwen4-kf-1m-tp`
- `1m`: 4-bit KV cache, 1,048,576-token context per conversation; KV pool 2,709,504 tokens on a free card (2,322,432-2,336,768 with the RAG stand holding 1.35 GB on GPU0), 16 seats
- `tp`: plain TP2 with P2P and no D3 (`--split tp`); on this PCIe 3.0 x16 pair D3 prefill is 7.2k tok/s against 11.3k for TP (TTFT at 8k: 2.01 s vs 0.80 s, 2.5x), see 3090D-29

Full write-up, raw data and extended quality suite: [results/3090D-29.md](../../results/3090D-29.md), [raw/runs/3090D-29.json](../../raw/runs/3090D-29.json), [results/3090D-30.md](../../results/3090D-30.md).

## Tested rig and stack
2x RTX 3090 24 GB (sm_86, MSI Gaming X Trio), no NVLink, PCIe 3.0 x16 each (P2P SM store 13.1 GB/s, copy engine 13.1 GB/s); Proxmox VE VM on EPYC 7282, 96 GB RAM, Ubuntu 24.04; QEngine 2.7.3 native (no Docker; tag `v2.7.3`, commit `f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd`); driver 620.85.02 with the aikitoria `620.85.02-p2p` branch and 32 GB BAR; gpu-unlock 2.0.0 active in all runs (BF16 112 TFLOP/s at 320 W; on this pair card 3090D-12 measured BF16 GEMM 67 -> 106 TFLOP/s at 290 W, Qwen4 W4A16 vLLM TTFT-8k -12 %, single-stream decode +1 %, batch-8 +11 %). Without the unlock the recipe still works: prefill and batched throughput drop, single-stream decode and quality stay the same. No locked/unlocked A/B of QEngine 2.7.3 itself was measured; power limit 320 W (systemd `gpu-power-limit.timer`, clock ceiling 1800 MHz). Checkpoint and drafter on the local NVMe ZFS mirror (`ssd-pool`, 2x SAMSUNG MZVL21T0HCLR): cold start 64-75 s (weights are read at 1.3-1.7 GB/s; the 36-40 s state+expert-groups phase is engine-bound - `FLASH_LOAD_THREADS` 8 and 24 gave the same 71 s), warm restart 21-25 s with `FLASH_WEIGHTS_COLD=0` + `FLASH_KV_ARCHIVE_GB=24`.

Note on paths: `/home/hermes/QEngine`, `/var/lib/ollama/weights/qwen4-final` and the log paths below are the tested host's layout. Any directory works: put the checkout of QEngine where you like and set `QE_BASE` (or edit `BASE=` in `start.sh`) to the directory holding `model/` and `dflash2/`.

## Files
- `start.sh` - launcher; reads the environment, `BASE=${QE_BASE:-/var/lib/ollama/weights/qwen4-final}`, creates the log directory, then `server/run.sh` with the tested flags and the long-prompt prefill profile by default (`QE_PREFILL_FLAGS` overrides)
- `final.env` - exact environment of the tested server: `SEQS=16 FLASH_COMM=p2p QE_DECODE_COMM=p2p QE_SAMPLING_THINKING=presence_penalty=1.5 QE_THINKING_BUDGET=low:8192,high:16384,xhigh:32768 QE_PORT=8103 FLASH_WEIGHTS_COLD=0 FLASH_KV_ARCHIVE_GB=24` (a systemd EnvironmentFile or `set -a; . ./final.env`)
- `qwen4-qe.service` - systemd unit (127.0.0.1:8103, served name `qwen4`); on the tested host `qwen4-vllm.service` is disabled and `qwen4-shim.service` is set `After=qwen4-qe.service`
- `apply_lmhead_lora.py` - merges any lm_head-only PEFT LoRA into a QEngine checkpoint (delta = (alpha/r) B@A in fp32 added to the BF16 head, one bf16 rounding, atomic replace, other tensors untouched); needs torch and safetensors (present in the QEngine venv)
- `reproduce.sh` - downloads the public checkpoint and drafter and optionally merges the LoRA
- `lora/` - the ru-fix adapter (`adapter_config.json`, `adapter_model.safetensors`, 0.5 MB); `base_model_name_or_path` inside is the training host's path and is ignored by the merge script

## 1. Get QEngine 2.7.3 (Linux, no Docker)
```
git clone https://github.com/bpx03/QEngine
cd QEngine
git checkout v2.7.3              # commit f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd
./build.sh qwen4 --for 3000      # CUDA 13.x, g++ 13-15, CMake 3.24+, Ninja; see docs/build.md
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt huggingface_hub
```
(`hf` CLI comes with `huggingface_hub`; torch and safetensors are used by the merge script.)

## 2. Build the checkpoint and drafter (from public files)
```
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir model
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
python apply_lmhead_lora.py model lora     # optional Russian fix; skip for base A-KF
```
Or `bash reproduce.sh <target_dir> lora` (it resolves its own directory, runs from the package and prints the start hint). Nothing is converted at start: the checkpoint is loaded as is.

## 3. Serve
```
cd QEngine
set -a; . <package>/final.env; set +a
QE_BASE=<target_dir> <package>/start.sh <logfile> [extra args]
```
The launcher runs `server/run.sh --port 8103 --model $BASE/model --served-name qwen4 --cards 0,1 --vision 1 --max-ctx 1048576 --split tp --kv-bits 4 --drafts $BASE/dflash2 --links p2p --prefill-chunk 4096 --prefill-chunk-idle 8192 --burst-wait 20 --long-share 0.5` (the last four flags are `QE_PREFILL_FLAGS`; set it to override).
With systemd: copy the unit to `/etc/systemd/system/`, point `EnvironmentFile=` and `ExecStart=` at your paths, then `systemctl daemon-reload && systemctl enable --now qwen4-qe.service`. Check: `curl 127.0.0.1:8103/v1/models` shows `max_model_len` 1048576 and `kv_pool_tokens` (about 2.7M on a free card); one chat completion returns text.

## Measured results (two 3090s, PCIe 3.0, 320 W default)
- 8-pack medium: 135 of 150 median thinking off (range 132-140), 130 median thinking on (126-138); club AutoRound dual 111 / 127-135, vLLM 0.36 ru-fix 118 / 136
- Russian judge ru_suite (qwen2.5:14b): ALL 4.94 and 4.83 (two KV4 runs, mean 4.89); vLLM 0.36 ru-fix 4.88; code 5/5/5, code auto tests 3/3 PASS
- rag20 20/20 (fact ratio 1.000); club scripts/verify-full.sh: all checks pass, vision 4/4
- 1M needle in the middle: found exactly, prompt 1,007,357 tokens, TTFT 136.5 s; warm 32k prefix 2.83 s -> 0.05 s
- nar decode 394.5 tok/s, code decode 677.4 tok/s (mean of 3 passes per cap, 5 runs each); prefill 10k/90k 10.87k/11.28k tok/s; TTFT 8k/32k/64k 0.78/3.01/5.96 s (4 runs each)
- long-prompt prefill profile (`--prefill-chunk 4096 --prefill-chunk-idle 8192 --burst-wait 20 --long-share 0.5`), 4 concurrent ~8.3K-token prompts x 64 output tokens: wall mean 3.87 s vs 4.95 s baseline (-19.5% vs passes 2-5; -20.9% vs control after restore), TTFT p50 2.64 s vs 3.47 s (-22.1%/-23.0%), max TTFT 3.61 s vs 4.70 s; single 32K prompt unchanged (3.03 s vs 3.01 s). 5 baseline passes / 4 flagged passes, 3 rounds each; baseline and flagged runs were separate service restarts with a baseline control run after restoring the stock unit
- slots 1/2/4/8/16 agg: medians 219/403/535/783/1084 tok/s (best 302/443/578/838/1186), n=5 reps each
- power: decode is not power-bound (average draw 251-254 W at 270, 320 and 370 W caps; step time 6.7-8.9 ms at every cap); 370 W adds <=1.3% prefill, 270 W clips bursts by -2.1/-3.0% prefill (10k/90k) and -3.9% slots-16 best; aggregate throughput per average watt is flat (best-of-5 agg16 / whole-run avg draw: 4.65 / 4.55 / 4.67 at 370 / 270 / 320 W)
- club reference (their rig, NVLink, 390 W, AutoRound dual, QEngine 1.7.3/2.1.0, FP8 KV, canonical presence_penalty 0.0): nar 418.85 / code 611.94, prefill 16.1k/17.0k; our code is +10.7%, nar -5.8%, prefill -32.5/-33.5% (PCIe 3.0, no NVLink; narrative also differs by checkpoint/engine/sampler, not by the 390 W cap)
- KV4 vs KV8: 4-bit is slightly lower within run spread (8-pack 132-136 vs 135-140; judge 4.72 n=1 vs 4.89 n=2; engine docs KL 0.072 -> 0.074, MTP acceptance about -3%); the 4-bit pool is 2,709,504 vs 1,570,816 tokens; the 1M needle was found with 4-bit, engine notes put 4-bit reach at ~83% of the 1M window vs ~91% FP8
- archive: the measured run used the 47.7 GB default budget; the package default is 24 GB (warm restart, MemAvailable 34-51 GB). Under a 32-request mixed load the 24 GB archive filled and evicted 249 idle conversations (47.7 GB also overflowed at 47.5 GB in an earlier boot); evicted conversations are recomputed on return - capacity, not correctness

## Russian fix as an option, and the same fix for another language
The ru-fix adapter changes only `lm_head.weight`; the base A-KF recipe works without it. To make the same fix for another language:
1. Base: official Qwen4-35B-A3B `lm_head.weight` (BF16); keep the rest frozen.
2. Data: 1-3k short prompts/completions in the target language plus 100-200 held-out prompts with a rubric judge.
3. Train PEFT LoRA with `target_modules=["lm_head"]`, r=1-4, alpha=r, 1-2 epochs; the adapter stays under 1 MB.
4. Evaluate before/after: language rubric judge, 8-pack medium (off/on), rag20, code auto tests, foreign-token count. Accept only if language scores rise and code/8-pack do not drop.
5. Merge: `python apply_lmhead_lora.py <model dir> <adapter dir>`; rerun verify-full and the judge.
6. Keep it optional: base A-KF remains clean and works without the adapter.

## Verification
- `scripts/verify-full.sh` (club-3090): all checks pass, vision 4/4.
- `scripts/soak-test.sh --continuous` (5x5 turns, CONTAINER=none): PASS - max VRAM growth 0 MiB, errors 0, silent-empty 0/25, TPS retention 100%, p50 decode 415 tok/s.
- Extended quality suite 3090D-30 (20 realistic tasks, EN/RU prose + modern code, thinking off/on): modern code 8/8 pass (judge 4.8-4.9), Russian prose 6/6 with thinking on, English prose 4-5/6; naturalness 4.8-5.0, misses are exact word counts; thinking-on needs max_tokens >=2500 prose / >=4500 code.
- During serving the engine reads nothing from disk (read_bytes delta 0 over 40 requests); all 10,496 routed experts and the KV cache are in VRAM, host RAM holds only pinned n-gram (20.8 GB), verify-head rows (0.51 GB), prefixes and the idle archive.
- Tested and rejected: `--mtp-k 3` (nar 373.1/378.8 vs baseline 385-405), `--split auto`/D3, margins/graph 64, `FLASH_DFLASH_ADAPT=0`, `FLASH_DFLASH_COSTS` scaled, prefill chunk >2048 alone (the combined long-prompt profile above is accepted), `FLASH_COMM=ce`, `FLASH_LOAD_THREADS=24`, 32 seats + `FLASH_BATCH_ROWS=32` (only helps 20-32 streams, VRAM free 225 MiB in mixed load), 370/270 W caps (no decode change). `FLASH_HEAD4R=16` and the 1M lookup corpus are already defaults (exact BF16 head rescore of top 16); 32 / 4M not measured, expected <1% and repeats only.
- Harnesses: club-3090 scripts (github.com/noonghunna/club-3090: `scripts/bench.sh`, `verify-full.sh`, `soak-test.sh`, `ru_suite.py`) plus small local harnesses for rag20, 1M needle, slot ladder and the 20-task extended suite; raw numbers in `raw/runs/3090D-29.json`, `raw/runs/3090D-30.json` and the sources listed there.

Club-3090 issue with the numbers and soak verdict: https://github.com/noonghunna/club-3090/issues/2481
