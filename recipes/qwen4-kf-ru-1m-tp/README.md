# qwen4-kf-ru-1m-tp: QEngine 2.7.3 recipe for Qwen4-35B-A3B on two RTX 3090s without NVLink

Recipe name, token by token:
- `qwen4`: Qwen/Qwen4-35B-A3B (Apache-2.0)
- `kf`: QEngine A-KF checkpoint, [bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine), the best quality/speed quant of the five measured in 3090D-16..20
- `ru`: optional Russian lm_head correction (ru-fix PEFT LoRA, r=1, alpha=1, target_modules=["lm_head"], 0.5 MB), merged into `lm_head.weight` BF16 (lm_head = bf16(fp32(lm_head) + B@A)); every other tensor stays A-KF byte-for-byte. Without it the recipe is `qwen4-kf-1m-tp`
- `1m`: 4-bit KV cache, 1,048,576-token context per conversation; KV pool 2,709,504 tokens on a free card (2,322,432-2,336,768 with the RAG stand holding 1.35 GB on GPU0), 16 seats
- `tp`: plain TP2 with P2P and no D3 (`--split tp`); on PCIe 3.0 x16 D3 is 2.5x slower than TP at prefill on this rig (see 3090D-29)

Full write-up and measurements: [results/3090D-29.md](../../results/3090D-29.md), raw data in [raw/runs/3090D-29.json](../../raw/runs/3090D-29.json).

## Tested rig and stack
2x RTX 3090 24 GB (sm_86, MSI Gaming X Trio), no NVLink, PCIe 3.0 x16 each (P2P SM store 13.1 GB/s, copy engine 13.1 GB/s); Proxmox VE VM on EPYC 7282, 96 GB RAM, Ubuntu 24.04; QEngine 2.7.3 native (no Docker); driver 620.85.02 with the aikitoria `620.85.02-p2p` branch and 32 GB BAR; gpu-unlock 2.0.0 (BF16 112 TFLOP/s at 320 W); power limit 320 W (unit `gpu-power-limit.timer`, clock ceiling 1800 MHz). Checkpoint and drafter on the local NVMe ZFS mirror (`ssd-pool`: 2x SAMSUNG MZVL21T0HCLR): cold start 64-75 s, warm restart 21-25 s with `FLASH_WEIGHTS_COLD=0` + `FLASH_KV_ARCHIVE_GB=24`.

## Files
- `start.sh` - launcher (`QE_PORT`, `SEQS`, `FLASH_COMM`, ... from the environment)
- `final.env` - exact environment of the tested server: `SEQS=16 FLASH_COMM=p2p QE_DECODE_COMM=p2p QE_SAMPLING_THINKING=presence_penalty=1.5 QE_THINKING_BUDGET=low:8192,high:16384,xhigh:32768 QE_PORT=8103 FLASH_WEIGHTS_COLD=0 FLASH_KV_ARCHIVE_GB=24`
- `qwen4-qe.service` - systemd unit (127.0.0.1:8103, served name `qwen4`); `qwen4-vllm.service` disabled, `qwen4-shim.service` set After=qwen4-qe.service
- `apply_lmhead_lora.py` - merge any lm_head-only PEFT LoRA into a QEngine checkpoint (fp32 B@A added to BF16 head, one bf16 rounding, atomic replace, backup-free but non-destructive to other files)
- `reproduce.sh` - build from public HF files (no Docker)
- `lora/` - the ru-fix adapter (`adapter_config.json`, `adapter_model.safetensors`, 0.5 MB)

## Build (from public files, no Docker)
```
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir model
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
python apply_lmhead_lora.py model lora            # optional Russian fix; skip for base A-KF
```
Start: `CUDA_VISIBLE_DEVICES=0,1 ./start.sh <logfile>` with the variables from `final.env` exported (or install `qwen4-qe.service`). The launcher runs:
```
server/run.sh --port 8103 --model model --served-name qwen4 --cards 0,1 --vision 1 \
  --max-ctx 1048576 --split tp --kv-bits 4 --drafts dflash2 --links p2p
```

## Measured results (two 3090s, PCIe 3.0, 320 W default)
- 8-pack medium: 135/150 median thinking off (range 132-140), 130 median thinking on (126-138); club AutoRound dual 111 / 127-135, vLLM 0.36 ru-fix 118 / 136
- Russian judge ru_suite (qwen2.5:14b): ALL 4.94 and 4.83 (two KV4 runs, mean 4.89); vLLM 0.36 ru-fix 4.88; code 5/5/5, code auto tests 3/3 PASS
- rag20 20/20 (fact ratio 1.000); club scripts/verify-full.sh: all checks pass, vision 4/4
- 1M needle in the middle: found exactly, prompt 1,007,357 tokens, TTFT 136.5 s; warm 32k prefix 2.83 s -> 0.05 s
- nar decode 394.5 tok/s, code decode 677.4 tok/s (mean of 3 passes per cap, 5 runs each); prefill 10k/90k 10.87k/11.28k tok/s; TTFT 8k/32k/64k 0.78/3.01/5.96 s (4 runs each)
- slots 1/2/4/8/16 agg: medians 219/403/535/783/1084 tok/s (best 302/443/578/838/1186), n=5 reps each
- power: decode is not power-bound (average draw 251-254 W at 270, 320 and 370 W caps); 370 W adds <=1.5% prefill, 270 W clips bursts by -3.4% prefill / -5% slots; decoded throughput per average watt 4.55-4.67 agg16 tok/s/W (~16.4-16.8k tokens per Wh)
- club reference (their rig, NVLink, 390 W, AutoRound dual): nar 418.85 / code 611.94, prefill 16.1k/17.0k; our code is equal or faster, nar -9%, prefill -33% (no NVLink, PCIe 3.0)

## Russian fix as an option, and the same fix for another language
The ru-fix adapter changes only `lm_head.weight`; the base A-KF recipe works without it. To make the same fix for another language:
1. Base: official Qwen4-35B-A3B `lm_head.weight` (BF16); keep the rest frozen.
2. Data: 1-3k short prompts/completions in the target language plus 100-200 held-out prompts with a rubric judge.
3. Train PEFT LoRA with `target_modules=["lm_head"]`, r=1-4, alpha=r, 1-2 epochs; adapter stays under 1 MB.
4. Evaluate before/after: language rubric judge, 8-pack medium (off/on), rag20, code auto tests, foreign-token count. Accept only if language scores rise and code/8-pack do not drop.
5. Merge: `python apply_lmhead_lora.py <model dir> <adapter dir>`; rerun verify-full and the judge.
6. Keep it optional: base A-KF remains clean and works without the adapter.

## Verification
- `scripts/verify-full.sh`: all checks pass, vision 4/4.
- `scripts/soak-test.sh --continuous` (5x5 turns): PASS - VRAM growth 0 MiB, errors 0, silent-empty 0/25, TPS retention 100%, p50 decode 415 tok/s.
- Extended quality suite 3090D-30 (20 realistic tasks, EN/RU prose + modern code, thinking off/on): modern code 8/8 pass (judge 4.8-4.9), Russian prose 6/6 with thinking on, English prose 4-5/6; naturalness 4.8-5.0, misses are exact word counts; thinking-on needs max_tokens >=2500 prose / 4500 code.
- During serving the engine reads nothing from disk (read_bytes delta 0 over 40 requests); all 10,496 routed experts and the KV cache are in VRAM, host RAM holds only pinned n-gram (20.8 GB), verify-head rows (0.51 GB), prefixes and the idle archive.
