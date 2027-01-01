# Dual RTX 3090 (2 x 24 GB, no NVLink) - measured results

Field notes from a pair of **RTX 3090 24 GB** cards in one Proxmox VE VM, serving local LLMs in December 2026.
The cards sit on PCIe x16 + x16 with no NVLink and peer-to-peer refused, so tensor-parallel collectives are
staged through pinned host memory. Every number was measured on this pair, not copied from a project README.
Negative results are published on purpose: the broken Russian of one fast model is as useful to know as the
speed of the others.

Closed experiments: **22** - 3 positive, 17 mixed, 1 negative, 1 with no measurable verdict.

## Test rig

| Component | Value |
|---|---|
| GPUs | 2 x RTX 3090 24 GB (MSI Gaming X Trio), compute capability 8.6 (GA102), no NVLink |
| Link | PCIe x16 + x16, peer-to-peer refused, all-reduce over pinned host memory, host-to-card 13.1 GB/s |
| Host | Proxmox VE VM 200 (ai-gpu), EPYC 7282 4-channel host, 104.1 GiB RAM visible, Ubuntu 24.04 |
| Driver | 620.73.04 (CUDA 13.2) for the two-3090 llama.cpp card; 595.112.07 for cards 01-10 |
| Engines | vLLM `vllm/vllm-openai:v0.34.0` (0.35.0 in a venv for qwen3.8-27b ultrafast); QEngine `ghcr.io/bpx03/qengine:2.6.2-vision`; Strata 0.2.38; ComfyUI 0.47.0 |
| Weights | `/srv/media/models-dl/club3090` on a ZFS raidz2 pool mounted over NFS (HDD) |

## Cards

| Idea | What | Result |
|---|---|---|
| [3090D-01](results/3090D-01.md) | Two RTX 3090s without NVLink: rig, engines and the method behind these cards | **Unstated.** The rig is a plain two-card PCIe pair with a host-staged all-reduce, and every number in this repository is traceable to one command, one harness and one raw file. |
| [3090D-02](results/3090D-02.md) | Decode speed of 12 lanes on two 3090s: within 16 % of club rows measured with P2P, faster on two MTP lanes | **Mixed.** The missing peer link costs single-digit to mid-teen percentages on MoE lanes with host-staged collectives, which is the tax a dual-3090 pair without NVLink pays, not a blocker; lanes whose club rows were run on a slower engine configuration can still beat the reference. |
| [3090D-03](results/3090D-03.md) | Blind judge on Russian text: Agents-A1 leads at 8.92, Qwen4 last at 6.67 with broken words | **Positive.** For Russian text on the pair, Agents-A1 (thinking off) and Qwen3.8-27B ultrafast (thinking on) are the two candidates within noise of each other and within about 0.4 of the cloud judge; Qwen4-35B-A3B is unusable for Russian regardless of quant or thinking. |
| [3090D-04](results/3090D-04.md) | Blind judge on code: Qwen4 takes 9.67, Qwen3.8-27B 8.50, and the judge catches every adjacent-interval miss | **Mixed.** For code with thinking on, Qwen4-35B-A3B is the strongest local build on the pair, but its Russian is broken (3090D-03/05); Qwen3.8-27B ultrafast is the balanced choice, and the judge's score of the same outputs can move by about 1 point between batches. |
| [3090D-05](results/3090D-05.md) | Qwen4-35B-A3B corrupts Russian in two different 4-bit builds: Chinese and Latin fragments inside words | **Negative.** Qwen4-35B-A3B on the pair is a fast code lane (code judge 9.5-9.7) but its Russian output is not publishable in either quant: the token corruption is a property of the model/serving stack, not of the INT4-DenseINT8 build. |
| [3090D-06](results/3090D-06.md) | Six Russian writing and coding tasks on the pair: zero foreign tokens for most builds, 4 for Qwen4, and a thinking budget that can empty the answer | **Mixed.** All local builds except Qwen4 can write clean Russian on the six-task suite; thinking on buys correctness on the strict code1 case but multiplies wall time by 4-10x and needs a large token budget, and for Agents-A1 a 6x budget empties the answer. |
| [3090D-07](results/3090D-07.md) | Quality packs with thinking on: Qwen3.8-27B ultrafast 142/150 and bugfind 15/15; Agents-A1 144/150 medium but 120/150 bugfind | **Mixed.** On the club quality packs with thinking on, Qwen3.8-27B ultrafast is the only lane that passes bugfind-15 cleanly (15/15) and keeps medium at 72/75; Agents-A1 wins medium (144) but fails bugfind 3 times out of 15 and takes 27 minutes to run medium; Qwen4 stays at 69/75 medium in both quants. |
| [3090D-08](results/3090D-08.md) | Agents-A1 on two 3090s: no MTP head, 147 tok/s, and thinking-on needs 8-11k tokens per answer | **Mixed.** Agents-A1 is a fast, compact Russian/agentic MoE on two 3090s only when thinking is off; with thinking on it is the slowest lane in this log (27 min for medium) and needs 8-11k tokens per long answer, and it has no speculative decoding to offset that. |
| [3090D-09](results/3090D-09.md) | Studio lanes on the pair: Krea 2 20 s a frame, Wan2.2 165 s per 5 s clip, Kokoro 3.6x realtime | **Positive.** The studio lanes are usable on the pair for photo (20 s per frame) and short video (165 s per 5 s clip), and TTS is effectively free on CPU but has no Russian voice; the second big video lane (Sulphur-2) remains unmeasured. |
| [3090D-10](results/3090D-10.md) | Muse Glimmer 1.5 30B on one 3090 (Strata): 49/90 tok/s, best Russian 9.00 and code 9.50, and a default thinking mode that empties short answers | **Mixed.** Muse Glimmer 1.5 30B is the best Russian-and-code quality measured on this pair so far (9.00 / 9.50) at a cost of 2-4x lower decode rate than the vLLM lanes (49/90 vs 112/202 tok/s), and its default reasoning level wastes the token budget on short answers; low-effort Russian quality and a second replica on GPU1 are the obvious next measurements. |
| [3090D-11](results/3090D-11.md) | Muse Glimmer 1.5 30B on two 3090s with llama.cpp: 233-249 code / 70 prose tok/s, 8 x 262K slots, Q4_K_XL beats Q5_K_M and np8 clears the queue np4 builds | **Mixed.** For the pair, Q4_K_XL on llama.cpp with np8, a 1M pool (262144 per slot) and KV q4_1 + SWA f16 is the best measured Glimmer setup: speed is hardware bound (dense 30B, no NVLink, draft acceptance 42 - 62 %), the quality packs are high on text and weaker on multi-step agent tasks. Glimmer always thinks: callers must pass reasoning_effort low for short answers or they pay 4x tokens and get empty content when the budget is small. |
| [3090D-12](results/3090D-12.md) | gpu-unlock 2.0.0 on two passed-through RTX 3090s: BF16 GEMM 67 -> 105 TFLOP/s at 290 W and 124 at 370 W, warm HiDream frame 33.1 -> 24.1 s, quantized vLLM up to +11% | **Positive.** Inside a KVM VFIO VM gpu-unlock 2.0.0 unlocks both RTX 3090s on a warm boot and on a cold power-on with the param; across 250-370 W it raises BF16 GEMM by 36-68% (67.2 -> 104.9 TFLOP/s at 290 W, 73.8 -> 124.2 at 370 W), the fp16 reranker by 35-54% and a warm HiDream-O1 frame from 33.1 s to 24.1 s at 290 W and 21.1 s at 330+ W, while quantized vLLM Qwen4 W4A16 stays at 103-107 tok/s decode with only TTFT (-12%) and batch-8 throughput (+10%) improving. |
| [3090D-13](results/3090D-13.md) | Qwen4-35B-A3B W4A16 TP=2 on vLLM 0.35.0: 169.7 / 276.0 / 466.8 agg tok/s at 1 / 4 / 8 slots, 340.8 s load | **Mixed.** vLLM 0.35.0 with MTP-2 is a working TP=2 baseline for Qwen4-35B-A3B on the pair (170 / 276 / 467 agg tok/s at 1 / 4 / 8 slots), but its 340.8 s load, 32k context ceiling and 390k-token KV pool make it the reference to beat rather than the configuration to deploy. |
| [3090D-14](results/3090D-14.md) | Qwen4-35B-A3B W4A16 TP=2 on vLLM 0.36.0: 180.2 / 394.5 / 578.3 agg tok/s, TTFT 0.10 / 0.382 / 0.40 s, 470k context | **Mixed.** vLLM 0.36.0 serves Qwen4-35B-A3B on the pair at 180 / 395 / 578 agg tok/s and cuts median TTFT to 0.10 / 0.38 / 0.40 s, but the measured gain over 0.35.0 belongs to the 0.36.0 stack as configured here (470k context, 0.93 memory fraction, LoRA loaded, temperature 0.0), not to the version alone, and at a single slot it is inside the spread between two repetitions. |
| [3090D-15](results/3090D-15.md) | Qwen4-35B-A3B TP=2 with NVFP4 KV cache on vLLM 0.36.0: 185.0 / 421.9 / 627.1 agg tok/s, 2.84x KV pool | **Mixed.** NVFP4 KV cache on vLLM 0.36.0 is worth it for the memory, not for the speed: it multiplies the KV pool by 2.84 (1.77M tokens at the same budget) while decode stays within run-to-run noise of BF16 KV (+3 to +8 %, own repetitions span 7 %) and TTFT is consistently lower; whether the quantized KV changes answer quality was not measured. |
| [3090D-16](results/3090D-16.md) | Qwen4-35B-A3B A-INT6 on QEngine 2.7.3 (two 3090s): 184/418/629/792 agg tok/s, 8-pack 122/150, best upstream KLD 0.041 but 3-9 % slower than A-KF | **Mixed.** A-INT6 is the accuracy-first checkpoint by upstream KLD (0.041) but on this pair it is 3-9 % slower than A-KF at equal quality proxies and with a 44 % smaller KV pool, so it is the pick only when the weight-level KLD matters more than speed. |
| [3090D-17](results/3090D-17.md) | Qwen4-35B-A3B A-KF on QEngine 2.7.3 (two 3090s): 203/460/670/814 agg tok/s, TTFT 1.06/3.90/7.81 s, 8-pack 122/150, best of five checkpoints | **Mixed.** A-KF is the checkpoint to deploy on two 3090s with QEngine 2.7.3: top TTFT (1.06 / 3.90 / 7.81 s), 814 agg tok/s at 16 slots, 8-pack 122/150, rag20 1.000, judge 4.61, and no other checkpoint beats it on more than one axis. |
| [3090D-18](results/3090D-18.md) | Qwen4-35B-A3B AutoRound W4A16 on QEngine 2.7.3 (two 3090s): 201/464/653/840 agg tok/s, 8-pack 114/150, rag20 0.967 | **Mixed.** AutoRound W4A16 is a speed peer of A-KF (201 / 464 / 653 / 840 agg tok/s) but loses on quality proxies (8-pack 114 against 122, rag20 0.967 against 1.000), so it is not the checkpoint to pick over A-KF. |
| [3090D-19](results/3090D-19.md) | Qwen4-35B-A3B A (INT4-DenseINT8) on QEngine 2.7.3 (two 3090s): 187/425/625/782 agg tok/s, 8-pack 114/150, best vision 8/12 photos | **Mixed.** The original A checkpoint is superseded by A-KF: equal or better on every measured axis except vision photos (8/12 against 6/12), where it leads among five weak results; it is the slowest at slots and TTFT and 8-pack stays at 114/150. |
| [3090D-20](results/3090D-20.md) | Qwen4-35B-A3B B (INT4-DenseINT4) on QEngine 2.7.3 (two 3090s): fastest c=1 (342/542 nar/code) and 693 at 8 slots, but 8-pack 112/150 | **Mixed.** B buys at most +6 to +9 % single-stream decode and a slightly bigger KV pool with the lowest quality proxies of the five (8-pack 112/150, Russian judge 3.33, 16 slots worse than A-KF), so it is not worth it for a quality-first deployment. |
| [3090D-21](results/3090D-21.md) | Qwen4-35B-A3B on vLLM 0.36.0 with merged Russian LoRA, NVFP4 KV and a 16384-token batch: 177/432/643/895 agg tok/s, TTFT 1.33/5.39/11.03 s, Russian judge 5.00, 8-pack 68/75 thinking on | **Mixed.** On two 3090s vLLM 0.36.0 gets both speed and Russian prose from one config once the ru-fix LoRA is merged into lm_head instead of run as a runtime adapter (runtime LoRA cost 20-22 % at c=1) and max-num-batched-tokens is raised to 16384: Russian judge 5.00 with 0 formal defects, code 5.00 (8/9 unit tests, one FAIL is the ambiguous intervals wording), 8-pack 68/75 thinking on, 176.7/431.5/642.5/894.6 agg tok/s at 1/4/8/16 slots; it still trails QEngine A-KF by 4-13 % at 1-8 slots and by 26-41 % on TTFT 8k/32k/64k. |
| [3090D-22](results/3090D-22.md) | Qwen4-35B-A3B on vLLM 0.36.0 over pipeline parallel (PP=2, no P2P) on two 3090s: 167/363/735/1180 agg tok/s at 1/4/8/16 slots, TTFT 0.90/2.65/4.63 s, prefill 9630/14871 tok/s; club bench decode 193/235; HumanEval+ 29-30/30, LiveCodeBench v6 14-17/30 | **Mixed.** On two RTX 3090s without P2P, pipeline-parallel vLLM 0.36.0 (PP=2, MTP n=2, NVFP4 KV, merged ru-fix lm_head, BATCH=16384) removes the per-layer host all-reduce of TP=2: prefill 9630/14871 tok/s against 5677/5426 (TTFT 64k 4.63 s against 11.03 s), 8/16 slots 735/1180 against 643/895, at the cost of single-stream decode 193.3/234.5 against 204.0/255.6 (club bench.sh) and 4 slots 362.5 against 431.5; KV pool 1,065,587 tokens (2.27x at 470k). In the club's own bench.sh our vLLM 193-204/235-256 sits at or above the club's vLLM dual-3090 row (191.46/212.99, NVLink NV4, custom AR on, MTP n=1, 290 W); the club's QEngine 418.85/611.94 (docs/engines/QENGINE.md, dual D3 + DFlash2) is a different engine with DFlash2 (accept 2.5-5.1) and D3, not reachable here (P2P refused in the VM). Code packs (club scenarios, club verifier, no Docker): HumanEval+ 29/30 off and 30/30 on, LiveCodeBench v6 14/30 off and 17/30 on. |

## Method in one paragraph

Speed comes from the club-3090 `scripts/bench.sh` harness (1000-token narrative and 800-token code decode, n=5,
prefill probe at 10K and 90K). Russian writing comes from `ru_suite.py`: six fixed tasks - short text (120-160
words), seven exact bullets, article (450-600 words), merge_intervals, LRUCache O(1), find_peak bugfix - at temp
0.6 / top_p 0.9 / presence_penalty 0. Quality comes from the club `quality-test.sh` packs: `--medium` (5 packs
x 15 deterministic scenarios) and `--pack bugfind-15` (15 real bug-repair tasks in a Docker sandbox), pass@k k=3
with thinking on. Judging of Russian text and code is done blind by a cloud model (deepseek-v4.1-flash-1214 via
routerai, temp 0, randomized labels, the judge's own answer included anonymously); its batch-to-batch spread on
the same model is +-0.5 to +-1.0, so only scores inside one batch are compared.

Every card states the engine, the command and what the numbers cannot support, and ships its raw JSON in
`raw/runs/`. Run `python tools/check_index.py` to confirm that cards, index, README and raw files agree.

## Related

- [rtx3090-field-notes](https://github.com/eightpaws/rtx3090-field-notes) - the same method on a single RTX 3090
  24 GB (GGUF throughput, SDXL, host-device bandwidth, OCR, product descriptions), 50 closed experiments.
- [v100-field-notes](https://github.com/eightpaws/v100-field-notes) - the same method on a Tesla V100 16 GB.
- [rtx4060-field-notes](https://github.com/eightpaws/rtx4060-field-notes) - the same method on an RTX 4060 Ti 16 GB
  running a shop RAG assistant.

Corrections are welcome: open an issue with the number you disagree with and the setup you measured it on.
