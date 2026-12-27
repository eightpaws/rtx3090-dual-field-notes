# Dual RTX 3090 (2 x 24 GB, no NVLink) - measured results

Field notes from a pair of **RTX 3090 24 GB** cards in one Proxmox VE VM, serving local LLMs in December 2026.
The cards sit on PCIe x16 + x16 with no NVLink and peer-to-peer refused, so tensor-parallel collectives are
staged through pinned host memory. Every number was measured on this pair, not copied from a project README.
Negative results are published on purpose: the broken Russian of one fast model is as useful to know as the
speed of the others.

Closed experiments: **12** - 3 positive, 7 mixed, 1 negative, 1 with no measurable verdict.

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
| [3090D-11](results/3090D-11.md) | Muse Glimmer 1.5 30B on two 3090s with llama.cpp: 233-249 code / 70 prose tok/s, 8 x 262K slots, Q4_K_XL beats Q5_K_M and np8 clears the queue np4 builds | **Mixed.** Speed is hardware bound: UD-Q4_K_XL wins over UD-Q5_K_M (equal medium pack 144/150 at 576 vs 692 s, code 233 vs 183 tok/s, 1.4 GiB less VRAM); np8 removes the queue np4 builds at 8 streams (TTFT 4.49 vs 6.68 s code, 2.66 vs 15.6 s prose). |
| [3090D-12](results/3090D-12.md) | gpu-unlock 2.0.0 on two passed-through RTX 3090s: BF16 GEMM 67 -> 105 TFLOP/s at 290 W and 124 at 370 W, warm HiDream frame 33.1 -> 24.1 s, quantized vLLM up to +11% | positive |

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
  24 GB (GGUF throughput, SDXL, host-device bandwidth, OCR, product descriptions), 48 closed experiments.
- [v100-field-notes](https://github.com/eightpaws/v100-field-notes) - the same method on a Tesla V100 16 GB.
- [rtx4060-field-notes](https://github.com/eightpaws/rtx4060-field-notes) - the same method on an RTX 4060 Ti 16 GB
  running a shop RAG assistant.

Corrections are welcome: open an issue with the number you disagree with and the setup you measured it on.
