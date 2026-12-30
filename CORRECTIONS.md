# Corrections

Calculation errors we found in FitLLM: what was wrong, which answers it changed, and how it was fixed. Newest first. The log starts with engine 2.21.4 (October 2026); the [release notes](https://github.com/click6067-ship-it/fitllm-engine/releases) cover everything else. Found a wrong answer? [Report a measurement](https://github.com/click6067-ship-it/fitllm-engine/issues/new?template=measurement.yml).

## Known, not fixed yet

- **Macs with stock mlx-lm: the estimate can be too low.** On an M4 Max with 36 GB, Qwen3.8-27B at 4-bit peaked at 19.5, 22.0, 24.4 and 28.2 GiB with 4K, 8K, 32K and 64K contexts ([NVSpool benchmark table](https://github.com/jhdcho/nvspool/blob/75d1cd3dda60aefdc60598e52a27efe76912b8b0/README.md)). FitLLM counts 15.0, 15.5, 17.9 and 21.2 GiB before the macOS share. Very short prompts, and engines that cap their cache, come close to our figure or stay below it, so no single constant fixes it. Until this is modeled, read "tight" on a Mac as "probably not" for long prompts.
- **Several graphics cards still use the old percentages** (12% of the weights, 15% of the KV cache). They are probably too high there as well, but the public logs for such rigs vary too much to calibrate on yet.
- **Weights are counted at the largest public file of a tier.** Files with the same tier name differ between uploaders (Qwen3.6-27B Q4_K_M: 15.4 to 17.8 GiB), so a smaller one can fit where we say it does not.
- **The 2.0 GiB kept for Windows with a display is an estimate**, not a measurement.

## 2.25.0 — 2026-12-30

### One graphics card: runtime memory was counted too high

**What was wrong.** On top of the weights and the KV cache, the engine added 12% of the weights, 15% of the KV cache and about 31 KiB per token of context as runtime memory. None of the three came from a measurement. A GGUF file already contains everything the 12% was meant to cover, and what llama.cpp really adds is mostly one compute buffer of 0.25 to 0.5 GiB.

**What it did.** Setups that run were answered "won't fit", mostly 27B–35B models on 24 GB cards. Qwen3.8-27B with a 64K context used 19.8 GiB on an RTX 4090; FitLLM said 27.2 GiB and "won't fit". In a public set of 220 runs that finished with every layer on one card, 19 were answered "won't fit". Engine 2.21.5 had made this worse in October by raising the weights to the largest public file while the 12% stayed: its notes list Qwen3.6-27B at 32K on a 24 GB card as a new "won't fit", and that setup runs in 17.8 GiB on a card without a display.

**The fix.** For one graphics card the engine now counts what llama.cpp allocates: a compute buffer sized from the model's vocabulary and width, 1 KiB per token for the attention mask, the 512 extra cells a sliding-window cache keeps for the current batch, and the real size of 8-bit and 4-bit caches (8.5 and 4.5 bits per value).

**How it was checked.**

| RTX 4090, no display, Q4_K_M · runs by [Kingy.ai](https://kingy.ai/blog/qwen3-8-27b-vs-qwen3-6-27b-vs-gemma-4-31b/), 2026-08-16 | Measured peak | 2.24.0 | 2.25.0 |
|---|---|---|---|
| Qwen3.8-27B · 32K | 17.76 GiB | 23.95 tight | 21.12 fits |
| Qwen3.8-27B · 64K | 19.79 | 27.23 won't fit | 23.15 tight |
| Gemma 4 31B · 32K | 21.39 | 25.80 won't fit | 23.14 tight |
| Gemma 4 31B · 64K, 8-bit cache | 21.44 | 26.33 won't fit | 22.78 fits |
| Gemma 4 31B · 64K, 16-bit cache | out of memory | 29.66 won't fit | 25.67 won't fit |

- All 12 successful runs we used from that evidence bundle are in [`fixtures/measured.json`](fixtures/measured.json), with peaks recomputed from the raw samples. 2.25.0 is 1.3 to 3.4 GiB above every one of them and never below.
- The buffer formula is at or above 15 public llama.cpp logs, from Llama 3.2 1B to Gemma 3 27B, and within 0.25 GiB of each.
- Of the 220 public one-card runs, 4 are still answered "won't fit" (it was 19). All four are Qwen3.8-27B Q6_K on 24 GB cards, where the file they used is 1.8 GiB smaller than the largest one.
- The other direction: 51 runs in the same set kept experts in system RAM. None is answered "fits", before or after; 48 are "won't fit", and 3 (gpt-oss-20b on 12 GB cards with a 512-token context) moved to "tight". Data: Local LLM Advisor (localllmadvisor.com), CC BY 4.0, [stored here](test/fixtures/local-llm-advisor-runs-2026-12-30.json).
- Compared with 2.24.0 over 741,690 combinations of card, model, file type, cache type and context, 27,977 answers changed and none became stricter. Macs, several cards and DGX Spark are unchanged.
- One existing conformance vector was wrong for the same reason and changed: Llama 3.1 8B Q4_K_M at 8K on an 8 GB card with Windows, from "won't fit" to "tight".

**What the new number assumes.** llama.cpp, Ollama or LM Studio with flash attention on, the default batch size and one chat slot. llama-server and LM Studio open four slots by default, which costs sliding-window models more (about 2.3 GiB for Gemma 4 31B); those answers say so. vLLM is not covered.

### Hugging Face configs that mix layer types: some layers were counted wrong

**What was wrong.** For a pasted Hugging Face model whose config lists only sliding-window layers, the engine invented full-context layers and counted too much KV cache (2.92 instead of 0.50 GiB for one 32-layer example at 128K). Models that mix sliding-window and linear layers had their linear layers counted as cache too. Catalog models were not affected.

**The fix.** The exact layer counts from the config are used. Found and fixed by [@xmacg198620](https://github.com/xmacg198620) in [#237](https://github.com/click6067-ship-it/fitllm-engine/pull/237). Thank you.

## 2.21.5 — 2026-10-23

- **gpt-oss and DeepSeek-V4 weights were counted too high.** Their experts ship in FP4 and stay that way in the public GGUFs at every tier, but the engine multiplied the whole model by the tier's average bits. gpt-oss-120b Q8_0 was counted at 115.6 GiB; the file is 59.0 GiB.
- **Some GGUF weights were counted too low.** Where the largest public file of a tier is more than 1% above the average, the engine now counts that file. [Release notes](https://github.com/click6067-ship-it/fitllm-engine/releases/tag/v2.21.5)

## 2.21.4 — 2026-10-20

- **One DGX Spark (GB10): totals were up to 10 GiB too high**, mostly from the same 12% of the weights. Public logs show the weights load at file size. [Calculated vs. measured](README.md#gb10-dgx-spark-class-calculated-vs-measured-in-public-logs)
