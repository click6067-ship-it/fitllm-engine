# Twelve measured setups, five other calculators and ours

On 2026-12-31 we asked five other memory calculators and FitLLM the same twelve questions: how much memory does this setup need on a graphics card? The answers were known, because [Kingy.ai](https://kingy.ai/blog/qwen3-8-27b-vs-qwen3-6-27b-vs-gemma-4-31b/) had measured all twelve on one RTX 4090 in August. This folder holds the questions, every raw answer, and the script that makes the tables below.

**Read this before the tables.** The twelve readings are the ones that showed us our own mistakes. FitLLM 2.24.0 was 3.4 to 7.4 GiB above them and 2.25.0 was 1.3 to 3.4; 2.26.0 was corrected with them in front of us. The other calculators had no such chance. Our two rows show that the correction worked, not that we are better. And twelve readings from one card, one tester and one runtime are too few to rank anybody: [our own rule](../README.md#claim-gate-and-kill-conditions) asks for thirty readings, three runtimes and six model families first.

| Calculator | Given | Average distance | Lowest | Highest | Answers below the reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| gguf-parser v0.32.1 | the file | 0.25 GiB | −0.20 | +1.48 | 7 of 12 |
| oobabooga's Space cad3b82 | the file | 5.13 GiB | +1.61 | +12.65 | 0 of 12 |
| FitLLM, with the link of the file 2.26.0 | the file | 0.63 GiB | +0.15 | +0.88 | 0 of 12 |
| canirun.ai 41edda6 | the model's name | 1.55 GiB | −1.83 | −1.24 | 11 of 11 |
| llmfit v1.1.28 | the model's name | 6.13 GiB | −0.28 | +27.83 | 8 of 12 |
| whichllm 0.6.12 | the model's name | 1.56 GiB | +0.89 | +1.85 | 0 of 11 |
| FitLLM, with the model's name 2.26.0 | the model's name | 0.45 GiB | +0.15 | +0.57 | 0 of 12 |

Average distance = the average of |answer − reading|. Lowest and highest = the answers furthest below and above the reading, in GiB. Two groups, because they are two different questions: a calculator that gets the file can read its size, one that gets a name has to know or guess which file you mean. The order inside a group says nothing.

An answer above the reading can talk you out of a model that runs. An answer below it can make you download one that does not.

## What the answers show

- **gguf-parser** reads the header of the file and is the closest here on every setup with a 16-bit cache, within 0.2 GiB. With the 8-bit cache it is 1.5 GiB above. If you already have the link of a file, it is a good tool.
- **FitLLM** is above every reading. Part of that is the 0.6 GiB we keep for the driver on Linux without a display; the card itself used about 0.4. The measured Qwen3.8 file also holds a draft layer that llama.cpp does not load in an ordinary run, and we count it (0.27 GiB). So does gguf-parser.
- **canirun.ai** and **whichllm** follow the context length well: their distance hardly changes from 8K to 64K. What differs is the fixed part. canirun.ai is 1.2 to 1.8 GiB below the card, whichllm 0.9 to 1.9 above.
- **llmfit** is within 0.3 GiB for both Qwen models and far above for Gemma 4 31B: it counts the full context on all 60 layers, while 50 of them only remember the last 1,024 tokens.
- **oobabooga's Space** grows faster with the context than the card does, about twice as fast for Qwen and six times for Gemma 4 31B.

## Every answer

| Setup | Measured | gguf-parser | oobabooga's Space | FitLLM, file | canirun.ai | llmfit | whichllm | FitLLM, name |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B, 8K, 16-bit cache | 16.24 | 16.30 | 18.12 | 17.11 | 14.60 | 16.01 | 18.01 | 16.57 |
| Qwen3.8-27B, 16K, 16-bit cache | 16.74 | 16.81 | 19.18 | 17.62 | 15.10 | 16.51 | 18.53 | 17.08 |
| Qwen3.8-27B, 32K, 16-bit cache | 17.76 | 17.83 | 21.31 | 18.63 | 16.10 | 17.51 | 19.56 | 18.09 |
| Qwen3.8-27B, 64K, 16-bit cache | 19.79 | 19.86 | 26.29 | 20.67 | 18.10 | 19.51 | 21.64 | 20.12 |
| Qwen3.6-27B, 8K, 16-bit cache | 16.24 | 16.03 | 17.85 | 16.80 | 15.00 | 16.01 | 18.01 | 16.80 |
| Qwen3.6-27B, 16K, 16-bit cache | 16.74 | 16.54 | 18.90 | 17.31 | 15.50 | 16.51 | 18.53 | 17.31 |
| Qwen3.6-27B, 32K, 16-bit cache | 17.76 | 17.56 | 20.99 | 18.33 | 16.50 | 17.51 | 19.56 | 18.33 |
| Qwen3.6-27B, 64K, 16-bit cache | 19.79 | 19.59 | 25.91 | 20.36 | 18.50 | 19.51 | 21.64 | 20.36 |
| Gemma 4 31B, 8K, 16-bit cache | 19.49 | 19.33 | 22.25 | 20.05 | 17.70 | 24.89 | 20.38 | 20.05 |
| Gemma 4 31B, 16K, 16-bit cache | 20.13 | 19.97 | 26.18 | 20.69 | 18.30 | 32.39 | 21.02 | 20.69 |
| Gemma 4 31B, 32K, 16-bit cache | 21.39 | 21.26 | 34.04 | 21.95 | 19.60 | 47.39 | 22.31 | 21.95 |
| Gemma 4 31B, 64K, 8-bit cache | 21.44 | 22.93 | 34.04 | 21.59 | (22.10) | 49.27 | (24.88) | 21.59 |

All in GiB. In parentheses: this calculator cannot be asked about an 8-bit cache, so it answered for 16-bit; those two answers are not in the averages.

## How they were asked

The machine that was measured: RTX 4090, no display, Ubuntu 22.04, llama.cpp b10453, unsloth's Q4_K_M files, flash attention on, batch 2048 with micro-batch 512, one chat slot. The reading is the highest whole-card value of nvidia-smi. The exact files are in [questions.json](questions.json). Where a calculator has a setting for one of these, we used it.

| Calculator | Version | Command | Value read |
| --- | --- | --- | --- |
| [gguf-parser](https://github.com/gpustack/gguf-parser-go) | v0.32.1 | `gguf-parser --url <file> --ctx-size <context> --flash-attention --gpu-layers -2 --cache-type-k f16 --cache-type-v f16 --batch-size 2048 --ubatch-size 512 --parallel 1 --json` | estimate.items[0].vrams[0].nonuma, in bytes; q8_0 for the 8-bit cache |
| [oobabooga's Space](https://huggingface.co/spaces/oobabooga/accurate-gguf-vram-calculator) | cad3b82 | `load_metadata(<file>), then estimate_memory_wrapper(gpu_layers=256, ctx_size=<context>, cache_type=fp16)` | the MiB in "Estimated memory usage"; q8_0 for the 8-bit cache; asked through the Space's own API |
| [FitLLM, with the link of the file](https://github.com/click6067-ship-it/fitllm-engine) | 2.26.0 | `npx fitllm <file> --gpu "RTX 4090" --env linux-headless --ctx <context> --json` | usedGB; --kv 8 for the 8-bit cache |
| [canirun.ai](https://github.com/midudev/canirun.ai) | 41edda6 | `POST https://canirun.ai/api/compatibility {"hardware":{"ramGb":64,"gpu":{"name":"NVIDIA RTX 4090"}},"modelId":"qwen3.8-27b","quantization":"Q4_K_M","contextTokens":<context>}` | estimated.vramRequiredGb; the version is the newest commit of its repository on that day; it has no setting for an 8-bit cache |
| [llmfit](https://github.com/AlexsJones/llmfit) | v1.1.28 | `llmfit plan <original model> --context <context> --quant Q4_K_M --kv-quant fp16 --json` | minimum.vram_gb; q8_0 for the 8-bit cache |
| [whichllm](https://github.com/Andyyyy64/whichllm) | 0.6.12 | `whichllm plan <original model> -c <context> -q Q4_K_M --json` | vram_by_quant.Q4_K_M.vram_bytes; it has no setting for an 8-bit cache |
| [FitLLM, with the model's name](https://github.com/click6067-ship-it/fitllm-engine) | 2.26.0 | `npx fitllm "Qwen 3.8 27B" --gpu "RTX 4090" --env linux-headless --ctx <context> --json` | usedGB; --kv 8 for the 8-bit cache |

- Every tool prints "GB" and compares it with a 24 GB card, which has 24 GiB, so we read "GB" as GiB. For gguf-parser and whichllm we used the bytes, for oobabooga's Space the MiB.
- FitLLM was asked twice, by name and with the link of the file. By name it counts the file people download most. For Qwen3.8-27B that is a newer, smaller file of the same publisher than the one that was measured.
- **Left out:** [NyxKrage's Space](https://huggingface.co/spaces/NyxKrage/LLM-Model-VRAM-Calculator) stopped with a TypeError on all three models on that day ([its answers](raw/nyxkrage/answers.json)). Calculators that do not let you set the model, the quantization and the context were not asked.

Print the tables from the raw answers with `node benchmarks/2026-12-31-rtx-4090/table.mjs`. If your calculator was asked the wrong way, or a newer version answers differently, [open an issue](https://github.com/click6067-ship-it/fitllm-engine/issues/new) and we will ask again and publish the new answers next to these.
