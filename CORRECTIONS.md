# Corrections

Calculation errors we found in FitLLM: what was wrong, which answers it changed, and how it was fixed. Newest first. The log starts with engine 2.21.4 (October 2026); the [release notes](https://github.com/click6067-ship-it/fitllm-engine/releases) cover everything else. Found a wrong answer? [Report a measurement](https://github.com/click6067-ship-it/fitllm-engine/issues/new?template=measurement.yml).

## Known, not fixed yet

- **DeepSeek-V4 models on a Mac still use a flat allowance for long prompts.** We have not measured what MLX needs for their compressed cache, so answers at a long context may be too low.
- **Several graphics cards still use the old percentages** (12% of the weights, 15% of the KV cache). They are probably too high there as well, but the public logs for such rigs vary too much to calibrate on yet.
- **Ask by model name and the image encoder of a vision model is not counted.** The answer says so and gives its size: 1.1 GiB for Gemma 4 31B, 0.9 GiB for Qwen3.6-27B and Qwen3.8-27B. llama.cpp loads it with `-hf` unless you add `--no-mmproj`, and Ollama always loads it. Paste the command and it is counted, without its work buffer (0.24 GiB in the one log we have). For Ollama the draft model counts too, without the cache it keeps for itself.
- **A draft layer that an ordinary run leaves out is counted.** Some public files hold one more layer, for speculative decoding. llama.cpp loads it only when you ask for that, so our answers for these files are too high: by 0.4 to 1.5 GiB for Qwen 3.6 35B-A3B and Qwen4-35B-A3B from Q5_K_M to 16-bit, by 7 to 18 GiB for GLM-5.2 and GLM-5.3.
- **A model name stands for one file, and yours may be another.** Files with the same tier name differ between publishers (Qwen 3.8 27B Q4_K_M: 15.4 to 18.1 GiB). We count the one people download most and name it in the answer; paste the link of yours to count its real size. The download counts are from 2026-12-31 and are not renewed automatically.
- **The 2.0 GiB kept for Windows with a display is an estimate**, not a measurement.
- **Programs that use llama.cpp as a library can need far more for Gemma 4 and gpt-oss.** The library keeps the sliding window at full length unless the program turns that off (`swa_full`). llama-server, llama-cli and Ollama do; llama-cpp-python does not by itself. For Gemma 4 12B at 32K the difference is 9.5 GiB. We count the short window.

## 2.26.0 — 2026-12-31

### Macs: long prompts needed more memory than we said

**What was wrong.** For Macs the engine added 12% of the weights, 15% of the KV cache and about 31 KiB per token, none of it measured. While MLX reads a long prompt it keeps a score table that grows with the context, and for many models that table is larger than the KV cache. We did not count it.

**What it did.** Long contexts were answered "fits" on Macs that run out of memory. Qwen3.8-27B at 4-bit with 128K tokens peaked at 37.0 GiB on an M5 Max; FitLLM said 29.8. Of 33 published peaks for our catalog models, 12 were above our figure, by up to 7.3 GiB. In the other direction, 8-bit weights were counted 5% too high, 16-bit weights 12%, and Gemma 4 at 4 and 8 bits 12%.

**The fix.** The engine now counts what MLX allocates: the real size of its 4-bit and 8-bit weights, the score table, and its work buffers. M5 and newer chips with macOS 26.2 and MLX 0.32.5 or later need only a quarter to half of the table for most models, so give your chip: `--mac "M5 Pro 48"`. If only the table is in the way, the answer now says that `--prefill-step-size 512` makes it fit. An 8-bit or 4-bit cache is refused for models whose cache mlx-lm cannot make smaller (Gemma, gpt-oss, Laguna, GLM-4.7-Flash, GLM-5.x, DeepSeek); we used to count it.

**How it was checked.** 49 peaks that mlx-lm printed, from five public reports, [stored here](test/fixtures/mlx-peak-memory-2026-12-31.json). None is above the figure we give without a chip name; it is 1.1 to 1.8 GiB above them when the weights of the same build are used. Twelve of them come from an M5 with an MLX from before 0.32.5 or an unnamed one, which needs the whole table; if you name an M5 we assume 0.32.5 or later, and the answer says that older versions need more. [The table is in the README](README.md#macs-with-mlx-calculated-vs-measured), with what we could not check. Compared with 2.25.0 over 94,563 combinations of Mac, model, precision, cache type and context, this change made 3,134 answers stricter and 1,848 looser; questions about a cache that is refused now are left out. At the default 8K context with a 16-bit cache it is 44 and 139.

We listed this error as "known, not fixed yet" on 2026-12-30.

### Small Macs: we set aside more memory than macOS keeps

**What was wrong.** On every Mac we set 8 to 9 GB aside for macOS and other programs. An 8 GB Mac does not even have that much, and on a 16 GB Mac it left 7 GB for the model. macOS itself lets graphics use 5.3 of 8 GB, 10.7 of 16 and 16 of 24. This was wrong in every version until now.

**What it did.** An 8 GB Mac was told that nothing fits, not even a 0.6 GB model. On 16 GB Macs, models that need 7 to 10 GB were answered "won't fit", although people run them: a Qwen3-30B-A3B file that takes 9.1 GiB writes 19.6 tokens per second on an M1 with 16 GB.

**The fix.** On Macs up to 24 GB we now set aside what macOS keeps from graphics: 5.3 of 16 GB, 6 of 18 and 8 of 24. On 8 GB it is 3.7, because 1 GB has to stay free for the program itself. Macs with 32 GB or more keep their 8 to 8.5 GB. Over 108,927 combinations of Mac, model, precision, cache type and context this made 2,807 answers looser, 1,568 of them from "won't fit", and none stricter. When a run needs more than macOS hands out by default, the answer now says so and names the setting that raises the limit. Since macOS 26 that limit is higher (11.8 of 16 GB, 13.3 of 18, 17.8 of 24). We cannot see the version and count with the older one, and a "won't fit" that only the older one causes says that too.

**How it was checked.** llama.cpp prints this limit whenever it starts, and we read it in 43 public reports for 13 memory sizes. Then we looked for runs on Macs with 8 to 24 GB whose reports say how much was on graphics: 24 runs from 15 reports, of which 14 worked and 10 ran out of memory. None of the 10 would be called "fits". Each needed at least 2 GB more than the largest model that gets that answer on the same Mac; three would be "tight", seven "won't fit". Of the 14 that worked, the old share rejected 9. We still reject 6, because they needed the extra room that macOS 26 gives and older versions do not. Everything is [stored here](test/fixtures/mac-graphics-limit-2026-12-31.json) with links.

**What it does not show.** Three more reports describe a failure without giving a size. On an 8 GB Mac a development version of SGLang ran out of memory with Qwen3-0.6B, a model we call "fits" there, but only on one kind of request. On another, a 1.1 GB picture-reading model failed on one page of four and read it on the second try. On a 16 GB Mac, Gemma 4 12B at 32K, which we call "tight", failed in a program built on llama.cpp's library. We count what the model needs with mlx-lm or llama.cpp's own programs. We do not know what else is open on your Mac.

In July we wrote in [issue #8](https://github.com/click6067-ship-it/fitllm-engine/issues/8) that this share would change only after three people had measured the memory of a whole small Mac during a run. Nobody has, and we changed it on the evidence above instead. The issue stays open, because such measurements are still welcome.

### Large Macs: "fits" could need more than macOS hands to graphics

**What was wrong.** "Fits" on a Mac meant that a fifth of the memory stays free. On Macs with 192 GB or more that still allows more than the three quarters that macOS before version 26 lets graphics use. GLM-5.2 at 4-bit needs 400 GiB; on a 512 GB Mac that limit is 384, and we said "fits".

**The fix.** "Fits" now also stays 1 GB below that limit. Above it the answer is "tight" and names the setting that raises the limit. 35 of the same 108,927 answers changed, all on Macs with 256 or 512 GB.

### Macs: a GGUF file was answered as 8-bit MLX

`--mac 36 --quant Q4_K_M` ignored the file type and answered for 8-bit without a word. (A pasted file name or an Ollama tag got no answer at all: exit 2.) GGUF files on a Mac are now counted at their own size with llama.cpp's buffers, and an unknown precision ends with exit 2.

### Graphics cards: we counted a different file than the one most people download

**What was wrong.** Files with the same tier name differ between publishers, and for each model and tier we counted the largest one. Most people use a smaller one. We also counted the token table (0.1 to 1.3 GiB in the Q4_K_M files) on the card, although llama.cpp always keeps it in system RAM. And our list of files had holes: names that start with `UD-`, which is how Unsloth names most of its mixture-of-experts files, Ollama's own files, and publishers we had not looked at.

**What it did.**

- *Too high:* on an RTX 4090 our figures were 1.3 to 3.4 GiB above twelve published readings, and 4 of 220 public runs that had finished were answered "won't fit" (Qwen 3.8 27B at Q6_K on 24 GB cards).
- *Too low:* for 14 sizes of six models the file people download most is 1 to 9.5% larger than what we counted. The largest gaps were Gemma 4 26B A4B at Q5_K_M (18.0 GiB, the file is 19.7) and Hy3 (170.3 GiB at Q4_K_M, the file is 182.9). For gpt-oss-20b from Ollama we were 0.9 GiB too low on a graphics card.

**The fix.** A model name now stands for the public file with the most downloads, and every answer names it. If a larger file of the same name would not fit, the answer is "tight" instead of "fits" and names that one too. For gpt-oss the released 4-bit file counts; Ollama's is larger and is named when it matters. The token table is no longer counted on a single card. Compared with 2.25.0 over 190,650 combinations of card, model, file type, cache type and context, 2,303 answers became looser, 1,253 of them from "won't fit", and 121 stricter. At the default 8K context with a 16-bit cache it is 88 and 6.

**How it was checked.** The same twelve readings: we are now 0.15 to 0.57 GiB above them, 0.9 at most when we count the exact file that was measured, and below none. The same 220 runs: none is answered "won't fit". The sizes come from 716 public files of 48 models, [stored here](test/fixtures/gguf-public-files-2026-12-31.json) with their download counts; the token tables were read from the file headers and compared with what llama.cpp itself puts on the card. [The table is in the README](README.md#one-graphics-card-rtx-4090-calculated-vs-measured).

### GLM-5.2 and GLM-5.3 need more memory at a long context than we said

**What was wrong.** 21 of their 78 layers choose what to look at, and llama.cpp keeps an extra key per token for that. We did not count it, so the KV cache was 5.6% too small. For these models, Qwen4-35B-A3B and the two small Gemma 4 models, llama.cpp also needs a larger compute buffer at a long context than the formula of 2.25.0 gives.

**What it did.** At 1M tokens GLM-5.2 and GLM-5.3 were 7.1 GiB too low (0.7 GiB at 128K), Qwen4-35B-A3B 0.4 GiB, and Gemma 4 e2b and e4b 0.1 GiB at 128K. On one graphics card this alone makes 73 of the 190,650 answers stricter, for Qwen4-35B-A3B and Gemma 4 e4b.

**How it was checked.** For 50 of the 52 catalog models we had the official llama.cpp build b13845 calculate the memory for a public GGUF file at contexts up to 1M tokens. Of the 173 comparisons for models that 2.25.0 already had, 18 were above its figure and none is above the new one. The numbers are [stored here](test/fixtures/llamacpp-memory-2026-12-31.json).

### A name was answered with a different product

`RTX 4070 SUPER` was answered as the RTX 4070 Ti SUPER (16 GB instead of 12), `RTX 2080` as the RTX 2080 Ti, `GLM-4.7` as GLM-4.7-Flash, and `Gemma 3` as its 1B model. The search took the only entry that contained the words. Words in other scripts were dropped before the search, so `RTX 4090 노트북` (Korean for laptop, 16 GB) was answered as the 24 GB desktop card. A name now resolves only when no word that tells products apart (Ti, SUPER, Laptop, Flash, a size) is missing from it. Otherwise the tool lists what you may have meant and ends with exit 2. We also added 99 graphics cards, laptops included.

### Pasted Hugging Face links did not use the files behind them

An MLX repository was counted from its parameter count (12.8 GiB for one that is 14.95 GiB), an FP8 repository was answered at Q4_K_M size, and GGUF repositories were refused. The real bytes of the chosen file are used now, and a repository that does not match its original model is refused.

### A "tight" answer came with a maximum context below the one it had just answered

`Granite-4.2-30B` at Q5_K_M with 8K tokens on an RTX 4090 was "tight", and the next line said the maximum context was about 4K. That number was the longest context that still leaves some room. The answer now gives both, "~6K tokens with room to spare, ~11K at most", and the JSON output has `maxContextTight` next to `maxContext`.

### A context longer than the model can read was answered at a shorter one

`Qwen3-0.6B --ctx 131072` was answered at 41K tokens, the most that model reads, with exit code 0. `--top --ctx 131072` listed such models next to the ones that do read 131K. The question now ends with exit 2 and names the limit, and `--top` leaves those models out and says which.

### `scan` counted a model of unknown precision as Q4_K_M

When Ollama or LM Studio did not name the precision, `scan` assumed Q4_K_M, even for a 33 GB file of a model whose Q4_K_M is 20 GB. It now counts every file at the size it has on disk, takes the precision that matches that size when the runtime names none, and gives no answer when the size cannot be that model.

### A mistyped option was ignored

`--ctx=262144` (with an equals sign), `--cxt 262144` and a `--ctx` without a number were dropped without a word, and the answer was for 8K tokens: "fits", exit code 0. `--name=value` works now. An unknown option, a missing value and an option given twice end with exit 2.

In the GitHub Action, a model name such as `--help`, `--list` or `scan` ended with exit code 0, so the check passed without an answer. The Action now passes the name after `--`, and nothing behind that is read as an option.

### A crash looked like "won't fit"

If the command-line tool crashed, it ended with exit code 1, which means "won't fit". It now ends with 2, "no answer".

### `fitllm scan` and `measure --from-ollama` did not look at what is installed

`fitllm scan` never recognised the hardware of a real machine: it listed the models and gave no verdict. Its tests passed the hardware in directly, so they did not notice. It also treated every model as Q4_K_M, whatever was installed. `measure --from-ollama` wrote Q4_K_M and an 8K context into its report for every model. Both now use what the runtime reports, and the report skips a precision we have no size for. No published measurement came from this command.

## 2.25.0 — 2026-12-30

### One graphics card: runtime memory was counted too high

**What was wrong.** On top of the weights and the KV cache, the engine added 12% of the weights, 15% of the KV cache and about 31 KiB per token of context as runtime memory. None of the three came from a measurement. A GGUF file already contains everything the 12% was meant to cover, and what llama.cpp really adds is mostly one compute buffer of 0.25 to 0.5 GiB.

**What it did.** Setups that run were answered "won't fit", mostly 27B–35B models on 24 GB cards. Qwen3.8-27B with a 64K context used 19.8 GiB on an RTX 4090; FitLLM said 27.2 GiB and "won't fit". In a public set of 220 runs that finished with every layer on one card, 19 were answered "won't fit". Engine 2.21.5 had made this worse in October by raising the weights to the largest public file while the 12% stayed: its notes list Qwen3.6-27B at 32K on a 24 GB card as a new "won't fit", and that setup runs in 17.8 GiB on a card without a display.

**The fix.** For one graphics card the engine now counts what llama.cpp allocates: a compute buffer sized from the model's vocabulary and width, 1 KiB per token for the attention mask (both for the default 512-token batch), the context rounded up to a multiple of 256 tokens, the 512 extra cells a sliding-window cache keeps for the current batch, and the real size of 8-bit and 4-bit caches (8.5 and 4.5 bits per value).

**How it was checked.**

| RTX 4090, no display, Q4_K_M · runs by [Kingy.ai](https://kingy.ai/blog/qwen3-8-27b-vs-qwen3-6-27b-vs-gemma-4-31b/), 2026-08-16 | Measured peak | 2.24.0 | 2.25.0 |
|---|---|---|---|
| Qwen3.8-27B · 32K | 17.76 GiB | 23.95 tight | 21.12 fits |
| Qwen3.8-27B · 64K | 19.79 | 27.23 won't fit | 23.15 tight |
| Gemma 4 31B · 32K | 21.39 | 25.80 won't fit | 23.14 tight |
| Gemma 4 31B · 64K, 8-bit cache | 21.44 | 26.33 won't fit | 22.78 fits |
| Gemma 4 31B · 64K, 16-bit cache | out of memory | 29.66 won't fit | 25.67 won't fit |

- All 12 successful runs we used from that evidence bundle are in [`fixtures/measured.json`](fixtures/measured.json), with peaks recomputed from the raw samples. 2.25.0 is 1.3 to 3.4 GiB above every one of them and never below.
- The compute buffer is at or above the one in 15 public llama.cpp logs, from Llama 3.2 1B to Gemma 3 27B, and within 0.25 GiB of each. Twelve logs are from graphics cards and three from a GB10 and two Jetson boards. They check this one buffer, not whether a setup fits.
- Of the 220 public one-card runs, 4 are still answered "won't fit" (it was 19). All four are Qwen3.8-27B Q6_K on 24 GB cards, where the file they used is 1.8 GiB smaller than the largest one.
- The other direction: 51 runs in the same set kept experts in system RAM; the set does not say whether they would have failed without it. None is answered "fits", before or after. 48 are "won't fit", and 3 (gpt-oss-20b on 12 GB cards with a 512-token context) moved to "tight". Data: Local LLM Advisor (localllmadvisor.com), CC BY 4.0, [stored here](test/fixtures/local-llm-advisor-runs-2026-12-30.json).
- Compared with 2.24.0 over 741,690 combinations of card, model, file type, cache type and context, 27,952 answers changed and none became stricter. For catalog models, Macs, several cards and DGX Spark did not change, except for the two Gemma 4 models in the next section.
- One existing conformance vector was wrong for the same reason and changed: Llama 3.1 8B Q4_K_M at 8K on an 8 GB card with Windows, from "won't fit" to "tight".

**What the new number assumes.** llama.cpp, Ollama or LM Studio with flash attention on, the default batch size and one chat slot. llama-server and LM Studio open four slots by default, which costs sliding-window and hybrid models more (about 2.3 GiB for Gemma 4 31B, 0.4 GiB for Qwen3.6-27B); those answers say so. vLLM is not covered.

### Gemma 4 E2B and E4B: the KV cache was counted on the wrong layers

**What was wrong.** The engine gave every layer of these two models its own KV cache, with 256 values per head. In the official configs, the last 20 layers of E2B and the last 18 of E4B reuse the cache of earlier layers, and the full-context layers have 512 values per head.

**What it did.** At 128K with a 16-bit cache, E4B was counted at 1.78 GiB instead of 2.02 (too low) and E2B at 0.89 instead of 0.76 (too high), on every device. Few answers depend on it: over 347,904 combinations of Mac, two cards or DGX Spark with file type, cache type and context, 133 changed, some in each direction.

**The fix.** The cache layers now follow the official configs ([E2B](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json), [E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json)) and give the sizes that two public llama.cpp logs show ([#21325](https://github.com/ggml-org/llama.cpp/issues/21325), [#22786](https://github.com/ggml-org/llama.cpp/issues/22786)). We compared the other 44 catalog models with their official configs (for the gated Muse Spark Open, with a public copy of the same file) and found no second case. Found in a review of 2.25.0 before its release.

### Hugging Face configs that mix layer types: some layers were counted wrong

**What was wrong.** For a pasted Hugging Face model whose config lists only sliding-window layers, the engine invented full-context layers and counted too much KV cache (2.92 instead of 0.50 GiB for one 32-layer example at 128K). Models that mix sliding-window and linear layers had their linear layers counted as cache too. Catalog models were not affected.

**The fix.** The exact layer counts from the config are used. Found and fixed by [@xmacg198620](https://github.com/xmacg198620) in [#237](https://github.com/click6067-ship-it/fitllm-engine/pull/237). Thank you.

### Caches that llama.cpp cannot quantize were counted as quantized

For a pasted Hugging Face model whose attention head width is not a multiple of 32 (OpenLLaMA 3B v2 has 100), FitLLM answered with an 8-bit or 4-bit cache that llama.cpp refuses to start with. It is now counted at 16-bit and the answer says so; the command line refuses the request with exit 2. Catalog models were not affected. Found in the same review.

### Command line: unknown option values were replaced without a word

`--kv q8` was read as a 16-bit cache and `--count 0` as one card, so the answer was for a setup you did not ask about. Both options now stop with exit 2 and list the values they accept. Found in the same review.

## 2.21.5 — 2026-10-23

- **gpt-oss and DeepSeek-V4 weights were counted too high.** Their experts ship in FP4 and stay that way in the public GGUFs at every tier, but the engine multiplied the whole model by the tier's average bits. gpt-oss-120b Q8_0 was counted at 115.6 GiB; the file is 59.0 GiB.
- **Some GGUF weights were counted too low.** Where the largest public file of a tier is more than 1% above the average, the engine now counts that file. [Release notes](https://github.com/click6067-ship-it/fitllm-engine/releases/tag/v2.21.5)

## 2.21.4 — 2026-10-20

- **One DGX Spark (GB10): totals were up to 10 GiB too high**, mostly from the same 12% of the weights. Public logs show the weights load at file size. [Calculated vs. measured](README.md#gb10-dgx-spark-class-calculated-vs-measured-in-public-logs)
