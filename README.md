# FitLLM Engine

FitLLM is an open-source, zero-dependency engine that checks whether a local LLM fits on a GPU or Apple Silicon Mac using architecture-aware memory math.

[![npm](https://img.shields.io/npm/v/fitllm-engine?color=cb3837&label=npm)](https://www.npmjs.com/package/fitllm-engine)
[![conformance](https://img.shields.io/badge/conformance_vectors-91%2F91-brightgreen)](vectors/fit-vectors-v1.json)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![zero deps](https://img.shields.io/badge/dependencies-0-success)](package.json)

![npx fitllm — one-line fit verdict with the full memory breakdown](assets/demo.gif)

> **Live: https://fitllm.run · Bilingual  · Free · No ads · No login**
> 
> **Open engine:** [fitllm-engine](https://github.com/click6067-ship-it/fitllm-engine) (MIT · npm `fitllm-engine` · `npx fitllm`)
> 
> Zero dependencies. One readable file: [`engine.js`](engine.js). Conformance-vector tested. MIT.

## Install

```bash
# self-contained binary — no Node required
curl -fsSL https://fitllm.run/install.sh | sh

# Homebrew (tap) — the trust line is required for any third-party tap
brew tap click6067-ship-it/fitllm
brew trust click6067-ship-it/fitllm
brew install fitllm

# Windows (Scoop)
scoop install https://raw.githubusercontent.com/click6067-ship-it/fitllm-engine/master/packaging/fitllm.json

# already have Node? nothing to install
npx fitllm "Gemma 4 12b" --gpu "RTX 4090"
```

Binaries for macOS (arm64/x64), Linux (x64/arm64, glibc and musl) and Windows x64 are attached to every [release](https://github.com/click6067-ship-it/fitllm-engine/releases) with a `.sha256` next to each one; `install.sh` verifies the checksum and installs nothing if it does not match.

Two things stated plainly rather than buried: each binary embeds its JavaScript runtime, so it is **60–94 MB** — much larger than an equivalent Rust or Go tool, which is the price of not forking the engine into a second language. And this is a Homebrew **tap** ([click6067-ship-it/homebrew-fitllm](https://github.com/click6067-ship-it/homebrew-fitllm)), not homebrew-core: core's bar for a self-submitted project is 225 stars / 90 forks / 90 watchers, which this project does not meet yet.

## Quick start

```bash
npx fitllm "Gemma 4 12b" --gpu "RTX 4090"     # one line, exit 0 fits / 1 won't — run before you download
npx fitllm --top --gpu 4090                    # what can this hardware run?
npx fitllm "Qwen 3.8 27B" --gpu 4090 --env linux-headless     # no display on the card: 0.6 GB kept for the system instead of 2.0
npx fitllm --top --detect --json               # detect every supported local GPU; agent-ready JSON
npx fitllm hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M --gpu 4090   # paste a Hugging Face link: the real file sizes in that repository
npx fitllm "Qwen 3.6 35B-A3B" --gpu 4060 --system-ram 32      # card + system RAM, for mixture-of-experts models
npx fitllm Qwen/Qwen3-32B --detect --json      # public Hugging Face ID or URL; unsupported configs fail closed
npx fitllm "Gemma 4 12b" --detect --json --why # include architecture, evidence, assumptions, and exact memory inputs
npx fitllm scan                                # what you already downloaded — does it fit this machine?
npm install fitllm-engine                      # use the same engine as a library (see Usage)
```

### Paste a link or a command

A repository, a link to one file or folder, or the run command from a model card all work, and the answer uses the real size of the file you would get:

```bash
npx fitllm hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M --gpu 4090
npx fitllm "llama-server -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M -c 32768" --gpu 4090   # the context in the command counts too
npx fitllm "ollama run glm-4.7-flash" --gpu 4090                                    # the file Ollama downloads
npx fitllm "vllm serve Qwen/Qwen3.8-27B" --gpu "RTX PRO 6000 Blackwell"             # the released weights, all of them on the card
npx fitllm "hf download unsloth/Qwen3.8-27B-GGUF --include '*UD-Q2_K_XL*'" --gpu "RTX 3060 12GB"
npx fitllm https://huggingface.co/mlx-community/Qwen3.8-27B-4bit --mac 36
```

A command is answered for what it really loads:

- its context. `llama-server -c 0`, and `vllm serve` without `--max-model-len`, mean the whole context of the model;
- its cache type (`-ctk`, `-ctv`, `--kv-bits`) and the number of cards vLLM uses (one, unless the command says `--tensor-parallel-size`);
- its chat slots. `llama-server` and LM Studio open four unless you say otherwise (`-np`), and a model with a sliding window or a recurrent state keeps memory for each of them: 2.3 GiB more for Gemma 4 31B than with one;
- the files that come along. Ollama always loads a model's image encoder and draft model with it, and `llama-server -hf` loads the image encoder unless you add `--no-mmproj`. The answer lists them.

You get exit 2 and the reason, not an answer for some other run, when a command

- has an option that changes the memory in a way we do not count (a second model, `--dtype float32`, `-ub 4096`, `--flash-attn off`);
- keeps part of the model off the card (`-ngl 20`, `--n-cpu-moe 30`, `--cpu-offload-gb 20`). For a mixture-of-experts model, ask for card and RAM together with `--system-ram`;
- names a model whose file we do not know: somebody's own upload on Ollama, or a model on Docker Hub.

The layer structure comes from the original model that the repository names, and for a GGUF file it is compared with what the file says about itself. Only the file list, `config.json` and the first 64 KiB of the file are read. `--system-ram` with a mixture-of-experts model also reads the rest of the file's header (11–17 MB) to get the size of every layer. If a header cannot be read, the answer says so.

You get exit 2 and the reason, not a number, when the repository names no original model or a different one, when files are missing, when the link points to a helper file (image projector, draft model, adapter), when the file was made for a program other than llama.cpp, or when the model has a structure this engine does not know.

### `fitllm scan` — start from what you already have

Instead of typing a model name, read the ones already on disk:

```bash
$ fitllm scan
Hardware: RTX 4090 (24GB) · ctx 8,192 · each model at its installed quant

ollama (3)
  ✓ FITS  qwen3:0.6b  →  Qwen3-0.6B @ Q4_K_M
          3.7 GB used, 20.3 GB free  (on disk: 0.5 GB · Q4_K_M)
  ?       some-finetune:latest  —  not in the catalog, no verdict  (on disk: 6.7 GB · Q5_K_M)
```

Every file counts at the size it has on disk, image encoder and draft model included. A size that cannot be that model (Ollama lists its cloud models with a few hundred bytes), or a `--ctx` longer than the model reads, gets no verdict and the reason. To ask about other hardware, add `--gpu`, `--mac`, `--count` or `--env`.

It reads **Ollama** through its loopback API and **LM Studio** through `lms ls --json`. Both are read-only: no pull, no load, no settings written, and nothing is sent anywhere. A non-loopback `OLLAMA_HOST` is refused rather than queried.

A model the catalog does not know gets **no estimate** — only the size and quant the runtime itself reported. Guessing from a similar name would hand you another model's numbers, which is worse than no number.

Verification status, stated plainly: the Ollama path is exercised end-to-end in CI against a real Ollama install (`verify-install-paths.yml`). The LM Studio path is covered by fixtures only — there is no LM Studio on the machine this was written on, so it has not been run against the real CLI.

## Remote MCP server

Connect any Streamable HTTP MCP client to `https://fitllm.run/api/mcp`:

```json
{
  "mcpServers": {
    "fitllm": {
      "url": "https://fitllm.run/api/mcp"
    }
  }
}
```

## Tools

- `check_llm_fit` — check one model against a GPU, multi-GPU rig, or Mac and return the verdict, memory breakdown, and a fix when it does not fit.
- `what_fits_on_hardware` — rank the supported local models that fit the given GPU, multi-GPU rig, or Mac.
- `list_supported` — list the built-in model and hardware names accepted by the fit checker.

The server is read-only, stateless, and requires no authentication.

```bash
npx fitllm "GLM-4.7-Flash" --gpu 4090     # ✓ FITS — 19.7/24 GB, free 4.3 GB
npx fitllm "gpt-oss-120b" --mac 64        # ✗ WON'T FIT → what to change to make it fit
npx fitllm "Qwen 3.6 35B" --gpu "5090 + 3090"   # multi-GPU rig — VRAM pools (56GB), even mixed cards
npx fitllm --top --detect --json          # detect hardware + what fits, for people or agents
npx fitllm "Gemma 4 12b" --detect         # one verdict on this machine
```

`--detect` reads all `nvidia-smi` adapters, uses Apple Silicon unified memory on arm64 macOS, and can resolve an exact catalog GPU name through Windows/WSL PowerShell. It never uses `Win32_VideoController.AdapterRAM`, serials, PNP IDs, or full environment dumps. Intel-only, ambiguous, and unsupported adapters stop with exit 2 instead of borrowing a nearby GPU's memory.

**Why a CLI?** The "will it run?" question is born in the terminal — one line before `ollama pull`. No install, no tab-switching, and it reads your *actual* hardware with `--detect` instead of asking you to know your VRAM. Exit code 0/1 makes it a **pre-download guard**:

```bash
# in your model-pull script — stop BEFORE the 40 GB download:
npx fitllm "gpt-oss-120b" --detect
case $? in
  0) ollama pull gpt-oss:120b ;;
  1) echo "won't fit, nothing downloaded"; exit 1 ;;
  *) echo "no answer (unknown model or hardware), nothing downloaded"; exit 2 ;;
esac
```

### Put the guard in the download path

The CLI exit contract composes directly with model runtimes. The download or launch runs only after a `FITS` or `TIGHT` verdict; invalid inputs stop with exit 2.

```bash
npx fitllm "Gemma 4 12b" --detect && ollama pull gemma4:12b
npx fitllm "Llama-3.1-8B-Instruct" --detect && llama-cli -m ./Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

For CI, use the repository's composite Action. It needs no secret and returns the full `--json --why` result as `steps.preflight.outputs.result`:

```yaml
permissions:
  contents: read
steps:
  - name: Check model memory before download
    id: preflight
    uses: click6067-ship-it/fitllm-engine@v2.26.0
    with:
      model: Gemma 4 12b
      gpu: RTX 4090
      ctx: '8192'
```

Set exactly one of `gpu` or `mac`; `env` (`linux-headless` and so on) works as on the command line. `model` also takes a run command such as `ollama run gemma4:12b`; its own context and cache type count when you leave out `ctx` and `kv`. The Action preserves the CLI contract: exit 0 means fits/tight, 1 means it will not fit, and 2 means the request is invalid. Inputs cross the GitHub expression boundary through environment variables and are passed to Node as a Bash argument array.

Agents can collect a typed measurement without uploading anything:

```bash
npx fitllm measure "Qwen 3.6 27B" --detect --measured 15.3 --kind system_total_peak --unit GiB --runtime "llama.cpp b6400"
```

The command validates the conditions and prints a candidate JSON object plus a prefilled GitHub issue URL. Submission remains a human action.

If you run Ollama, you do not have to measure anything yourself — it already reports the resident size of a loaded model:

```bash
ollama run qwen3:0.6b        # in one shell
npx fitllm measure --from-ollama   # in another
```

This reads `GET /api/ps` and `GET /api/version` over loopback. It is read-only: it does not load, unload, pull, or change anything, and it submits nothing — you get the candidate and the issue link, and you decide.

**What it verifies, and what it does not.** The number is `idle_resident`: weights plus KV resident in VRAM with the model loaded and idle. It is not peak memory during generation, so it checks part of a prediction rather than all of it, and the candidate says so.

**When it refuses.** If `size_vram` differs from `size`, or is zero, no candidate is produced. Ollama's documentation does not define what those fields mean when they disagree, and partial residency is something this engine deliberately does not model — a number nobody can interpret is worse than no number. Models outside the catalog are skipped too: with no prediction, there is nothing to compare against. Public Hugging Face IDs (`org/model`) are fetched with a bounded config/index reader and accepted only when `parseHfConfig()` supports the architecture.

This is the open calculation core of FitLLM. **The math is open so you can audit it.**

Ask an LLM "does Qwen 3.6 fit my GPU?" and it can only go by the models it saw before its training cutoff. The CLI, API, and MCP use a curated catalog pinned to official configs. The web calculator can additionally inspect a pasted Hugging Face ID's **official `config.json` live**, so supported architectures work on **day-one releases** — including the hybrid / sliding-window / MoE structures that the textbook formula gets wrong.

Covers **Apple Silicon unified memory (M1–M6, Pro/Max/Ultra — up to the 512GB Mac Studio)**, **146 graphics cards** — NVIDIA GeForce for desktops and laptops (GTX 10/16, RTX 20/30/40/50 — a laptop card is its own entry because it often has less memory than the desktop card of the same number), workstation (RTX A2000–A6000, RTX Ada 2000–6000, RTX PRO Blackwell 2000–6000) and data-center cards (P40, P100, V100, T4, L4, L40S, A10, A100, H100, H200, B200), **AMD Radeon (RX 580, RX 5700 XT, RX 6000/7000/9000, PRO W6800/W7800/W7900, AI PRO R9700)**, **Intel Arc (A750, A770, B570, B580, Pro B50/B60/B70)**, **NVIDIA GB10 unified-memory systems (DGX Spark 128GB and the same-spec ASUS / Dell / HP / Lenovo / MSI / Acer / GIGABYTE boxes — a partner name resolves only as the full name with its capacity, e.g. `ASUS Ascent GX10 128GB`; linked 2× / 4× clusters via `--count`)**, and **multi-GPU presets (2×3090, 2×4090, 4×3090)** — with GGUF Q-tier weight quantization kept separate from KV-cache quantization. Hardware entries carry their source URLs per-value in `engine.js`; new entries require **≥2 independent sources** ([CONTRIBUTING](CONTRIBUTING.md)).

---

## Where the textbook KV formula goes wrong

Many guides, and some calculators, estimate the KV cache with the textbook formula:

```
KV ≈ 2 × num_layers × num_kv_heads × head_dim × context_length × bytes
```

That assumes **every layer keeps a full-context KV cache with one uniform head shape.** True for Llama-1/2 — wrong for most 2025–2026 models:

| Model | What the formula misses | Textbook KV | FitLLM KV | Off by |
|---|---|---|---|---|
| **Gemma 4 31B** @131K, 8-bit | 50 of 60 layers are sliding-window (keep only the last 1024 tokens); the 10 global layers use a different head shape (4 KV-heads × 512, not 16 × 256) | ~60 GB | ~5.4 GB | **11×** |
| **Qwen 3.6 27B** @131K, 8-bit | 48 of 64 layers are linear attention (Gated DeltaNet) — no growing KV cache | ~16 GB | ~4 GB | **4×** |
| **Qwen 3.8 27B** @256K, F16 KV | same shape, newest generation: KV lives on 16 of 64 layers only | 64.0 GiB | **16.0 GiB** | **4×** |
| **GLM-4.7-Flash** @128K, bf16 | MLA: K/V compressed into one shared latent (512+64 dims, cached once — not per-head K and V) | ~117 GB | ~6.6 GB | **17.8×** |
| **DeepSeek-V4.1-Flash-1017** @1M, bf16 | compressed sparse attention: only 4 of 40 layers keep a cache (1 entry per 2 tokens on three of them), the other 36 keep a 128-token window and reuse it | 80.0 GiB | **3.6 GiB** | **22×** |
| Plain dense (Llama, Mistral…) | nothing — standard transformer | same | same | 1× ✅ |

An 11× error flips the verdict. Gemma 4 31B at Q4_K_M with 131K tokens and an 8-bit cache fits an RTX 5090 (25.7 of 32 GB), while the textbook formula asks for about 60 GB for the cache alone.

### The six things the formula leaves out
1. **Sliding-window attention** (Gemma 2/3/4, gpt-oss): most layers only keep the last *N* tokens, so their KV stops growing. Only the global layers scale with full context.
2. **Hybrid / linear attention** (Qwen 3.6 / 3.8, many 2026 models): linear-attention layers use a fixed-size recurrent state, not a growing KV cache. That state is modeled too, as its own component (`linearState`) — it is a constant per sequence, so it never inflates the context curve. Mamba2 blocks (Nemotron-Cascade-3) work the same way: 6 of its 52 blocks hold a KV cache, and the 23 Mamba2 blocks add 47.6 MiB of fixed state. Qwen4's sparse-attention layers also keep index keys next to the KV cache, 25% on top of it in llama.cpp, and those are counted. NemoChonk Nano (32 of 40 layers) and GLM-5.3-Flash (34 of 45) are hybrids of this kind too. A model that runs its layers more than once keeps a KV cache per pass: Nanbeige4.3's 22 stored layers count as 44 and Inkling 2 Mini's 24 as 48, while GLM-5.4 repeats 28 of its 78 layers and keeps only a 128-token window for the second pass.
3. **MLA — Multi-head Latent Attention** (GLM-5.2, GLM-5.3, GLM-5.4, GLM-4.7-Flash, Hy4.1-flash, DeepSeek-V2/V3 family): the cache is a single low-rank latent (`kv_lora_rank` + RoPE dims) shared across all heads — per-head "2 × heads × head_dim" formulas over-count by an order of magnitude. Verified against the DeepSeek-V2 paper (arXiv:2405.04434) and the official DeepSeek-V3 inference code.
4. **Heterogeneous head dims + MoE**: global layers can use a different `head_dim` (Gemma 4: 512 vs 256). MoE keeps every expert in memory while activating only a few per token.
5. **PLE — Per-Layer Embeddings** (Gemma 4 e2b/e4b; the n-gram tables of Qwen4-35B-A3B, Qwen3.8-Flash-Next and Hy4.1-flash are placed the same way): the pinned llama.cpp/GGUF path assigns the `per_layer_token_embd` input-layer tensor to CPU/host buffers instead of accelerator memory, so only the non-PLE weights are counted against VRAM for the verified Gemma 4 e2b/e4b entries. Counting all 5.1B params against a GPU over-predicts e2b's resident weights by ~1.9× and flips small-card verdicts. This deduction is conditional and rests on that placement alone: the host memory the tensor needs is not budgeted by the GPU verdict, a runtime that loads PLE tensors onto the accelerator (vLLM, for example) invalidates the estimate, and unverified families keep their full weights resident. On Apple Silicon unified memory the full weights stay counted. The exact premise and its pinned sources are listed under [Structural premises](#structural-premises); a direct measurement on a Gemma 4 GGUF is welcome in issue #7.
6. **Compressed sparse attention** (DeepSeek-V4-Flash / V4-Pro, V4.1-Flash): one shared 512-dim KV head per layer, a 128-token sliding window everywhere, and a compressed cache (one entry per `compress_ratio` tokens) plus indexer keys only on the layers that compress their own KV — V4.1 shares one cache across six or more layers (CSA2). The engine counts the cache buffers DeepSeek's reference inference code allocates, plus a bounded indexer prefill workspace; V4.1's 1,600 cached elements per token are the 890 bytes/token its tech report states once DeepSeek's FP4 formats are applied. Configs that deviate from the official layout fail closed.

This engine models each layer type separately, verified against official HuggingFace `config.json` files.

---

## What it computes

```
Total = Parameters (quantization-adjusted)
      + KV cache (per layer kind: sliding / global / linear / dense)
      + Runtime buffers (one graphics card, and GGUF files on a Mac: the compute buffer, attention mask and cache cells
        llama.cpp allocates · MLX on a Mac: the score table for long prompts and MLX's work buffers ·
        elsewhere: 12% of the weights + 15% of the KV cache + activations; one GB10 unit without the 12%)
      + OS reserve (macOS base on Apple Silicon · DGX OS share on GB10 · driver/display reserve on discrete GPUs)
```

**GGUF weights are those of the file people download most.** Two files with the same name can differ a lot, because every publisher chooses which tensors stay at a higher precision: Qwen 3.8 27B Q4_K_M is 15.4 GiB from unsloth and 18.1 GiB from ggml-org, and Laguna S 2.1 Q4_K_M runs from 63.0 to 89.4 GiB. So a model name stands for one real file, the one whose repository had the most downloads on Hugging Face in the last 30 days, from any publisher, as long as the weights are unchanged (no fine-tunes or "uncensored" versions) and the official llama.cpp can read it. Unsloth's `UD-Q4_K_M` counts as Q4_K_M where the repository has no plain one. gpt-oss and NemoChonk Nano were released in 4-bit, and there the file that keeps the released weights counts at every tier up to Q8_0.

Every answer names the file it counted (`publicFiles` in `--json`):

- if a larger file of the same name would not fit, the answer is "tight" instead of "fits" and names that file;
- if the counted file does not fit but a smaller one of the same name does, the answer suggests it;
- asked with an Ollama command or tag (`ollama run gemma4:31b`), the file Ollama downloads counts, on a Mac as well, together with the image encoder and the draft model that Ollama loads with it (0.6 to 1.6 GiB for the 11 of its models that have one). The file can be a very different one: Ollama's gpt-oss-20b is 1.6 GiB larger than the file people download most, its Laguna S 2.1 23 GiB. We have read 24 of them, and for any other tag the answer says that it does not know Ollama's file;
- asked with a `vllm serve` or `mlx_lm` command and no precision, the released weights count;
- for any other file, paste its link and its real size counts.

The list has 716 files of 48 models, from 24 publishers on Hugging Face and from Ollama (sizes and downloads of 2026-12-31, [stored here](test/fixtures/gguf-public-files-2026-12-31.json)), and the table in `engine.js` is generated from it (`node scripts/public-gguf.mjs`). There is none for the DeepSeek-V4 family and for some tiers of very large models: those are counted as parameters × the average bits of the tier, never below the released size. MLX builds on a Mac do not use the list. A Hugging Face checkpoint takes over a model's files only when its tensor list matches that model exactly.

**The token table stays in system RAM.** llama.cpp never puts the input embedding on the card, however many layers you offload, so on one graphics card it is not counted (0.1 to 1.3 GiB in the public Q4_K_M files, 0.7 for Qwen 3.8 27B, and up to 3.8 at 16-bit). When a file has no separate output layer, as with Gemma 4, the same table is needed on the card and is counted. Unified memory (GB10, a GGUF file on a Mac) and several cards count the whole file.

**One graphics card (GGUF in llama.cpp, Ollama or LM Studio).** Since 2.25.0 the runtime share is counted from the buffers llama.cpp allocates, not from percentages:

- weights: the GGUF file as described above without its token table, nothing added on top;
- compute buffer: (vocabulary + 2 × hidden size) × the 512-token batch × 4 bytes + a 64 MiB margin, which is 0.26–0.58 GiB for the catalog models (0.8 GiB when a model's vocabulary is unknown). Twelve models build something larger while they read a prompt (sparse attention, Inkling's position scores, Gemma 4 e2b/e4b). For those a line fitted to llama.cpp's own figures is used instead, e.g. 216 MiB + 3 KiB per token for GLM-5.3, where the formula was up to 1.8 GiB too low;
- attention mask: 1 KiB per token of context at that batch size;
- a context shorter than 512 tokens shrinks the batch, and with it both of these;
- KV cache: the context rounded up to a multiple of 256 tokens, as llama.cpp does; a sliding-window layer keeps its window plus one 512-token batch, also rounded up to 256;
- 8-bit and 4-bit caches: their real block size, 8.5 and 4.5 bits per value. llama.cpp cannot quantize the cache of a model whose attention head width is not a multiple of 32, so that one is counted at 16-bit.

This assumes flash attention on, the default batch sizes and one chat slot (a pasted `llama-server` command is counted with the slots it opens). The image encoder of a vision model (0.2–1.1 GiB at 16-bit for Gemma 4 and Qwen 3.6/3.8) is not counted when you ask by name, and the answer says so. It is counted when you paste a command that loads it (Ollama, or llama.cpp with `-hf`), without its work buffer. Cache and buffer of 50 of the 52 catalog models are compared with what the official llama.cpp build b13845 calculates for a public GGUF of the same model, at up to 1M tokens (207 comparisons, [stored here](test/fixtures/llamacpp-memory-2026-12-31.json)): the cache is equal within 6 MiB (for DeepSeek-V4 we count a work area on top), the buffer is never below and at most 0.35 GiB above. The two DeepSeek-V4.1 entries are missing because that build cannot read their files. The buffer formula is also checked against 15 public allocation logs and the totals against 12 whole-card readings ([calculated vs. measured](#one-graphics-card-rtx-4090-calculated-vs-measured)). Several cards and GB10 clusters still add 12% of the weights, 15% of the KV cache and about 31 KiB per token. A GGUF file on a Mac is counted like one card, with the macOS share and 2 GiB for the runtime instead of the card's reserve.

**A Mac with MLX (mlx-lm, Ollama's MLX runner).** Since 2.26.0 this is counted from what MLX allocates, not from percentages:

- weights: parameters × 4, 8 or 16 bits, plus half a bit per parameter at 4 and 8 bits, because MLX stores a 16-bit scale and a 16-bit offset for every 64 values. Of 68 public MLX builds of 38 catalog models, 62 are within −4% and +0.5% of that size, and the other six keep some layers at a higher precision (paste the link of your build to count its real size);
- KV cache: the context rounded up to a multiple of 256 tokens; 8-bit and 4-bit caches at their real 8.5 and 4.5 bits per value; a sliding-window layer holds its window plus 2,047 tokens while a prompt is read;
- **score table for long prompts:** MLX reads a prompt 2,048 tokens at a time. For attention heads that are 192, 256 or 512 values wide it builds a table of heads × 2,048 × context × 2 bytes each time, plus 1 byte per entry for the mask. For Qwen3.8-27B at 128K that is 12.3 GiB, more than its 8 GiB cache. Heads 64 to 128 wide (Llama, Qwen3, gpt-oss) need none. On M5 and newer chips (macOS 26.2 and MLX 0.32.5 or later) only a step that is too short for MLX's fast path needs it, such as the last one of a prompt: under 512 tokens for Qwen, under 1,024 for Gemma 4 31B, any length for the small Gemma 4 models. We count the longest such step, 3.1 GiB for Qwen3.8-27B at 128K. An 8-bit or 4-bit cache needs the table on every chip. GLM-4.7-Flash, GLM-5.x and Sarvam need two;
- an 8-bit or 4-bit cache exists only for models with a plain cache. mlx-lm stops with an error or keeps 16-bit for models with a sliding window (Gemma, gpt-oss, Laguna) or a compressed cache (GLM-4.7-Flash, GLM-5.x, DeepSeek), and MLX itself stops when the attention head width is not a multiple of 64, so those are counted at 16-bit and the CLI answers `--kv 8` with exit 2;
- work buffers: one layer's cache is copied when the cache grows, and hybrid models keep one 32-bit vector per linear layer for each of the 2,048 tokens;
- macOS and everything else: 8 to 8.5 GB on Macs with 32 GB or more. Of that, 2 GB are for the program itself, and in the readings below MLX used 0.2 to 0.9 of them. Smaller Macs cannot spare as much. There we set aside only what macOS keeps from graphics, a third of the memory (5.3 of 16 GB, 8 of 24), and 3.7 of 8 GB. [The limits come from 43 public logs, and we checked the result against 24 runs on Macs with 8 to 24 GB](test/fixtures/mac-graphics-limit-2026-12-31.json): of the 10 that ran out of memory, none would be called "fits";
- "fits" also leaves a fifth of the memory free and stays 1 GB below what macOS before version 26 lets graphics use (that is the stricter of the two from 192 GB up). So it leaves at least 5.3 of 8 GB and 8.5 of 16 for macOS, the program and everything else you have open. We do not look at what is open: `--detect` reads how much memory the Mac has, not how much of it is free.

Give the chip to have it counted: `--mac "M5 Pro 48"`. `--detect` reads it by itself; without a chip we count for M1 to M4. On M1 to M4, mlx-lm's `--prefill-step-size 512` cuts the table to a quarter (an M5 is often there already), and the FitLLM answer says when that is enough. Sources: [MLX attention code](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/scaled_dot_product_attention.cpp) · [mlx-lm cache](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py) · [the pull request that measured the step size](https://github.com/ml-explore/mlx-lm/pull/1781) · [calculated vs. measured](#macs-with-mlx-calculated-vs-measured).

**Unified memory (GB10 / DGX Spark).** There is no dedicated VRAM: DGX OS, CPU processes and the GPU share one 128 GB LPDDR5x pool, so — like the Mac path — the OS and runtime share is subtracted from the same pool instead of using a discrete-card environment preset. The reserve is three sourced or labelled parts: the memory the OS cannot see (128 − 121.69 GiB `MemTotal`, which equals the CUDA total on DGX OS 7.6), about 5 GiB of idle DGX OS use (`MemTotal − MemAvailable`), and the same 2 GiB runtime allowance the Apple path uses (an engine estimate, not a GB10 measurement) — 13.31 GiB in total, with the Mac-style 20% headroom for the shared pool. On one unit the GGUF weights count at their file size: since 2.21.4 the 12% weight overhead that several cards and GB10 clusters add is not applied, because public GB10 allocation logs show no such share ([calculated vs. measured](#gb10-dgx-spark-class-calculated-vs-measured-in-public-logs)). Gemma 4 PLE is never deducted here (host buffers are the same pool), and a GB10 system cannot be pooled with other GPUs (fails closed). Per-value source URLs are in `engine.js`.

**GB10 clusters (2× / 4× DGX Spark).** Several identical GB10 units add up for one model only when a distributed runtime splits it across them over ConnectX-7 — NVIDIA documents vLLM with Ray and TensorRT-LLM with tensor parallel equal to the unit count, two units by a direct QSFP cable and four through a RoCE switch (DGX OS from April 2026). `npx fitllm <model> --gpu "DGX Spark 128GB" --count 2` (or `--gpu "2× DGX Spark 128GB"`) counts each unit's own reserve and activation buffers, and the KV cache as replicated when the model has fewer KV heads than units or uses an MLA latent cache or DeepSeek's compressed cache (vLLM / TensorRT-LLM tensor-parallel behaviour; a layer split would need less). Three units (ring), more than four, or a mix with other GPUs fail closed. NVIDIA's "two units, up to 405B" is a weights-only FP4 figure; the calculator answers at your context instead.

Plus a `parseHfConfig()` that turns configs from verified, modeled Hugging Face architecture families into the model shape above; unsupported structures fail closed instead of returning a guess. (No token/s prediction — deliberately: speed depends on runtime/backend in ways a static model can't claim honestly. Fit is a verifiable claim; speed is not.)

## Structural premises

Some verdicts are valid only under a structural premise about the artifact or the runtime path. The engine derives the active premises from the same normalized model fields the calculation uses and attaches them to affected results as `structuralAssumptions`, an array of `{ id, statement }`. Unaffected results, such as plain GQA models, carry no such key, so legacy JSON shapes are unchanged. The CLI prints each active premise as a `premise [id]:` line in text mode and includes the array in `--json` (also per row in `--top --json`); `--why` and the composite Action forward the same array. There is no runtime selector, no confidence score, and no speed claim: a premise tells you what the memory math assumes, not how fast the model runs.

- `mla-compressed-latent-cache` — KV memory assumes a compressed-latent MLA artifact or mode; legacy non-MLA GGUF or an explicitly uncompressed mode invalidates this estimate. Sources: [DeepSeek-V3 inference `model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [llama.cpp `convert_hf_to_gguf.py`](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) · [llama.cpp `llama-kv-cache.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp).
- `ple-llamacpp-non-gpu-residency` — GPU weight memory excludes the verified Gemma 4 PLE tensors only because the pinned llama.cpp/GGUF path assigns the per_layer_token_embd input-layer tensor to CPU/host buffers instead of accelerator memory; that host memory is not budgeted here, and a runtime that loads PLE onto the accelerator invalidates this estimate. Sources: [Gemma 4 E2B `config.json`](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) (text body `model_type` is exactly `gemma4_text`) · pinned llama.cpp `8b4b3558f1459c13e4aa38d5c94d306a00dc6acd`: [input-layer device assignment](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp) · [`PER_LAYER_TOKEN_EMBD` as an input-layer tensor](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-arch.cpp) · [Gemma 4 construction](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/models/gemma4.cpp) · [loader header](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.h) · [loader implementation](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.cpp). The deduction applies only to the catalog entries `Gemma 4 e2b` and `Gemma 4 e4b` (`pleOffloadVerified: true`) and to parsed configs whose text body is exactly `gemma4_text` *and* whose full profile (layer count, `hidden_size`, `intermediate_size` and both PLE dimensions) matches a pinned official E2B/E4B config with a checkpoint that reconciles against the config's own dense body. A look-alike field on any other family, an altered dimension or layer count, or an inconsistent checkpoint keeps the full weights resident on the GPU, so an unverified config cannot flip a verdict toward "fits".
- `ngram-table-llamacpp-non-gpu-residency` — the same placement rule for the n-gram embedding tables of Qwen4-35B-A3B (20.5B parameters), Qwen3.8-Flash-Next (51.2B) and Hy4.1-flash (63.4B): the table is the GGUF `per_layer_token_embd` tensor, which llama.cpp never puts on a graphics card, so the discrete-GPU verdict leaves it out. A table above 4 GiB is not loaded into RAM either: llama.cpp reads the rows it needs from the file while the model runs (`--lazy-mode auto`), so keep the file on a fast SSD (10.7, 32.8 and 33.2 GiB in the Q4_K_M files we count). The rest of the file is counted. Macs and GB10 count the table in full. Sources: [Qwen4-35B-A3B `config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) · pinned llama.cpp `4ce0974e706b419540b3b3e94d08210963761654`: [model loader](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/llama-model.cpp) · [tensor classes](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/llama-arch.cpp) · [reading rows from the file](https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-model-loader.cpp#L1213).
- `sparse-attention-index-keys` — attached to models whose sparse-attention layers keep an index key per token to pick what to look at: Qwen4-35B-A3B, Qwen3.8-Flash-Next, GLM-5.2 / 5.3 / 5.4, GLM-5.3-Flash, Hy4.1-flash and NemoChonk Nano. The keys are counted as llama.cpp allocates them, at the chosen KV precision: 128 values per token on 21 of GLM-5.3's 78 layers, 256 on each of Qwen3.8-Flash-Next's 12 sparse layers (the raw and the pooled key side by side). Transformers keeps only the pooled keys (one per four tokens) where a model pools them, and needs less. Sources: [llama.cpp `llama-memory-hybrid-idx.cpp`](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/llama-memory-hybrid-idx.cpp) · [Transformers `modeling_qwen4_moe.py`](https://github.com/huggingface/transformers/blob/4c65d3e7283797846c02152f6fcec1d8bc86823c/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
- `native-fp4-expert-weights` — attached to models whose release ships its expert weights in FP4 (gpt-oss-20b / 120b and NemoChonk Nano 95B in MXFP4, DeepSeek-V4-Flash / V4-Pro / V4.1-Flash-1017 / V4.1-Flash-1214): 4-bit E2M1 values plus one E8M0 scale per 32 values, 4.25 bits. At any weight precision above 4.25 bits those tensors are counted at their shipped size and only the other weights follow the chosen tier, because GGUF has a native MXFP4 type and the public GGUFs keep them at every level. Where public GGUF files that keep them are known (gpt-oss, NemoChonk Nano), the weights are the bytes of such a file: for gpt-oss-120b ggml-org's 59.03 GiB from Q4_K_M to Q8_0 and 60.88 GiB at F16, against the 60.77 GiB release (the tier average would say 66.55, 115.59 and 217.56 GiB). Ollama's gpt-oss files are the larger ones (60.88 and, for the 20b, 12.85 GiB), and the answer names them when they would not fit. Where none is known (DeepSeek-V4, and Hugging Face checkpoints that are not a tensor-for-tensor match of a catalog row), the weights are never counted below the released checkpoint itself (plus 0.25% at F16 for those F32 copies). Builds that re-expand the experts to 8 or 16 bits (an MLX 8-bit build is 115.6 GiB) are larger without adding precision and are not what this counts; below 4.25 bits (Mac 4-bit) the experts follow the chosen precision. FP8 (E4M3) weights are not in this class: GGUF has no FP8 type, so Q8_0 and BF16 GGUFs re-encode them and the tier sizes already match the published files (GLM-5.3 Q8_0 746.3 GiB, BF16 1,404.4 GiB; FP8 release 703.7 GiB). Sources: [ggml `GGML_TYPE_MXFP4`](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/ggml/include/ggml.h) · [llama-quantize keeps already-quantized tensors](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/src/llama-quant.cpp) · [unsloth/gpt-oss-120b-GGUF file sizes](https://huggingface.co/api/models/unsloth/gpt-oss-120b-GGUF/revision/ff1a82da6ad466e32284fa3d2b86694db3204789?blobs=true) · [ggml-org/gpt-oss-120b-GGUF](https://huggingface.co/api/models/ggml-org/gpt-oss-120b-GGUF/revision/7200b74bea78b0a2964ef9f3897eefa401e890ff?blobs=true) · [bartowski/openai_gpt-oss-120b-GGUF](https://huggingface.co/api/models/bartowski/openai_gpt-oss-120b-GGUF/revision/8d64014efc314685c68ad448590f905fcb20e534?blobs=true) · [openai/gpt-oss-120b release](https://huggingface.co/api/models/openai/gpt-oss-120b/revision/b5c939de8f754692c1647ca79fbf85e8c1e70f8a?blobs=true) · [unsloth/DeepSeek-V4-Flash-GGUF](https://huggingface.co/api/models/unsloth/DeepSeek-V4-Flash-GGUF/revision/e3aa0d6a5fa4f820d9e132ac1fd1d01e1b2b49e0?blobs=true) · [unsloth/GLM-5.3-GGUF](https://huggingface.co/api/models/unsloth/GLM-5.3-GGUF/revision/346b3591c7f28d1a23716f97a065ecf12ec14771?blobs=true).
- `llamacpp-input-table-in-ram` — attached on one graphics card when the token table that is left out is larger than 0.5 GiB: llama.cpp and the programs built on it (Ollama, LM Studio) keep the input embedding in system RAM however many layers you put on the card. A runtime that loads it on the card, such as vLLM or ExLlama, needs that much more. Source: [llama.cpp `llama-model.cpp` (the input layer is always on the CPU)](https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp).
- `safetensors-build-runtime`, `file-header-unread`, `table-size-unread` — attached to pasted repositories: a safetensors build runs on vLLM, SGLang or Transformers while the buffers here follow llama.cpp; the first bytes of the file could not be read, so its structure comes from the repository's `base_model` label alone; the size of its lookup table could not be read and comes from other publishers' files of the same tier.
- `deepseek-compressed-sparse-kv` — KV memory follows the cache buffers of DeepSeek's reference inference code: a sliding-window cache on every layer, and a compressed cache plus indexer keys only on layers that compress their own KV; counted at the chosen KV precision (16-bit = the reference code's bf16 buffers) with the compressors' fp32 state, V4.1's Engram token history and a 512 MiB indexer prefill workspace (vLLM's default `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`), in full on every linked GB10 unit. Whole-prompt prefill as in the reference `generate.py` (its indexer score tensor grows with prompt × context) and runtimes that cache uncompressed KV need more and are not modeled. V4.1's 196.6B Engram tables are never counted below their FP8 storage (8.25 bits with scales), whatever the weight quantization; the vision tower and MTP/DSpark draft weights count as resident weights. Sources: [DeepSeek-V4-Flash inference `model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py) · [DeepSeek-V4.1-Flash-1017 inference `model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py) · [`engram.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/engram.py) · [DeepSeek-V4.1-Flash tech report (890 bytes/token global KV)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf) · [vLLM DeepSeek V4 blog (9.62 GiB bf16 KV at 1M for V4-Pro)](https://vllm.ai/blog/2026-04-24-deepseek-v4) · [vLLM `envs.py` (indexer logits budget)](https://github.com/vllm-project/vllm/blob/2067297b2f15f0776be6d2a7e1b435bd20af60c1/vllm/envs.py) · [vLLM indexer prefill chunking](https://github.com/vllm-project/vllm/blob/2067297b2f15f0776be6d2a7e1b435bd20af60c1/vllm/v1/attention/backends/mla/indexer.py).
- `llamacpp-metal-position-table` — attached to Inkling 2 Mini as a GGUF file on a Mac: llama.cpp's Metal code builds the whole table of position scores while it reads the prompt, context × 512 tokens × 200 bytes, which is 6.3 GiB at 64K and is counted. Graphics cards no longer need it. Sources: [Ollama issue 19934](https://github.com/ollama/ollama/issues/19934) · [llama.cpp pull request 32808](https://github.com/ggml-org/llama.cpp/pull/32808) (open on 2026-12-31).
- `llamacpp-one-chat-slot` — Memory that llama.cpp keeps for each chat (the sliding window, or the recurrent state of a hybrid model) is counted for one chat slot, which is what -np 1 allocates and what Ollama uses by default. llama-server and LM Studio open four slots by default and then keep four of them: about 2.3 GiB more for Gemma 4 31B at 16-bit, about 0.4 GiB more for Qwen 3.6 27B. If memory is short, start llama-server with -np 1 or set Max Concurrent Predictions to 1 in LM Studio. A pasted `llama-server` or `lms` command is counted with its own slots, so this line is not attached to it. Attached on one graphics card where three more slots would take over 0.25 GiB (Gemma 4 12b / 26b A4B / 31b, Qwen 3.6 27B, Qwen 3.8 27B and 2.4T-A95B, Nex-N2.5-Pro, Muse Spark Open, Aion-1.0-Instruct-2.3B). Sources: [llama.cpp `llama-kv-cache-iswa.cpp` (cells per sliding layer)](https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/llama-kv-cache-iswa.cpp) · [log with the recurrent state of four slots](https://github.com/ggml-org/llama.cpp/issues/19345) · [llama.cpp `server.cpp` (four slots by default)](https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/tools/server/server.cpp) · [LM Studio parallel requests](https://lmstudio.ai/docs/app/advanced/parallel-requests) · [Ollama `sched.go`](https://github.com/ollama/ollama/blob/16d307bab08134bb7c56d7b13aee7c225b4172b7/server/sched.go).
- `llamacpp-unquantizable-kv-cache` — The KV cache is counted at 16-bit, not at the precision you chose: llama.cpp stores 8-bit and 4-bit caches in blocks of 32 values, this model's attention head width is not a multiple of 32, and llama.cpp refuses to start with such a cache. Attached to GGUF answers (one or several cards, one GB10) when an 8-bit or 4-bit cache is chosen; the CLI refuses `--kv 8` and `--kv 4` for such a model with exit 2. No catalog model is affected, a pasted one can be (OpenLLaMA 3B v2: 100 values per head). Source: [llama.cpp `llama-context.cpp` (the check at start)](https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/llama-context.cpp).
- `macos-graphics-memory-limit` — attached to Mac answers that need more memory than macOS lets graphics use by default (two thirds up to 32 GB, three quarters above, somewhat more since macOS 26). Such an answer is "tight", never "fits", and the text names [the setting that raises the limit](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/README.md).
- `macos-26-graphics-limit` — attached to a "won't fit" on a Mac with 16, 18 or 24 GB when the higher default limit of macOS 26 (11.8, 13.3 and 17.8 GB) would allow the run. FitLLM does not know the version of macOS, so it counts with the older limit. Of eight public runs in that range, six worked. Sources: [the stored logs and runs](test/fixtures/mac-graphics-limit-2026-12-31.json).
- `mlx-prompt-score-table` — attached to MLX answers on a Mac when the table that MLX builds while it reads a long prompt is larger than 1 GiB: it is counted, and the text says whether an M5 or newer chip needs less. `mlx-short-step-score-table` takes its place when you name an M5 or newer chip: with macOS 26.2 and MLX 0.32.5 or later only short steps need the table, older versions need two to four times as much. `mlx-unquantizable-kv-cache` says that the cache is counted at 16-bit because mlx-lm cannot make a smaller one for this model. Sources: [MLX `scaled_dot_product_attention.cpp`](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/scaled_dot_product_attention.cpp) · [mlx-lm `base.py`](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/base.py).
- `mlx-long-prompt-not-measured` — attached to the DeepSeek-V4 family on a Mac: the memory for reading a long prompt is only a flat allowance there (15% of the cache and about 31 KiB per token), so answers at a long context may be too low.
- `mtp-ordinary-generation` — KV memory assumes ordinary non-speculative generation; an MTP draft context is not included. Sources: [llama.cpp `llama-hparams.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-hparams.cpp) · [llama.cpp `llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp) · [llama.cpp `convert_hf_to_gguf.py`](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) · [vLLM `qwen3_next_mtp.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next_mtp.py).
- `gb10-cluster-tensor-parallel` — attached to 2× / 4× GB10 verdicts: the units add up only under a runtime that splits one model across them (vLLM with Ray or TensorRT-LLM, tensor parallel = units); Ollama and LM Studio use one unit; per-unit reserve and activation buffers and tensor-parallel KV replication are counted; network/NCCL buffers and uneven splits are not. Sources: [NVIDIA DGX Spark clustering](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html) · [NVIDIA: up to four nodes (2026-03-16)](https://developer.nvidia.com/blog/scaling-autonomous-ai-agents-and-workloads-with-nvidia-dgx-spark/) · [NVIDIA vLLM playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md) · [vLLM decode context parallelism — MLA KV replicated per TP rank](https://vllm.ai/blog/2026-08-07-decode-context-parallelism) · [TensorRT-LLM parallel strategy](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html) · [ServeTheHome GB10 cluster](https://www.servethehome.com/big-cluster-little-power-the-8x-nvidia-gb10-cluster-marvell-cisco-ubiquiti-qnap-arm/).
- `gb10-cluster-tensor-parallel-incompatible` — attached when the model's attention, KV or linear-attention head counts do not divide across the units (vLLM / TensorRT-LLM refuse that tensor-parallel size); the verdict is `no` and no cluster fit is claimed. Source: [vLLM `llama.py` head-divisibility asserts](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama.py).
- `gb10-unified-memory-reserve` — attached to every GB10 (DGX Spark-class) verdict: the reserve subtracts the memory DGX OS cannot see, idle DGX OS use and a 2 GiB runtime allowance; on one unit the GGUF weights count at file size with no extra percentage, plus 15% of the KV cache and a context-scaled activation allowance — calibrated on llama.cpp/Ollama runs with flash attention on (both default to `--flash-attn auto`: [llama.cpp `common.h`](https://github.com/ggml-org/llama.cpp/blob/7adf160c411e7a55d9ee75b5d41deb497969dac4/common/common.h) · [Ollama `llama_server.go`](https://github.com/ollama/ollama/blob/e51196fe8c705fcadaf0669c3c4e7198ecf68287/llm/llama_server.go)); flash attention off (llama.cpp then holds the full attention scores) and vLLM (CUDA graphs, a pre-allocated KV pool) need more and are not budgeted; other running apps, the file page cache, llama-server's host-side prompt cache (`--cache-ram`, 8 GiB by default) and context checkpoints are not budgeted, and weights are assumed resident once (a loader that keeps an mmap page-cache copy can need up to the weight size again while loading). Sources: [NVIDIA DGX Spark porting guide — no fixed GPU carve-out](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html) · [NVIDIA DGX Spark known issues — `nvidia-smi` memory "Not Supported", page-cache flush](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) · `MemTotal`/CUDA total measurements: [bloomery #13](https://github.com/midagedev/bloomery/issues/13) · [NVIDIA developer forum](https://forums.developer.nvidia.com/t/driver-issue-with-580-178-04/383859) · [Back2Gaming](https://www.back2gaming.com/review/gigabyte-ai-top-atom-128gb-dgx-spark/) · idle use: [AAIF](https://aaif.io/blog/running-goose-fully-offline-on-a-dgx-spark) · [Techno Tim](https://technotim.com/posts/ubuntu-gb10/).

**Resident scope.** SSD/NVMe streaming, expert paging, swap and general CPU/RAM offload stay outside ordinary FitLLM fit verdicts. Expert layers kept in system RAM are answered separately ([`--system-ram`](#one-graphics-card--system-ram-mixture-of-experts-models)) and never turn the card verdict into "fits". The one disclosed structural exception is a placement fact, not storage paging: for the verified Gemma 4 e2b/e4b entries the discrete-GPU verdict excludes the per-layer-embedding (PLE) tensor because the pinned llama.cpp/GGUF path deterministically assigns that input-layer tensor to CPU/host buffers instead of accelerator memory (premise `ple-llamacpp-non-gpu-residency`, shown with the verdict). That host/system memory is not budgeted by the discrete-GPU verdict, a runtime that loads PLE onto the accelerator invalidates the PLE estimate, and on Apple unified memory — and on GB10 (DGX Spark) unified memory — the full weights stay counted.

```bash
npx fitllm "GLM-4.7-Flash" --gpu "RTX 4090"          # text adds:  premise [mla-compressed-latent-cache]: KV memory assumes …
npx fitllm "GLM-4.7-Flash" --gpu "RTX 4090" --json   # adds "structuralAssumptions": [{ "id": "…", "statement": "…" }]
npx fitllm "Llama-3.1-8B-Instruct" --gpu "RTX 4090" --json   # plain GQA: no structuralAssumptions key at all
```

## Usage

```js
// from npm:  npm install fitllm-engine
import { simulate, structuralAssumptions, LOCAL_MODELS, GPUS, gpuDevice, parseHfConfig } from 'fitllm-engine';
// …or vendored single-file:
// import { simulate, structuralAssumptions, LOCAL_MODELS, GPUS, gpuDevice, parseHfConfig } from './engine.js';

const model = LOCAL_MODELS.find((m) => m.name === 'Gemma 4 31b');
const sim = simulate(model, /*ram*/ 64, /*ctx*/ 131072, /*bits*/ 8);
// → { used, free, verdict: 'yes'|'tight'|'no', param, kv, rt, os, maxContext, ... }
// with the chip: simulate(model, appleDevice(64, { chip: 'M5 Pro' }), 131072, { weightBpw: 8, kvBits: 16 })

// affected results carry the active structural premises; plain GQA results have no such key:
const gpu = gpuDevice(GPUS.find((g) => g.name === 'RTX 4090'));
const mla = simulate(LOCAL_MODELS.find((m) => m.name === 'GLM-4.7-Flash'), gpu, 8192, { weightBpw: 4.8944, kvBits: 16 });
mla.structuralAssumptions; // → [{ id: 'mla-compressed-latent-cache', statement: '…' }]
structuralAssumptions(model, gpu); // → [] for an unaffected model (pure; same inputs as the calculation)

// a config from a modeled Hugging Face architecture family:
const m = parseHfConfig('Qwen/Qwen3-32B', configJson, totalSizeBytes);
```

## Verification

From a repository checkout, recompute the typed measured-vs-predicted ledger with `npm run benchmark:accuracy` (or add `-- --json`). Run the pinned estimator differential with `npm run benchmark:differential`. To recapture its uncut source output from a separately downloaded official llmfit release artifact:

```bash
npm run benchmark:capture:llmfit -- --binary /path/to/llmfit --artifact /path/to/llmfit-v1.1.12-x86_64-unknown-linux-gnu.tar.gz
```

The differential is labeled `architecture_differential_not_runtime_accuracy`: it demonstrates how estimators treat GQA, sliding-window attention, and MLA, but it is not runtime measurement evidence. The methodology, competitor input format, checksums, and precommitted kill conditions are in [`benchmarks/README.md`](benchmarks/README.md). The current evidence does **not** clear the comparative accuracy claim gate.

- Architecture values checked against official HuggingFace `config.json`.
- Gemma 4 31B full-context KV reproduces **20.78 GiB**, matching the published [architecture analysis](https://kaitchup.substack.com/p/gemma-4-31b-and-26b-a4b-architecture). Reproduce it by hand:

```
global: 10 layers × 2(K,V) × 4 heads × 512 dim × 2 B × 262,144 = 21,474,836,480 B
local:  50 layers × 2(K,V) × 16 heads × 256 dim × 2 B × 1,024  =    838,860,800 B
total = 22,313,697,280 B ÷ 1024³ = 20.78 GiB
```

- MLA per-token cost: GLM-4.7-Flash = (512 + 64) × 2 B × 47 layers = **54,144 B/token** — pinned by conformance vectors.

### GB10 (DGX Spark class): calculated vs. measured in public logs

Checked 2026-10-20. **Logged** is a **floor** of the run (`allocation_floor`), scoped per row. Qwen rows: the sum of the buffers the runtime listed when it loaded the model (weights, KV cache, recurrent state, compute, output); it leaves out the 248 MiB CPU compute buffer of the vision encoder that the same log lists, the encoder's own weights, the CUDA context and caches that grow with use. Gemma row: the per-process `nvidia-smi` figure, which includes the CUDA context but no host memory. **Calculated** = weights + KV cache + recurrent state + runtime buffers, excluding the 13.3 GiB GB10 reserve (6.3 GiB the OS cannot see, ~5 GiB idle DGX OS, 2 GiB runtime allowance). The entries, with raw-log hashes and the checks behind them, are in [`fixtures/measured.json`](fixtures/measured.json); `test/gb10-measured.test.mjs` keeps the calculation above every floor and the weights within 3% of the logged model buffers.

| Measured on · date · source | Model · runtime · settings | Logged (floor) | 2.21.3 excl. reserve | 2.21.4 excl. reserve |
|---|---|---|---|---|
| ASUS Ascent GX10 · 2026-06-07 · [ollama#16610](https://github.com/ollama/ollama/issues/16610) (log attached) | Qwen3.6-35B-A3B BF16 GGUF · llama-server via Ollama 0.30.6 · ctx 65,536 · KV q8_0 · flash-attn | 66.84 GiB | 75.76 (+13.4%) | 67.94 (+1.6%) |
| same machine and log | same · ctx 102,400 | 67.42 GiB | 77.27 (+14.6%) | 69.45 (+3.0%) |
| same machine, Ollama 0.24.0 log ¹ | Qwen3.6-35B-A3B Q8_0 · Ollama's own engine · ctx 102,400 · KV q8_0 | 40.3 GiB | 43.05 (+6.8%) | 38.89 (−3.5%) |
| DGX Spark · 2026-04-09 · [NVIDIA forum 366162](https://forums.developer.nvidia.com/t/366162) | Gemma 4 31B F16 GGUF · llama-server (source build) · ctx 65,536 · KV q8_0 · flash-attn | 62.60 GiB (`nvidia-smi`) | 69.34 (+10.8%) | 62.48 (−0.2%) |

**Where 2.21.3 was off:** it added 12% of the weights as runtime overhead — 7.8 GiB for the 35B BF16 file. The log shows the GGUF loading at its file size (66,221.98 + 970.00 MiB = 65.62 GiB) and compute buffers of 0.5–0.7 GiB (llama.cpp) or 1.7 GiB (Ollama's engine). 2.21.4 drops that 12% on one GB10 unit; the 15% KV padding and the context-scaled activation allowance stay. Adding the 2 GiB runtime allowance that sits inside the reserve, 2.21.4 is 1.5–6.0% above every row — headroom for the memory the floors leave out, not an error by itself.

**Limits:** four runs on two machines, all with flash attention on (the llama.cpp and Ollama default, `--flash-attn auto`). With it off, llama.cpp holds the full attention scores — about 24 GiB for a 48-head model at 262K tokens and batch 512, growing with batch size — which no version budgets; vLLM on one unit (CUDA graphs, a pre-allocated KV pool) is not covered either. Host memory that grows with use is not in any row: llama-server's prompt cache (up to 8 GiB by default) and up to 32 context checkpoints. ¹ Ollama 0.24.0 reports a KV cache 2.5× the hand count, which the log does not explain — that row is a floor check only (`community_unverified`). Several cards and GB10 clusters keep the 12%: neither has a comparable runtime-allocation check yet. One graphics card changed in 2.25.0 and Macs in 2.26.0, see the next sections. The same table is on [fitllm.run/data](https://fitllm.run/data/#gb10-measured).

### One graphics card (RTX 4090): calculated vs. measured

Checked 2026-12-30. **Measured** is the highest whole-card reading of `nvidia-smi`, sampled every 200 ms while llama-server loaded the model and answered three turns, on a card with no display attached. The turns used 76–97% of the context; llama.cpp allocates all of it at start. **Calculated** is FitLLM's total for the same setup, including the 0.6 GiB reserve for Linux without a display. The runs are by [Kingy.ai](https://kingy.ai/blog/qwen3-8-27b-vs-qwen3-6-27b-vs-gemma-4-31b/) (2026-08-16; llama.cpp b10453, unsloth Q4_K_M files, flash attention on, batch 2048 with micro-batch 512, one slot). We recomputed every peak from the raw samples in their evidence bundle; the rows with hashes are in [`fixtures/measured.json`](fixtures/measured.json).

| Q4_K_M · context · cache | Measured | 2.24.0 | 2.25.0 | 2.26.0 |
|---|---|---|---|---|
| Qwen3.6-27B and Qwen3.8-27B · 8K · 16-bit | 16.24 GiB | 21.48 fits | 19.59 fits | 16.80 and 16.57 fits |
| same · 16K | 16.74 | 22.30 fits | 20.10 fits | 17.31 and 17.08 fits |
| same · 32K | 17.76 | 23.95 tight | 21.12 fits | 18.33 and 18.09 fits |
| same · 64K | 19.79 | 27.23 won't fit | 23.15 tight | 20.36 and 20.12 fits |
| Gemma 4 31B · 8K · 16-bit | 19.49 | 22.91 tight | 21.24 fits | 20.05 fits |
| same · 16K | 20.13 | 23.87 tight | 21.87 fits | 20.69 fits |
| same · 32K | 21.39 | 25.80 won't fit | 23.14 tight | 21.95 fits |
| same · 64K · 8-bit | 21.44 | 26.33 won't fit | 22.78 fits | 21.59 fits |
| same · 64K · 16-bit | out of memory | 29.66 won't fit | 25.67 won't fit | 24.48 won't fit |

**What changed:** 2.24.0 added 12% of the weights, 15% of the KV cache and about 31 KiB per token as runtime memory, and was 3.4–7.4 GiB above these readings in total. 2.25.0 counted llama.cpp's buffers instead and was 1.3–3.4 GiB above: it took the largest public Q4_K_M of a model (17.78 and 18.25 GiB), while these runs used unsloth's (15.66 to 17.07 GiB), and it counted the token table on the card. 2.26.0 counts the file people download most, which is unsloth's here too, and is 0.15–0.57 GiB above. The table therefore checks the calculation, not the choice of file: ggml-org's file of the same Qwen needs 2.6 GiB more. Unsloth has also replaced its Qwen3.8 file since these runs (15.93 GiB then, 15.43 now). With the exact file that was measured we are 0.9 GiB above.

**One reading from another tester:** ComputingForGeeks (December 2026, a rented Ubuntu 24.04 machine with an RTX 4090, llama.cpp b13815) [shows 21.1 GiB in `nvidia-smi`](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/) for ggml-org's Qwen4-35B-A3B Q4_K_M at 32K. For that file we calculate 21.4. The page does not say whether that is the whole card or the peak of the run, so it is not in our list of measurements.

**A second check, for the verdicts:** of 220 public one-card runs that finished with every layer on the GPU, 2.24.0 answered 19 with "won't fit", 2.25.0 four and 2.26.0 none. Of 51 runs that kept experts in system RAM, no version answers any with "fits". 2.26.0 answers six with "tight": gpt-oss-20b on 12 GB cards with up to 4.6K tokens, where the released file does fit on the card. The set does not say whether they would have failed without RAM. Data: Local LLM Advisor (localllmadvisor.com), CC BY 4.0, [stored here](test/fixtures/local-llm-advisor-runs-2026-12-30.json). `test/gpu-runtime-measured.test.mjs` keeps both checks.

**Limits:** three models on one card for the readings, all with llama.cpp, flash attention on, the default batch and one slot. With flash attention off, a larger batch, more slots or vLLM, more memory is used than we count. The image encoder of a vision model counts only for a command that loads it, and then without its work buffer (0.24 GiB in the one log we have). Some files hold a draft layer that an ordinary llama.cpp run leaves out and we count, so those answers are too high: by 0.3 GiB for the Qwen3.8-27B file that was measured, by 0.4 to 1.5 GiB for Qwen 3.6 35B-A3B and Qwen4-35B-A3B from Q5_K_M to 16-bit. llama.cpp builds from before 2026-05-29 keep a second, larger copy of the attention mask: 0.5 GiB at 256K, though the one log we have at that length shows a compute buffer only 0.18 GiB above ours. The 2.0 GiB kept for Windows with a display is an estimate. What we got wrong before, and what is still wrong, is in [CORRECTIONS.md](CORRECTIONS.md).

**Other calculators, same twelve setups:** we asked five other memory calculators too, and [every raw answer is published](benchmarks/2026-12-31-rtx-4090/README.md), ours included. Twelve readings from one card, which we also used to correct this engine, cannot rank anybody, so that page does not.

### Macs with MLX: calculated vs. measured

Checked 2026-12-31. **Measured** is the peak that mlx-lm printed (`mx.get_peak_memory`) for one prompt with a 16-bit cache. **Calculated** is what FitLLM counts for the model plus the 2 GB it keeps for the program, without the share for macOS. All in GiB.

| MLX 4-bit · tokens read | Mac | Measured | 2.25.0 | 2.26.0 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B · 8K | M5 Max, MLX 0.32.0 ¹ | 20.2 | 20.7 | 21.6 |
| same · 64K | same | 24.9 | **23.6** | 26.3 |
| same · 192K | same | 35.4 | **30.3** | 37.0 |
| Qwen3.8-27B · 128K | M5 Max ¹ | 37.0 | **29.8** | 39.3 |
| same, `--prefill-step-size 512` | same | 26.6 | 29.8 | 28.7 |
| Gemma 4 26B A4B · 32K | Mac Studio 36 GB | 17.9 | 19.9 | 19.7 |
| same · 128K | same | 26.2 | **25.0** | 28.1 |
| gpt-oss-20b · 8K | M6 | 11.3 | 13.4 | 13.2 |
| Qwen3-1.7B · 8K | M4 Pro | 2.6 | 4.2 | 3.8 |

Bold: below what was measured. ¹ MLX before 0.32.5 builds the whole table on an M5 too, so these rows are counted without a chip name, as for an M4. If you name the chip (`--mac "M5 Max 128"`), we assume MLX 0.32.5 or later and count 27.9 GiB for the 192K row and 30.1 GiB for the 128K one, which is less than these older versions needed. The answer then says so.

All 49 readings we found, from five reports and seven models, are in [`test/fixtures`](test/fixtures/mlx-peak-memory-2026-12-31.json) with a link to each. With the weights of the build that was measured, the formula is never below a reading and 1.1 to 1.8 GiB above it. (For 9 of the 49 the report names the model and precision but no repository; there we took the mlx-community build.) As the calculator answers without a chip name (33 readings of catalog models at 4 or 8 bits), 2.25.0 was too low for 12 of them, by up to 7.3 GiB. 2.26.0 is too low for none and 1.3 to 2.8 GiB above.

**Limits:** no reading was found for GLM-4.7-Flash, GLM-5.x and Sarvam, whose table follows from the code only, and only a second-hand one for an M5 with a new MLX. The smaller table we count there follows from MLX's code. The image part of Qwen 3.6 and 3.8 (0.9 GiB) is not counted: mlx-lm leaves it out, while LM Studio and Ollama load it. Activity Monitor can show up to 2 GiB more than these peaks, because MLX keeps freed buffers and gives them back only when memory runs short ([`allocator.cpp`](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/allocator.cpp#L145-L147)). The DeepSeek-V4 family still uses the old allowance on Macs.

### One graphics card + system RAM (mixture-of-experts models)

A mixture-of-experts model uses a few experts per token, so llama.cpp can keep the expert weights of some layers in the PC's own memory and still compute on the card. It does this by itself when the card is too small (`--fit`, on by default), but it does not check whether the PC has enough RAM. FitLLM answers both halves:

```bash
$ npx fitllm "Qwen 3.6 35B-A3B" --gpu 4060 --ctx 32768 --system-ram 32
✓ RUNS WITH SYSTEM RAM — Qwen 3.6 35B-A3B on RTX 4060 (8GB) + 32 GB of RAM @ Q4_K_M, 33K tokens
  card 7.5 / 8 GB · RAM 16.4 of weights + 10 for the system and other programs = 26.4 / 32 GB
  the experts of 35 of 40 layers stay in RAM (llama.cpp picks this by itself; to set it: --n-cpu-moe 35). Slower than a model that fits on the card.
```

With `--system-ram` the exit code is for card and RAM together. Without it, the card verdict and its exit code stay as they are, and one line says how much RAM would make the model run. In `--json`, `verdict` is always the card alone and `runsWithSystemRam` is the answer for both (`null` = not calculated: only mixture-of-experts models are). `offload` holds the split, and `offload.largest` the same for the largest public file. It is calculated for one graphics card so far; with several cards or on a unified-memory machine `--system-ram` ends with exit 2.

`npx fitllm --top --gpu 4060 --system-ram 32` lists every catalog model that runs this way next to the ones that fit on the card.

Some 2026 models also carry a lookup table of tens of gigabytes. llama.cpp reads the rows it needs from the file, so the table takes neither card memory nor RAM, but it needs a fast SSD. The answer names its size:

```bash
$ npx fitllm "Qwen3.8-Flash-Next" --gpu 4060 --system-ram 96
✓ RUNS WITH SYSTEM RAM — Qwen3.8-Flash-Next on RTX 4060 (8GB) + 96 GB of RAM @ Q4_K_M, 8K tokens
  card 7.1 / 8 GB · RAM 75.3 of weights + 10 for the system and other programs = 85.3 / 96 GB
  the experts of 48 of 48 layers stay in RAM (llama.cpp picks this by itself; to set it: --n-cpu-moe 48). Slower than a model that fits on the card.
  32.8 GB of the file (a lookup table) is read from disk while it runs, so keep it on a fast SSD.
```

**How it is counted:** the card keeps the cache, the buffers and everything that is not an expert, plus room for the expert weights llama.cpp copies to the card while it reads your prompt (up to one layer). The size of every expert layer is read from the header of the file we count, or of the file you paste. If the largest public file of the same name needs more RAM or does not fit the card at all, the answer names it: poolside's Laguna S 2.1 Q4_K_M, which is also Ollama's, keeps its last 8 layers in 16-bit and needs 82 GB of RAM next to an RTX 4090, bartowski's 57. When a header cannot be read we use an upper bound and say so. RAM holds the moved experts and the token table plus 10 GB for the system and other programs, the rule [Strata](https://github.com/Niko1221/Strata/blob/main/terminal/setup.py#L8529-L8548) publishes.

**What it was checked against (2026-12-31):** 72 splits of six models that llama.cpp calculated itself (`llama-fit-params`): the weights on the card agree within 51 MiB, those in RAM within 2 MiB, and our card total is never below and at most 1.2 GiB above, because we always keep room for two expert tensors. Eight more models with every expert layer in RAM (16 results) are never below either. The upper bound for unread files was compared with the real layer sizes of 207 public GGUF files of 30 models. It holds for all but three whose last layers are about twice as large or more, Laguna S 2.1 Q4_K_M from poolside and from Ollama and Ollama's Inkling 2 Mini, and for those the layer sizes are on our list. And 51 public runs kept experts in RAM. The reports leave out how much RAM those PCs had, so we asked with 64 GB: we answer 45 with "runs", and by our count the other 6 fit on the card alone. The data is in [`test/fixtures`](test/fixtures), the checks in `test/system-ram.test.mjs`.

**Limits:** one graphics card and llama.cpp only. No whole-card reading of such a run has been compared yet. Because we round to the safe side, `--n-cpu-moe` can be a few layers higher than what llama.cpp picks. We do not predict speed.

All figures are estimates — real usage varies with the runtime (MLX/Ollama/llama.cpp), OS state, and quantization scheme.

## Conformance vectors

[`vectors/fit-vectors-v1.json`](vectors/fit-vectors-v1.json) pins **91 language-neutral test vectors** (exact KV bytes, per-token costs, cache and buffer bytes on one card and on a Mac, expert layers in system RAM, fit verdicts) derived by hand from official `config.json` values — e.g. *"Gemma 4 31B at 262,144 ctx, bf16 = exactly 22,313,697,280 bytes"*. **Any implementation in any language conforms if every vector passes** — run ours with `node vectors/run.mjs`.

**Why this matters:** the formulas are easy to copy; a verified answer key is not. If you port this engine to Python, Rust or Go, you don't become an untrusted fork — pass the vectors and you're a **conformant implementation of the same standard**. Port the engine, keep the vectors.

## The Fit Census — every model × every device, one truth table

[`census/`](census/README.md) holds **21,892 verdicts** (52 models incl. draft tier × 107 GPUs/Macs × quant tiers) computed by this engine — as CSV/JSON you can import, chart or cite. Cards with the same memory share rows; [`census/devices.csv`](census/devices.csv) says which rows to read for each of the 146 graphics cards. It comes with a starter matrix ("biggest model that fits comfortably per device"). Regenerate it yourself: `npm run census`. Real-world measurements land next to predictions via [`fixtures/`](fixtures/README.md) PRs — **predicted vs. measured, in public.**

## Embed a fit badge

Show whether a model runs on given hardware — live from the engine, one line in any README or model card:

```markdown
![fits](https://img.shields.io/endpoint?url=https%3A%2F%2Ffitllm.run%2Fapi%2Fbadge%3Fmodel%3DGLM-4.7-Flash%26gpu%3D4090)
```

![fits](https://img.shields.io/endpoint?url=https%3A%2F%2Ffitllm.run%2Fapi%2Fbadge%3Fmodel%3DGLM-4.7-Flash%26gpu%3D4090)

Params: `model` (name, fuzzy), `gpu` (name, fuzzy) **or** `ram` (GB, Apple unified memory), optional `quant` (GGUF tier / 4|8|16), `ctx`, `kv`. Verdict color: green fits · yellow tight · red won't fit.

**Why embed it?** The #1 question under every model card and local-AI tutorial is *"will it run on my machine?"* The badge answers it **live from the engine** — recomputed when the data updates, not a stale claim frozen into your README. If you publish models or write guides: one line replaces a whole FAQ paragraph and cuts the "it OOM'd on my 8GB card" issues before they're filed.

## Ask your AI assistant (MCP)

The engine runs as a public **MCP server** at `https://fitllm.run/api/mcp` — connect it once and your assistant answers *"can I run X on my Y?"* with this engine's math instead of guessing from stale training data.

- **Claude** (web / desktop / mobile): Settings → Connectors → **Add custom connector** → paste `https://fitllm.run/api/mcp`
- **Claude Code**: `claude mcp add --transport http fitllm https://fitllm.run/api/mcp`
- **Cursor / Windsurf**: add to `mcp.json` → `{ "mcpServers": { "fitllm": { "url": "https://fitllm.run/api/mcp" } } }`
- **ChatGPT**: Settings → Apps → Advanced → Developer mode → add MCP server (Plus/Pro)

Tools: `check_llm_fit` (verdict + full memory breakdown + fix suggestion — supports multi-GPU rigs like `"RTX 5090 + RTX 3090"`), `what_fits_on_hardware` (ranked list for your machine), `list_supported`. Resources: `fitllm://models`, `fitllm://hardware`, `fitllm://census`, `fitllm://engine`. **Intentionally open**: read-only, stateless, no auth, no secrets — every call is a pure function of public data.

Listed on: [official MCP registry](https://registry.modelcontextprotocol.io) (`run.fitllm/fitllm`) · [Glama](https://glama.ai/mcp/connectors/run.fitllm/fitllm) · [mcp.so](https://mcp.so/servers/fitllm) · [Smithery](https://smithery.ai/server/click6067/fitllm)

## For agents & scripts — plain HTTP API

No MCP client? One GET, no auth, no key — JSON by default, plain text for curl:

```bash
curl 'https://fitllm.run/api/check?model=gemma%204%2031b&gpu=4090'
# multi-GPU rigs: gpu=5090%2B3090 · Mac: ram=64 · usage: curl https://fitllm.run/api/check
```

Open data: the full **Fit Census** (21,892 verdicts, **CC0**) at [fitllm.run/data](https://fitllm.run/data) and on [Hugging Face Datasets](https://huggingface.co/datasets/click6067/fitllm-fit-census). Try the engine in-browser: [HF Space demo](https://huggingface.co/spaces/click6067/fitllm).

## Principles

**No ads. No login. No affiliate links. Output is never for sale.** Fit is a *winnable*, verifiable claim; raw tok/s is not — so this engine refuses speed predictions rather than dress a guess as precision.

## Help calibrate

Ran a model and measured real peak memory? **[Report a measurement](../../issues/new?template=measurement.yml)** — it improves the estimates for everyone.

## Built by

[yongha](https://yonghakim.com) — [GitHub](https://github.com/click6067-ship-it). Powers [fitllm.run](https://fitllm.run).

## License

MIT © click6067-ship-it
