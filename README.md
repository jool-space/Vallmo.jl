# Vallmo

LLM inference and training in Julia: each model written once as plain array
code, compiled by [Tempest](https://github.com/jool-space/Tempest.jl) or
[Reactant](https://github.com/EnzymeAD/Reactant.jl), or run eagerly as it is.
*Vallmo* is Swedish for poppy.

*(The earlier hand-written cuTile kernel implementation is preserved on the
`legacy` and `verify` branches.)*

## What's here

- **`src/`** — the package.
  - `model.jl` + `models/`: self-contained model families written in plain array code with [Einops](https://github.com/AntonOresten/Einops.jl), naming no compiler and no device, sharing one contract (`trunk!`, `head`, `states`, `forward!`, `loss`):
    - `models/llama.jl`: Llama 2 / 3 / 3.1 / 3.2 / 3.3 (GQA, Llama-3 smooth RoPE scaling, SwiGLU, tied/untied head).
    - `models/qwen35.jl`: Qwen3.5 (4B & 27B: hybrid full attention with partial RoPE & output gates + Gated DeltaNet linear-attention recurrence & causal conv1d).
    - `models/inkling2.jl`: Inkling 2 Loop (looped shared-weight core with cross-pass controllers, attention over depth / AttnRes, sliding-window ring KV caches, dynamic short convs, relative-position bias + sinks, top-8/128 MoE with NVFP4/MXFP8 checkpoint loading).
  - `engine.jl`: `Vallmo.Model` holds the weights and, for each call shape `(T, B)`, what a backend makes of `forward!`; `Vallmo.prefill!`, `Vallmo.decode!`, and `Vallmo.generate` run over any backend. `Eager` is built-in; `TempestBackend` and `ReactantBackend` are tiny package extensions (`ext/`).
  - Zero-copy, mmap-backed loaders for safetensors checkpoints (sharded or not), block-scaled NVFP4/MXFP8 tensors (`microscaling.jl`), and GGUF files (`gguf/llamacpp.jl`).
- **`chat/`** — Poppy, a server-agnostic chat TUI for any `/v1/chat/completions` endpoint. A poppy blooms in the terminal while the model streams.
- **`cli/`** — the `vallmo` app: `vallmo chat` opens Poppy; `vallmo serve` serves `/v1/chat/completions` over the engine (`cli/src/server.jl`) with SSE streaming, family-aware chat templates & reasoning channels, and a prefix cache on any backend (`--backend tempest`, `reactant`, `eager`, or `cpu`).

## Requirements

- Julia 1.11 or later and an NVIDIA GPU (every model also runs eagerly or compiled on the CPU).
- The [jool registry](https://github.com/jool-space/registry).
- Weights: an HF checkpoint directory (Llama 3, Qwen3.5, Inkling-2-Mini) or a BF16 Qwen3.5 GGUF.

## Running

```julia
using Vallmo
model = Vallmo.load("models/Qwen3.5-4B"; Ctx = 4096)    # eager, on the CPU
prompts = [[...], [...]]                                 # 1-based token ids
Vallmo.generate(model, prompts; max_new = 64)            # each sequence's new tokens
```

Compiled for the GPU by Tempest, with the kernel packages its plans choose among:

```julia
using Vallmo, Tempest, CUDACore, cuTile, cuBLAS, cuDNN
model = Vallmo.load("models/Qwen3.5-4B"; Ctx = 4096, backend = Vallmo.TempestBackend(CuArray))
```

or by Reactant, `using Vallmo, Reactant` and `backend = Vallmo.ReactantBackend()`.
The first call of each shape compiles `forward!` for it; subsequent calls run the compiled program (and Tempest caches compiled plans/kernels on disk for warm restarts).

## Benchmark

`bench/decode.jl` is the scoreboard: one script for every model and every backend, through the engine's interface alone. It times each shape's first call, prefill chunks, and decode steps across batch sizes, checks greedy parity where a reference is given, and appends rows to a TSV.

```sh
julia -t 4 --project=ENV bench/decode.jl tempest  models/Qwen3.5-4B --ctx 512
julia -t 4 --project=ENV bench/decode.jl reactant models/Qwen3.5-4B --ctx 512
julia -t 4 --project=ENV bench/decode.jl tempest  models/Inkling-2-Mini --ctx 512 --chunks 512,64,16,1 --batches 1
```

`ENV` is an environment with Vallmo and the backend's packages: Tempest, CUDACore, cuTile, cuBLAS and cuDNN; Reactant; or CUDA.jl (for `eager` on the GPU).
