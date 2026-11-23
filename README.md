# Vallmo

Qwen3.5 inference in Julia: the model written once as plain array code,
compiled by Tempest or Reactant, or run as it is.
*Vallmo* is Swedish for poppy.

## What's here

- **`src/`** — the package.
  - `model.jl`: Qwen3.5 as array code, spelled with Einops. One `forward!(weights, config, states, tokens, positions)` serves decode and prefill for a batch of sequences, each at its own positions, writing its states in place. It names no compiler and no device, and runs as it is on `Array`s.
  - `engine.jl`: `Vallmo.Model` holds the weights and, for each shape of call, what a backend makes of `forward!`; `Vallmo.generate` prefills prompts in chunks and decodes them together, greedily. The engine names no compiler: the eager backend runs `forward!` as it is, and Tempest and Reactant are package extensions (`ext/`), loaded with their package.
  - Zero-copy, mmap-backed loaders for safetensors checkpoints (sharded or not) and GGUF files, with a llama.cpp-convention GGUF adapter that maps unsloth-style BF16 GGUFs back onto the HF layout.
- **`chat/`** — Poppy, a server-agnostic chat TUI for any `/v1/chat/completions` endpoint. A poppy blooms in the terminal while the model streams.
- **`cli/`** — the `vallmo` app: `vallmo chat` opens Poppy with the Vallmo persona. `vallmo serve` is `/v1/chat/completions` over the engine (`cli/src/server.jl`): one worker, greedy, streamed, with a one-conversation prefix cache; `--backend` is `tempest` (the default), `reactant`, `eager` (CUDA) or `cpu`, its packages loaded only when serving.

## Requirements

- Julia 1.11 or later and an NVIDIA GPU (the model also runs eagerly on the CPU).
- The [jool registry](https://github.com/jool-space/registry).
- Weights: the HF `Qwen/Qwen3.5-4B` checkpoint directory, or a BF16 GGUF.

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
The first call of each shape compiles `forward!` for it, which takes from
seconds to about a minute; later calls run the compiled program.

## Benchmark

`bench/decode.jl` is the scoreboard: the same script for every backend,
through the engine's interface alone. It times each program's first call,
a chunk of 64 tokens, and a decode step at 1, 4 and 16 sequences; holds
greedy tokens to recorded ones where given; and appends a row of each to a
TSV with the backend's version, Vallmo's commit and the device.

```sh
julia --project=ENV bench/decode.jl tempest  models/Qwen3.5-4B --ctx 512
julia --project=ENV bench/decode.jl reactant models/Qwen3.5-4B --ctx 512
julia --project=ENV bench/decode.jl eager    models/Qwen3.5-4B --ctx 512 --steps 3
```

`ENV` is an environment with Vallmo and the backend's packages: Tempest,
CUDACore, cuTile, cuBLAS and cuDNN; Reactant; or CUDA.jl, whose OMEinsum
extension the model's products need eagerly on the GPU. `--reference DIR`
names `prompts.jls` and `vallmo.jls` to hold tokens to, and `--tsv FILE`
where rows go (`bench/decode.tsv`, not kept in the repository).

