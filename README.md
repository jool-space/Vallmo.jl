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
- **`cli/`** — the `vallmo` app: `vallmo chat` opens Poppy with the Vallmo persona. `vallmo serve` ran the previous engine's server and does not run on this one.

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
