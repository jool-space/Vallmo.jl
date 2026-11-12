module Vallmo

# Checkpoints: safetensors and GGUF read in place, into the tree of weights
# the model takes.
include("safetensors/safetensors.jl")
include("gguf/gguf.jl")
include("gguf/llamacpp.jl")
include("checkpoint.jl")
public safetensors, GGUF, open_checkpoint, config

# The model, as plain array code.
include("model.jl")
public forward!

# Generation on the model compiled by Tempest. The kernel packages are loaded
# for what they offer Tempest's plans: each runs some of a program faster,
# none is needed for it to run.
using CUDACore: CuArray
import cuTile, cuBLAS, cuDNN
include("engine.jl")
public Model, load, states, prefill!, generate

end
