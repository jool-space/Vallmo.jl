module Vallmo

# Checkpoints: safetensors and GGUF read in place, into the tree of weights
# the model takes.
include("safetensors/safetensors.jl")
include("gguf/gguf.jl")
include("gguf/llamacpp.jl")
include("microscaling.jl")
include("checkpoint.jl")
public safetensors, GGUF, open_checkpoint, config

# The model, as plain array code.
include("model.jl")
include("chat.jl")
public forward!, loss, chat_prompt, reply_channels

# Generation on the model, run by a backend: eager here, Tempest and Reactant
# as package extensions (ext/).
include("engine.jl")
public Model, load, states, on_device, prefill!, prefill, decode!, generate, synchronize
public Backend, Eager, TempestBackend, ReactantBackend

end
