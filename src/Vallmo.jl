module Vallmo

# Checkpoints: safetensors and GGUF read in place, into the tree of weights
# the model takes.
include("safetensors/safetensors.jl")
include("gguf/gguf.jl")
include("microscaling.jl")
include("checkpoint.jl")
include("gguf/llamacpp.jl")
public safetensors, GGUF, open_checkpoint, config

# The model corpus, as plain array code.
include("chat.jl")
include("model.jl")
public forward!, loss, chat_prompt, prompt_cache_prefix, reply_channels

# Generation on the model, run by a backend: eager here, Tempest and Reactant
# as package extensions (ext/).
include("engine.jl")
include("paging.jl")
public Model, load, states, on_device, prefill!, prefill, decode!, generate, synchronize
public KVPool, DenseKV, PagedKV, PagedSequence, PagedBatch, release!, reset!, fork_sequence, match_prefix!, clear_prefix_cache!, checkpoint_prefix!, cached_snapshots
public Backend, Eager, TempestBackend, ReactantBackend

end
