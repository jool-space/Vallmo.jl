# A checkpoint opened, wherever it comes from: a directory (config.json and
# safetensors shards) or a llama.cpp-convention .gguf (its config made from
# the metadata, its tensors put back in the HF checkpoint's names and layout,
# gguf/llamacpp.jl). Either gives the config dict and a dict of tensors alike
# in orientation, so what reads them never asks which it was.
function open_checkpoint(path::AbstractString)
    path = expanduser(path)
    if isfile(path) && endswith(path, ".gguf")
        g = GGUF(path)
        arch = get(g.metadata, "general.architecture", nothing)
        arch == "qwen35" || error("$path: unsupported architecture $(repr(arch))")
        return llamacpp_qwen35(g)
    end
    return JSON.parsefile(joinpath(path, "config.json")), SafeTensors(checkpoint_shards(path))
end

# The family of models a checkpoint's config names, by its `model_type`.
const FAMILIES = Dict("qwen3_5" => :Qwen35, "inkling2_loop" => :Inkling2)

function family(cj)
    name = get(FAMILIES, get(cj, "model_type", nothing), nothing)
    name === nothing && error("unsupported model_type $(repr(get(cj, "model_type", nothing)))")
    getfield(@__MODULE__, name)
end

# What the model reads of a checkpoint's config, as its family's type of
# config. `Ctx` is not the checkpoint's: it is how many positions the caches
# hold, chosen where the model is loaded.
config(cj; Ctx) = family(cj).config(cj; Ctx)
