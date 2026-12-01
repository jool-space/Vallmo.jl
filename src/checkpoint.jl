# checkpoint.jl — opening a checkpoint (safetensors directory or GGUF) and
# dispatching its `model_type` / `architectures` to the registered model family.

struct FamilyEntry
    mod::Module
    architectures::Union{Nothing, Tuple{Vararg{String}}}
end

const FAMILIES = Dict{String, Vector{FamilyEntry}}()
const GGUF_ADAPTERS = Dict{String, Any}()

"""
    register_family!(mod, model_types...; architectures = nothing)

Register model family module `mod` for HuggingFace `config.json` `model_type`
strings. When `architectures` is given, checkpoints that declare an
`"architectures"` list must include one of them (preventing e.g. a draft model
sharing a base `model_type` from misloading).
"""
function register_family!(mod::Module, model_types::String...; architectures = nothing)
    archs = architectures === nothing ? nothing : Tuple(String.(architectures))
    entry = FamilyEntry(mod, archs)
    for mt in model_types
        entries = get!(() -> FamilyEntry[], FAMILIES, mt)
        any(e -> e.mod === mod && e.architectures == archs, entries) || push!(entries, entry)
    end
    mod
end

register_gguf!(arch::String, adapter) = (GGUF_ADAPTERS[arch] = adapter)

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
        adapter = get(GGUF_ADAPTERS, arch, nothing)
        adapter === nothing && error("$path: unsupported GGUF architecture $(repr(arch))")
        return adapter(g)
    end
    return JSON.parsefile(joinpath(path, "config.json")), SafeTensors(checkpoint_shards(path))
end

# The family of models a checkpoint's config names, by its `model_type`
# (and `architectures` when present).
function family(cj)
    mt = get(cj, "model_type", nothing)
    if mt === nothing && haskey(cj, "text_config")
        mt = get(cj["text_config"], "model_type", nothing)
    end
    entries = get(FAMILIES, mt, nothing)
    entries === nothing && error("unsupported model_type $(repr(mt))")
    archs = get(cj, "architectures", nothing)
    if archs !== nothing && !isempty(archs)
        for e in entries
            e.architectures !== nothing && any(in(e.architectures), archs) && return e.mod
        end
        for e in entries
            e.architectures === nothing && return e.mod
        end
        error("unsupported architectures $(repr(archs)) for model_type $(repr(mt))")
    end
    length(entries) == 1 && return only(entries).mod
    for e in entries
        e.architectures === nothing && return e.mod
    end
    error("ambiguous model_type $(repr(mt)) without architectures")
end

# What the model reads of a checkpoint's config, as its family's type of
# config. `Ctx` is not the checkpoint's: it is how many positions the caches
# hold, chosen where the model is loaded.
config(cj; Ctx) = family(cj).config(cj; Ctx)
