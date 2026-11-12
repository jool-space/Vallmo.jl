# engine.jl — generation on `forward!`. The model file is what is compiled;
# this file is where Tempest enters. A `Model` holds the weights where they
# run and `forward!` compiled once for each shape of call it is given, T
# tokens of B sequences; `generate` runs prompts through it.
#
#     model = Vallmo.load("Qwen3.5-4B"; Ctx = 4096)
#     Vallmo.generate(model, [prompt₁, prompt₂]; max_new = 64)   # 1-based ids
#
# A prompt is prefilled alone, in chunks, into states of one sequence, which
# are then set into the batch's; the batch then decodes one token of every
# sequence a step. Prompts of different lengths need nothing more: each
# sequence decodes at its own positions (model.jl).

using Tempest: compile

"""
    Model(weights, config; compiled = true, measure = :none)

The model's weights, the checkpoint's tree as `forward!` reads it, on the
device that is to run it (arrays of its kind: `CuArray`s, or `Array`s for the
CPU), its `config`, and the programs: `forward!` compiled by Tempest for each
shape of call, (T, B), the first time a call of that shape is made, planned
with `measure` (`:none`: from estimates alone). With `compiled = false` it
runs `forward!` itself, eagerly.
"""
struct Model{W, C}
    weights::W
    config::C
    compiled::Bool
    measure::Symbol
    programs::Dict{Tuple{Int, Int}, Any}
end

Model(weights, config; compiled = true, measure = :none) =
    Model(weights, config, compiled, measure, Dict{Tuple{Int, Int}, Any}())

"""
    load(path; Ctx, array = CuArray, kw...)

The checkpoint at `path` (a directory or a .gguf) as a [`Model`](@ref) whose
caches hold `Ctx` positions, its weights copied into arrays of type `array`.
"""
function load(path; Ctx, array = CuArray, kw...)
    cj, tensors = open_checkpoint(path)
    cfg = config(cj; Ctx)
    # model.jl scores with the embedding: a head of its own is not read.
    cfg.tied || error("$path has a head apart from its embedding, which the model does not read yet")
    weights = GC.@preserve tensors mapleaves(array, tree(tensors).model.language_model)
    Model(weights, cfg; kw...)
end

# An array of the host's on the weights' device.
on_device(m::Model, x::AbstractArray) = copyto!(similar(m.weights.embed_tokens.weight, eltype(x), size(x)), x)

"""
    states(model, B)

Empty states for B sequences, on the weights' device, laid out as model.jl
states them: the caches and the conv's inputs in the weights' element type,
the delta rule's S at least in Float32, as the model computes it.
"""
function states(m::Model, B)
    (; Dh, Hkv, Ctx, DkL, HkL, DvL, HvL, convK, layer_types) = m.config
    E = m.weights.embed_tokens.weight
    zeroed(T, dims...) = fill!(similar(E, T, dims), zero(T))
    low, high = eltype(E), promote_type(eltype(E), Float32)
    n = 2DkL * HkL + DvL * HvL
    Tuple(kind == "full_attention" ?
        (K = zeroed(low, Dh, Ctx, Hkv, B), V = zeroed(low, Dh, Ctx, Hkv, B)) :
        (S = zeroed(high, DkL, DvL, HvL, B), conv = zeroed(low, n, convK, B))
        for kind in layer_types)
end

arrays(states) = Iterators.flatten(states)

# The states of one sequence set as sequence b of a batch's.
function set!(batch, b, one)
    for (x, y) in zip(arrays(batch), arrays(one))
        selectdim(x, ndims(x), b) .= selectdim(y, ndims(y), 1)
    end
    batch
end

"""
    forward!(model, states, tokens, positions)

`forward!` of model.jl on the model's weights: compiled for the call's shape,
or eagerly. `tokens` and `positions` are (T, B) on the weights' device.
"""
function forward!(m::Model, states, tokens, positions)
    f = m.compiled ? program(m, states, tokens, positions) : forward!
    f(m.weights, m.config, states, tokens, positions)
end

program(m::Model, states, tokens, positions) = get!(m.programs, size(tokens)) do
    compile(forward!, m.weights, m.config, states, tokens, positions; measure = m.measure)
end

# n cut greedily into the sizes, largest first, which must hold 1:
# 367 = 5·64 + 2·16 + 15·1.
function chunked(n, sizes)
    1 in sizes || throw(ArgumentError("chunk sizes $sizes cannot cut every length without 1"))
    out = Int[]
    for s in sort(collect(sizes); rev = true), _ in 1:n÷s
        push!(out, s)
        n -= s
    end
    out
end

"""
    prefill!(model, states, prompt; chunks = (64, 16, 1)) -> token

A prompt of one sequence into its `states` (of one sequence, empty), in
chunks of the sizes given, each a program; returns the token after it.
"""
function prefill!(m::Model, states, prompt; chunks = (64, 16, 1))
    at, next = 0, nothing
    for T in chunked(length(prompt), chunks)
        tokens = on_device(m, reshape(Int32.(prompt[at+1:at+T]), T, 1))
        positions = on_device(m, reshape(Int32.(at+1:at+T), T, 1))
        next = forward!(m, states, tokens, positions)
        at += T
    end
    Int32(only(Array(next)))
end

"""
    generate(model, prompts; max_new, eos = model.config.eos, chunks = (64, 16, 1))

Greedy continuations of `prompts`, each a vector of 1-based token ids,
decoded together as one batch: a vector of each sequence's new tokens. A
sequence stops at `eos`, which it keeps as its last token, at `max_new`
tokens, or when its cache is full; one that has stopped steps on with the
batch, its tokens no longer kept, until every sequence has stopped.
"""
function generate(m::Model, prompts; max_new, eos = m.config.eos, chunks = (64, 16, 1))
    B, Ctx = length(prompts), m.config.Ctx
    all(p -> 1 <= length(p) <= Ctx, prompts) || throw(ArgumentError("each prompt must hold 1 to Ctx = $Ctx tokens"))
    batch = states(m, B)
    one = B == 1 ? batch : states(m, 1)
    outputs = map(enumerate(prompts)) do (b, prompt)
        b == 1 || foreach(x -> fill!(x, zero(eltype(x))), arrays(one))
        next = prefill!(m, one, prompt; chunks)
        B == 1 || set!(batch, b, one)
        [next]
    end

    # A sequence's last token is its token number `fed`, at that position.
    fed(b) = length(prompts[b]) + length(outputs[b])
    stopped(b) = last(outputs[b]) == eos || length(outputs[b]) >= max_new || fed(b) > Ctx
    tokens, positions = on_device(m, zeros(Int32, 1, B)), on_device(m, zeros(Int32, 1, B))
    while !all(stopped, 1:B)
        copyto!(tokens, last.(outputs))
        copyto!(positions, min.(fed.(1:B), Ctx))
        next = Array(forward!(m, batch, tokens, positions))
        for b in 1:B
            stopped(b) || push!(outputs[b], next[b])
        end
    end
    outputs
end
