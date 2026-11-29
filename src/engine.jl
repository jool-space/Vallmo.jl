# engine.jl — generation on `forward!`. A `Model` holds the weights where a
# backend runs them and, for each shape of call it is given, T tokens of B
# sequences, what the backend made of `forward!` for it; `generate` runs
# prompts through it. The engine names no compiler.
#
#     model = Vallmo.load("Qwen3.5-4B"; Ctx = 4096)                # eager, on the CPU
#     model = Vallmo.load("Qwen3.5-4B"; Ctx = 4096, backend = Vallmo.TempestBackend(CuArray))
#     Vallmo.generate(model, [prompt₁, prompt₂]; max_new = 64)      # 1-based ids
#
# A prompt is prefilled alone, in chunks, into states of one sequence, which
# are then set into the batch's; the batch then decodes one token of every
# sequence a step. Prompts of different lengths need nothing more: each
# sequence decodes at its own positions (model.jl).

# ── backends ─────────────────────────────────────────────────────────────────

# A backend runs `forward!`. It is two functions, and a third with a default:
#
#   place(backend, x)              a host array as the backend's programs take
#                                  it: the weights, once, at load
#   program(backend, f, args...)   f as a callable for calls alike `args`,
#                                  made once for each call shape
#   synchronize(backend, x)        returns once what its programs write into
#                                  the arrays of x is written; a result read
#                                  back already waits for its own work, and on
#                                  one stream for all before it (the default)
#
# Eager is here. Tempest and Reactant are package extensions, loaded with
# their package (`using Vallmo, Tempest`); each adds its methods for the
# backend named below.
abstract type Backend end

place(b::Backend, x) = needs(b)
program(b::Backend, f, args...) = needs(b)
synchronize(b::Backend, x) = nothing
needs(b) = error("$(nameof(typeof(b))) needs its package: `using $(chopsuffix(string(nameof(typeof(b))), "Backend"))`")

"""
    Eager(array = Array)

`forward!` run as it is, on arrays made by `array`: `Array` for the CPU,
`CuArray` for the GPU.
"""
struct Eager{A} <: Backend
    array::A
end
Eager() = Eager(Array)
place(b::Eager, x) = b.array(x)
program(::Eager, f, args...) = f

"""
    TempestBackend(array = Array; options...)

`forward!` compiled by Tempest, `compile(forward!, args...; options...)`, on
arrays made by `array`. Needs `using Tempest`; on the GPU, also the kernel
packages Tempest's plans are to choose among (cuTile, cuBLAS, cuDNN).
"""
struct TempestBackend{A, O} <: Backend
    array::A
    options::O
end
TempestBackend(array = Array; options...) = TempestBackend(array, NamedTuple(options))
place(b::TempestBackend, x) = b.array(x)

"""
    ReactantBackend()

`forward!` compiled by Reactant's `@compile`, on Reactant's arrays, which its
programs write in place. Needs `using Reactant`.
"""
struct ReactantBackend <: Backend end

# ── the model ────────────────────────────────────────────────────────────────

"""
    Model(weights, config; backend = Eager(), chunks = prefill_chunks(config))

The model's weights, the checkpoint's tree as `forward!` reads it, placed as
`backend` takes them, its `config`, the prompt lengths it prefills in
(`chunks`, its family's by default), and the programs: what `backend` makes
of `forward!` for each shape of call, (T, B), the first time a call of that
shape is made.
"""
struct Model{W, C, B <: Backend}
    weights::W
    config::C
    backend::B
    chunks::Tuple{Vararg{Int}}
    programs::Dict{Tuple{Int, Int}, Any}
end

Model(weights, config; backend = Eager(), chunks = prefill_chunks(config)) =
    Model(weights, config, backend, Tuple(chunks), Dict{Tuple{Int, Int}, Any}())

"""
    load(path; Ctx, backend = Eager(), chunks = prefill_chunks(config))

The checkpoint at `path` (a directory or a .gguf) as a [`Model`](@ref) whose
caches hold `Ctx` positions, its weights placed as `backend` takes them.
"""
function load(path; Ctx, backend = Eager(), chunks = nothing)
    cj, tensors = open_checkpoint(path)
    cfg = config(cj; Ctx)
    weights = GC.@preserve tensors mapleaves(x -> placed(backend, x), model_weights(tensors, cfg))
    Model(weights, cfg; backend, chunks = something(chunks, prefill_chunks(cfg)))
end

# A leaf of the weights as the backend holds it; each weight's pages are asked
# for whole before it is placed (`prefetch`, safetensors.jl), and a block-scaled
# weight is placed as stored and made dense there (microscaling.jl), so its
# dense values are the only copy held.
placed(b::Backend, x) = place(b, prefetch(x))
placed(b::Backend, q::BlockScaled) = dense(mapstored(x -> place(b, prefetch(x)), q))

# An array of the host's where the weights are: tokens and positions.
on_device(m::Model, x::AbstractArray) = copyto!(similar(embedding(m.weights, m.config), eltype(x), size(x)), x)

# Empty states for B sequences alike the weights: where they are, the caches
# in their element type (`states` of model.jl).
states(m::Model, B) = states(m.config, B, embedding(m.weights, m.config))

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

`forward!` of model.jl on the model's weights, as its backend runs a call of
this shape. `tokens` and `positions` are (T, B), where the weights are.
"""
function forward!(m::Model, states, tokens, positions)
    f = get!(m.programs, size(tokens)) do
        program(m.backend, forward!, m.weights, m.config, states, tokens, positions)
    end
    f(m.weights, m.config, states, tokens, positions)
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
    prefill!(model, states, prompt; from = 0, chunks = model.chunks) -> token

A prompt of one sequence into its `states` (of one sequence), at positions
`from + 1` on, in chunks of the sizes given, each a program; returns the
token after it. From 0 the states are to be empty; from `n` they are to hold
the sequence's first `n` tokens, and the prompt goes on from there.
"""
function prefill!(m::Model, states, prompt; from = 0, chunks = m.chunks)
    from + length(prompt) <= m.config.Ctx || throw(ArgumentError("$from + $(length(prompt)) tokens do not fit Ctx = $(m.config.Ctx)"))
    at, next = 0, nothing
    for T in chunked(length(prompt), chunks)
        tokens = on_device(m, reshape(Int32.(prompt[at+1:at+T]), T, 1))
        positions = on_device(m, reshape(Int32.(from+at+1:from+at+T), T, 1))
        next = forward!(m, states, tokens, positions)
        at += T
    end
    Int32(only(Array(next)))
end

"""
    prefill(model, prompts; chunks = model.chunks) -> (states, tokens)

The states of a batch, one sequence for each of `prompts` (vectors of 1-based
token ids), after its prompt, and the token after each. Each prompt is
prefilled alone, in chunks, into states of one sequence, then set into the
batch's.
"""
function prefill(m::Model, prompts; chunks = m.chunks)
    B, Ctx = length(prompts), m.config.Ctx
    all(p -> 1 <= length(p) <= Ctx, prompts) || throw(ArgumentError("each prompt must hold 1 to Ctx = $Ctx tokens"))
    batch = states(m, B)
    one = B == 1 ? batch : states(m, 1)
    next = map(enumerate(prompts)) do (b, prompt)
        b == 1 || foreach(x -> fill!(x, zero(eltype(x))), arrays(one))
        token = prefill!(m, one, prompt; chunks)
        B == 1 || set!(batch, b, one)
        token
    end
    batch, next
end

"""
    decode!(f, model, states, next, fed; max_new, eos = model.config.eos)

Greedy decoding of a batch whose `states` hold, for each sequence b, its
first `fed[b]` tokens, and whose next token is `next[b]`: `f(b, token)` is
called with each sequence's new tokens, `next[b]` first. A sequence stops at
`eos`, which it keeps as its last token, at `max_new` tokens, or when its
cache is full; one that has stopped steps on with the batch, `f` no longer
called for it, until every sequence has stopped.
"""
function decode!(f, m::Model, states, next, fed; max_new, eos = m.config.eos)
    B, Ctx = length(next), m.config.Ctx
    last, new = collect(Int32, next), ones(Int, B)
    foreach(b -> f(b, last[b]), 1:B)
    # A sequence's last token is its token number `at(b)`, at that position.
    at(b) = fed[b] + new[b]
    stopped(b) = last[b] == eos || new[b] >= max_new || at(b) > Ctx
    tokens, positions = on_device(m, zeros(Int32, 1, B)), on_device(m, zeros(Int32, 1, B))
    while !all(stopped, 1:B)
        copyto!(tokens, reshape(last, 1, B))
        copyto!(positions, reshape(Int32.(min.(at.(1:B), Ctx)), 1, B))
        out = Array(forward!(m, states, tokens, positions))
        for b in 1:B
            stopped(b) && continue
            last[b], new[b] = out[b], new[b] + 1
            f(b, last[b])
        end
    end
    states
end

"""
    generate([f,] model, prompts; max_new, eos = model.config.eos, chunks = model.chunks)

Greedy continuations of `prompts`, each a vector of 1-based token ids,
decoded together as one batch ([`decode!`](@ref)): a vector of each
sequence's new tokens, or, given `f`, `f(b, token)` called with each new
token of sequence b as it is made.
"""
function generate(f, m::Model, prompts; max_new, eos = m.config.eos, chunks = m.chunks)
    batch, next = prefill(m, prompts; chunks)
    decode!(f, m, batch, next, length.(prompts); max_new, eos)
    nothing
end

function generate(m::Model, prompts; kw...)
    outputs = [Int32[] for _ in prompts]
    generate((b, token) -> push!(outputs[b], token), m, prompts; kw...)
    outputs
end
