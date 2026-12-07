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
devices(::Backend) = nothing
with_device(f, ::Backend, dev) = f()
with_device_of(f, ::Backend, x) = f()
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
    TempestBackend(array = Array; devices = nothing, options...)

`forward!` compiled by Tempest, `compile(forward!, args...; options...)`, on
arrays made by `array`. Needs `using Tempest`; on the GPU, also the kernel
packages Tempest's plans are to choose among (cuTile, cuBLAS, cuDNN).
When `devices` is given (e.g. `(0, 1, 2)`), layers and their states are
distributed across those devices and Tempest plans crossings between them.
"""
struct TempestBackend{A, D, O} <: Backend
    array::A
    devices::D
    options::O
end
function TempestBackend(array = Array; devices = nothing, options...)
    devs = if devices === nothing
        nothing
    else
        d = Tuple(Int.(devices))
        isempty(d) && throw(ArgumentError("devices must not be empty"))
        d
    end
    TempestBackend(array, devs, NamedTuple(options))
end
place(b::TempestBackend, x) = b.array(x)
devices(b::TempestBackend) = b.devices
pads_prefill(::Backend) = false
pads_prefill(::TempestBackend) = true

"""
    ReactantBackend()

`forward!` compiled by Reactant's `@compile`, on Reactant's arrays, which its
programs write in place. Needs `using Reactant`.
"""
struct ReactantBackend <: Backend end
pads_prefill(::ReactantBackend) = true

default_chunks(b::Backend, cfg) = pads_prefill(b) ? (256, 1) : prefill_chunks(cfg)

function cap_chunks(sizes, Ctx)
    1 in sizes || throw(ArgumentError("chunk sizes $sizes cannot cut every length without 1"))
    Tuple(sort!(unique(Int[min(s, Ctx) for s in sizes]); rev = true))
end

# ── the model ────────────────────────────────────────────────────────────────

"""
    Model(weights, config; backend = Eager(), chunks = default_chunks(backend, config))

The model's weights, the checkpoint's tree as `forward!` reads it, placed as
`backend` takes them, its `config`, the prompt lengths it prefills in
(`chunks`, `(256, 1)` on compiled backends and `(64, 16, 1)` on `Eager`, capped
at `config.Ctx`), and the programs: what `backend` makes of `forward!` for each
shape of call, (T, B), the first time a call of that shape is made.
"""
const ProgramKey = Tuple{Tuple{Int, Int}, Vector{Tuple{Vararg{Int}}}, Int}

struct Model{W, C, B <: Backend}
    weights::W
    config::C
    backend::B
    chunks::Tuple{Vararg{Int}}
    pad_cutoff::Base.RefValue{Int}
    programs::Dict{ProgramKey, Any}
end

Model(weights, config; backend = Eager(), chunks = default_chunks(backend, config), pad_cutoff::Int = 7) =
    Model(weights, config, backend, cap_chunks(chunks, config.Ctx), Ref(max(pad_cutoff, 1)), Dict{ProgramKey, Any}())

"""
    load(path; Ctx, backend = Eager(), chunks = default_chunks(backend, config))

The checkpoint at `path` (a directory or a .gguf) as a [`Model`](@ref) whose
caches hold `Ctx` positions, its weights placed as `backend` takes them.
"""
function load(path; Ctx, backend = Eager(), chunks = nothing)
    cj, tensors = open_checkpoint(path)
    cfg = config(cj; Ctx)
    weights = GC.@preserve tensors place_weights(backend, model_weights(tensors, cfg), cfg)
    Model(weights, cfg; backend, chunks = something(chunks, default_chunks(backend, cfg)))
end

# A leaf of the weights as the backend holds it; each weight's pages are asked
# for whole before it is placed (`prefetch`, safetensors.jl), and a block-scaled
# weight is placed as stored and made dense there (microscaling.jl), so its
# dense values are the only copy held.
placed(b::Backend, x) = place(b, prefetch(x))
function placed(b::Backend, q::BlockScaled)
    out = dense(mapstored(x -> place(b, prefetch(x)), q))
    GC.gc(false)
    out
end

function place_weights(b::Backend, w, cfg)
    devs = devices(b)
    if devs === nothing
        return mapleaves(x -> placed(b, x), w)
    elseif length(devs) == 1
        return with_device(b, only(devs)) do
            mapleaves(x -> placed(b, x), w)
        end
    end
    place_layers(b, w, devs)
end

# Distribute a model tree across `devs`: layers split evenly across `devs`,
# embeddings on `devs[1]`, final norm and head on `devs[end]`, and Inkling's
# per-layer depth queries on their layer's device.
function place_layers(b::Backend, w::Tree, devs)
    hasproperty(w, :layers) || error("cannot distribute weights without :layers across devices $devs")
    L = length(w.layers)
    n = length(devs)
    layer_dev(l) = devs[(l - 1) * n ÷ L + 1]
    on(d, x) = with_device(b, d) do
        mapleaves(y -> placed(b, y), x)
    end
    place_attn_res(ar::Tree) = Tree(NamedTuple(
        k => if k === :attn_queries
            [on(layer_dev(i + 1), q) for (i, q) in enumerate(v)]
        elseif k === :mlp_queries
            [on(layer_dev(l), q) for (l, q) in enumerate(v)]
        elseif k === :output_query
            on(devs[end], v)
        else
            on(devs[1], v)
        end for (k, v) in pairs(ar)))
    Tree(NamedTuple(
        k => if k === :layers
            [on(layer_dev(l), v[l]) for l in 1:L]
        elseif k === :attn_res && v isa Tree
            place_attn_res(v)
        elseif k in (:norm, :unembed, :lm_head)
            on(devs[end], v)
        else
            on(devs[1], v)
        end for (k, v) in pairs(w)))
end

first_leaf(t::Tree) = first_leaf(first(values(getfield(t, :fields))))
first_leaf(v::Vector{<:Union{Tree, AbstractArray}}) = first_leaf(first(v))
first_leaf(x::AbstractArray) = x

# An array of the host's where the embedding is: tokens and positions.
function on_device(m::Model, x::AbstractArray)
    emb = embedding(m.weights, m.config)
    with_device_of(m.backend, emb) do
        copyto!(similar(emb, eltype(x), size(x)), x)
    end
end

# Empty states for B sequences alike the weights: each layer's caches on its
# layer's device, in the weights' element type (`states` of model.jl).
function states(m::Model, B)
    emb = embedding(m.weights, m.config)
    if !hasproperty(m.weights, :layers)
        return with_device_of(m.backend, emb) do
            states(m.config, B, emb)
        end
    end
    layer_leaves = [first_leaf(l) for l in m.weights.layers]
    states(m.config, B, emb; alloc = (l, T, dims...) -> begin
        ref = layer_leaves[l]
        with_device_of(m.backend, ref) do
            fill!(similar(ref, T, dims), zero(T))
        end
    end)
end

collect_arrays!(out, x::AbstractArray) = (push!(out, x); out)
collect_arrays!(out, kv::DenseKV) = (push!(out, kv.K, kv.V); out)
collect_arrays!(out, kv::PagedKV) = (push!(out, kv.K, kv.V, kv.block_table, kv.slots); out)
collect_arrays!(out, ::Nothing) = out
collect_arrays!(out, s::Union{Tuple, NamedTuple}) = (foreach(x -> collect_arrays!(out, x), values(s)); out)
arrays(s) = collect_arrays!(AbstractArray[], s)

function zero_states!(m::Model, s)
    for x in arrays(s)
        with_device_of(m.backend, x) do
            fill!(x, zero(eltype(x)))
        end
    end
    s
end

function copy_states!(m::Model, to, from)
    for (x, y) in zip(arrays(to), arrays(from))
        with_device_of(m.backend, x) do
            copyto!(x, y)
        end
    end
    to
end

# The states of one sequence set as sequence b of a batch's.
function set!(m::Model, batch, b, one)
    for (x, y) in zip(arrays(batch), arrays(one))
        with_device_of(m.backend, x) do
            selectdim(x, ndims(x), b) .= selectdim(y, ndims(y), 1)
        end
    end
    batch
end

page_size_of(::Any) = 0
page_size_of(kv::PagedKV) = kv.page_size
page_size_of(s::Union{Tuple, NamedTuple}) = foldl((a, x) -> a == 0 ? page_size_of(x) : a, values(s); init = 0)

program_key(states, tokens) =
    (size(tokens), Tuple{Vararg{Int}}[size(x) for x in arrays(states)], page_size_of(states))

"""
    forward!(model, states, tokens, positions)

`forward!` of model.jl on the model's weights, as its backend runs a call of
this shape. `tokens` and `positions` are (T, B), where the weights are.
"""
function forward!(m::Model, states, tokens, positions)
    f = get!(m.programs, program_key(states, tokens)) do
        program(m.backend, forward!, m.weights, m.config, states, tokens, positions)
    end
    f(m.weights, m.config, states, tokens, positions)
end

# Cut `n` tokens into `(call_T, valid_T)` steps using `sizes` (which must hold 1).
# Full chunks (> 1) run largest-first; the final remainder `r < T_min` pads into
# `(T_min, r)` when `pad && r > pad_cutoff`, otherwise runs `r` steps of `(1, 1)`.
function prefill_steps(n, sizes; pad::Bool = false, pad_cutoff::Int = 7)
    1 in sizes || throw(ArgumentError("chunk sizes $sizes cannot cut every length without 1"))
    big = sort!(filter(>(1), unique(collect(Int, sizes))); rev = true)
    steps = Tuple{Int, Int}[]
    for s in big, _ in 1:n÷s
        push!(steps, (s, s))
        n -= s
    end
    if n > 0
        if pad && !isempty(big) && n > pad_cutoff
            push!(steps, (last(big), n))
        else
            for _ in 1:n
                push!(steps, (1, 1))
            end
        end
    end
    steps
end

# n cut greedily into the sizes, largest first, which must hold 1:
# 367 = 5·64 + 2·16 + 15·1.
chunked(n, sizes) = first.(prefill_steps(n, sizes; pad = false))

# Hooks specialized by `PagedBatch` in paging.jl; no-ops for dense states.
prepare_prefill!(::Model, states, prompt, from; prefix_cache::Bool = true) = (from, prompt)
finish_prefill!(::Model, states) = nothing
check_batch(::Any, B::Int) = nothing
finish_decode!(::Model, states) = nothing
prepare_step!(::Model, states, ::AbstractMatrix{Int32}) = states
commit_step!(::Model, states, ::AbstractMatrix{Int32}, ::AbstractMatrix{Int32}) = nothing

function step!(m::Model, states, tok_host::AbstractMatrix{Int32}, pos_host::AbstractMatrix{Int32})
    s = prepare_step!(m, states, pos_host)
    out = forward!(m, s, on_device(m, tok_host), on_device(m, pos_host))
    commit_step!(m, states, tok_host, pos_host)
    out
end

function step!(m::Model, states, tokens, positions, tok_host::AbstractMatrix{Int32}, pos_host::AbstractMatrix{Int32})
    s = prepare_step!(m, states, pos_host)
    with_device_of(m.backend, tokens) do
        copyto!(tokens, tok_host)
        copyto!(positions, pos_host)
    end
    out = forward!(m, s, tokens, positions)
    commit_step!(m, states, tok_host, pos_host)
    out
end

"""
    prefill!(model, states, prompt; from = 0, chunks = model.chunks, prefix_cache = true) -> token

A prompt of one sequence into its `states` (of one sequence), at positions
`from + 1` on, in chunks of the sizes given, each a program; returns the
token after it. On compiled backends (`pads_prefill`), a final remainder larger
than `model.pad_cutoff[]` runs as one right-padded call of the smallest
multi-token chunk in `chunks` (`positions == 0` for padded entries).
"""
function prefill!(m::Model, states, prompt; from = 0, chunks = m.chunks, prefix_cache::Bool = true)
    from + length(prompt) <= m.config.Ctx || throw(ArgumentError("$from + $(length(prompt)) tokens do not fit Ctx = $(m.config.Ctx)"))
    from, prompt = prepare_prefill!(m, states, prompt, from; prefix_cache)
    at, next = 0, nothing
    for (T, valid) in prefill_steps(length(prompt), chunks; pad = pads_prefill(m.backend), pad_cutoff = m.pad_cutoff[])
        if valid == T
            tok_host = reshape(Int32.(prompt[at+1:at+T]), T, 1)
            pos_host = reshape(Int32.(from+at+1:from+at+T), T, 1)
        else
            tok_host = fill(Int32(prompt[at+valid]), T, 1)
            tok_host[1:valid, 1] .= Int32.(prompt[at+1:at+valid])
            pos_host = zeros(Int32, T, 1)
            pos_host[1:valid, 1] .= Int32.(from+at+1:from+at+valid)
        end
        next = step!(m, states, tok_host, pos_host)
        at += valid
    end
    finish_prefill!(m, states)
    with_device_of(m.backend, next) do
        Int32(only(Array(next)))
    end
end

"""
    prefill(model, prompts; chunks = model.chunks, paged = false, pool = nothing,
            page_size = 32, num_pages = nothing, prefix_cache = true) -> (states, tokens)

The states of a batch, one sequence for each of `prompts` (vectors of 1-based
token ids), after its prompt, and the token after each. Each prompt is
prefilled alone, in chunks, into states of one sequence, then set into the
batch's. When `paged = true` or a [`KVPool`](@ref) is passed via `pool`, returns
a [`PagedBatch`](@ref) whose full-attention layers share physical KV pages
without copying caches across sequences.
"""
function prefill(m::Model, prompts; chunks = m.chunks, paged::Bool = false, pool = nothing,
                 page_size::Int = 32, num_pages = nothing, prefix_cache::Bool = true)
    if paged || pool !== nothing
        return prefill_paged(m, prompts; chunks, pool, page_size, num_pages, prefix_cache)
    end
    B, Ctx = length(prompts), m.config.Ctx
    all(p -> 1 <= length(p) <= Ctx, prompts) || throw(ArgumentError("each prompt must hold 1 to Ctx = $Ctx tokens"))
    batch = states(m, B)
    one = B == 1 ? batch : states(m, 1)
    next = map(enumerate(prompts)) do (b, prompt)
        b == 1 || zero_states!(m, one)
        token = prefill!(m, one, prompt; chunks)
        B == 1 || set!(m, batch, b, one)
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
    check_batch(states, B)
    last, new = collect(Int32, next), ones(Int, B)
    foreach(b -> f(b, last[b]), 1:B)
    # A sequence's last token is its token number `at(b)`, at that position.
    at(b) = fed[b] + new[b]
    stopped(b) = last[b] == eos || new[b] >= max_new || at(b) > Ctx
    tokens, positions = on_device(m, zeros(Int32, 1, B)), on_device(m, zeros(Int32, 1, B))
    while !all(stopped, 1:B)
        pos = Int32[stopped(b) ? 0 : at(b) for b in 1:B]
        raw = step!(m, states, tokens, positions, reshape(last, 1, B), reshape(pos, 1, B))
        out = with_device_of(m.backend, raw) do
            Array(raw)
        end
        for b in 1:B
            stopped(b) && continue
            last[b], new[b] = out[b], new[b] + 1
            f(b, last[b])
        end
    end
    finish_decode!(m, states)
    states
end

"""
    generate([f,] model, prompts; max_new, eos = model.config.eos, chunks = model.chunks,
             paged = false, pool = nothing, page_size = 32, num_pages = nothing, prefix_cache = true)

Greedy continuations of `prompts`, each a vector of 1-based token ids,
decoded together as one batch ([`decode!`](@ref)): a vector of each
sequence's new tokens, or, given `f`, `f(b, token)` called with each new
token of sequence b as it is made.
"""
function generate(f, m::Model, prompts; max_new, eos = m.config.eos, chunks = m.chunks,
                  paged::Bool = false, pool = nothing, page_size::Int = 32,
                  num_pages = nothing, prefix_cache::Bool = true)
    batch, next = prefill(m, prompts; chunks, paged, pool, page_size, num_pages, prefix_cache)
    try
        decode!(f, m, batch, next, length.(prompts); max_new, eos)
    finally
        batch isa PagedBatch && release!(batch)
    end
    nothing
end

function generate(m::Model, prompts; kw...)
    outputs = [Int32[] for _ in prompts]
    generate((b, token) -> push!(outputs[b], token), m, prompts; kw...)
    outputs
end
