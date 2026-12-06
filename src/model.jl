# model.jl — the model corpus contract, shared math primitives, and the
# inference/training entry points (`forward!`, `loss`). These files name no
# compiler and no device: what they say runs as it is on plain `Array`s (which
# in Float64 on the CPU is the reference), on GPU arrays, and compiled by
# Tempest or Reactant. Shapes are spelled with Einops, so each line names the
# axes it moves.
#
# Each family of models lives in its own file under `src/models/` as a module
# with its own `Config` type, registers its HF `model_type` strings via
# `register_family!`, and meets one contract by methods dispatching on its
# config:
#
#   Required:
#     config(cj; Ctx)                                  -> Config
#     with_ctx(cfg, Ctx)                               -> Config
#     model_weights(tensors, cfg)                      -> weights tree
#     embedding(weights, cfg)                          -> array states/inputs match
#     states(cfg, B, like)                             -> empty states of B sequences
#     trunk!(weights, cfg, states, tokens, positions)  -> residual stream (D, T, B)
#     head(weights, cfg, x)                            -> logits (V, ...)
#
#   Optional (defaults here and in chat.jl):
#     prefill_chunks(cfg)                              -> (64, 16, 1)
#     chat_prompt(cfg, messages; options...)           -> String
#     reply_channels(cfg)                              -> (start = :content, markers = ())
#
#   Shared across every family (defined once below):
#     forward!(weights, cfg, states, tokens, positions) -> (B,) Int32 greedy next tokens
#     loss(weights, cfg, tokens)                        -> mean cross-entropy scalar
#
#   tokens     (T, B) Int32, 1-based: T tokens of each of B sequences
#   positions  (T, B) Int32, 1-based: where in its sequence's context each token sits
#
# The batch is the last axis of every array that has one.

using Einops
using Statistics: mean

function trunk! end
function head end
function with_ctx end
function states end
function kv_pool_layers end
function seq_states end
function model_weights end
function embedding end

# Paged KV inference states over a shared physical page pool. `layers` mirrors
# `states(cfg, B, like)`, except each full-attention layer holds shared 3D pools
# `K, V :: (Dh, P * Np, Hkv)` (hybrid states such as DeltaNet's `(S, conv)` and
# Inkling-2's sliding-window rings and short convs stay per-sequence).
# `block_table` is `(Mp, B) Int32` (1-based physical page indices; unused slots
# point at the reserved scratch page `Np`), `slots` is `(T, B) Int32` (1-based
# flat slots in `1:(P * Np)`; padded/idle tokens point at the scratch page).
struct PagedStates{L, BT, SL}
    layers::L
    block_table::BT
    slots::SL
    page_size::Int
end

layer_states(s) = s
layer_states(s::PagedStates) = s.layers
paging(::Any) = nothing
paging(s::PagedStates) = (block_table = s.block_table, slots = s.slots, page_size = s.page_size)

zeroed(like::AbstractArray, T, dims...) = fill!(similar(like, T, dims), zero(T))

# Default unpadded prefill chunk sizes (used by Eager; compiled backends that
# support padded remainders default to `(256, 1)` in engine.jl).
prefill_chunks(config) = (64, 16, 1)

# ── shared entry points ──────────────────────────────────────────────────────

# Number of valid (positions > 0) tokens per sequence in a (T, B) positions matrix.
valid_counts(positions) = vec(sum(positions .> 0; dims = 1))

# Gather the last valid token's hidden state per sequence: (D, T, B) -> (D, B).
function gather_last(x, positions)
    size(x, 2) == 1 && return x[:, 1, :]
    D, T, B = size(x)
    last_t = max.(valid_counts(positions), 1)
    lin = reshape(1:D, D, 1) .+ reshape((last_t .- 1) .* D .+ (0:B-1) .* (D * T), 1, B)
    reshape(vec(x)[vec(lin)], D, B)
end

# Gather length-H contiguous slices starting at n_valid[b] + 1 along dim 2 of x (n, M, B).
function gather_tail(x, n_valid, H)
    n, M, B = size(x)
    t_idx = reshape(1:H, 1, H, 1) .+ reshape(n_valid, 1, 1, B)
    lin = reshape(1:n, n, 1, 1) .+ (t_idx .- 1) .* n .+ reshape((0:B-1) .* (n * M), 1, 1, B)
    reshape(vec(x)[vec(lin)], n, H, B)
end

# Write x (Dh, Hkv, T, B) into cache (Dh, Hkv, L, B) at 1-based `positions` (T, B).
# Padded entries (`positions == 0`) — and, on a ring shorter than T, entries
# older than the last L valid positions — scatter idempotently to the last
# valid slot; when a sequence has no valid tokens, its fallback reads back the
# written slot (slot 1), leaving the cache unchanged and matching a masked
# write at the fold's own key.
function write_kv!(cache, x, positions; ring::Bool = false)
    Dh, Hkv, L, B = size(cache)
    T = size(x, 3)
    P = eltype(positions)
    xc = eltype(cache) === eltype(x) ? x : eltype(cache).(x)
    slot_of(p) = ring ? (mod.(p .- one(P), P(L)) .+ one(P)) : p
    offset = 0:L:((B - 1) * L)
    if T == 1
        p_last = vec(positions)
        has_valid = p_last .> 0
        slot_last = ifelse.(has_valid, slot_of(p_last), one(P))
        lin = slot_last .+ offset
        fb = reshape(reshape(cache, Dh, Hkv, L * B)[:, :, lin], Dh, Hkv, 1, B)
        x_fb = ifelse.(reshape(has_valid, 1, 1, 1, B), xc, fb)
        for b in axes(positions, 2)
            cache[:, :, slot_last[b:b], b:b] = x_fb[:, :, :, b:b]
        end
        return cache
    end
    n_valid = valid_counts(positions)
    t_last = max.(n_valid, 1)
    has_valid = n_valid .> 0
    p_last = vec(positions)[t_last .+ (0:B-1) .* T]
    slot_last = ifelse.(has_valid, slot_of(p_last), one(P))

    s = Dh * Hkv
    lin_x = reshape(1:s, Dh, Hkv, 1, 1) .+ reshape((t_last .- 1) .* s .+ (0:B-1) .* (s * T), 1, 1, 1, B)
    x_last = reshape(vec(xc)[vec(lin_x)], Dh, Hkv, 1, B)

    keep = ring ? ((positions .> 0) .& (positions .> reshape(p_last .- P(L), 1, B))) : (positions .> 0)
    slots = ifelse.(keep, slot_of(positions), reshape(slot_last, 1, B))
    x_new = ifelse.(reshape(keep, 1, 1, T, B), xc, x_last)
    lin = flatten_idx(slots .+ reshape(offset, 1, B))
    fb = reshape(reshape(cache, Dh, Hkv, L * B)[:, :, lin], Dh, Hkv, T, B)
    vals = ifelse.(reshape(has_valid, 1, 1, 1, B), x_new, fb)

    for b in axes(positions, 2)
        cache[:, :, slots[:, b], b:b] = vals[:, :, :, b:b]
    end
    cache
end

flatten_idx(x) = vec(x)

# Write x (Dh, Hkv, T, B) into a 3D paged physical pool (Dh, P * Np, Hkv) at
# 1-based flat `slots` (length T * B, or (T, B)). Storing the pool directly as
# 3D (rather than reshaping a 4D pool on write) mutates `pool` in place across
# Eager, Tempest (donated, zero staged copies), and Reactant (`reshape` on
# `TracedRArray` does not alias). Passing 1D `slots` avoids `ReshapedArray`
# index wrappers on Reactant. Padded/idle tokens (`positions == 0`) route
# `slots` to the pool's reserved scratch page so real pages stay untouched.
function write_paged_kv!(pool, x, slots)
    xc = eltype(pool) === eltype(x) ? x : eltype(pool).(x)
    idx = slots isa AbstractVector ? slots : flatten_idx(slots)
    pool[:, idx, :] = @rearrange(xc, "d h t b -> d (t b) h")
    pool
end

# Causal GQA/MHA attention over 3D paged pools K_pool, V_pool (Dh, P * Np, Hkv),
# reshaped to (Dh, P, Np, Hkv) and gathered via `block_table` (Mp, B).
# Padded queries (`positions == 0`) are zeroed after `V * p`.
# Kept as one primitive so backends (e.g. Reactant) can specialize it to a
# custom kernel or cuDNN paged SDPA without modifying any model file.
function paged_attention(K_pool, V_pool, q, positions, block_table, page_size::Int)
    Dh, total, Hkv = size(K_pool)
    Np = total ÷ page_size
    Mp = size(block_table, 1)
    K = reshape(K_pool, Dh, page_size, Np, Hkv)[:, :, block_table, :]
    V = reshape(V_pool, Dh, page_size, Np, Hkv)[:, :, block_table, :]
    scores = @einsum(K, eltype(K).(q), "d s p b h, d (g h) t b -> s p g h t b") ./ sqrt(Float32(Dh))
    seen = reshape(1:(page_size * Mp), page_size, Mp) .<= @rearrange(positions, "t b -> 1 1 1 1 t b")
    scores = ifelse.(seen, scores, typemin(eltype(scores)))
    p = exp.(scores .- @reduce(maximum, scores, "s p g h t b -> 1 1 g h t b"))
    p = p ./ @reduce(sum, p, "s p g h t b -> 1 1 g h t b")
    o = @einsum(V, p, "d s p b h, s p g h t b -> d (g h) t b")
    ifelse.(@rearrange(positions .> 0, "t b -> 1 1 t b"), o, zero(eltype(o)))
end

# Paged full attention with Inkling-2's relative-position bias and sinks.
function paged_attention_rel(K_pool, V_pool, q, r, proj, sink, positions, block_table, page_size::Int)
    Dh, total, Hkv = size(K_pool)
    Np = total ÷ page_size
    Mp = size(block_table, 1)
    K = reshape(K_pool, Dh, page_size, Np, Hkv)[:, :, block_table, :]
    V = reshape(V_pool, Dh, page_size, Np, Hkv)[:, :, block_table, :]
    key_pos = reshape(1:(page_size * Mp), page_size, Mp)
    distance = @rearrange(positions, "t b -> 1 1 t b") .- key_pos
    extent = size(proj, 1)
    profiles = proj[clamp.(distance, 0, extent - 1) .+ 1, :]
    bias = @einsum(profiles, @rearrange(r, "e (g h) t b -> e g h t b"; h = Hkv), "s p t b e, e g h t b -> s p g h t b")
    bias = ifelse.(@rearrange(distance .< extent, "s p t b -> s p 1 1 t b"), wide(bias), 0.0f0)
    scores = @einsum(K, eltype(K).(q), "d s p b h, d (g h) t b -> s p g h t b") ./ sqrt(Float32(Dh)) .+ bias
    seen = key_pos .<= @rearrange(positions, "t b -> 1 1 1 1 t b")
    scores = ifelse.(seen, scores, typemin(eltype(scores)))
    lse = logsumexp(scores; dims = (1, 2))
    o = @einsum(V, exp.(scores .- lse), "d s p b h, s p g h t b -> d (g h) t b")
    x = @rearrange(lse, "1 1 g h t b -> 1 (g h) t b") .- sink
    ex = exp.(.-abs.(x))
    scale = ifelse.(x .>= zero(eltype(x)), one(eltype(x)), ex) ./ (one(eltype(x)) .+ ex)
    ifelse.(@rearrange(positions .> 0, "t b -> 1 1 t b"), o .* scale, zero(eltype(o)))
end

# Greedy next token of each sequence after its last valid token, leaving
# `states` updated in place.
forward!(w, cfg, states, tokens, positions) =
    argmax_rows(head(w, cfg, gather_last(trunk!(w, cfg, states, tokens, positions), positions)))

# A training pass is a prefill of every sequence from its first position, so
# its caches hold the T positions it writes and then reads, and its positions
# are the tokens' rows, a broadcast that runs where the tokens are.
function loss(w, cfg, tokens)
    T, B = size(tokens)
    positions = Int32.(axes(tokens, 1) .+ zero.(tokens))
    empty = states(with_ctx(cfg, T), B, embedding(w, cfg))
    x = trunk!(w, cfg, empty, tokens, positions)
    # The last token has none after it to be scored against.
    logits = head(w, cfg, x[:, 1:end-1, :])
    # The log of the softmax, its largest logit taken out first as attention's
    # is, read at the row of the token that follows.
    z = logits .- @reduce(maximum, logits, "v t b -> 1 t b")
    logp = z .- log.(@reduce(sum, exp.(z), "v t b -> 1 t b"))
    follows = axes(logits, 1) .== @rearrange(tokens[2:end, :], "t b -> 1 t b")
    -sum(ifelse.(follows, logp, zero(eltype(logp)))) / ((T - 1) * B)
end

# ── shared math primitives ───────────────────────────────────────────────────
#
# Numerics, as one rule: what is held in memory and what a product reads are
# in the weights' element type (the residual stream and what its norms return,
# the caches and conv states, a projection's input), and the arithmetic
# between them (norms and their sums, softmax, gates, recurrences) is at least
# Float32. In Float32 and Float64 it changes nothing; in BFloat16, Julia would
# otherwise compute every pointwise step in BFloat16.
wide(x::Number) = promote_type(typeof(x), Float32)(x)
wide(x::AbstractArray) = wide.(x)
residual(x, h) = eltype(x).(x .+ h)

silu(x) = (y = wide(x); y / (1 + exp(-y)))
sigmoid(x) = 1 / (1 + exp(-wide(x)))
softplus(x) = log1p(exp(wide(x)))
softcap(x, cap) = cap * tanh(wide(x) / cap)

# Numerically stable log-sum-exp along `dims`. Backends with a fused
# online-softmax primitive (such as `Tempest.logsumexp`) specialize it.
function logsumexp(x; dims = :)
    m = maximum(x; dims)
    m .+ log.(sum(exp.(x .- m); dims))
end

# The checkpoint's linears are (in, out). `linear` reads its input in the
# weights' element type and returns in it, accumulating wider; `linear32`
# keeps both operands wide (routers, controller gates).
linear(W, x) = @einsum(W, eltype(W).(x), "i o, i ... -> o ...")
linear32(W, x) = @einsum(wide(W), wide(x), "i o, i ... -> o ...")

# Along the first axis: x over its root mean square, and x at unit length.
rms(x, eps) = (y = wide(x); y ./ sqrt.(@reduce(mean, abs2.(y), "d ... -> 1 ...") .+ eps))
unit(x) = (y = wide(x); y ./ sqrt.(@reduce(sum, abs2.(y), "d ... -> 1 ...") .+ 1.0f-6))

# Row index (1..n) from the indices returned by `findmax(x; dims = 1)`.
# Standard Julia arrays return `CartesianIndex`es; extensions for tracing
# backends whose `findmax` returns linear indices specialize `row_index`.
row_index(at, _) = getindex.(at, 1)

# Row of the largest element in each column, as (B,) Int32.
function argmax_rows(x)
    _, at = findmax(x; dims = 1)
    Int32.(vec(row_index(at, size(x, 1))))
end

# Positions of the n largest elements along the first axis, (n, ...).
# Keep the final mask unconditional so every iteration has identical shape for
# loop-rolling compilers (skipping it on k == n splits a rolled recurrence into
# mismatched Carried states in Tempest).
function topk(x, n)
    picked = Any[]
    for k in 1:n
        _, at = findmax(x; dims = 1)
        i = row_index(at, size(x, 1))
        push!(picked, i)
        x = ifelse.(axes(x, 1) .== i, typemin(eltype(x)), x)
    end
    vcat(picked...)
end

# Elements of `x` (E, ...) read along its first axis at `idx` (k, ...), using
# linear indexing so eager GPU, Tempest, and Reactant all handle it uniformly.
function gather_rows(x, idx)
    E = size(x, 1)
    tail = Base.tail(size(x))
    off = reshape((0:prod(tail)-1) .* E, 1, tail...)
    reshape(vec(x)[vec(idx .+ off)], size(idx))
end

# ── registered model families ────────────────────────────────────────────────
include("models/llama.jl")
include("models/qwen35.jl")
include("models/inkling2.jl")
