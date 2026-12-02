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
function model_weights end
function embedding end

zeroed(like::AbstractArray, T, dims...) = fill!(similar(like, T, dims), zero(T))

# The prompt lengths the engine prefills a sequence in, a call each, longest
# first and ending in 1.
prefill_chunks(config) = (64, 16, 1)

# ── shared entry points ──────────────────────────────────────────────────────

# Greedy next token of each sequence after its last token, leaving `states`
# updated in place.
forward!(w, cfg, states, tokens, positions) =
    argmax_rows(head(w, cfg, trunk!(w, cfg, states, tokens, positions)[:, end, :]))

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
