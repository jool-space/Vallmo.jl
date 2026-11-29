# model.jl — the models as array code. These files name no compiler and no
# device: what they say runs as it is on any arrays, which in Float64 on the
# CPU is the reference, and it is what a compiler is handed. Shapes are
# spelled with Einops, so each line names the axes it moves.
#
# A family of models is a module of its own (qwen35.jl, inkling2.jl) with a
# type of config, `config(cj; Ctx)` of checkpoint.jl choosing the family from
# the checkpoint's `model_type`. Every family meets one contract, by methods
# of the functions below on its config:
#
#     forward!(weights, config, states, tokens, positions) -> tokens
#     states(config, B, like) -> the empty states of B sequences
#     model_weights(tensors, config) -> weights, from the checkpoint's tensors
#     embedding(weights, config) -> the array inputs and states are made like
#
#   weights    the checkpoint's own tree, as the family's `model_weights`
#              takes it from the tensors
#   states     what the family keeps between calls, each array of B
#              sequences, made empty by `states`: arrays of the kind of
#              `like` (an `Array`, a `CuArray`) in the precision its family
#              says
#   tokens     (T, B) Int32, 1-based: T tokens of each of B sequences
#   positions  (T, B) Int32, 1-based: where in its sequence's context each
#              token sits
#
# `forward!` returns the greedy next token of each sequence, (B,) Int32, after
# the last of its tokens, and leaves in `states` the states after them: the
# states are the one thing it writes, each where it is. One token is a decode
# step; T tokens into empty states are a prefill; T tokens at later positions
# into kept states are a prefill resumed. The sequences of a batch share
# nothing but the weights, and each reads its states up to its own position.
#
# The batch is the last axis of every array that has one.

using Einops
using Statistics: mean

function forward! end
function trunk! end
function head end
function with_ctx end
function states end
function model_weights end
function embedding end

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
    # The log of the softmax, its largest logit taken out first as the
    # attention's is, read at the row of the token that follows.
    z = logits .- @reduce(maximum, logits, "v t b -> 1 t b")
    logp = z .- log.(@reduce(sum, exp.(z), "v t b -> 1 t b"))
    follows = axes(logits, 1) .== @rearrange(tokens[2:end, :], "t b -> 1 t b")
    -sum(ifelse.(follows, logp, zero(eltype(logp)))) / ((T - 1) * B)
end

# The prompt lengths the engine prefills a sequence in, a call each, longest
# first and ending in 1; a family whose cost a token does not fall with a
# longer call says shorter ones.
prefill_chunks(config) = (64, 16, 1)

# Numerics, as one rule: what is held in memory and what a product reads
# are in the weights' element type (the residual stream and what its norms
# return, the caches and the conv state, a projection's input), and the
# arithmetic between them (norms and their sums, the softmax, the gates, the
# delta rule) is at least Float32. In Float32 and Float64 it changes nothing;
# in BFloat16, Julia would otherwise compute every pointwise step in BFloat16.
# A gate is a function of a number, which it widens as the norms widen arrays.
wide(x::Number) = promote_type(typeof(x), Float32)(x)
wide(x::AbstractArray) = wide.(x)
residual(x, h) = eltype(x).(x .+ h)

silu(x) = (y = wide(x); y / (1 + exp(-y)))
sigmoid(x) = 1 / (1 + exp(-wide(x)))
softplus(x) = log1p(exp(wide(x)))

# The checkpoint's linears are (in, out). A linear reads its input in the
# weights' element type and returns in it, accumulating wider.
linear(W, x) = @einsum(W, eltype(W).(x), "i o, i ... -> o ...")

# Along the first axis: x over its root mean square, and x at unit length.
rms(x, eps) = (y = wide(x); y ./ sqrt.(@reduce(mean, abs2.(y), "d ... -> 1 ...") .+ eps))
unit(x) = (y = wide(x); y ./ sqrt.(@reduce(sum, abs2.(y), "d ... -> 1 ...") .+ 1.0f-6))

include("qwen35.jl")
include("inkling2.jl")
