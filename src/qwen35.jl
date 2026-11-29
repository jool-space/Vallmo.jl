# qwen35.jl — Qwen3.5 as array code, under the contract of model.jl.
#
#     forward!(weights, config, states, tokens, positions) -> tokens
#
#   weights    the checkpoint's own tree, `tree(st).model.language_model`
#   config     a `Qwen35.Config`, `config(cj; Ctx)` (checkpoint.jl)
#   states     one per layer, in the layers' order, each of B sequences
#              (`states(config, B, like)` makes them empty):
#                attention  (K, V)     each (Dh, Hkv, Ctx, B)
#                DeltaNet   (S, conv)  S (DkL, DvL, HvL, B); conv (n, convK, B),
#                                      the conv's last convK inputs,
#                                      n = 2·DkL·HkL + DvL·HvL
#   tokens     (T, B) Int32, 1-based: T tokens of each of B sequences
#   positions  (T, B) Int32, 1-based: where in its sequence's context each
#              token sits
#
# It returns the greedy next token of each sequence, (B,) Int32, after the
# last of its tokens, and leaves in `states` the states after them: the states
# are the one thing it writes, each where it is, a cache at its sequence's
# positions. One token is a decode step; T tokens into empty states are a
# prefill; T tokens at later positions into kept states are a prefill resumed.
#
# The sequences of a batch share nothing but the weights. Each has its own
# states and its own positions, and reads its cache up to its own position,
# so sequences of different lengths step together. Every (t, b) is a token of
# its sequence: a batch steps T tokens of each. test/model.jl holds each
# sequence of a batch to itself alone, and the three uses to each other.
#
# Axes, by the letters the patterns use: `t` tokens, `b` the batch's
# sequences, `c` the cache's positions, `d` a head's features, `h` heads, `g`
# the query heads that share a key head, `i` and `o` a linear's inputs and
# outputs. The batch is the last axis of every array that has one.

module Qwen35

using Einops
using Statistics: mean
import ..wide, ..residual, ..silu, ..sigmoid, ..softplus, ..linear, ..rms, ..unit, ..tree
import ..forward!, ..trunk!, ..head, ..with_ctx, ..states, ..model_weights, ..embedding

# What the model reads of a checkpoint's config, under the names its code
# uses. `Ctx` is not the checkpoint's: it is how many positions the caches
# hold, chosen where the model is loaded.
Base.@kwdef struct Config
    D::Int
    eps::Float32
    Dh::Int
    Hq::Int
    Hkv::Int
    rot_half::Int
    theta::Float64
    DkL::Int
    HkL::Int
    DvL::Int
    HvL::Int
    convK::Int
    inter::Int
    # A config is constants: a compiler takes an array among a call's
    # arguments for an input it traces.
    layer_types::Tuple{Vararg{String}}
    tied::Bool
    eos::Int32
    Ctx::Int
end

function config(cj; Ctx)
    tc = cj["text_config"]
    rope = tc["rope_parameters"]
    tied = something(get(cj, "tie_word_embeddings", nothing), get(tc, "tie_word_embeddings", nothing), false)
    Config(;
        D = Int(tc["hidden_size"]),
        eps = Float32(tc["rms_norm_eps"]),
        Dh = Int(tc["head_dim"]),
        Hq = Int(tc["num_attention_heads"]),
        Hkv = Int(tc["num_key_value_heads"]),
        rot_half = Int(tc["head_dim"] * rope["partial_rotary_factor"]) ÷ 2,
        theta = Float64(rope["rope_theta"]),
        DkL = Int(tc["linear_key_head_dim"]),
        HkL = Int(tc["linear_num_key_heads"]),
        DvL = Int(tc["linear_value_head_dim"]),
        HvL = Int(tc["linear_num_value_heads"]),
        convK = Int(tc["linear_conv_kernel_dim"]),
        inter = Int(tc["intermediate_size"]),
        layer_types = Tuple(String.(tc["layer_types"])),
        tied,
        eos = Int32(tc["eos_token_id"] + 1),
        Ctx,
    )
end

with_ctx(cfg::Config, Ctx) = Config(; (k => k === :Ctx ? Ctx : getfield(cfg, k) for k in fieldnames(Config))...)

# The model's weights among a checkpoint's tensors: the language model's, and
# beside it the head where the checkpoint has one apart from its embedding
# (the 27B; the 4B ties them), under the checkpoint's own name for it, `lm_head`.
function model_weights(tensors, cfg::Config)
    whole = tree(tensors)
    lm = whole.model.language_model
    cfg.tied ? lm : merge(lm, (; lm_head = whole.lm_head))
end

# The array the states and the inputs are made like: where the weights are,
# in the stream's element type.
embedding(w, ::Config) = w.embed_tokens.weight

# The states of B sequences, empty, as the header lays them out: arrays of
# the kind of `like` (an `Array`, a `CuArray`), the caches and the conv's
# inputs in its element type, the delta rule's S at least in Float32, as the
# rule below computes it.
function states(cfg::Config, B, like::AbstractArray)
    (; Dh, Hkv, Ctx, DkL, HkL, DvL, HvL, convK, layer_types) = cfg
    zeroed(T, dims...) = fill!(similar(like, T, dims), zero(T))
    low, high = eltype(like), promote_type(eltype(like), Float32)
    n = 2DkL * HkL + DvL * HvL
    Tuple(kind == "full_attention" ?
        (K = zeroed(low, Dh, Hkv, Ctx, B), V = zeroed(low, Dh, Hkv, Ctx, B)) :
        (S = zeroed(high, DkL, DvL, HvL, B), conv = zeroed(low, n, convK, B))
        for kind in layer_types)
end

# Qwen's norm weighs by 1 + w.
rmsnorm(x, w, eps) = eltype(x).(rms(x, eps) .* (1 .+ wide(w)))

function mlp(w, x)
    gate = linear(w.gate_proj.weight, x)
    up = linear(w.up_proj.weight, x)
    linear(w.down_proj.weight, silu.(gate) .* up)
end

# ── attention ────────────────────────────────────────────────────────────────

# The first 2r features of each head, r = `rot_half`, turned in pairs
# (j, j + r) by the token's position times the j-th frequency. Text has one
# position stream, so Qwen's interleaved mrope is this.
function rope(x, positions, cfg)
    r = cfg.rot_half
    # The frequencies stay one broadcast over the range, which runs where the
    # positions are, rather than an array built apart from them.
    p = @rearrange(positions .- 1, "t b -> 1 1 t b")
    angle = Float32.(cfg.theta .^ .-((0:r-1) ./ r)) .* p
    c = cos.(angle)
    s = sin.(angle)
    a = x[1:r, :, :, :]
    b = x[r+1:2r, :, :, :]
    vcat(a .* c .- b .* s, b .* c .+ a .* s, x[2r+1:end, :, :, :])
end

# `q_proj` gives each query head its query and then its output gate. Keys and
# values are written into the state's caches at the tokens' positions, each
# sequence at its own, and each query reads its sequence's cache up to its own
# position, which is causality and the cache's length at once.
function attention!(state, w, cfg, x, positions)
    (; Dh, eps) = cfg
    qg = @rearrange(linear(w.q_proj.weight, x), "(d s h) t b -> d s h t b"; d = Dh, s = 2)
    q = rope(rmsnorm(qg[:, 1, :, :, :], w.q_norm.weight, eps), positions, cfg)
    gate = qg[:, 2, :, :, :]
    k = @rearrange(linear(w.k_proj.weight, x), "(d h) t b -> d h t b"; d = Dh)
    k = rope(rmsnorm(k, w.k_norm.weight, eps), positions, cfg)
    v = @rearrange(linear(w.v_proj.weight, x), "(d h) t b -> d h t b"; d = Dh)

    # Each sequence writes its tokens at its own positions. Were an array of
    # Cartesian indices built from traced positions taken by every compiler,
    # this would be one statement, each token's place its (position,
    # sequence): `at = CartesianIndex.(positions, @rearrange(axes(positions,
    # 2), "b -> 1 b")); K[:, :, at] .= k`.
    (; K, V) = state
    for b in axes(positions, 2)
        K[:, :, positions[:, b], b:b] = k[:, :, :, b:b]
        V[:, :, positions[:, b], b:b] = v[:, :, :, b:b]
    end

    # The scores read the queries in the cache's type, as the rule has a
    # product's operands. The output's product reads the softmax as it is: p
    # rounded would be another model, its division no longer the product's.
    scores = @einsum(K, eltype(K).(q), "d h c b, d (g h) t b -> c g h t b") ./ sqrt(Float32(Dh))
    seen = axes(K, 3) .<= @rearrange(positions, "t b -> 1 1 1 t b")
    scores = ifelse.(seen, scores, typemin(eltype(scores)))
    p = exp.(scores .- @reduce(maximum, scores, "c g h t b -> 1 g h t b"))
    p = p ./ @reduce(sum, p, "c g h t b -> 1 g h t b")
    o = @einsum(V, p, "d h c b, c g h t b -> d (g h) t b") .* sigmoid.(gate)
    linear(w.o_proj.weight, @rearrange(o, "d h t b -> (d h) t b"))
end

# ── gated DeltaNet ───────────────────────────────────────────────────────────

# One token of the delta rule, a state S (i, j) to each value head of each
# sequence: it decays, is corrected toward v along k by β, and is read along q.
function delta_step(S, q, k, v, decay, β)
    S = S .* @rearrange(decay, "h b -> 1 1 h b")
    δ = @rearrange(β, "h b -> 1 h b") .* (v .- @einsum(S, k, "i j h b, i h b -> j h b"))
    S = S .+ @einsum(k, δ, "i h b, j h b -> i j h b")
    S, @einsum(S, q, "i j h b, i h b -> j h b")
end

function delta_rule(S, q, k, v, decay, β)
    outputs = []
    for t in axes(q, 3)
        S, o = delta_step(S, q[:, :, t, :], k[:, :, t, :], v[:, :, t, :], decay[:, t, :], β[:, t, :])
        push!(outputs, o)
    end
    @rearrange(stack(outputs), "j h b t -> j h t b"), S
end

# `in_proj_qkv` gives the channels q | k | v, which a depthwise causal conv
# mixes with the convK - 1 inputs before each token: the state's `conv` holds
# the last convK inputs, the newest last, and is left holding the last of
# these, as `S` is left as the delta rule leaves it. Each value head reads the
# key head it shares with HvL ÷ HkL - 1 others.
function deltanet!(state, w, cfg, x)
    (; DkL, HkL, DvL, HvL, convK, eps) = cfg
    T = size(x, 2)
    inputs = hcat(state.conv, linear(w.in_proj_qkv.weight, x))
    windows = stack((inputs[:, j+1:j+T, :] for j in 1:convK); dims = 2)
    kernel = @rearrange(w.conv1d.weight, "k 1 n -> n k")
    y = silu.(@einsum(kernel, windows, "n k, n k t b -> n t b"))
    state.conv .= inputs[:, end-convK+1:end, :]

    nq = DkL * HkL
    r = HvL ÷ HkL
    q = @rearrange(y[1:nq, :, :], "(d h) t b -> d h t b"; d = DkL)
    k = @rearrange(y[nq+1:2nq, :, :], "(d h) t b -> d h t b"; d = DkL)
    v = @rearrange(y[2nq+1:end, :, :], "(d h) t b -> d h t b"; d = DvL)
    q = @repeat(unit(q) ./ sqrt(Float32(DkL)), "d h t b -> d (r h) t b"; r)
    k = @repeat(unit(k), "d h t b -> d (r h) t b"; r)

    a = linear(w.in_proj_a.weight, x)
    b = linear(w.in_proj_b.weight, x)
    decay = exp.(.-exp.(w.A_log) .* softplus.(a .+ w.dt_bias))
    o, S = delta_rule(state.S, q, k, v, decay, sigmoid.(b))
    state.S .= S

    z = @rearrange(linear(w.in_proj_z.weight, x), "(d h) t b -> d h t b"; d = DvL)
    gated = rms(o, eps) .* w.norm.weight .* silu.(z)
    linear(w.out_proj.weight, @rearrange(gated, "d h t b -> (d h) t b"))
end

# ── the model ────────────────────────────────────────────────────────────────

# The layers: the residual stream after the last of them, (D, T, B), each
# column what the model holds of its sequence after that token.
function trunk!(w, cfg::Config, states, tokens, positions)
    x = w.embed_tokens.weight[:, tokens]
    for (i, layer) in enumerate(w.layers)
        xn = rmsnorm(x, layer.input_layernorm.weight, cfg.eps)
        if cfg.layer_types[i] == "full_attention"
            h = attention!(states[i], layer.self_attn, cfg, xn, positions)
        else
            h = deltanet!(states[i], layer.linear_attn, cfg, xn)
        end
        x = residual(x, h)
        x = residual(x, mlp(layer.mlp, rmsnorm(x, layer.post_attention_layernorm.weight, cfg.eps)))
    end
    x
end

# The head: each column of the stream scored against every token, the logits
# of the token that follows it. Its weight is the embedding where the
# checkpoint ties the two (the 4B) and the checkpoint's own where it does not
# (the 27B). The logits are scored wide: in the stream's type, near ties would tie.
unembedding(w, cfg::Config) = cfg.tied ? w.embed_tokens.weight : w.lm_head.weight
head(w, cfg::Config, x) = @einsum(unembedding(w, cfg), wide(rmsnorm(x, w.norm.weight, cfg.eps)), "d v, d ... -> v ...")

function forward!(w, cfg::Config, states, tokens, positions)
    logits = head(w, cfg, trunk!(w, cfg, states, tokens, positions)[:, end, :])
    # Each sequence's token is the row of its column's largest logit.
    Int32.(vec(mapslices(argmax, logits; dims = 1)))
end

end
