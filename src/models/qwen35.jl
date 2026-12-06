# models/qwen35.jl — Qwen3.5 as array code, under the contract of model.jl.
#
#   weights    the checkpoint's own tree, `tree(st).model.language_model`
#              (or `tree(st).model` for text-only checkpoints), plus `lm_head`
#              where untied (e.g. 27B)
#   config     a `Qwen35.Config`, `config(cj; Ctx)` (checkpoint.jl)
#   states     one per layer, in the layers' order, each of B sequences:
#                attention  (K, V)     each (Dh, Hkv, Ctx, B)
#                DeltaNet   (S, conv)  S (DkL, DvL, HvL, B); conv (n, convK, B),
#                                      the conv's last convK inputs,
#                                      n = 2·DkL·HkL + DvL·HvL
#
# Axes, by the letters the patterns use: `t` tokens, `b` the batch's
# sequences, `c` the cache's positions, `d` a head's features, `h` heads, `g`
# the query heads that share a key head, `i` and `o` a linear's inputs and
# outputs. The batch is the last axis of every array that has one.

module Qwen35

using Einops
using Statistics: mean
import ..wide, ..residual, ..silu, ..sigmoid, ..softplus, ..linear, ..rms, ..unit, ..tree, ..content_text, ..zeroed, ..valid_counts, ..gather_tail, ..write_kv!, ..write_paged_kv!, ..paged_attention, ..layer_states, ..paging
import ..trunk!, ..head, ..with_ctx, ..states, ..kv_pool_layers, ..seq_states, ..model_weights, ..embedding, ..chat_prompt, ..prompt_cache_prefix, ..reply_channels, ..register_family!

# What the model reads of a checkpoint's config, under the names its code
# uses. `Ctx` is not the checkpoint's: it is how many positions the caches
# hold, chosen where the model is loaded.
Base.@kwdef struct Config{L}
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
    # A config is constants with concrete field types (Tempest traces Vector
    # fields; Reactant's type tracer rejects unbound Tuple{Vararg{T}}).
    layer_types::NTuple{L, String}
    tied::Bool
    eos::Int32
    Ctx::Int
end

function config(cj; Ctx)
    tc = get(cj, "text_config", cj)
    rope = tc["rope_parameters"]
    tied = something(get(cj, "tie_word_embeddings", nothing), get(tc, "tie_word_embeddings", nothing), false)
    layer_types = Tuple(String.(tc["layer_types"]))
    Config{length(layer_types)}(;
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
        layer_types,
        tied,
        eos = Int32(tc["eos_token_id"] + 1),
        Ctx,
    )
end

with_ctx(cfg::Config{L}, Ctx) where {L} = Config{L}(; (k => k === :Ctx ? Ctx : getfield(cfg, k) for k in fieldnames(Config))...)

# The model's weights among a checkpoint's tensors: the language model's, and
# beside it the head where the checkpoint has one apart from its embedding
# (the 27B; the 4B ties them), under the checkpoint's own name for it, `lm_head`.
function model_weights(tensors, cfg::Config)
    whole = tree(tensors)
    lm = hasproperty(whole.model, :language_model) ? whole.model.language_model : whole.model
    cfg.tied ? lm : merge(lm, (; lm_head = whole.lm_head))
end

# The array the states and the inputs are made like: where the weights are,
# in the stream's element type.
embedding(w, ::Config) = w.embed_tokens.weight

# The states of B sequences, empty: arrays of the kind of `like` (an `Array`,
# a `CuArray`), the caches and the conv's inputs in its element type, the delta
# rule's S at least in Float32, as the rule below computes it.
function states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; Dh, Hkv, Ctx, DkL, HkL, DvL, HvL, convK, layer_types) = cfg
    low, high = eltype(like), promote_type(eltype(like), Float32)
    n = 2DkL * HkL + DvL * HvL
    Tuple(kind == "full_attention" ?
        (K = alloc(l, low, Dh, Hkv, Ctx, B), V = alloc(l, low, Dh, Hkv, Ctx, B)) :
        (S = alloc(l, high, DkL, DvL, HvL, B), conv = alloc(l, low, n, convK, B))
        for (l, kind) in enumerate(layer_types))
end

function kv_pool_layers(cfg::Config, like::AbstractArray; page_size::Int, num_pages::Int, alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; Dh, Hkv, layer_types) = cfg
    low = eltype(like)
    Tuple(kind == "full_attention" ?
        (K = alloc(l, low, Dh, page_size * num_pages, Hkv), V = alloc(l, low, Dh, page_size * num_pages, Hkv)) :
        nothing
        for (l, kind) in enumerate(layer_types))
end

function seq_states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; DkL, HkL, DvL, HvL, convK, layer_types) = cfg
    low, high = eltype(like), promote_type(eltype(like), Float32)
    n = 2DkL * HkL + DvL * HvL
    Tuple(kind == "full_attention" ?
        (;) :
        (S = alloc(l, high, DkL, DvL, HvL, B), conv = alloc(l, low, n, convK, B))
        for (l, kind) in enumerate(layer_types))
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
function attention!(state, w, cfg, x, positions, pg = nothing)
    (; Dh, eps) = cfg
    qg = @rearrange(linear(w.q_proj.weight, x), "(d s h) t b -> d s h t b"; d = Dh, s = 2)
    q = rope(rmsnorm(qg[:, 1, :, :, :], w.q_norm.weight, eps), positions, cfg)
    gate = qg[:, 2, :, :, :]
    k = @rearrange(linear(w.k_proj.weight, x), "(d h) t b -> d h t b"; d = Dh)
    k = rope(rmsnorm(k, w.k_norm.weight, eps), positions, cfg)
    v = @rearrange(linear(w.v_proj.weight, x), "(d h) t b -> d h t b"; d = Dh)

    (; K, V) = state
    o = if pg === nothing
        write_kv!(K, k, positions)
        write_kv!(V, v, positions)

        # The scores read the queries in the cache's type, as the rule has a
        # product's operands. The output's product reads the softmax as it is: p
        # rounded would be another model, its division no longer the product's.
        # Compare directly against the `positions` input so compilers recognize the
        # runtime KV bound for early-exit sweeps; zero padded queries (`positions == 0`,
        # inference-only — `loss` always passes `positions >= 1`) after `V * p`.
        scores = @einsum(K, eltype(K).(q), "d h c b, d (g h) t b -> c g h t b") ./ sqrt(Float32(Dh))
        seen = axes(K, 3) .<= @rearrange(positions, "t b -> 1 1 1 t b")
        scores = ifelse.(seen, scores, typemin(eltype(scores)))
        p = exp.(scores .- @reduce(maximum, scores, "c g h t b -> 1 g h t b"))
        p = p ./ @reduce(sum, p, "c g h t b -> 1 g h t b")
        o = @einsum(V, p, "d h c b, c g h t b -> d (g h) t b")
        ifelse.(@rearrange(positions .> 0, "t b -> 1 1 t b"), o, zero(eltype(o)))
    else
        write_paged_kv!(K, k, pg.slots)
        write_paged_kv!(V, v, pg.slots)
        paged_attention(K, V, q, positions, pg.block_table, pg.page_size)
    end
    o = o .* sigmoid.(gate)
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
function deltanet!(state, w, cfg, x, positions)
    (; DkL, HkL, DvL, HvL, convK, eps) = cfg
    T = size(x, 2)
    valid = @rearrange(positions .> 0, "t b -> 1 t b")
    inputs = hcat(state.conv, linear(w.in_proj_qkv.weight, x))
    windows = stack((inputs[:, j+1:j+T, :] for j in 1:convK); dims = 2)
    kernel = @rearrange(w.conv1d.weight, "k 1 n -> n k")
    y_raw = silu.(@einsum(kernel, windows, "n k, n k t b -> n t b"))
    y = ifelse.(valid, y_raw, zero(eltype(y_raw)))
    state.conv .= gather_tail(inputs, valid_counts(positions), convK)

    nq = DkL * HkL
    r = HvL ÷ HkL
    q = @rearrange(y[1:nq, :, :], "(d h) t b -> d h t b"; d = DkL)
    k = @rearrange(y[nq+1:2nq, :, :], "(d h) t b -> d h t b"; d = DkL)
    v = @rearrange(y[2nq+1:end, :, :], "(d h) t b -> d h t b"; d = DvL)
    q = @repeat(unit(q) ./ sqrt(Float32(DkL)), "d h t b -> d (r h) t b"; r)
    k = @repeat(unit(k), "d h t b -> d (r h) t b"; r)

    a = linear(w.in_proj_a.weight, x)
    b = linear(w.in_proj_b.weight, x)
    decay_raw = exp.(.-exp.(w.A_log) .* softplus.(a .+ w.dt_bias))
    decay = ifelse.(valid, decay_raw, one(eltype(decay_raw)))
    β_raw = sigmoid.(b)
    β = ifelse.(valid, β_raw, zero(eltype(β_raw)))
    o, S = delta_rule(state.S, q, k, v, decay, β)
    state.S .= S

    z = @rearrange(linear(w.in_proj_z.weight, x), "(d h) t b -> d h t b"; d = DvL)
    gated = rms(o, eps) .* w.norm.weight .* silu.(z)
    linear(w.out_proj.weight, @rearrange(gated, "d h t b -> (d h) t b"))
end

# ── the model ────────────────────────────────────────────────────────────────

# The layers: the residual stream after the last of them, (D, T, B), each
# column what the model holds of its sequence after that token.
function trunk!(w, cfg::Config, states, tokens, positions)
    layers, pg = layer_states(states), paging(states)
    x = w.embed_tokens.weight[:, tokens]
    for (i, layer) in enumerate(w.layers)
        xn = rmsnorm(x, layer.input_layernorm.weight, cfg.eps)
        if cfg.layer_types[i] == "full_attention"
            h = attention!(layers[i], layer.self_attn, cfg, xn, positions, pg)
        else
            h = deltanet!(layers[i], layer.linear_attn, cfg, xn, positions)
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

# ── chat ─────────────────────────────────────────────────────────────────────

const EMPTY_THINK = "<think>\n\n</think>\n\n"

# Qwen3.5: `<|im_start|>role\n…<|im_end|>\n` and the assistant's header to
# go on from. History never carries thought: the template strips assistant
# think blocks. `enable_thinking = false` (or `reasoning_effort = "none"` / `0`)
# prefills an empty think block, so the model sees thinking as over and answers
# directly.
function chat_prompt(::Config, messages; enable_thinking = nothing, reasoning_effort = nothing, _...)
    thinking = if enable_thinking !== nothing
        enable_thinking === true
    elseif reasoning_effort === nothing
        true
    elseif reasoning_effort isa AbstractString
        strip(reasoning_effort) != "none"
    else
        Float64(reasoning_effort) > 0
    end
    io = IOBuffer()
    for m in messages
        text = content_text(m["content"])
        m["role"] == "assistant" && (text = replace(text, r"<think>.*?</think>\s*"s => ""))
        print(io, "<|im_start|>", m["role"], "\n", text, "<|im_end|>\n")
    end
    print(io, "<|im_start|>assistant\n")
    thinking || print(io, EMPTY_THINK)
    String(take!(io))
end

prompt_cache_prefix(::Config, prompt::AbstractString) = chopsuffix(prompt, EMPTY_THINK)

reply_channels(::Config) = (start = :content, markers = ("<think>" => :reasoning, "</think>" => :content))

register_family!(Qwen35, "qwen3_5", "qwen3_5_text";
    architectures = ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"))

end
