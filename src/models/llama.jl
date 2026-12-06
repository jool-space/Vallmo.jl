# models/llama.jl — Llama (Llama 2 / 3 / 3.1 / 3.2 / 3.3) as plain array code,
# under the contract of model.jl.
#
#   weights    `tree(st).model`, plus `lm_head` where untied
#   config     a `Llama.Config`, `config(cj; Ctx)` (checkpoint.jl)
#   states     one (K, V) pair per layer, each (Dh, Hkv, Ctx, B)
#
# Standard GQA Transformer: pre-RMSNorm (weighed by w), full-head RoPE (with
# optional Llama-3 smooth frequency scaling), causal KV cache, SwiGLU MLP.

module Llama

using Einops
import ..wide, ..residual, ..silu, ..linear, ..rms, ..tree, ..content_text, ..zeroed, ..write_kv!, ..write_paged_kv!, ..paged_attention, ..layer_states, ..paging
import ..trunk!, ..head, ..with_ctx, ..states, ..kv_pool_layers, ..seq_states, ..model_weights, ..embedding, ..chat_prompt, ..register_family!

Base.@kwdef struct Config
    D::Int
    L::Int
    eps::Float32
    Dh::Int
    Hq::Int
    Hkv::Int
    inter::Int
    theta::Float64
    rope_factor::Float64
    low_freq_factor::Float64
    high_freq_factor::Float64
    orig_ctx::Int
    tied::Bool
    eos::Int32
    Ctx::Int
end

function config(cj; Ctx)
    tc = get(cj, "text_config", cj)
    D = Int(tc["hidden_size"])
    Hq = Int(tc["num_attention_heads"])
    Hkv = Int(get(tc, "num_key_value_heads", Hq))
    Dh = Int(get(tc, "head_dim", D ÷ Hq))
    rs = get(tc, "rope_scaling", nothing)
    is_llama3 = rs isa AbstractDict && get(rs, "rope_type", get(rs, "type", nothing)) == "llama3"
    raw_eos = something(get(cj, "eos_token_id", nothing), get(tc, "eos_token_id", nothing), 2)
    eos = Int32((raw_eos isa AbstractVector ? first(raw_eos) : raw_eos) + 1)
    tied = something(get(cj, "tie_word_embeddings", nothing), get(tc, "tie_word_embeddings", nothing), false)
    Config(;
        D,
        L = Int(tc["num_hidden_layers"]),
        eps = Float32(tc["rms_norm_eps"]),
        Dh,
        Hq,
        Hkv,
        inter = Int(tc["intermediate_size"]),
        theta = Float64(get(tc, "rope_theta", 10000.0)),
        rope_factor = is_llama3 ? Float64(rs["factor"]) : 1.0,
        low_freq_factor = is_llama3 ? Float64(rs["low_freq_factor"]) : 1.0,
        high_freq_factor = is_llama3 ? Float64(rs["high_freq_factor"]) : 4.0,
        orig_ctx = is_llama3 ? Int(rs["original_max_position_embeddings"]) : 8192,
        tied,
        eos,
        Ctx,
    )
end

with_ctx(cfg::Config, Ctx) = Config(; (k => k === :Ctx ? Ctx : getfield(cfg, k) for k in fieldnames(Config))...)

function model_weights(tensors, cfg::Config)
    whole = tree(tensors)
    lm = whole.model
    cfg.tied ? lm : merge(lm, (; lm_head = whole.lm_head))
end

embedding(w, ::Config) = w.embed_tokens.weight

function states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; L, Dh, Hkv, Ctx) = cfg
    T = eltype(like)
    Tuple((K = alloc(l, T, Dh, Hkv, Ctx, B), V = alloc(l, T, Dh, Hkv, Ctx, B)) for l in 1:L)
end

function kv_pool_layers(cfg::Config, like::AbstractArray; page_size::Int, num_pages::Int, alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; L, Dh, Hkv) = cfg
    T = eltype(like)
    Tuple((K = alloc(l, T, Dh, page_size * num_pages, Hkv), V = alloc(l, T, Dh, page_size * num_pages, Hkv)) for l in 1:L)
end

seq_states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...)) =
    Tuple((;) for _ in 1:cfg.L)

rmsnorm(x, w, eps) = eltype(x).(rms(x, eps) .* wide(w))

function mlp(w, x)
    gate = linear(w.gate_proj.weight, x)
    up = linear(w.up_proj.weight, x)
    linear(w.down_proj.weight, silu.(gate) .* up)
end

# ── attention ────────────────────────────────────────────────────────────────

function llama3_inv_freq(j, r, theta, factor, low_f, high_f, orig_ctx)
    f = theta ^ -(j / r)
    wavelen = 2π / f
    low = orig_ctx / low_f
    high = orig_ctx / high_f
    smooth = (orig_ctx / wavelen - low_f) / (high_f - low_f)
    Float32(ifelse(wavelen > low, f / factor,
            ifelse(wavelen < high, f, (1 - smooth) * (f / factor) + smooth * f)))
end

function rope(x, positions, cfg)
    r = cfg.Dh ÷ 2
    p = @rearrange(positions .- 1, "t b -> 1 1 t b")
    angle = if cfg.rope_factor == 1.0
        Float32.(cfg.theta .^ .-((0:r-1) ./ r)) .* p
    else
        llama3_inv_freq.(0:r-1, r, cfg.theta, cfg.rope_factor, cfg.low_freq_factor, cfg.high_freq_factor, cfg.orig_ctx) .* p
    end
    c = cos.(angle)
    s = sin.(angle)
    a = x[1:r, :, :, :]
    b = x[r+1:2r, :, :, :]
    vcat(a .* c .- b .* s, b .* c .+ a .* s)
end

function attention!(state, w, cfg, x, positions, pg = nothing)
    (; Dh) = cfg
    q = rope(@rearrange(linear(w.q_proj.weight, x), "(d h) t b -> d h t b"; d = Dh), positions, cfg)
    k = rope(@rearrange(linear(w.k_proj.weight, x), "(d h) t b -> d h t b"; d = Dh), positions, cfg)
    v = @rearrange(linear(w.v_proj.weight, x), "(d h) t b -> d h t b"; d = Dh)

    (; K, V) = state
    o = if pg === nothing
        write_kv!(K, k, positions)
        write_kv!(V, v, positions)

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
    linear(w.o_proj.weight, @rearrange(o, "d h t b -> (d h) t b"))
end

# ── the model ────────────────────────────────────────────────────────────────

function trunk!(w, cfg::Config, states, tokens, positions)
    layers, pg = layer_states(states), paging(states)
    x = w.embed_tokens.weight[:, tokens]
    for (i, layer) in enumerate(w.layers)
        h = attention!(layers[i], layer.self_attn, cfg, rmsnorm(x, layer.input_layernorm.weight, cfg.eps), positions, pg)
        x = residual(x, h)
        x = residual(x, mlp(layer.mlp, rmsnorm(x, layer.post_attention_layernorm.weight, cfg.eps)))
    end
    x
end

unembedding(w, cfg::Config) = cfg.tied ? w.embed_tokens.weight : w.lm_head.weight
head(w, cfg::Config, x) = @einsum(unembedding(w, cfg), wide(rmsnorm(x, w.norm.weight, cfg.eps)), "d v, d ... -> v ...")

# ── chat ─────────────────────────────────────────────────────────────────────

# Llama 3 instruct template.
function chat_prompt(::Config, messages; _...)
    io = IOBuffer()
    print(io, "<|begin_of_text|>")
    for m in messages
        print(io, "<|start_header_id|>", m["role"], "<|end_header_id|>\n\n",
              content_text(m["content"]), "<|eot_id|>")
    end
    print(io, "<|start_header_id|>assistant<|end_header_id|>\n\n")
    String(take!(io))
end

register_family!(Llama, "llama"; architectures = ("LlamaForCausalLM",))

end
