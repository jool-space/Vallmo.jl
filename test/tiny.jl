# A tiny random Qwen3.5-shaped checkpoint, built in memory in the exact
# (config dict, tensor dict) form `open_checkpoint` yields, so the real
# loader builds it. Layout conventions are the checkpoint's as read by the
# safetensors reader (row-major HF shapes reversed): linears are (in, out).

using BFloat16s: BFloat16
using Random

function tiny_qwen35_checkpoint(;
    D = 256, Dh = 64, Hq = 4, Hkv = 2, rot = 0.25,
    DkL = 64, HkL = 2, DvL = 64, HvL = 4, convK = 4,
    inter = 512, vocab = 512,
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    eos = 2, rng = Random.MersenneTwister(0), scale = 0.2f0,
)
    r(dims...) = BFloat16.(randn(rng, Float32, dims...) .* scale)
    st = Dict{String,Array}()
    p = "model.language_model."
    st[p * "embed_tokens.weight"] = BFloat16.(randn(rng, Float32, D, vocab))
    st[p * "norm.weight"] = r(D)
    n = 2DkL * HkL + DvL * HvL
    for (i, lt) in enumerate(layer_types)
        l = p * "layers.$(i-1)."
        st[l * "input_layernorm.weight"] = r(D)
        st[l * "post_attention_layernorm.weight"] = r(D)
        st[l * "mlp.gate_proj.weight"] = r(D, inter)
        st[l * "mlp.up_proj.weight"] = r(D, inter)
        st[l * "mlp.down_proj.weight"] = r(inter, D)
        if lt == "full_attention"
            st[l * "self_attn.q_proj.weight"] = r(D, 2Dh * Hq)
            st[l * "self_attn.k_proj.weight"] = r(D, Dh * Hkv)
            st[l * "self_attn.v_proj.weight"] = r(D, Dh * Hkv)
            st[l * "self_attn.o_proj.weight"] = r(Dh * Hq, D)
            st[l * "self_attn.q_norm.weight"] = r(Dh)
            st[l * "self_attn.k_norm.weight"] = r(Dh)
        else
            st[l * "linear_attn.in_proj_qkv.weight"] = r(D, n)
            st[l * "linear_attn.in_proj_z.weight"] = r(D, DvL * HvL)
            st[l * "linear_attn.in_proj_a.weight"] = r(D, HvL)
            st[l * "linear_attn.in_proj_b.weight"] = r(D, HvL)
            st[l * "linear_attn.out_proj.weight"] = r(DvL * HvL, D)
            st[l * "linear_attn.conv1d.weight"] = BFloat16.(randn(rng, Float32, convK, 1, n) .* 0.3f0)
            st[l * "linear_attn.A_log"] = Float32.(randn(rng, Float32, HvL))
            st[l * "linear_attn.dt_bias"] = Float32.(randn(rng, Float32, HvL))
            st[l * "linear_attn.norm.weight"] = r(DvL)
        end
    end
    cj = Dict{String,Any}(
        "tie_word_embeddings" => true,
        "text_config" => Dict{String,Any}(
            "hidden_size" => D, "rms_norm_eps" => 1e-6, "head_dim" => Dh,
            "num_attention_heads" => Hq, "num_key_value_heads" => Hkv,
            "rope_parameters" => Dict{String,Any}("partial_rotary_factor" => rot,
                                                  "rope_theta" => 1e7),
            "linear_key_head_dim" => DkL, "linear_num_key_heads" => HkL,
            "linear_value_head_dim" => DvL, "linear_num_value_heads" => HvL,
            "linear_conv_kernel_dim" => convK, "intermediate_size" => inter,
            "layer_types" => layer_types, "eos_token_id" => eos,
        ),
    )
    return cj, st
end

# A tiny random DFlash draft shaped for the tiny target above — flat config
# with dflash_config, keys at the root (fc, hidden_norm, norm, layers.N.*),
# classic Qwen3 attention (no gate), full rope.
function tiny_dflash_checkpoint(;
    D = 256, Dh = 64, Hq = 4, Hkv = 2, inter = 384,
    layer_types = ["sliding_attention", "full_attention"],
    target_layer_ids = [0, 2], mask_id = 500,
    rng = Random.MersenneTwister(1), scale = 0.2f0,
)
    r(dims...) = BFloat16.(randn(rng, Float32, dims...) .* scale)
    st = Dict{String,Array}()
    st["fc.weight"] = r(length(target_layer_ids) * D, D)
    st["hidden_norm.weight"] = r(D)
    st["norm.weight"] = r(D)
    for i in 1:length(layer_types)
        l = "layers.$(i-1)."
        st[l * "input_layernorm.weight"] = r(D)
        st[l * "post_attention_layernorm.weight"] = r(D)
        st[l * "mlp.gate_proj.weight"] = r(D, inter)
        st[l * "mlp.up_proj.weight"] = r(D, inter)
        st[l * "mlp.down_proj.weight"] = r(inter, D)
        st[l * "self_attn.q_proj.weight"] = r(D, Dh * Hq)
        st[l * "self_attn.k_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.v_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.o_proj.weight"] = r(Dh * Hq, D)
        st[l * "self_attn.q_norm.weight"] = r(Dh)
        st[l * "self_attn.k_norm.weight"] = r(Dh)
    end
    cj = Dict{String,Any}(
        "hidden_size" => D, "rms_norm_eps" => 1e-6, "head_dim" => Dh,
        "num_attention_heads" => Hq, "num_key_value_heads" => Hkv,
        "intermediate_size" => inter,
        "rope_parameters" => Dict{String,Any}("rope_theta" => 1e7),
        "layer_types" => layer_types, "sliding_window" => 4096,
        "dflash_config" => Dict{String,Any}(
            "block_size" => 8, "mask_token_id" => mask_id,
            "target_layer_ids" => target_layer_ids),
    )
    return cj, st
end

# A tiny random DFlash2 draft: grouped dynamic convs, candidate selector,
# global is_causal=false, block_size 8-style config.
function tiny_dflash2_checkpoint(;
    D = 256, Dh = 64, Hq = 4, Hkv = 2, inter = 384,
    layer_types = ["sliding_attention", "sliding_attention"],
    target_layer_ids = [0, 2], mask_id = 500,
    convK = 2, group = 16, rank = 32, top_k = 8,
    rng = Random.MersenneTwister(2), scale = 0.2f0,
)
    r(dims...) = BFloat16.(randn(rng, Float32, dims...) .* scale)
    ng = D ÷ group
    st = Dict{String,Array}()
    st["fc.weight"] = r(length(target_layer_ids) * D, D)
    st["hidden_norm.weight"] = r(D)
    st["norm.weight"] = r(D)
    st["candidate_selector.hidden_projection.weight"] = r(D, rank)
    st["candidate_selector.predecessor_codebook"] = r(rank, 512)
    st["candidate_selector.successor_codebook"] = r(rank, 512)
    for i in 1:length(layer_types)
        l = "layers.$(i-1)."
        st[l * "input_layernorm.weight"] = r(D)
        st[l * "post_attention_layernorm.weight"] = r(D)
        st[l * "mlp.gate_proj.weight"] = r(D, inter)
        st[l * "mlp.up_proj.weight"] = r(D, inter)
        st[l * "mlp.down_proj.weight"] = r(inter, D)
        st[l * "self_attn.q_proj.weight"] = r(D, Dh * Hq)
        st[l * "self_attn.k_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.v_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.o_proj.weight"] = r(Dh * Hq, D)
        st[l * "self_attn.q_norm.weight"] = r(Dh)
        st[l * "self_attn.k_norm.weight"] = r(Dh)
        for c in ("attention_conv", "mlp_conv")
            st[l * c * ".base_kernel"] = r(D, convK, 2)
            st[l * c * ".kernel_projection.weight"] = r(D, 2convK * ng)
        end
    end
    cj = Dict{String,Any}(
        "hidden_size" => D, "rms_norm_eps" => 1e-6, "head_dim" => Dh,
        "num_attention_heads" => Hq, "num_key_value_heads" => Hkv,
        "intermediate_size" => inter, "is_causal" => false,
        "rope_parameters" => Dict{String,Any}("rope_theta" => 1e7),
        "layer_types" => layer_types, "sliding_window" => 4096,
        "dflash_config" => Dict{String,Any}(
            "block_size" => 8, "mask_token_id" => mask_id,
            "conv_kernel_size" => convK, "conv_group_size" => group,
            "selector_rank" => rank, "selector_top_k" => top_k,
            "target_layer_ids" => target_layer_ids),
    )
    return cj, st
end

# ── quantized tiny checkpoint ────────────────────────────────────────────────
# The tiny checkpoint pushed through the unsloth Qwen3.8-27B-NVFP4 recipe:
# MLPs → NVFP4 (group 16, e4m3 block scales, f32 global stored as divisor),
# attention/deltanet projections + lm_head → FP8 per-channel, everything
# else BF16. Untied so the FP8 argmax-head path is exercised. The loader
# sees the exact on-disk tensor names (`weight_packed` &c).

using Microfloats: Float8_E4M3FN

const E2M1_GRID = Float32[0, 0.5, 1, 1.5, 2, 3, 4, 6]
function e2m1_code(v::Float32)
    mag = argmin(abs.(E2M1_GRID .- abs(v))) - 1
    return UInt8(mag) | (v < 0 ? 0x8 : 0x0)
end
e2m1_val(c::UInt8) = E2M1_GRID[(c & 0x7) + 1] * (c >= 0x8 ? -1f0 : 1f0)

function quantize_fp8(w)                             # (K, M) → weight + (1, M) scale
    W = Float32.(w)
    s = BFloat16.(maximum(abs, W; dims = 1) ./ 448)
    # saturate: the BF16-rounded scale can shrink, pushing |w/s| past 448 —
    # and E4M3FN has no Inf, it wraps to NaN
    w8 = Float8_E4M3FN.(clamp.(W ./ max.(Float32.(s), 1f-20), -448, 448))
    return w8, s
end

function quantize_nvfp4(w)                           # (K, M) → packed, bscale, gscale
    W = Float32.(w)
    K, M = size(W)
    gs = Float32(2688 / max(maximum(abs, W), 1f-20))
    bs = Matrix{Float8_E4M3FN}(undef, K ÷ 16, M)
    packed = Matrix{UInt8}(undef, K ÷ 2, M)
    for j in 1:M
        for b in 1:K÷16
            r = (b-1)*16+1 : b*16
            bsf = Float8_E4M3FN(maximum(abs, view(W, r, j)) * gs / 6)
            bs[b, j] = bsf
            d = max(Float32(bsf), 1f-20)
            for i2 in 1:8
                lo = e2m1_code(W[r[2i2-1], j] * gs / d)
                hi = e2m1_code(W[r[2i2],   j] * gs / d)
                packed[(b-1)*8 + i2, j] = lo | (hi << 4)
            end
        end
    end
    return packed, bs, Float32[gs]
end

function tiny_quantized_checkpoint(; kws...)
    cj, st = tiny_qwen35_checkpoint(; kws...)
    cj["tie_word_embeddings"] = false
    cj["text_config"]["tie_word_embeddings"] = false
    st["lm_head.weight"] = copy(st["model.language_model.embed_tokens.weight"])
    for name in collect(keys(st))
        if occursin(r"mlp\.(gate|up|down)_proj\.weight$", name)
            base = name[1:end-7]                     # strip ".weight"
            packed, bs, gs = quantize_nvfp4(st[name])
            delete!(st, name)
            st[base * ".weight_packed"] = packed
            st[base * ".weight_scale"] = bs
            st[base * ".weight_global_scale"] = gs
        elseif occursin(r"(self_attn\.(q|k|v|o)_proj|in_proj_qkv|in_proj_z|out_proj)\.weight$", name) ||
               name == "lm_head.weight"
            base = name[1:end-7]
            w8, s = quantize_fp8(st[name])
            st[name] = w8
            st[base * ".weight_scale"] = s
        end
    end
    return cj, st
end
