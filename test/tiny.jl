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
