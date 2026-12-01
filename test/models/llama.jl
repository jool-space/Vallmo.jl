# A tiny random Llama-3-shaped checkpoint, built in memory in the (config dict,
# tensor dict) form `open_checkpoint` yields, with Llama-3 RoPE scaling enabled.

using BFloat16s: BFloat16
using Random

function tiny_llama_checkpoint(;
    D = 128, L = 3, Hq = 4, Hkv = 2, Dh = 32, inter = 256, vocab = 256,
    eos = 2, tied = true, llama3_rope = true, rng = MersenneTwister(0), scale = 0.2f0,
)
    r(dims...) = BFloat16.(randn(rng, Float32, dims...) .* scale)
    near1(dims...) = BFloat16.(1 .+ randn(rng, Float32, dims...) .* 0.1f0)
    st = Dict{String, Array}()
    st["model.embed_tokens.weight"] = BFloat16.(randn(rng, Float32, D, vocab))
    st["model.norm.weight"] = near1(D)
    tied || (st["lm_head.weight"] = BFloat16.(randn(rng, Float32, D, vocab)))
    for i in 0:L-1
        l = "model.layers.$i."
        st[l * "input_layernorm.weight"] = near1(D)
        st[l * "post_attention_layernorm.weight"] = near1(D)
        st[l * "self_attn.q_proj.weight"] = r(D, Dh * Hq)
        st[l * "self_attn.k_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.v_proj.weight"] = r(D, Dh * Hkv)
        st[l * "self_attn.o_proj.weight"] = r(Dh * Hq, D)
        st[l * "mlp.gate_proj.weight"] = r(D, inter)
        st[l * "mlp.up_proj.weight"] = r(D, inter)
        st[l * "mlp.down_proj.weight"] = r(inter, D)
    end
    cj = Dict{String, Any}(
        "model_type" => "llama",
        "architectures" => ["LlamaForCausalLM"],
        "hidden_size" => D,
        "num_hidden_layers" => L,
        "num_attention_heads" => Hq,
        "num_key_value_heads" => Hkv,
        "head_dim" => Dh,
        "intermediate_size" => inter,
        "rms_norm_eps" => 1e-5,
        "rope_theta" => 500000.0,
        "tie_word_embeddings" => tied,
        "eos_token_id" => eos,
    )
    if llama3_rope
        cj["rope_scaling"] = Dict{String, Any}(
            "rope_type" => "llama3",
            "factor" => 32.0,
            "low_freq_factor" => 1.0,
            "high_freq_factor" => 4.0,
            "original_max_position_embeddings" => 8192,
        )
    end
    return cj, st
end
