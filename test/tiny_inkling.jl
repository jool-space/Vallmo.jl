# A tiny random Inkling 2 Loop checkpoint, built in memory in the (config
# dict, tensor dict) form `open_checkpoint` yields, under the real checkpoint's
# names and orientations (its row-major shapes reversed): six layers in blocks
# of two, a core of two run twice, full attention at layers 1, 3 and 5
# (0-based) and a window shorter than the tests' prompts.

using Random

function tiny_inkling_checkpoint(;
    D = 32, H = 4, Hkv = 2, Dh = 8, d_rel = 4, extent = 6, window = 4, convK = 4,
    experts = 6, chosen = 2, inter = 16, rank = 4, vocab = 60, padded = 64,
    L = 6, block = 2, core = (2, 4), passes = 2, full = (1, 3, 5),
    eos = 7, rng = MersenneTwister(0),
)
    r(std, dims...) = randn(rng, Float32, dims...) .* Float32(std)
    near1(dims...) = 1 .+ r(0.1, dims...)
    st = Dict{String,Array}()
    p = "model.llm."
    st[p * "embed.weight"] = r(1, D, padded)
    st[p * "embed_norm.weight"] = near1(D)
    st[p * "norm.weight"] = near1(D)
    st[p * "unembed.weight"] = r(1.5 / sqrt(D), D, padded)
    st[p * "attn_res.output_query"] = r(1, D)
    ncore = core[2] - core[1]
    st[p * "middle_cycle_cross_pass_queries"] = r(1, D, 2ncore)
    st[p * "middle_cycle_cross_pass_kv_queries"] = r(1, D, 2ncore)
    for i in 0:L-1
        l = p * "layers.$i."
        sliding = !(i in full)
        i > 0 && (st[p * "attn_res.attn_queries.$(i-1)"] = sliding ? r(1, D) : r(1, D, 3))
        st[p * "attn_res.mlp_queries.$i"] = r(1, D)
        st[l * "attn.wq_du.weight"] = r(0.3, D, H * Dh)
        st[l * "attn.wk_dv.weight"] = r(0.3, D, Hkv * Dh)
        st[l * "attn.wv_dv.weight"] = r(1 / sqrt(D), D, Hkv * Dh)
        st[l * "attn.wo_ud.weight"] = r(1 / sqrt(H * Dh), H * Dh, D)
        st[l * "attn.gate_attn.weight"] = r(1 / sqrt(D), D, H * Dh)
        st[l * "attn.attn_sink_proj.weight"] = r(1 / sqrt(D), D, H)
        st[l * "attn.wr_du.weight"] = r(0.3, D, H * d_rel)
        st[l * "attn.rel_logits_proj.proj"] = r(0.7, extent, d_rel)
        st[l * "attn.q_l2_clip.scale"] = near1(Dh, H)
        st[l * "attn.rel_l2_clip.scale"] = near1(d_rel, H)
        if sliding
            st[l * "attn_norm.weight"] = near1(D)
            st[l * "attn.k_sconv.weight"] = r(0.4, convK, 1, Hkv * Dh)
            st[l * "attn.v_sconv.weight"] = r(0.4, convK, 1, Hkv * Dh)
        else
            for x in ("q", "k", "v")
                st[l * "$(x)_input_norm.weight"] = near1(D)
            end
            for x in ("k", "v")
                st[l * "attn.$(x)_sconv.static_w"] = r(0.4, Hkv * Dh, convK)
                st[l * "attn.$(x)_sconv.weight_proj"] = r(0.3 / sqrt(D), D, Hkv * convK)
            end
        end
        st[l * "attn_sconv.weight"] = r(0.4, convK, 1, D)
        st[l * "mlp_sconv.weight"] = r(0.4, convK, 1, D)
        st[l * "mlp_norm.weight"] = near1(D)
        st[l * "mlp.gate.weight"] = r(1 / sqrt(D), D, experts)
        st[l * "mlp.gate.bias"] = r(0.3, experts)
        st[l * "mlp.experts.w13_weight"] = r(1.5 / sqrt(D), D, 2inter, experts)
        st[l * "mlp.experts.w2_weight"] = r(0.5 / sqrt(inter), inter, D, experts)
        if core[1] <= i < core[2]
            for c in ("attn", "k", "v", "mlp")
                st[l * "controllers.$c.down_weight"] = r(1 / sqrt(2D), 2D, rank)
                st[l * "controllers.$c.forget_weight"] = r(0.7 / sqrt(rank), rank, D)
                st[l * "controllers.$c.gain_weight"] = r(0.7 / sqrt(rank), rank, D)
            end
        end
    end
    cj = Dict{String,Any}(
        "model_type" => "inkling2_loop",
        "eos_token_id" => eos,
        "text_config" => Dict{String,Any}(
            "hidden_size" => D, "rms_norm_eps" => 1e-6, "num_hidden_layers" => L,
            "num_attention_heads" => H, "num_key_value_heads" => Hkv, "head_dim" => Dh,
            "swa_num_attention_heads" => H, "swa_num_key_value_heads" => Hkv, "swa_head_dim" => Dh,
            "sliding_window_size" => window, "d_rel" => d_rel, "rel_extent" => extent,
            "qk_l2_clip_threshold" => 2.0, "rel_l2_clip_threshold" => 1.5,
            "log_scaling_n_floor" => 2, "log_scaling_alpha" => 0.25,
            "sconv_kernel_size" => convK, "n_layers_per_attn_res_block" => block,
            "n_routed_experts" => experts, "num_experts_per_tok" => chosen, "route_scale" => 2.0,
            "mlp_gate_softcap" => 2.0, "mlp_up_softcap" => 3.0, "final_logit_softcapping" => 5.0,
            "vocab_size" => padded, "unpadded_vocab_size" => vocab,
            "local_layer_ids" => [i for i in 0:L-1 if !(i in full)],
            "loop_config" => Dict{String,Any}("core_start" => core[1], "core_end" => core[2],
                                              "num_passes" => passes, "gate_rank" => rank),
        ),
    )
    return cj, st
end
