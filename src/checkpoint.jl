# A checkpoint opened, wherever it comes from: a directory (config.json and
# safetensors shards) or a llama.cpp-convention .gguf (its config made from
# the metadata, its tensors put back in the HF checkpoint's names and layout,
# gguf/llamacpp.jl). Either gives the config dict and a dict of tensors alike
# in orientation, so what reads them never asks which it was.
function open_checkpoint(path::AbstractString)
    path = expanduser(path)
    if isfile(path) && endswith(path, ".gguf")
        g = GGUF(path)
        arch = get(g.metadata, "general.architecture", nothing)
        arch == "qwen35" || error("$path: unsupported architecture $(repr(arch))")
        return llamacpp_qwen35(g)
    end
    return JSON.parsefile(joinpath(path, "config.json")), SafeTensors(checkpoint_shards(path))
end

# What the model reads of a checkpoint's config, under the names its code
# uses. `Ctx` is not the checkpoint's: it is how many positions the caches
# hold, chosen where the model is loaded.
function config(cj; Ctx)
    tc = cj["text_config"]
    rope = tc["rope_parameters"]
    tied = something(get(cj, "tie_word_embeddings", nothing), get(tc, "tie_word_embeddings", nothing), false)
    (;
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
        layer_types = String.(tc["layer_types"]),
        tied,
        eos = Int32(tc["eos_token_id"] + 1),
        Ctx,
    )
end
