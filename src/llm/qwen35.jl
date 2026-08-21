# qwen35.jl — the model is a file. Weights are nouns (the checkpoint's own
# tree, packed once at load), forwards are verbs (kernels + matmuls).
# Decode temporaries live in a model-owned Arena: step! opens a step frame
# (residual x/xn/h), each layer a nested frame (everything else), so all
# layers share one region and every step replays the same addresses — which
# is exactly what graph capture needs, and eager gets bump-allocation and
# automatic retraction from the same code.
#
# Two layer kinds, two structs; the per-layer verbs are methods:
#   decode!(h, l, m, gen, xn; space)       — one token, arena-framed, capturable
#   forward(l, m, xn, T, B)                — prefill, eager, allocates freely
# The engine skeletons (step!/prefill!) hold what the kinds share: norm,
# residual, MLP.
#
# Checkpoint facts (Qwen3.5-4B, config.json + HF names):
#   model.language_model.{embed_tokens, norm, layers.N.*}; visual branch unread.
#   attention: Hq=16, Hkv=4, Dh=256, q_proj packs [q|gate] per head
#   (attn_output_gate), qk-norm per head, partial rope 64 dims.
#   deltanet: Dk=Dv=128, Hk=16, Hv=32, conv kernel 4, state kept Float32
#   (mamba_ssm_dtype). in_proj packs [qkv|a|b|z].
#   mrope note: mrope_interleaved sections only reassign which *position
#   stream* feeds each frequency; text-only runs have t=h=w, so the table
#   degenerates to standard rope with theta=1e7. Nothing to implement.
#   tie_word_embeddings: lm head IS the embedding — (D, vocab) K-major raw,
#   exactly lm_head_argmax!'s W. Zero-copy tie. (27B: untied, own tensor.)
#   Qwen3.8 note: there are TWO output gates and output_gate_type names only
#   one of them. It describes the deltanet gated norm — rmsnorm(out)·silu(z),
#   swish == silu — which fused_deltanet already does. The attention o-gate
#   is a separate, unconfigurable knob: o ⊙ sigmoid(gate), hardcoded in every
#   reference (sglang fused_sigmoid_mul, vLLM Qwen3NextAttention) and
#   verified here empirically — silu there produces token soup.
#   mtp_* weights (multi-token prediction) sit in the tree, unread.

using CUDACore: CUDACore, cu, CuArray, CuMatrix, CuVector
using Stiletto: Stiletto

# linear: `y = Wᵀx` with W stored (in, out) — K-major, the checkpoint's own
# orientation (and the one narrow types want). Two routes by batch width:
# small N (decode, block verify) takes the cuTile GEMV — cuBLAS gemvx
# streams at only ~175 GB/s at these K on GB10, the tile kernel at ~230;
# large N (prefill) takes cuDNN through Stiletto's jit — compiled once per
# shape signature, then a cached plan replay into the caller's buffers.
_linear!(y, Wᵀ, x) = (Stiletto.mul!(y, Wᵀ, x); nothing)
function linear!(y, x, W)
    if size(x, 2) <= GEMV_MAX_N
        gemv!(y, x, W)
    else
        Stiletto.jit(_linear!, y, PermutedDimsArray(W, (2, 1)), x)
    end
    return y
end
# quantized weights always take the tile kernel (it chunks large N itself)
linear!(y, x, W::QuantWeight) = gemv!(y, x, W)
linear(x, W) = linear!(similar(x, size(W, 2), size(x, 2)), x, W)

softplus(x) = log1p(exp(x))

# A layer is still a NamedTuple; the struct is a dispatch tag around it.
# `l.q` etc. forward through, so the verbs read the same as before.
struct AttnLayer{NT<:NamedTuple}
    w::NT
end
struct DeltaNetLayer{NT<:NamedTuple}
    w::NT
end
const Layer = Union{AttnLayer, DeltaNetLayer}
Base.getproperty(l::Layer, s::Symbol) =
    s === :w ? getfield(l, :w) : getproperty(getfield(l, :w), s)
Base.propertynames(l::Layer) = propertynames(getfield(l, :w))

struct Qwen35{CFG,E,H,NW,R,L,SP}
    cfg    :: CFG       # parsed text_config as a NamedTuple
    E      :: E         # (D, vocab) BF16 — the embedding
    head   :: H         # (D, vocab) — lm head: E itself when tied (4B),
                        #   the checkpoint's own lm_head.weight when not (9B)
    norm_w :: NW        # (D,) final norm
    rope   :: R         # (; cos, sin) :: (HALF_ROT, Ctx) Float32
    layers :: L         # Vector{Union{AttnLayer, DeltaNetLayer}} (union-split)
    space  :: SP        # Arena for decode temporaries; watermark(m.space)
                        #   measures the true per-step byte requirement
    eos    :: Int32     # 1-based
    kept   :: Vector{Any}   # verify! → commit! hand-off (see the block verify)
    tap    :: Base.RefValue{Any}   # nothing, or hidden-state taps (see dflash.jl):
                        #   (; layers, X, prefill) — verify! copies the residual
                        #   stream after layer i ∈ layers into X's row block
                        #   (persistent storage: the reader runs a round later),
                        #   prefill! parks the prompt's taps in prefill[]
end

# ── load ─────────────────────────────────────────────────────────────────────

# Source-agnostic checkpoint opening: a directory (config.json + safetensors
# shards), or a standard llama.cpp-convention .gguf (config synthesized from
# its metadata, tensors re-canonicalized to HF naming — gguf_llamacpp.jl).
# Either way: the config dict + an AbstractDict{String,Array} of tensors in
# identical orientation, so everything downstream is source-blind.
function open_checkpoint(path::AbstractString)
    path = expanduser(path)
    if isfile(path) && endswith(path, ".gguf")
        g = GGUF(path)
        arch = get(g.metadata, "general.architecture", nothing)
        arch == "qwen35" || error("$path: unsupported architecture $(repr(arch))")
        return llamacpp_qwen35(g)
    end
    return JSON.parsefile(joinpath(path, "config.json")),
           SafeTensors(checkpoint_shards(path))
end

function qwen35(dir::AbstractString; kws...)
    cj, st = open_checkpoint(dir)
    return qwen35(cj, st; kws...)
end

# The config dict + tensor dict form — what `open_checkpoint` yields, and
# what a synthetic checkpoint (tests) builds directly.
function qwen35(cj::AbstractDict, st::AbstractDict; Ctx::Int, B::Int,
                arena_bytes::Int = 64 << 20)
    tc = cj["text_config"]
    tied = something(get(cj, "tie_word_embeddings", nothing),
                     get(tc, "tie_word_embeddings", nothing), false)
    cfg = (;
        D    = Int(tc["hidden_size"]),
        eps  = Float32(tc["rms_norm_eps"]),
        Dh   = Int(tc["head_dim"]),
        Hq   = Int(tc["num_attention_heads"]),
        Hkv  = Int(tc["num_key_value_heads"]),
        rot_half = Int(tc["head_dim"] * tc["rope_parameters"]["partial_rotary_factor"]) ÷ 2,
        theta = Float64(tc["rope_parameters"]["rope_theta"]),
        DkL = Int(tc["linear_key_head_dim"]),   HkL = Int(tc["linear_num_key_heads"]),
        DvL = Int(tc["linear_value_head_dim"]), HvL = Int(tc["linear_num_value_heads"]),
        convK = Int(tc["linear_conv_kernel_dim"]),
        inter = Int(tc["intermediate_size"]),
        layer_types = String.(tc["layer_types"]),
        Ctx, B,
    )

    GC.@preserve st begin   # tree's leaves alias st's mmaps; every cu() reads them
        full = tree(st)
        w = full.model.language_model
        E = cu(w.embed_tokens.weight)                    # (D, vocab)
        head = tied ? E : proj(full.lm_head)             # untied: own tensor (maybe FP8)

        layers = map(collect(enumerate(w.layers))) do (i, lw)
            cfg.layer_types[i] == "full_attention" ?
                attn_layer(lw, cfg) : deltanet_layer(lw, cfg)
        end

        return Qwen35(cfg, E, head, cu(w.norm.weight), rope_tables(cfg), layers,
                      Arena(CuVector{UInt8}(undef, arena_bytes)),
                      Int32(tc["eos_token_id"] + 1), Any[], Ref{Any}(nothing))
    end
end

function rope_tables(cfg)
    inv_freq = Float32.(cfg.theta .^ .-((0:cfg.rot_half-1) ./ cfg.rot_half))
    angles = inv_freq * Float32.(0:cfg.Ctx-1)'           # (HALF_ROT, Ctx); col p = pos p-1
    return (; cos = cu(cos.(angles)), sin = cu(sin.(angles)))
end

# HF Conv1d weight is (dim, 1, K) row-major → raw (K, 1, dim); we want (dim, K).
conv_weight_matrix(w) = permutedims(dropdims(w; dims=2), (2, 1))

# One projection from the checkpoint tree, in whatever precision it ships:
# plain `weight` → dense BF16; `weight` + `weight_scale` → FP8 per-channel;
# `weight_packed` → NVFP4 group-16 (global scale, a divisor on disk, folded
# into the per-channel `s` as 1/gs). `proj_hcat` fuses same-scheme siblings
# the way the dense loader hcats them — weights hcat along M, channel
# scales concatenate, so each part keeps its own global scale.
scheme(t) = :weight_packed in propertynames(t) ? :nvfp4 :
            :weight_scale in propertynames(t)  ? :fp8   : :dense

proj(t) = proj_hcat(t)
function proj_hcat(ts...)
    sch = scheme(ts[1])
    @assert all(t -> scheme(t) === sch, ts)
    # CuArray, not cu(): cu is opinionated about float eltypes and would
    # promote Float8_E4M3FN to Float32 — quadrupling the bytes we quantized
    # to save and breaking the kernel dispatch.
    sch === :dense && return cu(reduce(hcat, [t.weight for t in ts]))
    sch === :fp8 && return FP8Weight(
        CuArray(reduce(hcat, [t.weight for t in ts])),
        CuArray(reduce(vcat, [Float32.(vec(t.weight_scale)) for t in ts])))
    return NVFP4Weight(
        CuArray(reduce(hcat, [t.weight_packed for t in ts])),
        CuArray(reduce(hcat, [t.weight_scale for t in ts])),
        CuArray(reduce(vcat, [fill(1f0 / Float32(t.weight_global_scale[1]),
                                   size(t.weight_packed, 2)) for t in ts])))
end

mlp_parts(mw) = (;
    Wgu = proj_hcat(mw.gate_proj, mw.up_proj),               # (D, 2I)
    Wd  = proj(mw.down_proj),                                # (I, D)
)

function attn_layer(lw, cfg)
    (; Dh, Hkv, B, Ctx) = cfg
    sa = lw.self_attn
    return AttnLayer((;
        norm1 = cu(lw.input_layernorm.weight),
        norm2 = cu(lw.post_attention_layernorm.weight),
        Wqkv = proj_hcat(sa.q_proj, sa.k_proj, sa.v_proj),
        Wo = proj(sa.o_proj),
        qw = cu(sa.q_norm.weight), kw = cu(sa.k_norm.weight),
        K_cache = CUDACore.zeros(BFloat16, Dh, Ctx, Hkv, B),
        V_cache = CUDACore.zeros(BFloat16, Dh, Ctx, Hkv, B),
        mlp = mlp_parts(lw.mlp),
    ))
end

function deltanet_layer(lw, cfg)
    (; DkL, DvL, HkL, HvL, convK, B) = cfg
    dn = lw.linear_attn
    @assert DkL == DvL                                   # slot math in decode! assumes it
    n = 2DkL * HkL + DvL * HvL                           # conv_dim: q|k|v channels
    return DeltaNetLayer((;
        norm1 = cu(lw.input_layernorm.weight),
        norm2 = cu(lw.post_attention_layernorm.weight),
        # [qkv|z] in one GEMV — 12352 total rows don't divide by DkL, so the
        # a|b tail is its own tiny GEMV.
        Wqz = proj_hcat(dn.in_proj_qkv, dn.in_proj_z),
        Wab = cu(hcat(dn.in_proj_a.weight, dn.in_proj_b.weight)),   # never quantized
        Wout = proj(dn.out_proj),
        conv_w = cu(conv_weight_matrix(dn.conv1d.weight)),
        conv_b = :bias in propertynames(dn.conv1d) ? cu(dn.conv1d.bias) : nothing,
        conv_state = CUDACore.zeros(BFloat16, n, convK, B),
        A_log = cu(Float32.(dn.A_log)), dt_bias = cu(Float32.(dn.dt_bias)),
        gnorm_w = cu(dn.norm.weight),
        S = CUDACore.zeros(Float32, DkL, DvL, HvL, B),   # mamba_ssm_dtype: float32
        mlp = mlp_parts(lw.mlp),
    ))
end

"""
    reset!(m::Qwen35)

Zero the model-level recurrent state — deltanet `S` and `conv_state` —
which carries across generations (nothing masks it). The K/V caches need
no reset: attention reads them through `positions`, and prefill overwrites
the rows it uses.
"""
function reset!(m::Qwen35)
    for l in m.layers
        if l isa DeltaNetLayer
            l.S .= 0f0
            l.conv_state .= zero(eltype(l.conv_state))
        end
    end
    return m
end

# ── the decode step (the capture target) ─────────────────────────────────────

function decode!(h, l::AttnLayer, m::Qwen35, gen, xn)
    (; eps, Dh, Hq, Hkv, B) = m.cfg
    # Slot layout of the packed GEMV output, reshaped (Dh, slots, B):
    # [q₁ g₁ q₂ g₂ … q_Hq g_Hq | k₁…k_Hkv | v₁…v_Hkv]. Kernel args must be at
    # most one wrapper over a CuArray (cuTile's device_pointer limit), so:
    # reshape the whole buffer (still a CuArray), then single strided views.
    qkv = alloc(BFloat16, Dh * (2Hq + 2Hkv), B)
    linear!(qkv, xn, l.Wqkv)
    qkv3 = reshape(qkv, (Dh, 2Hq + 2Hkv, B))
    qg, k, v = splitaxis(qkv3, (2Hq, Hkv, Hkv); dims = 2)
    q      = view(qkv3, :, 1:2:2Hq, :)     # [q|gate] interleaves per head:
    q_gate = view(qkv3, :, 2:2:2Hq, :)     #   stride-2 slots, beyond splitaxis

    qnorm_rope!(q, l.qw, m.rope.cos, m.rope.sin;
        positions = gen.positions, eps, offset = 1f0)
    knorm_rope_append!(l.K_cache, l.V_cache, k, v, l.kw,
        m.rope.cos, m.rope.sin; positions = gen.positions, eps, offset = 1f0)
    # densify q: it is a stride-2 view (gate interleave), and the decode
    # wrapper reshapes the group axis out of the head axis — only valid on
    # dense storage
    qd = alloc(BFloat16, Dh, Hq, B)
    qd .= q
    (; O) = decode_attention(qd, l.K_cache, l.V_cache; lengths = gen.positions)
    O .*= sigmoid.(q_gate)
    linear!(h, reshape(O, :, B), l.Wo)
    return
end

function decode!(h, l::DeltaNetLayer, m::Qwen35, gen, xn)
    (; eps, DkL, DvL, HkL, HvL, B) = m.cfg
    n = 2DkL * HkL + DvL * HvL
    qz = alloc(BFloat16, n + DvL * HvL, B)
    ab = alloc(BFloat16, 2HvL, B)
    linear!(qz, xn, l.Wqz)
    linear!(ab, xn, l.Wab)
    qz3 = reshape(qz, (DkL, 2HkL + 2HvL, B))
    conv_in = view(qz, 1:n, :)                       # the q|k|v slots, flat
    _, _, _, z = splitaxis(qz3, (HkL, HkL, HvL, HvL); dims = 2)
    alpha, beta = splitaxis(ab, 2)

    (; Y) = causal_conv1d(conv_in, l.conv_state, l.conv_w, l.conv_b;
        σ = silu, output_override = (; S′ = l.conv_state))       # S′ = S: in place
    conv3 = reshape(Y, (DkL, 2HkL + HvL, B))
    q, k, v = splitaxis(conv3, (HkL, HkL, HvL); dims = 2)

    (; O) = fused_deltanet_decode(q, k, v, alpha, beta, z,
        l.A_log, l.dt_bias, l.gnorm_w, l.S;
        eps, output_override = (; S′ = l.S))                     # S′ = S: in place
    linear!(h, reshape(O, :, B), l.Wout)
    return
end

function mlp!(h, mlp, cfg, xn)
    (; inter) = cfg
    N = size(xn, 2)                        # B tokens at decode, T·B for a block
    gu = alloc(BFloat16, 2inter, N)
    linear!(gu, xn, mlp.Wgu)
    gate, up = splitaxis(gu, 2)
    mid = alloc(BFloat16, inter, N)
    mid .= silu.(gate) .* up
    linear!(h, mid, mlp.Wd)
    return
end

function step!(m::Qwen35, gen)
    (; D, B, eps) = m.cfg
    scratchspace(m.space) do step          # the step frame: residual stream
        x  = alloc(BFloat16, D, B)
        xn = alloc(BFloat16, D, B)
        h  = alloc(BFloat16, D, B)
        x .= uview(m.E, :, gen.result)     # in bounds: result is a vocab id

        # Every norm rides fused with the residual add before it; layer 1's
        # norm1 has no residual before it (raw embedding), so it's the loop
        # prologue, and the final norm is the last iteration's `next_w`.
        rms_norm!((; Y = xn), x, first(m.layers).norm1; eps, offset = 1f0)

        for (i, l) in enumerate(m.layers)
            scratchspace() do              # the layer frame: all temporaries
                decode!(h, l, m, gen, xn)
                fused_add_rms_norm!((; Y = xn, X′ = x), x, h, l.norm2; eps, offset = 1f0)
                mlp!(h, l.mlp, m.cfg, xn)
            end
            next_w = i == length(m.layers) ? m.norm_w : m.layers[i+1].norm1
            fused_add_rms_norm!((; Y = xn, X′ = x), x, h, next_w; eps, offset = 1f0)
        end

        lm_head_argmax!((; Result = gen.result), xn, m.head)   # scratch: step frame
    end
    return
end

# ── the block verify (speculative decoding's capture target) ─────────────────
#
# `verify!(m, gen)` runs the block `gen.block` (T, B) — per sequence
# [last token | T−1 drafts], token t at column positions[b] + t − 1 — and
# writes the prediction at every position to `gen.preds` (T, B). Same
# discipline as step!: device-driven, arena-carved, fixed shapes; the GEMMs
# see N = T·B columns, which is the point. The engine decides acceptance
# (`accept!` → gen.lengths, positions, result) and then `commit!(m, gen)`
# advances the recurrent states to the accepted prefix.
#
# What verify! leaves where: attention K/V are written for all T tokens —
# no commit needed, next round overwrites from the new positions and
# attention reads only up to them. DeltaNet S and the conv ring are READ,
# never written (the block recurrence runs into frame scratch); commit!
# replays the recurrence over the accepted prefix in place and re-seeds the
# ring at the accepted length — a second small pass over state-sized data,
# instead of materializing T states per layer. The replay's inputs (the
# conv input/z buffer, α|β, the conv output) are carved from the frame the
# engine opens around the round and kept in `m.kept`:
#
#     scratchspace(space(m)) do
#         draft!(gen); verify!(m, gen); accept!(gen); commit!(m, gen)
#     end
#
# Arena discipline: they are carved BEFORE each layer's frame opens — the
# arena is a bump allocator, so anything carved while a nested frame is
# open sits above its mark and is retracted with it.

space(m::Qwen35) = m.space

function verify!(m::Qwen35, gen)
    (; D, B, eps) = m.cfg
    T = gen.T
    N = T * B
    empty!(m.kept)

    x  = alloc(BFloat16, D, N)
    xn = alloc(BFloat16, D, N)
    h  = alloc(BFloat16, D, N)
    x .= uview(m.E, :, vec(gen.block))     # column n = token (t, b), n = (b−1)T + t
    posN = alloc(Int32, N)                 # per-token clock: positions[b] + t − 1
    reshape(posN, T, B) .= Int32.(0:T-1) .+ transpose(gen.positions)
    klen = alloc(Int32, B)                 # keys visible to the block's last token
    klen .= gen.positions .+ Int32(T - 1)

    rms_norm!((; Y = xn), x, first(m.layers).norm1; eps, offset = 1f0)
    tap = m.tap[]
    for (i, l) in enumerate(m.layers)
        kept = keep(l, m, N)               # round-lived, carved below the layer's mark
        scratchspace() do
            verify!(h, l, m, gen, xn, posN, klen, kept)
            fused_add_rms_norm!((; Y = xn, X′ = x), x, h, l.norm2; eps, offset = 1f0)
            mlp!(h, l.mlp, m.cfg, xn)
        end
        next_w = i == length(m.layers) ? m.norm_w : m.layers[i+1].norm1
        fused_add_rms_norm!((; Y = xn, X′ = x), x, h, next_w; eps, offset = 1f0)
        # x now holds the residual stream after layer i (HF hidden_states[i]);
        # a tap copies it into persistent storage — the draft reads it NEXT
        # round, after this round's frames have retracted
        if tap !== nothing
            for (j, li) in enumerate(tap.layers)
                li == i && (uview(tap.X, (j-1)*D+1:j*D, :) .= x)
            end
        end
    end
    lm_head_argmax!((; Result = vec(gen.preds)), xn, m.head)
    return
end

keep(::AttnLayer, m::Qwen35, N) = nothing

function verify!(h, l::AttnLayer, m::Qwen35, gen, xn, posN, klen, kept)
    (; eps, Dh, Hq, Hkv, B) = m.cfg
    T = gen.T
    N = T * B
    qkv = alloc(BFloat16, Dh * (2Hq + 2Hkv), N)
    linear!(qkv, xn, l.Wqkv)
    qkv3 = reshape(qkv, (Dh, 2Hq + 2Hkv, N))
    _, k, v = splitaxis(qkv3, (2Hq, Hkv, Hkv); dims = 2)
    q = view(qkv3, :, 1:2:2Hq, :)
    qnorm_rope!(q, l.qw, m.rope.cos, m.rope.sin; positions = posN, eps, offset = 1f0)
    knorm_rope_append!(l.K_cache, l.V_cache, k, v, l.kw,
        m.rope.cos, m.rope.sin; positions = posN, eps, offset = 1f0, T)

    # attention takes queries time-second, (Dh, T, Hq, B); the projection is
    # head-second — a small permute copy each way, the gate folded into the
    # way back
    qkv4 = reshape(qkv, (Dh, 2Hq + 2Hkv, T, B))
    qT = alloc(BFloat16, Dh, T, Hq, B)
    qT .= PermutedDimsArray(view(qkv4, :, 1:2:2Hq, :, :), (1, 3, 2, 4))
    O = alloc(BFloat16, Dh, T, Hq, B)
    attention!((; O), qT, l.K_cache, l.V_cache; causal = true, k_lengths = klen)
    Og = alloc(BFloat16, Dh, Hq, T, B)
    Og .= PermutedDimsArray(O, (1, 3, 2, 4)) .*
          sigmoid.(view(qkv4, :, 2:2:2Hq, :, :))
    linear!(h, reshape(Og, :, N), l.Wo)
    return
end

# the views commit! rebuilds from the kept buffers
function deltanet_block_views(l::DeltaNetLayer, m::Qwen35, qz, ab, Y)
    (; DkL, DvL, HkL, HvL) = m.cfg
    n = 2DkL * HkL + DvL * HvL
    N = size(qz, 2)
    conv_in = view(qz, 1:n, :)
    _, _, _, z = splitaxis(reshape(qz, (DkL, 2HkL + 2HvL, N)), (HkL, HkL, HvL, HvL); dims = 2)
    alpha, beta = splitaxis(ab, 2)
    q, k, v = splitaxis(reshape(Y, (DkL, 2HkL + HvL, N)), (HkL, HkL, HvL); dims = 2)
    return (; conv_in, z, alpha, beta, q, k, v)
end

# the commit replay's inputs: the conv input/z buffer, α|β, the conv output
function keep(::DeltaNetLayer, m::Qwen35, N)
    (; DkL, DvL, HkL, HvL) = m.cfg
    n = 2DkL * HkL + DvL * HvL
    return (; qz = alloc(BFloat16, n + DvL * HvL, N),
              ab = alloc(BFloat16, 2HvL, N),
              Y  = alloc(BFloat16, n, N))
end

function verify!(h, l::DeltaNetLayer, m::Qwen35, gen, xn, posN, klen, kept)
    (; eps, DkL, DvL, HkL, HvL, B) = m.cfg
    T = gen.T
    N = T * B
    (; qz, ab, Y) = kept
    linear!(qz, xn, l.Wqz)
    linear!(ab, xn, l.Wab)
    (; conv_in, z, alpha, beta, q, k, v) = deltanet_block_views(l, m, qz, ab, Y)

    causal_conv1d_sequence!((; Y), conv_in, l.conv_w, l.conv_b;
        σ = silu, S = l.conv_state, T)                  # ring read, not written
    O = alloc(BFloat16, DvL, HvL, N)
    S′ = alloc(Float32, DkL, DvL, HvL, B)                # scratch state
    fused_deltanet_sequence!((; O, S′), q, k, v, alpha, beta, z,
        l.A_log, l.dt_bias, l.gnorm_w, l.S; T, eps)
    push!(m.kept, (; l, qz, ab, Y))
    linear!(h, reshape(O, :, N), l.Wout)
    return
end

function commit!(m::Qwen35, gen)
    (; eps) = m.cfg
    T = gen.T
    for (; l, qz, ab, Y) in m.kept
        (; conv_in, z, alpha, beta, q, k, v) = deltanet_block_views(l, m, qz, ab, Y)
        fused_deltanet_sequence!((; O = nothing, S′ = l.S), q, k, v, alpha, beta, z,
            l.A_log, l.dt_bias, l.gnorm_w, l.S; T, lengths = gen.lengths, eps)
        causal_conv1d_commit!((; S′ = l.conv_state), conv_in, l.conv_state;
            lengths = gen.lengths, T)
    end
    empty!(m.kept)
    return
end

# ── prefill (eager: allocations, permutes, and host offsets are all fine) ────

# Reference-style helpers, Float32 math. `x` is (Dh, H, T, B).
head_rmsnorm(x, w, eps) =
    Float32.(x) .* (Float32.(w) .+ 1f0) ./
        .√(sum(abs2, Float32.(x); dims=1) ./ size(x, 1) .+ eps)

function apply_rope(x, cos_t, sin_t, half)
    r = 2half
    c = reshape(cos_t, (half, 1, size(cos_t, 2), 1))
    s = reshape(sin_t, (half, 1, size(sin_t, 2), 1))
    x1 = x[1:half, :, :, :]
    x2 = x[half+1:r, :, :, :]
    return vcat(x1 .* c .- x2 .* s, x2 .* c .+ x1 .* s, x[r+1:end, :, :, :])
end

# (Dh, H, T, B) → (Dh, T, H, B), the kernels' time-second convention
tsecond(x) = permutedims(x, (1, 3, 2, 4))

function forward(l::AttnLayer, m::Qwen35, xn, T, B; offset::Int = 0)
    cos_t = @view m.rope.cos[:, offset+1:offset+T]
    sin_t = @view m.rope.sin[:, offset+1:offset+T]
    (; eps, Dh, Hq, Hkv, rot_half) = m.cfg
    qkv = linear(xn, l.Wqkv)
    Nq = 2Dh * Hq
    qg = reshape(view(qkv, 1:Nq, :), (Dh, 2, Hq, T, B))
    q  = qg[:, 1, :, :, :]                       # (Dh, Hq, T, B)
    g  = qg[:, 2, :, :, :]
    k  = reshape(qkv[Nq+1:Nq+Dh*Hkv, :], (Dh, Hkv, T, B))
    v  = reshape(qkv[Nq+Dh*Hkv+1:end, :], (Dh, Hkv, T, B))

    qr = tsecond(apply_rope(head_rmsnorm(q, l.qw, eps), cos_t, sin_t, rot_half))
    kr = tsecond(apply_rope(head_rmsnorm(k, l.kw, eps), cos_t, sin_t, rot_half))
    copyto!(view(l.K_cache, :, offset+1:offset+T, :, :), BFloat16.(kr))
    copyto!(view(l.V_cache, :, offset+1:offset+T, :, :), BFloat16.(tsecond(v)))

    # Queries are the suffix of keys — the kernel derives the causal
    # offset as k_len − q_len, so chunked (suffix) prefill is free.
    o = similar(xn, Dh, T, Hq, B)
    attention!((; O = o), BFloat16.(qr),
        view(l.K_cache, :, 1:offset+T, :, :), view(l.V_cache, :, 1:offset+T, :, :);
        causal = true)
    o .*= sigmoid.(tsecond(Float32.(g)))
    return linear(reshape(permutedims(o, (1, 3, 2, 4)), (Dh * Hq, T * B)), l.Wo)
end

function forward(l::DeltaNetLayer, m::Qwen35, xn, T, B; offset::Int = 0)
    (; eps, DkL, DvL, HkL, HvL) = m.cfg
    qz = linear(xn, l.Wqz)
    ab = linear(xn, l.Wab)
    n = 2DkL * HkL + DvL * HvL
    X = reshape(qz[1:n, :], (n, T, B))
    # A suffix's conv window crosses into the prefix: the ring buffer holds
    # the last K raw prefix inputs, and the kernel reads its left context
    # from there (zeros past a shorter prefix — its own left padding). The
    # S′ seed is the new state either way.
    conv = similar(xn, n, T, B)
    causal_conv1d_sequence!((; Y = conv), X, l.conv_w, l.conv_b; σ = silu,
        S = offset == 0 ? nothing : l.conv_state, S′ = l.conv_state)
    cf = reshape(conv, (n, T * B))

    l2n(y) = Float32.(y) ./ .√(sum(abs2, Float32.(y); dims=1) .+ 1f-6)
    q = l2n(reshape(cf[1:DkL*HkL, :], (DkL, HkL, T, B))) .* (1f0 / √Float32(DkL))
    k = l2n(reshape(cf[DkL*HkL+1:2DkL*HkL, :], (DkL, HkL, T, B)))
    qe = tsecond(q)                              # (Dk, T, Hk, B); kernel maps heads
    ke = tsecond(k)
    ve = tsecond(reshape(cf[2DkL*HkL+1:n, :], (DvL, HvL, T, B)))

    a = reshape(ab[1:HvL, :], (HvL, T, B))
    b = reshape(ab[HvL+1:2HvL, :], (HvL, T, B))
    gate = .-exp.(Float32.(l.A_log)) .* softplus.(Float32.(a) .+ l.dt_bias)
    beta = sigmoid.(Float32.(b))

    o = CuArray{Float32}(undef, DvL, T, HvL, B)
    deltanet_sequence!((; O = o, S′ = l.S),                 # S′ = S: in place
        Float32.(qe), Float32.(ke), Float32.(ve), beta, gate, l.S)

    z = reshape(qz[n+1:end, :], (DvL, HvL, T, B))
    rstd = 1f0 ./ .√(sum(abs2, o; dims=1) ./ DvL .+ eps)
    o .*= rstd .* reshape(Float32.(l.gnorm_w), (DvL, 1, 1, 1)) .*
          silu.(tsecond(Float32.(z)))
    return linear(BFloat16.(reshape(permutedims(o, (1, 3, 2, 4)), (DvL * HvL, T * B))), l.Wout)
end

function prefill!(m::Qwen35, gen, ids; offset::Int = 0)
    (; D, eps) = m.cfg
    T, B = size(ids)
    offset + T <= m.cfg.Ctx ||
        throw(ArgumentError("prefill past Ctx: offset $offset + $T tokens > $(m.cfg.Ctx)"))

    x = m.E[:, vec(ids)]                                 # (D, T·B) gather
    xn = similar(x)

    rms_norm!((; Y = xn), x, first(m.layers).norm1; eps, offset = 1f0)   # prologue (see step!)

    tap = m.tap[]
    Xp = tap === nothing ? nothing :
         (tap.prefill[] = CUDACore.zeros(BFloat16, length(tap.layers) * D, T * B))
    for (i, l) in enumerate(m.layers)
        h = forward(l, m, xn, T, B; offset)
        fused_add_rms_norm!((; Y = xn, X′ = x), x, h, l.norm2; eps, offset = 1f0)

        gu = linear(xn, l.mlp.Wgu)
        mid = silu.(view(gu, 1:m.cfg.inter, :)) .* view(gu, m.cfg.inter+1:2m.cfg.inter, :)
        h = linear(mid, l.mlp.Wd)
        next_w = i == length(m.layers) ? m.norm_w : m.layers[i+1].norm1
        fused_add_rms_norm!((; Y = xn, X′ = x), x, h, next_w; eps, offset = 1f0)
        if Xp !== nothing
            for (j, li) in enumerate(tap.layers)
                li == i && (view(Xp, (j-1)*D+1:j*D, :) .= x)
            end
        end
    end

    xlast = view(reshape(xn, (D, T, B)), :, T, :)        # uniform T; ragged is M2+
    lm_head_argmax!((; Result = gen.result), xlast, m.head)
    gen.positions .= Int32(offset + T + 1)               # the final act: seed the clock
    return
end

# ── prefix caching: the recurrent-state snapshot ─────────────────────────────

"""
    snapshot(m::Qwen35) -> snap
    snapshot!(snap, m::Qwen35) -> snap
    restore!(m::Qwen35, snap) -> m

The state a resumable prefix needs: deltanet `S` and `conv_state` per
layer — the only model state decode mutates in place. Attention K/V
needs no snapshot: decode appends *beyond* the prefix rows and a suffix
prefill overwrites from the boundary. Take the snapshot right after a
prefill (before decode pollutes the recurrence with generated tokens),
restore it before continuing with `prefill!(...; offset)` on the suffix.
"""
snapshot(m::Qwen35) =
    Any[l isa DeltaNetLayer ? (copy(l.S), copy(l.conv_state)) : nothing
        for l in m.layers]

function snapshot!(snap, m::Qwen35)
    for (s, l) in zip(snap, m.layers)
        s === nothing || (copyto!(s[1], l.S); copyto!(s[2], l.conv_state))
    end
    return snap
end

function restore!(m::Qwen35, snap)
    for (s, l) in zip(snap, m.layers)
        s === nothing || (copyto!(l.S, s[1]); copyto!(l.conv_state, s[2]))
    end
    return m
end
