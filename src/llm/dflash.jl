# dflash.jl — the DFlash v1 draft (arXiv 2602.06036, z-lab reference): a
# small block-diffusion transformer that fills the whole noise block in ONE
# non-autoregressive forward. The engine (generate.jl) stays draft-agnostic;
# this file provides the `draft!` closure and its prefill seeding.
#
# How context reaches the draft: not through token embeddings — through the
# TARGET's residual stream. verify! taps the residual after `tap_layers`
# (concatenated: K·D rows), the draft projects them (fc → hidden_norm) into
# pseudo-tokens whose K/V are appended to its own cache at the tokens'
# absolute positions. The block itself enters as embeddings: row 1 the real
# anchor token, rows 2..T the mask token; hidden state at a masked position
# predicts the token AT that position, through the target's tied lm head.
#
# The clocks coincide: draft-cache column = target position. Committed
# context occupies columns 1..positions−1, this round's noise block writes
# columns positions..positions+T−1 (never advancing the committed length —
# the same overwrite-next-round trick as the target's attention cache), and
# k_len = positions + T − 1 is the target's own klen.
#
# The ragged hand-off (why draft! starts with an append): acceptance is
# decided AFTER verify!, so the taps of round r are appended at the start of
# round r+1, masked by `lengths` — accepted tokens t = 1..lengths[b] go to
# their positions, the rejected tail to a trash column (Ctx, never inside
# any k_len). The invariant "pending = lengths tokens ending at positions−1"
# also covers round 1: reset! leaves lengths = 1, and seed! parks the LAST
# prompt token's tap in tapX column 1 while seeding columns 1..P−1 eagerly —
# the captured append then completes the context, no special case.
#
# Layer flavors (config layer_types): "sliding_attention" layers are causal
# (window 4096 — unimplemented, so Ctx must stay ≤ window+1, asserted at
# load); the "full_attention" layer is fully bidirectional (causal = false),
# queries see the whole context AND the whole block.
#
# Draft-specific conventions vs the target: classic Qwen3 norms (plain w·x̂,
# offset = 0 — the target's are zero-centered, offset = 1), full rope
# (HALF_ROT = Dh÷2 covers the head), no q-gate, untied projections packed
# Wq | Wkv at load (ctx pseudo-tokens need only K/V — packing q with them
# would waste a third of the append's reads).

struct DFlashDraft{CFG,W,V,R,L}
    cfg     :: CFG
    fc      :: W                    # (K·D, D) — tap concat → hidden
    hnorm_w :: V                    # (D,)
    norm_w  :: V                    # (D,) final norm
    rope    :: R                    # own tables (full rope, own theta)
    layers  :: L
    tapX    :: CuMatrix{BFloat16}   # (K·D, T·B) — verify! writes, draft! reads
end

function dflash(dir::AbstractString, target::Qwen35, gen; kws...)
    cj = JSON.parsefile(joinpath(expanduser(dir), "config.json"))
    st = SafeTensors(checkpoint_shards(expanduser(dir)))
    return dflash(cj, st, target, gen; kws...)
end

function dflash(cj::AbstractDict, st::AbstractDict, target::Qwen35, gen)
    dc = cj["dflash_config"]
    (; Ctx, B) = target.cfg
    T = gen.T
    cfg = (;
        D    = Int(cj["hidden_size"]),
        eps  = Float32(cj["rms_norm_eps"]),
        Dh   = Int(cj["head_dim"]),
        Hq   = Int(cj["num_attention_heads"]),
        Hkv  = Int(cj["num_key_value_heads"]),
        rot_half = Int(cj["head_dim"]) ÷ 2,              # full rope
        theta = Float64(cj["rope_parameters"]["rope_theta"]),
        inter = Int(cj["intermediate_size"]),
        mask_id = Int32(dc["mask_token_id"] + 1),
        Ctx, B, T,
    )
    cfg.D == target.cfg.D || error("draft hidden $(cfg.D) ≠ target $(target.cfg.D)")
    window = Int(get(cj, "sliding_window", typemax(Int)))
    Ctx <= window + 1 || error(
        "sliding-window masking is unimplemented; Ctx $Ctx > window $window")
    tap_layers = Int.(dc["target_layer_ids"]) .+ 1       # HF 0-based → ours

    GC.@preserve st begin
        w = tree(st)
        layers = map(collect(enumerate(w.layers))) do (i, lw)
            sa = lw.self_attn
            (;
                norm1 = cu(lw.input_layernorm.weight),
                norm2 = cu(lw.post_attention_layernorm.weight),
                Wq  = cu(sa.q_proj.weight),
                Wkv = cu(hcat(sa.k_proj.weight, sa.v_proj.weight)),
                Wo  = cu(sa.o_proj.weight),
                qw = cu(sa.q_norm.weight), kw = cu(sa.k_norm.weight),
                K_cache = CUDACore.zeros(BFloat16, cfg.Dh, Ctx, cfg.Hkv, B),
                V_cache = CUDACore.zeros(BFloat16, cfg.Dh, Ctx, cfg.Hkv, B),
                causal = String(cj["layer_types"][i]) == "sliding_attention",
                mlp = mlp_parts(lw.mlp),
            )
        end
        tapX = CUDACore.zeros(BFloat16, length(tap_layers) * cfg.D, T * B)
        d = DFlashDraft(cfg, cu(w.fc.weight), cu(w.hidden_norm.weight),
                        cu(w.norm.weight), rope_tables(cfg), layers, tapX)
    end
    target.tap[] = (; layers = tap_layers, X = tapX, prefill = Ref{Any}(nothing))
    return d
end

# ── the captured round step ──────────────────────────────────────────────────

# project pending taps into ctx K/V: accepted tokens to their positions,
# the rejected tail to the trash column
function append_ctx!(d::DFlashDraft, X, positions, lengths)
    (; D, Dh, Hkv, eps, Ctx) = d.cfg
    N = size(X, 2)
    T = N ÷ d.cfg.B
    c = alloc(BFloat16, D, N)
    linear!(c, X, d.fc)
    cn = alloc(BFloat16, D, N)
    rms_norm!((; Y = cn), c, d.hnorm_w; eps, offset = 0f0)
    posC = alloc(Int32, N)
    # one fused broadcast — a nested `transpose(a .- b)` would carve a pool
    # temporary, which is capture-fatal
    reshape(posC, T, :) .= ifelse.(Int32.(1:T) .<= transpose(lengths),
        Int32.(0:T-1) .+ transpose(positions) .- transpose(lengths), Int32(Ctx))
    for l in d.layers
        kv = alloc(BFloat16, Dh * 2Hkv, N)
        linear!(kv, cn, l.Wkv)
        k, v = splitaxis(reshape(kv, (Dh, 2Hkv, N)), (Hkv, Hkv); dims = 2)
        knorm_rope_append!(l.K_cache, l.V_cache, k, v, l.kw,
            d.rope.cos, d.rope.sin; positions = posC, eps, offset = 0f0, T)
    end
    return
end

function draft!(d::DFlashDraft, m::Qwen35, gen)
    (; D, Dh, Hq, Hkv, eps, mask_id, Ctx, B) = d.cfg
    T = gen.T
    N = T * B

    # 1. last round's accepted taps become context
    append_ctx!(d, d.tapX, gen.positions, gen.lengths)

    # 2. the block: anchor (row 1, already set by the engine) + mask tokens
    uview(gen.block, 2:T, :) .= mask_id
    x  = alloc(BFloat16, D, N)
    xn = alloc(BFloat16, D, N)
    h  = alloc(BFloat16, D, N)
    x .= uview(m.E, :, vec(gen.block))
    posN = alloc(Int32, N)
    reshape(posN, T, B) .= Int32.(0:T-1) .+ transpose(gen.positions)
    klen = alloc(Int32, B)
    klen .= gen.positions .+ Int32(T - 1)

    # 3. the NAR forward
    rms_norm!((; Y = xn), x, first(d.layers).norm1; eps, offset = 0f0)
    for (i, l) in enumerate(d.layers)
        scratchspace() do
            q = alloc(BFloat16, Dh * Hq, N)
            linear!(q, xn, l.Wq)
            kv = alloc(BFloat16, Dh * 2Hkv, N)
            linear!(kv, xn, l.Wkv)
            q3 = reshape(q, (Dh, Hq, N))
            k, v = splitaxis(reshape(kv, (Dh, 2Hkv, N)), (Hkv, Hkv); dims = 2)
            qnorm_rope!(q3, l.qw, d.rope.cos, d.rope.sin;
                positions = posN, eps, offset = 0f0)
            knorm_rope_append!(l.K_cache, l.V_cache, k, v, l.kw,
                d.rope.cos, d.rope.sin; positions = posN, eps, offset = 0f0, T)
            qT = alloc(BFloat16, Dh, T, Hq, B)
            qT .= PermutedDimsArray(reshape(q, (Dh, Hq, T, B)), (1, 3, 2, 4))
            O = alloc(BFloat16, Dh, T, Hq, B)
            attention!((; O), qT, l.K_cache, l.V_cache;
                causal = l.causal, k_lengths = klen)
            Ot = alloc(BFloat16, Dh, Hq, T, B)
            Ot .= PermutedDimsArray(O, (1, 3, 2, 4))
            linear!(h, reshape(Ot, :, N), l.Wo)
            fused_add_rms_norm!((; Y = xn, X′ = x), x, h, l.norm2; eps, offset = 0f0)
            mlp!(h, l.mlp, d.cfg, xn)
        end
        next_w = i == length(d.layers) ? d.norm_w : d.layers[i+1].norm1
        fused_add_rms_norm!((; Y = xn, X′ = x), x, h, next_w; eps, offset = 0f0)
    end

    # 4. masked positions predict their own tokens, via the target's head
    preds = alloc(Int32, T, B)
    lm_head_argmax!((; Result = vec(preds)), xn, m.head)
    uview(gen.block, 2:T, :) .= uview(preds, 2:T, :)
    return
end

# ── prefill seeding (eager) ──────────────────────────────────────────────────

# Prompt taps → draft context for positions offset+1 .. offset+P−1; the last
# tap goes to tapX column 1, where round 1's pending-append (lengths = 1,
# base = positions − 1) places it — see the header. `positions`/`lengths`
# for the eager append are host-built columns of the same shape.
function seed!(d::DFlashDraft, m::Qwen35, gen; offset::Int = 0)
    (; D, B, Ctx) = d.cfg
    tap = m.tap[]
    Xp = tap.prefill[]
    Xp === nothing && error("no prefill taps — was the draft attached before prefill?")
    P = size(Xp, 2) ÷ B
    T = gen.T

    reshape(d.tapX, :, T, B)[:, 1, :] .= reshape(Xp, :, P, B)[:, P, :]
    if P > 1
        scratchspace(m.space) do _
            positions = CuVector{Int32}(fill(Int32(offset + P), B))
            lengths = CuVector{Int32}(fill(Int32(P - 1), B))
            append_ctx!(d, Xp, positions, lengths)
        end
    end
    tap.prefill[] = nothing
    return
end

# ── the generate entry points ────────────────────────────────────────────────

function generate_dflash!(m::Qwen35, d::DFlashDraft, gen, ids;
                          prefill_offset::Int = 0, kws...)
    generate_spec!(m, gen, ids; kws..., prefill_offset,
        draft! = g -> draft!(d, m, g),
        on_prefilled = () -> seed!(d, m, gen; offset = prefill_offset))
end

function generate_dflash_captured!(m::Qwen35, d::DFlashDraft, gen, ids;
                                   prefill_offset::Int = 0, kws...)
    generate_spec_captured!(m, gen, ids; kws..., prefill_offset,
        draft! = g -> draft!(d, m, g),
        on_prefilled = () -> seed!(d, m, gen; offset = prefill_offset))
end
