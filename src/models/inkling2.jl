# models/inkling2.jl — Inkling 2 Loop (Thinking Machines) as array code, under
# the contract of model.jl. The reference is transformers' `modeling_inkling2_loop`.
#
#   weights    the checkpoint's own tree, `tree(st).model.llm` (or `tree(st).model`),
#              its quantized experts dequantized on placement (`model_weights`)
#   config     an `Inkling2.Config`, `config(cj; Ctx)` (checkpoint.jl)
#   states     one per layer application, in the order they run (the
#              prelude's, each pass's through the core, the coda's), each of
#              B sequences: (K, V) each (Dh, Hkv, L, B), a linear cache of
#              Ctx slots for full attention (slot p holds position p) and a
#              ring of `min(window, Ctx)` slots for sliding-window layers; and
#              the short convolutions' last convK - 1 inputs of keys, values,
#              the attention's output and the MoE's output, (n, convK - 1, B)
#
# The layers are a prelude, a core run `passes` times with shared weights, and
# a coda. Every pass starts from the prelude's output; each pass after the
# first reads messages from the one before it. There is no rotary embedding:
# a relative-position bias carries positions. The residual stream is kept in
# blocks of `block` layer applications: the first layer of a block archives
# the stream and starts a new one, and every sublayer reads an attention over
# depth, the archived blocks and the stream.
#
# Axes, by the letters the patterns use: as Qwen35's, and `n` the blocks of
# the depth attention, `e` experts or the relative bias's features, `k` the
# chosen experts or a convolution's lags.

module Inkling2

using Einops
import ..wide, ..sigmoid, ..softcap, ..linear, ..linear32, ..rms, ..topk, ..gather_rows, ..tree, ..Tree, ..stored, ..content_text, ..zeroed, ..valid_counts, ..gather_tail, ..write_kv!, ..write_paged_kv!, ..paged_attention_rel, ..layer_states, ..paging, ..logsumexp
import ..trunk!, ..head, ..with_ctx, ..states, ..kv_pool_layers, ..seq_states, ..model_weights, ..embedding, ..chat_prompt, ..reply_channels, ..register_family!

# A config is constants, every field a number or a tuple of them: a compiler
# takes an array among a call's arguments, a config's fields too, for an
# input it traces.
Base.@kwdef struct Config{L}
    D::Int
    eps::Float32
    # (H, Hkv, Dh) of the full-attention and of the sliding-window layers
    full::NTuple{3, Int}
    swa::NTuple{3, Int}
    window::Int
    d_rel::Int
    rel_extent::Int
    qk_clip::Float32
    rel_clip::Float32
    log_floor::Float32
    log_alpha::Float32
    convK::Int
    block::Int
    experts::Int
    chosen::Int
    route_scale::Float32
    gate_cap::Float32
    up_cap::Float32
    logit_cap::Float32
    vocab::Int
    # each physical layer: is its attention a sliding window's (concrete NTuple
    # so both Tempest and Reactant trace Config as constants)
    sliding::NTuple{L, Bool}
    # the core's first and last physical layer
    core::NTuple{2, Int}
    passes::Int
    eos::Int32
    Ctx::Int
end

function config(cj; Ctx)
    tc = get(cj, "text_config", cj)
    loop = tc["loop_config"]
    L = Int(tc["num_hidden_layers"])
    local_ids = Set(Int.(tc["local_layer_ids"]))
    eos = something(get(cj, "eos_token_id", nothing), get(tc, "eos_token_id", nothing))
    Config{L}(;
        D = Int(tc["hidden_size"]),
        eps = Float32(tc["rms_norm_eps"]),
        full = (Int(tc["num_attention_heads"]), Int(tc["num_key_value_heads"]), Int(tc["head_dim"])),
        swa = (Int(tc["swa_num_attention_heads"]), Int(tc["swa_num_key_value_heads"]), Int(tc["swa_head_dim"])),
        window = Int(tc["sliding_window_size"]),
        d_rel = Int(tc["d_rel"]),
        rel_extent = Int(tc["rel_extent"]),
        qk_clip = Float32(tc["qk_l2_clip_threshold"]),
        rel_clip = Float32(tc["rel_l2_clip_threshold"]),
        log_floor = Float32(tc["log_scaling_n_floor"]),
        log_alpha = Float32(tc["log_scaling_alpha"]),
        convK = Int(tc["sconv_kernel_size"]),
        block = Int(tc["n_layers_per_attn_res_block"]),
        experts = Int(tc["n_routed_experts"]),
        chosen = Int(tc["num_experts_per_tok"]),
        route_scale = Float32(tc["route_scale"]),
        gate_cap = Float32(tc["mlp_gate_softcap"]),
        up_cap = Float32(tc["mlp_up_softcap"]),
        logit_cap = Float32(tc["final_logit_softcapping"]),
        vocab = Int(tc["unpadded_vocab_size"]),
        sliding = ntuple(i -> (i - 1) in local_ids, L),
        core = (Int(loop["core_start"]) + 1, Int(loop["core_end"])),
        passes = Int(loop["num_passes"]),
        eos = Int32(eos + 1),
        Ctx,
    )
end

with_ctx(cfg::Config{L}, Ctx) where {L} = Config{L}(; (k => k === :Ctx ? Ctx : getfield(cfg, k) for k in fieldnames(Config))...)
embedding(w, ::Config) = w.embed.weight

# The physical layer of each layer application, in the order they run.
core_layers(cfg) = cfg.core[1]:cfg.core[2]
applications(cfg) = (core = core_layers(cfg);
    vcat(1:first(core)-1, repeat(core, cfg.passes), last(core)+1:length(cfg.sliding)))

# Cache length: Ctx for full attention (linear cache, slot p holds position p)
# and `min(window, Ctx)` for a sliding window's ring (slot mod(p - 1, L) + 1).
ring(cfg, sliding) = sliding ? min(cfg.window, cfg.Ctx) : cfg.Ctx

function states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; D, convK) = cfg
    T = eltype(like)
    Tuple(begin
        _, Hkv, Dh = cfg.sliding[l] ? cfg.swa : cfg.full
        L = ring(cfg, cfg.sliding[l])
        (K = alloc(l, T, Dh, Hkv, L, B), V = alloc(l, T, Dh, Hkv, L, B),
         kconv = alloc(l, T, Dh * Hkv, convK - 1, B), vconv = alloc(l, T, Dh * Hkv, convK - 1, B),
         aconv = alloc(l, T, D, convK - 1, B), mconv = alloc(l, T, D, convK - 1, B))
    end for l in applications(cfg))
end

function kv_pool_layers(cfg::Config, like::AbstractArray; page_size::Int, num_pages::Int, alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    T = eltype(like)
    _, Hkv, Dh = cfg.full
    Tuple(cfg.sliding[l] ? nothing :
        (K = alloc(l, T, Dh, page_size * num_pages, Hkv), V = alloc(l, T, Dh, page_size * num_pages, Hkv))
        for l in applications(cfg))
end

function seq_states(cfg::Config, B, like::AbstractArray; alloc = (_, T, dims...) -> zeroed(like, T, dims...))
    (; D, convK) = cfg
    T = eltype(like)
    Tuple(begin
        _, Hkv, Dh = cfg.sliding[l] ? cfg.swa : cfg.full
        if cfg.sliding[l]
            L = ring(cfg, true)
            (K = alloc(l, T, Dh, Hkv, L, B), V = alloc(l, T, Dh, Hkv, L, B),
             kconv = alloc(l, T, Dh * Hkv, convK - 1, B), vconv = alloc(l, T, Dh * Hkv, convK - 1, B),
             aconv = alloc(l, T, D, convK - 1, B), mconv = alloc(l, T, D, convK - 1, B))
        else
            (kconv = alloc(l, T, Dh * Hkv, convK - 1, B), vconv = alloc(l, T, Dh * Hkv, convK - 1, B),
             aconv = alloc(l, T, D, convK - 1, B), mconv = alloc(l, T, D, convK - 1, B))
        end
    end for l in applications(cfg))
end

# Inkling's norm weighs by w.
rmsnorm(x, w, eps) = eltype(w).(rms(x, eps) .* wide(w))

# Each head scaled down to length `threshold` where it is longer.
clip(x, threshold) = (y = wide(x); y .* min.(1, threshold ./ (sqrt.(@reduce(sum, abs2.(y), "d ... -> 1 ...")) .+ 1.0f-6)))

# ── attention over depth ─────────────────────────────────────────────────────

# The blocks and the stream x, each at unit root mean square, mixed by a
# softmax over them against each of the queries (D, n): (D, n, T, B), Float32.
function depth(blocks, x, queries, eps)
    S = rms(stack((blocks..., x); dims = 2), eps)
    q = reshape(wide(queries), size(queries, 1), :)
    scores = @einsum(q, S, "d n, d m t b -> m n t b") ./ sqrt(Float32(size(S, 1)))
    p = exp.(scores .- @reduce(maximum, scores, "m n t b -> 1 n t b"))
    p = p ./ @reduce(sum, p, "m n t b -> 1 n t b")
    @einsum(S, p, "d m t b, m n t b -> d n t b")
end

# A pass's message mixed into a layer's input: x kept by 1 - forget and the
# message added by gain, both gated on x and the message at unit size.
function control(c, x, message, eps)
    g = linear(c.down_weight, vcat(rms(x, eps), rms(message, eps)))
    forget = tanh.(linear32(c.forget_weight, g))
    gain = tanh.(linear32(c.gain_weight, g))
    (1 .- forget) .* wide(x) .+ gain .* wide(message)
end

# ── short convolutions ───────────────────────────────────────────────────────

# x (n, T, B) after the history's convK - 1 inputs, by lag: (n, k, T, B), lag
# k - 1 at k; the history is left holding the last convK - 1 valid inputs.
function lagged!(history, x, n_valid)
    K = size(history, 2) + 1
    T = size(x, 2)
    inputs = hcat(history, x)
    history .= gather_tail(inputs, n_valid, K - 1)
    stack((inputs[:, K-k+1:K-k+T, :] for k in 1:K); dims = 2)
end

# conv1d's taps (convK, 1, n) run oldest first; by lag they are reversed.
function convolve!(history, weight, x, n_valid)
    taps = @rearrange(wide(weight), "k 1 n -> n k")[:, end:-1:1]
    y = @einsum(taps, wide(lagged!(history, x, n_valid)), "n k, n k t b -> n t b")
    eltype(x).((y .+ wide(x)) ./ sqrt(eltype(y)(size(taps, 2) + 1)))
end

# Taps of each head and token added to the static ones, projected from the
# projection's input u.
function convolve!(history, static, projection, x, u, Dh, n_valid)
    K = size(static, 2)
    dynamic = @rearrange(wide(linear(projection, u)), "(k h) t b -> 1 h k t b"; k = K)
    taps = @rearrange(wide(static), "(d h) k -> d h k 1 1"; d = Dh) .+ dynamic
    windows = @rearrange(wide(lagged!(history, x, n_valid)), "(d h) k t b -> d h k t b"; d = Dh)
    y = @rearrange(@reduce(sum, taps .* windows, "d h k t b -> d h 1 t b"), "d h 1 t b -> (d h) t b")
    eltype(x).((y .+ wide(x)) ./ sqrt(eltype(y)(2K + 1)))
end

# ── attention ────────────────────────────────────────────────────────────────

# 1 + α log(max(1, position / floor)): the full-attention layers' queries and
# relative features grow with the position.
logscale(positions, cfg, T) = 1 .+ cfg.log_alpha .* log.(max.(1, T.(positions) ./ cfg.log_floor))

# Queries, the relative features and the sinks and output gate read the query
# input; keys and values their own inputs. A query reads the keys of the
# positions up to its own, the sliding-window layers no further back than the
# window: the cache as the calls before this one left it, then this call's own
# keys, which are then written into the cache. The score of a key d positions
# back carries the bias r · proj[d + 1, :] for d below the bias's extent, and
# a sink per query and head takes a share of the softmax's mass for no value.
function attention!(state, w, cfg, xq, xk, xv, positions, sliding, pg = nothing)
    H, Hkv, Dh = sliding ? cfg.swa : cfg.full
    T = eltype(xq)
    q = @rearrange(linear(w.wq_du.weight, xq), "(d h) t b -> d h t b"; d = Dh)
    q = T.(clip(q .* wide(w.q_l2_clip.scale), cfg.qk_clip))
    r = @rearrange(linear(w.wr_du.weight, xq), "(e h) t b -> e h t b"; e = cfg.d_rel)
    r = T.(clip(r .* wide(w.rel_l2_clip.scale), cfg.rel_clip))
    if !sliding
        τ = @rearrange(logscale(positions, cfg, eltype(wide(q))), "t b -> 1 1 t b")
        q, r = T.(q .* τ), T.(r .* τ)
    end
    k = linear(w.wk_dv.weight, xk)
    v = linear(w.wv_dv.weight, xv)
    n_valid = valid_counts(positions)
    k = sliding ? convolve!(state.kconv, w.k_sconv.weight, k, n_valid) :
        convolve!(state.kconv, w.k_sconv.static_w, w.k_sconv.weight_proj, k, xk, Dh, n_valid)
    v = sliding ? convolve!(state.vconv, w.v_sconv.weight, v, n_valid) :
        convolve!(state.vconv, w.v_sconv.static_w, w.v_sconv.weight_proj, v, xv, Dh, n_valid)
    k = T.(clip(@rearrange(k, "(d h) t b -> d h t b"; d = Dh), cfg.qk_clip))
    v = T.(rms(@rearrange(v, "(d h) t b -> d h t b"; d = Dh), cfg.eps))

    (; K, V) = state
    sink = @rearrange(wide(linear(w.attn_sink_proj.weight, xq)), "h t b -> 1 h t b")
    o = if !sliding && pg !== nothing
        write_paged_kv!(K, k, pg.slots)
        write_paged_kv!(V, v, pg.slots)
        paged_attention_rel(K, V, T.(q), r, w.rel_logits_proj.proj, sink, positions, pg.block_table, pg.page_size)
    else
        if sliding
            keys, values = cat(K, k; dims = 3), cat(V, v; dims = 3)
            distance = vcat(back(K, positions), @rearrange(positions, "t b -> 1 t b") .- @rearrange(positions, "s b -> s 1 b"))
            write!(K, k, positions)
            write!(V, v, positions)
        else
            # Full attention uses a linear write-first cache (slot p holds position
            # p) so `seen` compares `axes(K, 3) .<= positions` directly and Tempest's
            # observed-mask analysis skips KV tiles past `positions`.
            write_kv!(K, k, positions; ring = false)
            write_kv!(V, v, positions; ring = false)
            keys, values = K, V
            distance = @rearrange(positions, "t b -> 1 t b") .- axes(K, 3)
        end

        extent = size(w.rel_logits_proj.proj, 1)
        profiles = w.rel_logits_proj.proj[clamp.(distance, 0, extent - 1) .+ 1, :]
        bias = @einsum(profiles, @rearrange(r, "e (g h) t b -> e g h t b"; h = Hkv), "c t b e, e g h t b -> c g h t b")
        bias = ifelse.(@rearrange(distance .< extent, "c t b -> c 1 1 t b"), wide(bias), 0.0f0)

        scores = @einsum(keys, T.(q), "d h c b, d (g h) t b -> c g h t b") ./ sqrt(Float32(Dh)) .+ bias
        # A key is seen from no further back than the window, and is a position
        # (at least 1): a slot no call has written holds none.
        seen = sliding ? @rearrange(0 .<= distance .< min.(cfg.window, @rearrange(positions, "t b -> 1 t b")), "c t b -> c 1 1 t b") :
            axes(K, 3) .<= @rearrange(positions, "t b -> 1 1 1 t b")
        scores = ifelse.(seen, scores, typemin(eltype(scores)))
        lse = logsumexp(scores; dims = 1)
        o = @einsum(values, exp.(scores .- lse), "d h c b, c g h t b -> d (g h) t b")
        # Sink gate: Z / (Z + exp(sink - m)) = sigmoid(lse - sink), written stably
        # with exp(-|x|) so it neither overflows nor NaNs even at lse == -Inf.
        # For padded queries (`positions == 0`) `scores` are all -Inf and `o` is NaN,
        # so mask after multiplying by `scale`.
        x = @rearrange(lse, "1 g h t b -> 1 (g h) t b") .- sink
        ex = exp.(.-abs.(x))
        scale = ifelse.(x .>= zero(eltype(x)), one(eltype(x)), ex) ./ (one(eltype(x)) .+ ex)
        ifelse.(@rearrange(positions .> 0, "t b -> 1 1 t b"), o .* scale, zero(eltype(o)))
    end

    gate = sigmoid.(linear(w.gate_attn.weight, xq))
    linear(w.wo_ud.weight, T.(@rearrange(o, "d h t b -> (d h) t b") .* gate))
end

# How far back from each query at p (positions (t, b)) the position each
# slot of a ring of L holds is, (L, t, b), as the calls before left it: the
# latest q before the call's first position whose slot it is.
function back(cache, positions)
    L = size(cache, 3)
    before = @rearrange(positions[1:1, :] .- 1, "1 b -> 1 1 b")
    @rearrange(positions, "t b -> 1 t b") .- (before .- mod.(before .- axes(cache, 3), L))
end

# The call's valid keys or values into the ring at their positions' slots.
write!(cache, x, positions) = write_kv!(cache, x, positions; ring = true)

# ── mixture of experts ───────────────────────────────────────────────────────

# Each token goes to the experts whose sigmoid scores plus the router's bias
# are largest, and returns their outputs weighed by the scores, normalized and
# scaled. An expert's w13 interleaves its gate's and up projection's rows.
function moe(w, cfg, x)
    scores = sigmoid.(linear32(w.gate.weight, x))
    chosen = topk(scores .+ wide(w.gate.bias), cfg.chosen)
    weights = gather_rows(scores, chosen)
    weights = weights ./ (@reduce(sum, weights, "k t b -> 1 t b") .+ 1.0f-20) .* cfg.route_scale

    w13 = w.experts.w13_weight[:, :, chosen]
    gu = @rearrange(@einsum(w13, x, "i o k t b, i t b -> o k t b"), "(s o) k t b -> s o k t b"; s = 2)
    gate, up = gu[1, :, :, :, :], gu[2, :, :, :, :]
    a = eltype(x).(softcap.(gate, cfg.gate_cap) .* sigmoid.(gate) .* softcap.(up, cfg.up_cap))
    y = @einsum(w.experts.w2_weight[:, :, chosen], a, "o i k t b, o k t b -> i k t b")
    eltype(x).(@einsum(wide(y), weights, "i k t b, k t b -> i t b"))
end

# ── the layers ───────────────────────────────────────────────────────────────

# One layer application: the attention over the stream x's depth mix (three
# mixes, for queries, keys and values, in a full-attention layer), then the
# MoE over the depth mix of what that leaves. The first layer of a block
# archives x into the blocks and starts its stream from the attention's
# output. In a pass after the first, `messages` (D, 4, T, B) holds the
# previous pass's messages for the query, key, value and MoE inputs.
function layer!(state, lw, queries, cfg, x, blocks, positions, boundary, sliding, messages, pg = nothing)
    (; eps) = cfg
    mixed = queries.attn === nothing ? @rearrange(wide(x), "d t b -> d 1 t b") : depth(blocks, x, queries.attn, eps)
    nm = size(mixed, 2)
    inputs = (mixed[:, 1, :, :], mixed[:, min(2, nm), :, :], mixed[:, min(3, nm), :, :])
    if messages !== nothing
        inputs = (
            control(lw.controllers.attn, inputs[1], messages[:, 1, :, :], eps),
            control(lw.controllers.k, inputs[2], messages[:, 2, :, :], eps),
            control(lw.controllers.v, inputs[3], messages[:, 3, :, :], eps),
        )
    end
    norms = sliding ? (lw.attn_norm, lw.attn_norm, lw.attn_norm) : (lw.q_input_norm, lw.k_input_norm, lw.v_input_norm)
    xq = rmsnorm(inputs[1], norms[1].weight, eps)
    xk = rmsnorm(inputs[2], norms[2].weight, eps)
    xv = rmsnorm(inputs[3], norms[3].weight, eps)
    h = attention!(state, lw.attn, cfg, xq, xk, xv, positions, sliding, pg)
    n_valid = valid_counts(positions)
    h = wide(convolve!(state.aconv, lw.attn_sconv.weight, h, n_valid))

    blocks = boundary ? (blocks..., x) : blocks
    stream = boundary ? h : wide(x) .+ h
    m = depth(blocks, stream, queries.mlp, eps)[:, 1, :, :]
    m = messages === nothing ? m : control(lw.controllers.mlp, m, messages[:, 4, :, :], eps)
    m = convolve!(state.mconv, lw.mlp_sconv.weight, moe(lw.mlp, cfg, rmsnorm(m, lw.mlp_norm.weight, eps)), n_valid)
    eltype(x).(stream .+ m), blocks
end

# Layer l's depth queries; the checkpoint's attention queries start at the
# second layer, which the first layer has no blocks to mix for.
depth_queries(w, l) = (attn = l == 1 ? nothing : w.attn_res.attn_queries[l-1], mlp = w.attn_res.mlp_queries[l])

# The core's layer j reads four messages, queries (D, 4) for the query, key,
# value and MoE inputs; the checkpoint holds them as [query, MoE] and [key,
# value] of each layer in turn.
function message_queries(w, j)
    qm = @rearrange(w.middle_cycle_cross_pass_queries, "d (s l) -> d s l"; s = 2)
    kv = @rearrange(w.middle_cycle_cross_pass_kv_queries, "d (s l) -> d s l"; s = 2)
    hcat(qm[:, 1, j], kv[:, 1, j], kv[:, 2, j], qm[:, 2, j])
end

# The residual stream after every token, x (D, T, B) in the weights' type,
# mixed over its depth and normed.
function trunk!(w, cfg::Config, states, tokens, positions)
    (; eps, block) = cfg
    layers, pg = layer_states(states), paging(states)
    core = core_layers(cfg)
    x = rmsnorm(w.embed.weight[:, tokens], w.embed_norm.weight, eps)
    blocks = ()
    step = 0
    function run!(l, x, blocks, messages = nothing)
        step += 1
        boundary = (l - 1) % block == 0
        layer!(layers[step], w.layers[l], depth_queries(w, l), cfg, x, blocks, positions, boundary, cfg.sliding[l], messages, pg)
    end
    for l in 1:first(core)-1
        x, blocks = run!(l, x, blocks)
    end
    prelude, prelude_blocks = x, blocks
    # The bank a pass leaves the next: its blocks after the first, which
    # every pass archives alike (the prelude's output), and its output.
    for pass in 1:cfg.passes
        bank = pass == 1 ? nothing : (blocks[length(prelude_blocks)+2:end], x)
        x, blocks = prelude, prelude_blocks
        for (j, l) in enumerate(core)
            messages = bank === nothing ? nothing : depth(bank..., message_queries(w, j), eps)
            x, blocks = run!(l, x, blocks, messages)
        end
    end
    for l in last(core)+1:length(cfg.sliding)
        x, blocks = run!(l, x, blocks)
    end
    rmsnorm(depth(blocks, x, w.attn_res.output_query, eps)[:, 1, :, :], w.norm.weight, eps)
end

# The logits of the token after each column of the stream, over the
# vocabulary without the unembedding's padding, softcapped. The logits are
# scored wide: in the stream's type, near ties would tie.
function head(w, cfg::Config, x)
    logits = @einsum(w.unembed.weight, wide(x), "d v, d ... -> v ...")
    softcap.(logits[1:cfg.vocab, ntuple(_ -> Colon(), ndims(x) - 1)...], cfg.logit_cap)
end

logits!(w, cfg, states, tokens, positions) = head(w, cfg, trunk!(w, cfg, states, tokens, positions))

# ── the checkpoint ───────────────────────────────────────────────────────────

# The model's weights among a checkpoint's tensors: the language model's,
# each layer's experts as stored, block-scaled (NVFP4 in the real checkpoint's
# first 20 layers, MXFP8 in its last 4) or dense, their dense values in the
# checkpoint's own type.
function model_weights(tensors, cfg::Config)
    whole = tree(tensors)
    llm = hasproperty(whole.model, :llm) ? whole.model.llm : whole.model
    T = eltype(llm.embed.weight)
    experts(e) = Tree((; w13_weight = stored(e, :w13_weight, T), w2_weight = stored(e, :w2_weight, T)))
    layers = [merge(l, (; mlp = merge(l.mlp, (; experts = experts(l.mlp.experts))))) for l in llm.layers]
    merge(llm, (; layers))
end

# ── chat ─────────────────────────────────────────────────────────────────────

const ROLES = Dict("user" => "<|message_user|>", "assistant" => "<|message_model|>",
                   "system" => "<|message_system|>", "tool" => "<|message_tool|>")
const EFFORTS = Dict("none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7,
                     "high" => 0.9, "xhigh" => 0.99, "max" => 0.99)

# A reply is messages of the model's: `<|message_model|>`, then
# `<|content_thinking|>` or `<|content_text|>` and the message's text, closed
# by `<|end_message|>`.
reply_channels(::Config) = (start = :none,
    markers = ("<|content_thinking|>" => :reasoning, "<|content_text|>" => :content, "<|end_message|>" => :none))

function chat_prompt(::Config, messages; reasoning_effort = nothing, enable_thinking = nothing, _...)
    effort = if reasoning_effort !== nothing
        reasoning_effort isa AbstractString ? EFFORTS[strip(reasoning_effort)] : Float64(reasoning_effort)
    elseif enable_thinking === false
        0.0
    else
        0.9
    end
    0 <= effort <= 0.99 || throw(ArgumentError("reasoning_effort must be in [0, 0.99], not $effort"))
    effort_line = "<|message_system|><|content_text|>Thinking effort level: $(effort == 0 ? "0" : effort)<|end_message|>"
    io = IOBuffer()
    said = false
    for m in messages
        role = m["role"]
        haskey(ROLES, role) || throw(ArgumentError("unknown message role $(repr(role))"))
        role == "system" || said || (print(io, effort_line); said = true)
        head = ROLES[role]
        thought = get(m, "reasoning_content", nothing)
        role == "assistant" && !isnothing(thought) && !isempty(thought) &&
            print(io, head, "<|content_thinking|>", thought, "<|end_message|>")
        content = m["content"]
        # An assistant's empty text beside its thought is not written.
        texts = content isa AbstractString ? (isempty(content) && !isnothing(thought) && !isempty(thought) ? () : (content,)) :
                (p["text"] for p in content if get(p, "type", "text") in ("text", "input_text"))
        for text in texts
            print(io, head, "<|content_text|>", text, "<|end_message|>")
        end
        role == "assistant" && print(io, "<|content_model_end_sampling|>")
    end
    said || print(io, effort_line)
    String(take!(io))
end

register_family!(Inkling2, "inkling2_loop", "inkling2_loop_text";
    architectures = ("Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM"))

end
