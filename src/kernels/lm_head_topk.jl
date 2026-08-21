# Fused lm-head GEMV + streaming argmax — never materializes the logits.
#
# The lm head is the fattest single read at decode (W is (K, N) with N = vocab);
# writing N logits to HBM and scanning them back is pure waste when greedy
# decode only wants one index. Each block owns TILE_N vocab columns: it streams
# the GEMV over K and reduces its columns to a (max, index) pair in registers.
# `lm_head_argmax_combine` then folds the per-tile pairs to one index per
# sequence. Argmax only (no top-k): the output shape is deterministic, which is
# what graph capture needs; sampling wants the same split with a per-tile top-k
# — a later variant, same scratch.
#
# The batch dimension rides in the tile (the decode_attention! GROUP trick):
# each K/W tile is read once for all B sequences, so there is no batched
# variant — B=1 is just the degenerate tile.
#
# Layout (column-major):
#   X (K, B)                      — hidden state per sequence
#   W (K, N)                      — K-major; the raw-checkpoint orientation,
#                                   so a tied embedding loads with no transpose
#   Result (B,) Int32             — 1-based token index per sequence
#
# Partials (allocated by the host wrapper):
#   LocalMax (num_tiles, B) Float32
#   LocalIdx (num_tiles, B) Int32
#
# Ties resolve to the smallest index, within tiles and across them.

function lm_head_argmax_split_fwd(
    X::TileMatrix,
    W::TileMatrix,
    S::Optional{TileVector{Float32}},   # per-vocab-column scale (FP8 head)
    LocalMax::TileMatrix{Float32},
    LocalIdx::TileMatrix{Int32},
    Tc::Type,
    B::Int,
    TILE_N::Int,
    TILE_K::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid = ct.bid(1)
    N = size(W, 2)
    num_k = ct.num_tiles(W, 1, (TILE_K, TILE_N))

    # B rides in the tile padded to a fixed B_P = 32: mid-size batch tiles
    # (8, 16) hit a pathological MMA lowering (~7 GB/s vs ~225 at 1 or 32 —
    # the same cliff the GEMV's fixed N_P dodges). Padded columns compute
    # garbage maxima that the store's boundary mask drops.
    B_P = 32
    acc = zeros(Float32, (TILE_N, B_P))
    for i in 1i32:num_k
        x = ct.load(X, (i, 1), (TILE_K, B_P); padding_mode)
        w = ct.load(W, (i, pid), (TILE_K, TILE_N); padding_mode, latency=2)
        acc = muladd((w)ᵀ → Tc, x → Tc, acc)
    end
    if !isnothing(S)
        s = ct.load(S, (pid,), (TILE_N,); padding_mode)
        acc = acc .* reshape(s, (TILE_N, 1))
    end

    # 0-based vocab ids, converted to 1-based only at the store — the same
    # `scalar .+ (arange .- 1)` idiom as the attention kernels. (A cuTile dev
    # snapshot once miscompiled the bare `scalar .+ arange` fold here;
    # registered releases fold it correctly, so this is style, not workaround.)
    ids0 = (pid - 1i32) * Int32(TILE_N) .+ (ct.arange(TILE_N) .- 1i32)
    valid = ids0 .< Int32(N)
    acc = ifelse.(valid, acc, Float32(-Inf32))

    local_max = maximum(acc, dims=1)
    is_max = acc .== local_max
    local_idx = minimum(ifelse.(is_max, ids0, Int32(N)), dims=1) .+ 1i32

    ct.store(LocalMax, (pid, 1), reshape(local_max, (1, B_P)))
    ct.store(LocalIdx, (pid, 1), reshape(local_idx, (1, B_P)))

    return
end

# One block per sequence, small (TILE_T, 1) column chunks. The obvious
# (TILE_T, B) single-block layout scalarizes into TILE_T·B-element
# straight-line PTX — at (1024, 16) that is ~100k virtual registers and
# ptxas takes half an hour. Per-lane running (val, idx) pairs keep the
# tile at ≤256 elements; a lane tie keeps the earlier chunk (smaller tile
# row ⇒ smaller vocab range ⇒ smaller index), and the final cross-lane
# min preserves the smallest-index-on-ties contract.
function lm_head_argmax_combine(
    Result::TileVector{Int32},
    LocalMax::TileMatrix{Float32},
    LocalIdx::TileMatrix{Int32},
    TILE_T::Int,
)
    padding_mode = ct.PaddingMode.Zero
    b = ct.bid(1)
    num_tiles = size(LocalMax, 1)
    num_chunks = ct.num_tiles(LocalMax, 1, (TILE_T, 1))

    offs_t = ct.arange(TILE_T) .- 1i32

    best_val = fill(-Inf32, (TILE_T, 1))
    best_idx = fill(typemax(Int32), (TILE_T, 1))

    for t in 1i32:num_chunks
        vals = ct.load(LocalMax, (t, b), (TILE_T, 1); padding_mode) → Float32
        idxs = ct.load(LocalIdx, (t, b), (TILE_T, 1); padding_mode) → Int32

        # Zero-padded rows past num_tiles would beat negative logits; mask them.
        rows = (t - 1i32) * Int32(TILE_T) .+ offs_t
        vals = ifelse.(rows .< Int32(num_tiles), vals, Float32(-Inf32))

        # Strict > keeps the earlier (smaller-index) chunk on lane ties.
        take = vals .> best_val
        best_idx = ifelse.(take, idxs, best_idx)
        best_val = max.(best_val, vals)
    end

    lane_max = maximum(best_val, dims=1)
    is_max = best_val .== lane_max
    idx = minimum(ifelse.(is_max, best_idx, typemax(Int32)), dims=1)
    ct.store(Result, (b,), reshape(idx, (1,)))

    return
end

# Fused lm-head GEMV + argmax: `Result[b] = argmax(Wᵀ X[:, b])`, 1-based,
# without materializing the `(N, B)` logits.
function lm_head_argmax!(
    (; Result),
    X, W;
    tensorcore = tensorcore_type(eltype(X)),
    TILE_N = 256,
    TILE_K = 128,
    space = ambientspace(Similar(X)),
    scratch = alloc(space, Pol.scratch(lm_head_argmax!, X, W; TILE_N)),
)
    (; LocalMax, LocalIdx) = scratch
    Wm, S = W isa FP8Weight ? (W.W, W.s) : (W, nothing)

    @sizes begin
        X => (K, B)
        Wm => (K, N)
        Result => (B,)
        LocalMax => (num_tiles, B)
        LocalIdx => (num_tiles, B)
    end

    @assert num_tiles == cld(N, TILE_N)
    @cutile(blocks=num_tiles,
        lm_head_argmax_split_fwd(
            X, Wm, S, LocalMax, LocalIdx,
            tensorcore,
            Constant(B),
            Constant(TILE_N),
            Constant(TILE_K),
        )
    )

    TILE_T = min(nextpow(2, num_tiles), 256)
    @cutile(blocks=(B,),
        lm_head_argmax_combine(
            Result, LocalMax, LocalIdx,
            Constant(TILE_T),
        )
    )
end

Pol.outputs(::typeof(lm_head_argmax!), X, W; kwargs...) =
    (; Result = Undef(Int32, (size(X, 2),)))

function Pol.scratch(::typeof(lm_head_argmax!), X, W; TILE_N)
    Wm = W isa FP8Weight ? W.W : W
    @sizes begin
        X  => (K, B)
        Wm => (K, N)
    end
    num_tiles = cld(N, TILE_N)
    return (;
        LocalMax = Undef(Float32, (num_tiles, B)),
        LocalIdx = Undef(Int32, (num_tiles, B)),
    )
end

Pol.@takes_space lm_head_argmax!
const lm_head_argmax = Allocating(lm_head_argmax!)

# ── exact top-K over materialized logits ─────────────────────────────────────
#
# DFlash2's candidate selector needs the top-K logit VALUES and ids per
# block position — argmax's fused-GEMV trick doesn't extend cheaply to
# K-selection, and the logits matrix for a block is small ((vocab, T·B)
# f32 ≈ 8 MB), so the caller materializes it with one `linear!` (the
# weight read is the same either way) and this kernel does K selection
# passes per column: scan for the max, record it, knock it out with a
# −Inf scatter, repeat. DESTRUCTIVE on L — it is scratch by contract.
# Reads K·vocab·4 bytes per column — trivial next to the head GEMM.
function topk_columns_fwd(
    L::TileMatrix{Float32},
    Vals::TileMatrix{Float32},
    Ids::TileMatrix{Int32},
    K::Int,
    TILE::Int,
)
    padding_mode = ct.PaddingMode.Zero
    b = ct.bid(1)
    V = size(L, 1)
    nch = ct.num_tiles(L, 1, (TILE, 1))
    offs = ct.arange(TILE) .- 1i32                     # 0-based lane rows
    for j in 1i32:Int32(K)
        best_val = fill(-Inf32, (TILE, 1))
        best_row = fill(typemax(Int32), (TILE, 1))
        for c in 1i32:nch
            v = ct.load(L, (c, b), (TILE, 1); padding_mode)
            rows0 = (c - 1i32) * Int32(TILE) .+ offs
            v = ifelse.(rows0 .< Int32(V), v, Float32(-Inf32))
            take = v .> best_val                        # ties keep earlier chunk
            best_row = ifelse.(take, rows0, best_row)
            best_val = max.(v, best_val)
        end
        m = maximum(best_val, dims=1)
        row0 = minimum(ifelse.(best_val .== m, best_row, typemax(Int32)), dims=1)
        ct.store(Vals, (j, b), m)
        ct.store(Ids, (j, b), row0 .+ 1i32)
        r1 = reshape(row0 .+ 1i32, (1,))
        ct.scatter(L, (r1, r1 .* 0i32 .+ b), fill(-Inf32, (1,)))
    end
    return
end

"""
    topk_columns!((; Vals, Ids), L; TILE = 512)

Per-column exact top-K of `L :: (V, N) Float32`: `Vals/Ids :: (K, N)`,
values descending, ids 1-based, ties to the smaller id. MUTATES `L`
(selected entries become −Inf) — pass scratch.
"""
function topk_columns!((; Vals, Ids), L; TILE = 512)
    @sizes begin
        L    => (V, N)
        Vals => (K, N)
        Ids  => (K, N)
    end
    @cutile(blocks=(N,),
        topk_columns_fwd(L, Vals, Ids, Constant(K), Constant(TILE)))
end
