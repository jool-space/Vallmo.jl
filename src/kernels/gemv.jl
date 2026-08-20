# Weights-stationary GEMV / small-N GEMM: `Y = Wᵀ X` with W stored (K, M) —
# K-major, the checkpoint's own orientation. Each block owns TILE_M output
# rows and streams over K; the batch dimension rides in the tile (the
# lm_head_argmax_split / decode_attention! trick), so every W tile is read
# once for all N columns.
#
# Exists because cuBLAS gemvx streams at only ~165–178 GB/s at short K on
# GB10, while this kernel shape measures ~230 GB/s — the HBM ceiling — at
# the same K (profiled: lm_head_argmax_split_fwd vs internal::gemvx).
# `linear!` routes small N (decode + block verify) here; large N (prefill)
# stays on the cuDNN GEMM, which is compute-bound territory where CUTLASS
# earns its keep.
#
# The batch tile is padded to a FIXED width N_P = GEMV_MAX_N, not
# nextpow(2, N): loads zero-fill the phantom columns, stores mask them.
# Fixed for two reasons: (1) the MMA lowering differs per tile width, so a
# fixed width makes per-column results bit-identical across batch sizes —
# chunked prefill == full prefill, and decode/verify projections agree
# exactly; (2) measured N_P=32 runs at the ~230 GB/s ceiling while N_P=8
# hits a pathological lowering at ~16 GB/s. Padding is masked, not read —
# the weight stream dominates and is identical either way.

function gemv_fwd(
    Y::TileMatrix,
    X::TileMatrix,
    W::TileMatrix,
    Tc::Type,
    N_P::Int,
    TILE_M::Int,
    TILE_K::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid = ct.bid(1)
    num_k = ct.num_tiles(W, 1, (TILE_K, TILE_M))

    acc = zeros(Float32, (TILE_M, N_P))
    for i in 1i32:num_k
        x = ct.load(X, (i, 1), (TILE_K, N_P); padding_mode)
        w = ct.load(W, (i, pid), (TILE_K, TILE_M); padding_mode, latency=2)
        acc = muladd((w)ᵀ → Tc, x → Tc, acc)
    end
    ct.store(Y, (pid, 1), acc → eltype(Y))

    return
end

# Above this, the batch tile stops paying for itself; route to cuDNN.
const GEMV_MAX_N = 32

function gemv!(
    y, x, W;
    tensorcore = tensorcore_type(eltype(x)),
    # small M starves the 48-SM grid at TILE_M=256 (M=2560 → 10 blocks,
    # ~187 GB/s); shrink the tile until there are ~40 blocks to spread
    TILE_M = clamp(prevpow(2, max(cld(size(W, 2), 40), 1)), 64, 256),
    TILE_K = 128,
    N_P = GEMV_MAX_N,
)
    @sizes begin
        x => (K, N)
        W => (K, M)
        y => (M, N)
    end
    @cutile(blocks=cld(M, TILE_M),
        gemv_fwd(
            y, x, W,
            tensorcore,
            Constant(N_P),
            Constant(TILE_M),
            Constant(TILE_K),
        )
    )
    return y
end
