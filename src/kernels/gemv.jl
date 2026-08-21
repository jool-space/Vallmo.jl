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

# ── quantized weights: W8A16 / W4A16 dequant-in-registers ────────────────────
#
# The unsloth Qwen3.8-27B-NVFP4 checkpoint (compressed-tensors mixed-precision)
# has two quantized schemes; both run through the same weights-stationary GEMV
# with dequant folded into the weight load — no activation quantization, no
# cuDNN. Conventions pinned empirically against the BF16 checkpoint
# (scratchpad/pin_quant.jl):
#
#   FP8   : w = f32(w8_e4m3) * s[channel]            (s: per-out-channel, BF16
#           on disk → f32 here; exact in BF16 — e4m3 ⊂ bf16)
#   NVFP4 : w = e2m1(nibble) * f32(e4m3_blockscale) / global_scale
#           nibbles low-first along K, blocks of 16 along K; the global
#           scale is stored as a divisor — folded into `s` as 1/gs at load
#           (per-channel so hcat'd parts keep their own gs).
#
# Dequant is exact in BF16 (e2m1 × e4m3 ≤ 6 significand bits), so the MMA
# runs in the same numeric class as the BF16 model.

struct FP8Weight{W,S}
    W :: W       # (K, M) Float8_E4M3FN — K-major, checkpoint orientation
    s :: S       # (M,)   Float32 — per-output-channel scale
end

struct NVFP4Weight{P,BS,S}
    packed :: P  # (K÷2, M)  UInt8 — two E2M1 nibbles per byte, low first, along K
    bscale :: BS # (K÷16, M) Float8_E4M3FN — per-16-block scales
    s      :: S  # (M,)      Float32 — per-channel 1/global_scale (spliced on hcat)
end

const QuantWeight = Union{FP8Weight, NVFP4Weight}
Base.size(w::FP8Weight) = size(w.W)
Base.size(w::NVFP4Weight) = (size(w.packed, 1) * 2, size(w.packed, 2))
Base.size(w::QuantWeight, i::Int) = size(w)[i]
Base.eltype(::QuantWeight) = BFloat16   # what the compute sees

function gemv_fp8_fwd(
    Y::TileMatrix,
    X::TileMatrix,
    W::TileMatrix{Float8_E4M3FN},
    S::TileVector{Float32},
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
    s = ct.load(S, (pid,), (TILE_M,); padding_mode)
    acc = acc .* reshape(s, (TILE_M, 1))
    ct.store(Y, (pid, 1), acc → eltype(Y))

    return
end

function gemv_nvfp4_fwd(
    Y::TileMatrix,
    X::TileMatrix,
    Wp::TileMatrix{UInt8},
    Bs::TileMatrix{Float8_E4M3FN},
    S::TileVector{Float32},
    Tc::Type,
    N_P::Int,
    TILE_M::Int,
    TILE_K::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid = ct.bid(1)
    num_k = ct.num_tiles(Wp, 1, (TILE_K ÷ 2, TILE_M))

    acc = zeros(Float32, (TILE_M, N_P))
    for i in 1i32:num_k
        x = ct.load(X, (i, 1), (TILE_K, N_P); padding_mode)
        wp = ct.load(Wp, (i, pid), (TILE_K ÷ 2, TILE_M); padding_mode, latency=2)
        w = reinterpret(Float4_E2M1FN, wp) → Tc          # (TILE_K, TILE_M)
        bs = ct.load(Bs, (i, pid), (TILE_K ÷ 16, TILE_M); padding_mode) → Tc
        w = reshape(
            reshape(w, (16, TILE_K ÷ 16, TILE_M)) .* reshape(bs, (1, TILE_K ÷ 16, TILE_M)),
            (TILE_K, TILE_M))
        acc = muladd((w)ᵀ, x → Tc, acc)
    end
    s = ct.load(S, (pid,), (TILE_M,); padding_mode)
    acc = acc .* reshape(s, (TILE_M, 1))
    ct.store(Y, (pid, 1), acc → eltype(Y))

    return
end

# Measured on GB10 (scratchpad/quant_tune.jl): the quantized kernels want
# TILE_M=128 (256 starves occupancy under the dequant registers), TILE_K=256
# — except long-K NVFP4, where 128 streams better.
quant_tile_m(M) = clamp(prevpow(2, max(cld(M, 40), 1)), 64, 128)

function _gemv_quant!(y, x, W::FP8Weight; TILE_M, TILE_K = 256, N_P = GEMV_MAX_N)
    @cutile(blocks=cld(size(y, 1), TILE_M),
        gemv_fp8_fwd(y, x, W.W, W.s, BFloat16,
            Constant(N_P), Constant(TILE_M), Constant(TILE_K)))
end

function _gemv_quant!(y, x, W::NVFP4Weight;
                      TILE_M, TILE_K = size(W, 1) > 8192 ? 128 : 256, N_P = GEMV_MAX_N)
    @cutile(blocks=cld(size(y, 1), TILE_M),
        gemv_nvfp4_fwd(y, x, W.packed, W.bscale, W.s, BFloat16,
            Constant(N_P), Constant(TILE_M), Constant(TILE_K)))
end

# Quantized GEMV entry: N ≤ GEMV_MAX_N goes straight through; larger N
# (prefill) is chunked over contiguous column views — each chunk re-reads
# the weights, which is fine for the short-prompt prefills we run and
# avoids a second (GEMM) code path entirely.
function gemv!(y, x, W::QuantWeight; TILE_M = quant_tile_m(size(y, 1)), kws...)
    @sizes begin
        x => (K, N)
        y => (M, N)
    end
    @assert size(W) == (K, M)
    if N <= GEMV_MAX_N
        _gemv_quant!(y, x, W; TILE_M, kws...)
    else
        for lo in 1:GEMV_MAX_N:N
            r = lo:min(lo + GEMV_MAX_N - 1, N)
            _gemv_quant!(view(y, :, r), view(x, :, r), W; TILE_M, kws...)
        end
    end
    return y
end

"""
    fp8_at_load(w) -> FP8Weight

Quantize a host BF16/F32 weight matrix `(K, M)` to per-channel FP8 at
load: `s[m] = amax(column m)/448`, values saturated into E4M3 (which has
no Inf — overflow would be NaN). Near-lossless for W8A16; used for the
BF16 DFlash draft, whose read it halves.
"""
function fp8_at_load(w)
    W = Float32.(w)
    s = vec(maximum(abs, W; dims = 1)) ./ 448f0
    s .= max.(s, 1f-20)
    w8 = Float8_E4M3FN.(clamp.(W ./ s', -448f0, 448f0))
    return FP8Weight(CuArray(w8), CuArray(s))
end
