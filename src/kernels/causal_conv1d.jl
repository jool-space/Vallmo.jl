# Depthwise causal conv1d over the channel dim, with optional bias and
# activation. Decode form shifts a (D, K, B) ring-buffer state; sequence
# form reads left context directly from X.

#=== single step ===#

function causal_conv1d_update_fwd(
    Y::TileMatrix,       # (D, B) — output
    X::TileMatrix,       # (D, B) — new input
    S::TileArray3,   # (D, K, B) — ring buffer in, read only
    S′::TileArray3,  # (D, K, B) — shifted ring buffer out (alias in place:
                         #   col i+1 is read before iteration i+1 stores it)
    Weight::TileMatrix,  # (D, K) — conv weights
    Bias::Optional{TileVector},    # (D,)
    σ::Optional{Function},
    TILE_D::Int,
    KERNEL_SIZE::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid, b = ct.bid(1), ct.bid(2)

    x = ct.load(X, (pid, b), (TILE_D,); padding_mode) → Float32
    acc = zeros(Float32, TILE_D)

    for i in 1i32:KERNEL_SIZE
        s = i == KERNEL_SIZE ? x :
            ct.load(S, (pid, i + 1i32, b), (TILE_D,); padding_mode) → Float32

        ct.store(S′, (pid, i, b), s → eltype(S′))

        w = ct.load(Weight, (pid, i), (TILE_D,); padding_mode) → Float32
        acc = acc .+ s .* w
    end

    isnothing(Bias) || (acc = acc .+ ct.load(Bias, (pid,), (TILE_D,); padding_mode) → Float32)
    isnothing(σ) || (acc = σ.(acc))

    ct.store(Y, (pid, b), acc → eltype(Y))

    return
end

function causal_conv1d!((; Y, S′), X, S, Weight, Bias; σ=nothing)
    @sizes begin
        Y      => (D, B)
        X      => (D, B)
        S      => (D, K, B)
        S′     => (D, K, B)
        Weight => (D, K)
        Bias   => (D,)
    end

    TILE_D = 64
    @cutile(blocks=(cld(D, TILE_D), B),
        causal_conv1d_update_fwd(
            Y, X, S, S′, Weight, Bias, σ,
            Constant(TILE_D),
            Constant(K),
        )
    )
end

Pol.outputs(::typeof(causal_conv1d!), X, S, args...; kws...) =
    (; Y = Undef(X), S′ = Undef(S))

const causal_conv1d = Allocating(causal_conv1d!)


#=== full sequence ===#

# Tokens are columns of X (D, N), N = T·B with each sequence's T tokens
# contiguous — the projection's own layout, so a block rides in with no
# permute. Left context comes from the ring state S (D, K, B) when given
# (column K newest: x_{t-(K-i)} in column i — the update kernel's convention),
# zeros otherwise (a fresh sequence). S′ seeds the ring buffer with the last
# K inputs so decode continues at T + 1.
#
# Grid: (ceil(D/TILE_D), B), each block handles TILE_D channels for all T
# positions of one sequence.

function causal_conv1d_sequence_fwd(
    Y::TileMatrix,       # (D, N) — output
    X::TileMatrix,       # (D, N)
    Weight::TileMatrix,  # (D, K)
    Bias::Optional{TileVector},    # (D,)
    σ::Optional{Function},
    S::Optional{TileArray3},   # (D, K, B) — left context (read only)
    S′::Optional{TileArray3},  # (D, K, B) — seed for decode handoff (write-only)
    T_len::Int32,
    TILE_D::Int,
    KERNEL_SIZE::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid = ct.bid(1)  # tile along D
    b   = ct.bid(2)  # batch
    col0 = (b - 1i32) * T_len        # this sequence's first column, minus one

    bias = isnothing(Bias) ? nothing :
        ct.load(Bias, (pid,), (TILE_D,); padding_mode) → Float32

    for t in 1i32:T_len
        acc = zeros(Float32, TILE_D)

        for k in 1i32:KERNEL_SIZE
            src_t = t - Int32(KERNEL_SIZE) + k
            if src_t >= 1i32
                x_val = ct.load(X, (pid, col0 + src_t), (TILE_D,); padding_mode) → Float32
            elseif !isnothing(S)
                x_val = ct.load(S, (pid, Int32(KERNEL_SIZE) + src_t, b), (TILE_D,); padding_mode) → Float32
            else
                x_val = zeros(Float32, TILE_D)
            end
            w_val = ct.load(Weight, (pid, k), (TILE_D,); padding_mode) → Float32
            acc = acc .+ x_val .* w_val
        end

        isnothing(bias) || (acc = acc .+ bias)
        isnothing(σ) || (acc = σ.(acc))

        ct.store(Y, (pid, col0 + t), acc → eltype(Y))
    end

    # Seed the decode ring buffer: S′[:, i] = x_{T-K+i} — raw inputs, from S
    # where the sequence is shorter than the window (zeros if no S).
    if !isnothing(S′)
        for i in 1i32:KERNEL_SIZE
            src_t = T_len - Int32(KERNEL_SIZE) + i
            if src_t >= 1i32
                s = ct.load(X, (pid, col0 + src_t), (TILE_D,); padding_mode) → Float32
            elseif !isnothing(S)
                s = ct.load(S, (pid, Int32(KERNEL_SIZE) + src_t, b), (TILE_D,); padding_mode) → Float32
            else
                s = zeros(Float32, TILE_D)
            end
            ct.store(S′, (pid, i, b), s → eltype(S′))
        end
    end

    return
end

# X may be (D, T, B) or (D, N) with `T` given; Y matches X's rank.
function causal_conv1d_sequence!((; Y), X, Weight, Bias; σ=nothing, S=nothing, S′=nothing,
                                 T::Union{Int,Nothing}=nothing)
    if ndims(X) == 3
        T === nothing || T == size(X, 2) || throw(DimensionMismatch(
            "T = $T does not match X's time extent $(size(X, 2))"))
        T = size(X, 2)
        X = reshape(X, size(X, 1), :)
        Y = reshape(Y, size(Y, 1), :)
    end
    T === nothing && throw(ArgumentError("causal_conv1d_sequence!: X is (D, N); pass T"))
    @sizes begin
        Y      => (D, N)
        X      => (D, N)
        Weight => (D, K)
        Bias   => (D,)
    end
    N % T == 0 || throw(DimensionMismatch("$N tokens are not a multiple of T = $T"))
    nb = N ÷ T
    for st in (S, S′)
        st === nothing || size(st) == (D, K, nb) || throw(DimensionMismatch(
            "ring state is $(size(st)); expected $((D, K, nb)) for $N tokens at T = $T"))
    end

    TILE_D = 64
    @cutile(blocks=(cld(D, TILE_D), nb),
        causal_conv1d_sequence_fwd(
            Y, X, Weight, Bias, σ, S, S′,
            Int32(T),        # runtime: only a loop bound — a Constant here
                             # would recompile the kernel per sequence length
            Constant(TILE_D),
            Constant(K),
        )
    )
end

Pol.outputs(::typeof(causal_conv1d_sequence!), X, W, B; kws...) =
    (; Y = Undef(X))

const causal_conv1d_sequence = Allocating(causal_conv1d_sequence!)


#=== commit: re-seed the ring buffer at an accepted length ===#

# After a block of T inputs X (D, N) was run against ring state S, keep
# only the first lengths[b] of them: S′[:, i] = x_{L-K+i}, from X where
# L-K+i ≥ 1 and from S's own columns (K + L - K + i = L + i) otherwise. In
# place (S′ = S) is safe: iteration i reads column L + i > i and writes
# column i, ascending, so no read sees a write.

function causal_conv1d_commit_fwd(
    S′::TileArray3,      # (D, K, B)
    S::TileArray3,       # (D, K, B) — the pre-block state (alias in place)
    X::TileMatrix,       # (D, N)
    Lengths::TileVector{Int32},   # (B,) — 1 ≤ L ≤ T
    T_len::Int32,
    TILE_D::Int,
    KERNEL_SIZE::Int,
)
    padding_mode = ct.PaddingMode.Zero
    pid, b = ct.bid(1), ct.bid(2)
    col0 = (b - 1i32) * T_len
    L = Lengths[b]
    for i in 1i32:KERNEL_SIZE
        src_t = L - Int32(KERNEL_SIZE) + i
        if src_t >= 1i32
            s = ct.load(X, (pid, col0 + src_t), (TILE_D,); padding_mode) → Float32
        else
            s = ct.load(S, (pid, Int32(KERNEL_SIZE) + src_t, b), (TILE_D,); padding_mode) → Float32
        end
        ct.store(S′, (pid, i, b), s → eltype(S′))
    end
    return
end

function causal_conv1d_commit!((; S′), X, S; lengths, T::Int)
    @sizes begin
        S′      => (D, K, B)
        S       => (D, K, B)
        X       => (D, N)
        lengths => (B,)
    end
    N == T * B || throw(DimensionMismatch(
        "$N tokens are not $T per sequence over $B sequences"))
    TILE_D = 64
    @cutile(blocks=(cld(D, TILE_D), B),
        causal_conv1d_commit_fwd(
            S′, S, X, lengths, Int32(T),
            Constant(TILE_D), Constant(K),
        )
    )
end

Pol.outputs(::typeof(causal_conv1d_commit!), X, S; kws...) = (; S′ = Undef(S))
