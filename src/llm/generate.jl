# generate.jl — the decode engine: closed-loop generation with optional
# graph capture. Model-agnostic; a model is a file that extends the two
# stubs below.
#
# ── The model contract ──────────────────────────────────────────────────────
#
#   prefill!(model, gen, ids; offset = 0)   ids :: (T, B) device Int32, 1-based.
#     Eager. Fills the model's caches (bulk writes, host offsets fine here),
#     computes the first generated token into `gen.result`, and — as its
#     FINAL act — seeds the clock: `gen.positions .= prompt_lengths .+ 1`,
#     the column where `result` will be processed. (Attention inside
#     prefill uses the pre-seed prompt lengths; seeding last keeps
#     "positions = decode's clock" exception-free.)
#     `offset > 0` is a suffix prefill: `ids` continue an already-resident
#     prefix of `offset` tokens (prefix caching — the caller restored the
#     matching recurrent state first).
#
#   step!(model, gen)
#     One decode step, and the capture target, so it must be:
#       - device-driven: reads `gen.result` (last token) and `gen.positions`
#         (the clock); no host-computed offsets, sizes, or copies;
#       - pool-allocation-free: temporaries carved from a model-owned
#         Arena, whose frames retract each step so every step replays the
#         same addresses — never the CUDA pool, whose allocation under
#         capture records a memory node that replays against garbage
#         (see Pol/capture.jl).
#     It writes the next token into `gen.result` and touches nothing else
#     of the engine's.
#
# The engine owns the clock. `advance!` — the only writer — harvests
# `gen.result` into the output buffer and bumps `positions` and `step`,
# on device, so a captured (step!; advance!) is self-advancing: the decode
# loop is `launch(exec)` and nothing else. Host work per token: zero.
# EOS detection and streaming happen in an amortized poll every
# `poll_every` tokens (one small device→host copy), off the hot path.
#
# Four phases (the qwen3.5-triton ritual, minus its per-token host writes):
# prefill (eager) → warmup (eager step!s; plan caches and autotune spend
# themselves) → capture one (step!; advance!) → replay. Stream capture
# records without executing, so the capture itself produces no token —
# state is untouched and the first replay continues exactly where warmup
# left off. Token ids are 1-based end to end; subtract 1 at the tokenizer.

using CUDACore: CUDACore, CuVector, CuMatrix, capture, instantiate, launch

function prefill! end
function step! end

# ── The block contract (speculative decoding) ───────────────────────────────
#
#   verify!(model, gen)    runs `gen.block` (T, B) — per sequence the last
#     token followed by T−1 drafts, token t at clock position + t − 1 — and
#     writes the model's prediction at every position to `gen.preds`. Same
#     rules as step!, plus: recurrent state is read, not advanced.
#   commit!(model, gen)    advances recurrent state to the accepted prefix,
#     `gen.lengths` tokens per sequence, after the engine's `accept!`.
#   space(model)           the model's Arena; the engine frames one round
#     (draft → verify → accept → commit) on it, so buffers verify! keeps
#     for commit! live exactly that long.
#
# Acceptance is the engine's: `accept!(gen)` compares drafts to predictions
# on device, commits Preds[1:n+1] to the output, advances positions, and
# leaves the bonus token in `gen.result` — so a round is self-advancing and
# captures whole, like (step!; advance!).

function verify! end
function commit! end
function space end

# view minus the bounds check. GPUArrays' `view` checks device indices with a
# mapreduce + scalar read — a host sync, capture-illegal — and `@inbounds`
# can't elide it across a non-inlined call. Same SubArray its NonContiguous
# path builds; indices must be in bounds by construction.
uview(A, I...) = Base.unsafe_view(A, Base.to_indices(A, I)...)

struct Generation
    positions   :: CuVector{Int32}   # (B,) the device clock: current token's column
    step        :: CuVector{Int32}   # (B,) next row of tokens_out to write, per sequence
    result      :: CuVector{Int32}   # (B,) last generated token, 1-based
    tokens_out  :: CuMatrix{Int32}   # (max_new + T − 1, B) harvested tokens
    lin         :: CuVector{Int32}   # (B,) scratch: linear harvest indices
    col_offsets :: CuVector{Int32}   # (B,) 0-based column strides into tokens_out
    max_new     :: Int
    # the block (speculative decoding); T = 1 is plain autoregression
    T           :: Int               # block size: last token + T − 1 drafts
    block       :: CuMatrix{Int32}   # (T, B) the round's candidates
    preds       :: CuMatrix{Int32}   # (T, B) the model's prediction per position
    lengths     :: CuVector{Int32}   # (B,) tokens committed last round (1..T)
end

function Generation(B::Int, max_new::Int; T::Int = 1)
    T >= 1 || throw(ArgumentError("block size T must be ≥ 1, got $T"))
    rows = max_new + T - 1            # a round may overrun max_new by T − 1
    Generation(
        CuVector{Int32}(undef, B),
        CuVector{Int32}(undef, B),
        CuVector{Int32}(undef, B),
        CuMatrix{Int32}(undef, rows, B),
        CuVector{Int32}(undef, B),
        CuVector{Int32}((0:B-1) .* rows),
        max_new, T,
        CuMatrix{Int32}(undef, T, B),
        CuMatrix{Int32}(undef, T, B),
        CuVector{Int32}(undef, B),
    )
end

function reset!(gen::Generation)
    gen.step .= Int32(1)
    gen.tokens_out .= Int32(0)
    gen.lengths .= Int32(1)
    return gen
end

# Speculative acceptance (see kernels/accept.jl): drafts vs predictions →
# committed tokens, positions, result, lengths — all on device.
accept!(gen::Generation) = accept!(gen.block, gen.preds;
    result = gen.result, positions = gen.positions, lengths = gen.lengths,
    step = gen.step, tokens_out = gen.tokens_out, max_new = gen.max_new)

# Harvest the current token into the output buffer. After prefill the
# clock already points at the column where `result` will be processed, so
# the prefill harvest is this alone — bumping the clock there would skip a
# cache column (every decode token one too far from the prompt, attention
# reading an all-zero key/value in between).
function harvest!(gen::Generation)
    gen.lin .= gen.step .+ gen.col_offsets
    uview(vec(gen.tokens_out), gen.lin) .= gen.result   # in bounds: step ≤ max_new
    gen.step .+= 1
    return gen
end

# Harvest the step's token and advance the clock — the only writer of
# `positions`, once per step, captured along with step!.
function advance!(gen::Generation)
    harvest!(gen)
    gen.positions .+= 1
    return gen
end

# One device→host copy per poll: rows lo:hi of tokens_out. Returns the
# host chunk so the caller can stream it and check for EOS.
poll(gen::Generation, lo::Int, hi::Int) = Array(@view gen.tokens_out[lo:hi, :])

# The committed row count per sequence — where the spec engine's rounds have
# written up to; one small device→host copy.
committed(gen::Generation) = Array(gen.step) .- Int32(1)

# `eos` is a single id or a collection of them (Qwen3.8 stops on either
# <|im_end|> or <|endoftext|>); normalized to a tuple for the poll check.
eos_ids(eos) = eos === nothing ? nothing :
               eos isa Integer ? (Int32(eos),) : Tuple(Int32.(collect(eos)))

function _run!(model, gen::Generation, ids;
    max_new_tokens, launch_step!::F, eos, poll_every, on_tokens,
    prefill_offset::Int = 0, on_prefilled = nothing,
) where {F}
    eos = eos_ids(eos)
    reset!(gen)
    prefill_s = CUDACore.@elapsed begin
        prefill!(model, gen, ids; offset = prefill_offset)
        harvest!(gen)                        # prefill's token is row 1
    end
    # The prefix-caching hook: state is post-prefill, pre-decode — the
    # last moment it matches the prompt rather than the generation.
    isnothing(on_prefilled) || on_prefilled()

    n = 1
    polled = 0
    stop = false
    decode_s = CUDACore.@elapsed while n < max_new_tokens && !stop
        launch_step!()
        n += 1
        if n - polled >= poll_every || n == max_new_tokens
            chunk = poll(gen, polled + 1, n)
            isnothing(on_tokens) || on_tokens(chunk)
            isnothing(eos) || (stop = any(in(eos), chunk))
            polled = n
        end
    end

    tokens = Array(@view gen.tokens_out[1:n, :])
    timing = (;
        prefill_s,
        decode_s,
        decode_tokens = n - 1,
        tok_s = (n - 1) / decode_s,
        itl_ms = 1000 * decode_s / (n - 1),
    )
    return (; tokens, timing)
end

"""
    generate!(model, gen, ids; max_new_tokens, eos = nothing, poll_every = 8,
              on_tokens = nothing)

Eager generation (M1): every step launched from the host. The correctness
baseline that `generate_captured!` must match token-for-token.
"""
function generate!(model, gen::Generation, ids; max_new_tokens,
    eos = nothing, poll_every = 8, on_tokens = nothing,
    prefill_offset::Int = 0, on_prefilled = nothing,
)
    _run!(model, gen, ids; max_new_tokens, eos, poll_every, on_tokens,
        prefill_offset, on_prefilled,
        launch_step! = () -> (step!(model, gen); advance!(gen)))
end

"""
    CaptureSession()

The captured decode's cross-call state: the instantiated graph and how
much warmup has been spent. The graph records raw addresses, so it is
valid for exactly one (model, gen) pair — the same buffers replay
verbatim whatever tokens they hold. Pass one session to every
[`generate_captured!`](@ref) against that pair and warmup + capture are
paid once per process, not once per generation.
"""
mutable struct CaptureSession
    exec   :: Any
    n_warm :: Int
end
CaptureSession() = CaptureSession(nothing, 0)

"""
    generate_captured!(model, gen, ids; max_new_tokens, warmup = 3,
                       session = CaptureSession(), kwargs...)

Captured generation (M2): `warmup` eager steps (autotune, plan caches, and
pool allocations spend themselves), then one (step!; advance!) recorded as a
CUDA graph and replayed for the remaining tokens. Capture records without
executing, so warmup's last state flows straight into the first replay.
The default fresh `session` re-warms and re-captures every call; a served
model passes its own [`CaptureSession`](@ref) and replays from token 1.
"""
function generate_captured!(model, gen::Generation, ids; max_new_tokens,
    warmup = 3, session::CaptureSession = CaptureSession(),
    eos = nothing, poll_every = 8, on_tokens = nothing,
    prefill_offset::Int = 0, on_prefilled = nothing,
)
    function launch_step!()
        if session.n_warm < warmup
            step!(model, gen); advance!(gen)
            session.n_warm += 1
        else
            if isnothing(session.exec)
                graph = capture() do
                    step!(model, gen); advance!(gen)
                end
                session.exec = instantiate(graph)
            end
            launch(session.exec)
        end
    end
    _run!(model, gen, ids; max_new_tokens, eos, poll_every, on_tokens,
        prefill_offset, on_prefilled, launch_step!)
end


# ── speculative decoding ────────────────────────────────────────────────────
#
# A round: `draft!(gen)` fills gen.block[2:T, :] (the engine has put the last
# token in row 1); verify!; accept!; commit!. Rounds commit 1..T tokens per
# sequence, so tokens_out fills raggedly — `gen.step` is per sequence and
# polling reads up to the slowest sequence's row.

function _run_spec!(model, gen::Generation, ids;
    max_new_tokens, launch_round!::F, eos, poll_every, on_tokens,
    prefill_offset::Int = 0, on_prefilled = nothing,
) where {F}
    max_new_tokens <= gen.max_new || throw(ArgumentError(
        "max_new_tokens = $max_new_tokens exceeds this Generation's $(gen.max_new)"))
    eos = eos_ids(eos)
    reset!(gen)
    prefill_s = CUDACore.@elapsed begin
        prefill!(model, gen, ids; offset = prefill_offset)
        harvest!(gen)                        # prefill's token is row 1
    end
    isnothing(on_prefilled) || on_prefilled()

    rounds = 0
    polled = 0                               # rows streamed so far
    done = 1                                 # rows every sequence has committed
    stop = false
    decode_s = CUDACore.@elapsed while done < max_new_tokens && !stop
        launch_round!()
        rounds += 1
        if rounds % poll_every == 0
            done = minimum(committed(gen))
            hi = min(done, max_new_tokens)
            if hi > polled
                chunk = poll(gen, polled + 1, hi)
                isnothing(on_tokens) || on_tokens(chunk)
                isnothing(eos) || (stop = any(in(eos), chunk))
                polled = hi
            end
        end
    end

    n = min(done, max_new_tokens)
    tokens = Array(@view gen.tokens_out[1:n, :])
    timing = (;
        prefill_s,
        decode_s,
        decode_tokens = n - 1,
        rounds,
        tokens_per_round = (n - 1) / max(rounds, 1),
        tok_s = (n - 1) / decode_s,
    )
    return (; tokens, timing)
end

"""
    generate_spec!(model, gen, ids; draft!, max_new_tokens, eos = nothing,
                   poll_every = 1, on_tokens = nothing)

Eager speculative generation with block size `gen.T`: each round the engine
puts the last token in `gen.block[1, :]`, `draft!(gen)` fills rows `2:T`
(device-driven — it is captured too), and the model verifies, accepts, and
commits. Greedy and exact: with any draft, the output equals `generate!`'s.
"""
function generate_spec!(model, gen::Generation, ids; draft!, max_new_tokens,
    eos = nothing, poll_every = 1, on_tokens = nothing,
    prefill_offset::Int = 0, on_prefilled = nothing,
)
    round!() = scratchspace(space(model)) do _
        gen.block[1, :] .= gen.result
        draft!(gen)
        verify!(model, gen)
        accept!(gen)
        commit!(model, gen)
    end
    _run_spec!(model, gen, ids; max_new_tokens, eos, poll_every, on_tokens,
        prefill_offset, on_prefilled, launch_round! = round!)
end

"""
    generate_spec_captured!(model, gen, ids; draft!, max_new_tokens, warmup = 3,
                            session = CaptureSession(), kwargs...)

Captured speculative generation: `warmup` eager rounds, then one round
(draft → verify → accept → commit) recorded as a CUDA graph and replayed.
"""
function generate_spec_captured!(model, gen::Generation, ids; draft!, max_new_tokens,
    warmup = 3, session::CaptureSession = CaptureSession(),
    eos = nothing, poll_every = 1, on_tokens = nothing,
    prefill_offset::Int = 0, on_prefilled = nothing,
)
    round!() = scratchspace(space(model)) do _
        gen.block[1, :] .= gen.result
        draft!(gen)
        verify!(model, gen)
        accept!(gen)
        commit!(model, gen)
    end
    function launch_round!()
        if session.n_warm < warmup
            round!()
            session.n_warm += 1
        else
            if isnothing(session.exec)
                graph = capture() do
                    round!()
                end
                session.exec = instantiate(graph)
            end
            launch(session.exec)
        end
    end
    _run_spec!(model, gen, ids; max_new_tokens, eos, poll_every, on_tokens,
        prefill_offset, on_prefilled, launch_round!)
end
