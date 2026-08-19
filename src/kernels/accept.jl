# Speculative acceptance, on device — the step between a block verify and its
# commit, so the whole draft → verify → accept → commit round captures as one
# graph with no host in the loop.
#
# A round's block is [last token | T−1 drafts]; the verify pass produced the
# target's prediction at every position, Preds[t] = argmax after Block[1:t].
# Draft t (sitting at Block[t+1]) is right iff it equals Preds[t]; the
# accepted count n is the length of the leading run of right drafts. The
# committed tokens are then Preds[1:n+1] — the n matched drafts are those
# very predictions, and Preds[n+1] is the bonus — so the harvest is one
# masked scatter of the prediction column.
#
# Per sequence b:
#   Result[b]    = Preds[n+1, b]              — the new last token
#   Lengths[b]   = n + 1                      — tokens consumed this round
#   Positions[b] += n + 1                     — the clock
#   TokensOut[Step[b] + t − 1, b] = Preds[t, b]  for t ≤ n + 1;  Step[b] += n + 1
#
# A sequence that has already committed `max_new` rows (Step[b] > max_new)
# is finished: it commits nothing (Lengths 0, clock and result untouched),
# so a batch's faster sequences idle while the slowest catches up, and
# nothing runs past tokens_out or the context.
#
# Layout: Block, Preds (T, B) Int32; Result, Positions, Lengths, Step (B,);
# TokensOut (max_new + T − 1, B). TILE_T = nextpow(2, T), rows past T
# masked.

function accept_fwd(
    Block::TileMatrix{Int32},
    Preds::TileMatrix{Int32},
    Result::TileVector{Int32},
    Positions::TileVector{Int32},
    Lengths::TileVector{Int32},
    Step::TileVector{Int32},
    TokensOut::TileMatrix{Int32},
    MaxNew::Int32,
    T::Int,
    TILE_T::Int,
)
    padding_mode = ct.PaddingMode.Zero
    b = ct.bid(1)
    ts = ct.arange(TILE_T)                                   # 1..TILE_T
    bs = ts .* 0i32 .+ b
    step = ct.load(Step, (b,), (1,))
    active = step .<= MaxNew                                 # (1,) still generating
    preds = ct.load(Preds, (1, b), (TILE_T,); padding_mode)
    # draft t lives at Block[t+1]; beyond T there is no draft
    has_draft = ts .< Int32(T)
    drafts = ct.gather(Block, (ts .+ 1i32, bs); mask = has_draft)
    right = ifelse.((drafts .== preds) .& has_draft, 1i32, 0i32)
    # leading run: a running min is 1 exactly up to the first miss
    run = ct.accumulate(min, right; dims = 1, init = 1i32)
    n1 = sum(run, dims = 1)                                  # (1,) accepted drafts
    n1 = ifelse.(active, n1, -1i32)                          # finished: commit 0
    committed = ts .<= n1 .+ 1i32
    old = ct.load(Result, (b,), (1,))
    result = sum(ifelse.(ts .== n1 .+ 1i32, preds, 0i32), dims = 1)
    ct.store(Result, (b,), ifelse.(active, result, old))
    ct.store(Lengths, (b,), n1 .+ 1i32)
    pos = ct.load(Positions, (b,), (1,))
    ct.store(Positions, (b,), pos .+ n1 .+ 1i32)
    rows = step .+ ts .- 1i32
    ct.scatter(TokensOut, (rows, bs), preds; mask = committed)
    ct.store(Step, (b,), step .+ n1 .+ 1i32)
    return
end

function accept!(block, preds; result, positions, lengths, step, tokens_out, max_new::Int)
    @sizes begin
        block      => (T, B)
        preds      => (T, B)
        result     => (B,)
        positions  => (B,)
        lengths    => (B,)
        step       => (B,)
        tokens_out => (R, B)
    end
    R >= max_new + T - 1 || throw(DimensionMismatch(
        "tokens_out has $R rows; a round may commit up to $(max_new + T - 1)"))
    @cutile(blocks=(B,),
        accept_fwd(block, preds, result, positions, lengths, step, tokens_out,
                   Int32(max_new), Constant(T), Constant(nextpow(2, T)))
    )
end
