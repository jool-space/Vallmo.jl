# DFlash2's candidate selector, greedy — the pairwise re-ranking that turns
# per-position top-K marginals into one coherent path. Walking the block
# left to right, position t+1's token is
#
#   argmax_k  unary[k] + ⟨ pred_cb[:, prev] ⊙ h_{t+1}, succ_cb[:, cand_k] ⟩
#
# where `prev` is the previous choice (position 1's anchor starts the
# chain), h is the rank-R `hidden_projection` of the draft hidden state,
# and unary/cand are the top-K logits. Inherently sequential over the
# block, so one CTA per sequence loops the T−1 steps; each step is two
# tiny gathers (an (R,) predecessor column and an (R, K) candidate slab)
# and a rank-R contraction. Writes the choice straight into Block rows
# 2..T — row 1 is read as the anchor. Ties: torch.argmax takes the first
# maximum, so the min-index reduction matches the reference.

function selector_chain_fwd(
    Block::TileMatrix{Int32},        # (T, B): row 1 read, rows 2..T written
    TopVals::TileArray3{Float32},    # (K, T, B); columns 2..T used
    TopIds::TileArray3{Int32},
    H,                               # (R, T, B) hidden projection
    PredCB,                          # (R, V) — column per token id
    SuccCB,                          # (R, V)
    R::Int,
    K::Int,
    T::Int,
)
    b = ct.bid(1)
    rs = ct.arange(R)
    ks = ct.arange(K)
    pred = ct.load(Block, (1, b), (1, 1))
    for t in 1i32:Int32(T - 1)
        pr = reshape(pred, (1,))
        p = ct.gather(PredCB, (rs, rs .* 0i32 .+ pr)) → Float32          # (R,)
        h = reshape(ct.load(H, (1, t + 1i32, b), (R, 1, 1)), (R,)) → Float32
        w = p .* h
        cids = reshape(ct.load(TopIds, (1, t + 1i32, b), (K, 1, 1)), (K,))
        S = ct.gather(SuccCB, (reshape(rs, (R, 1)), reshape(cids, (1, K)))) → Float32
        unary = reshape(ct.load(TopVals, (1, t + 1i32, b), (K, 1, 1)), (K,))
        scores = unary .+ reshape(sum(reshape(w, (R, 1)) .* S, dims = 1), (K,))
        m = maximum(scores, dims = 1)
        jmin = minimum(ifelse.(scores .== m, ks, typemax(Int32)), dims = 1)
        pred = reshape(sum(ifelse.(ks .== jmin, cids, 0i32), dims = 1), (1, 1))
        ct.store(Block, (t + 1i32, b), pred)
    end
    return
end

"""
    selector_chain!(block, topvals, topids, H, pred_cb, succ_cb)

Fill `block[2:T, :]` with the selector's greedy path; `block[1, :]` is the
anchor. `topvals/topids :: (K, T, B)`, `H :: (R, T, B)`,
`pred_cb/succ_cb :: (R, V)`.
"""
function selector_chain!(block, topvals, topids, H, pred_cb, succ_cb)
    @sizes begin
        block   => (T, B)
        topvals => (K, T, B)
        topids  => (K, T, B)
        H       => (R, T, B)
        pred_cb => (R, V)
        succ_cb => (R, V)
    end
    @cutile(blocks=(B,),
        selector_chain_fwd(block, topvals, topids, H, pred_cb, succ_cb,
                           Constant(R), Constant(K), Constant(T)))
end
