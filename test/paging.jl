# paging.jl — conformance tests for paged KV attention, KVPool allocation,
# copy-on-write forking, content-addressed prefix caching, LRU eviction,
# hybrid states, and multi-device pool placement. Runs after corpus.jl.

# Snapshot every physical page owned by `seq` from its pool (for bit-exact checks).
function snapshot_seq_pages(seq::Vallmo.PagedSequence)
    P = seq.pool.page_size
    out = Any[]
    for l in seq.pool.layers
        l === nothing && continue
        for p in seq.pages
            r = ((Int(p) - 1) * P + 1):(Int(p) * P)
            push!(out, copy(l.K[:, r, :]))
            push!(out, copy(l.V[:, r, :]))
        end
    end
    for x in Vallmo.arrays(seq.seq_state)
        push!(out, copy(x))
    end
    out
end

@testset "paged KV conformance (eager): $(c.name)" for c in CORPUS
    m64 = corpus_model(c, Float64)
    mbf = corpus_model(c, BFloat16)

    @testset "generate parity vs dense across page sizes" begin
        dense_out = Vallmo.generate(m64, c.prompts; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))
        for P in (4, 8, 32)
            got = Vallmo.generate(m64, c.prompts; max_new = 5, eos = NEVER_EOS, chunks = (4, 1), paged = true, page_size = P)
            @test got == dense_out
        end
        # BFloat16 parity against dense BFloat16
        dense_bf = Vallmo.generate(mbf, c.prompts; max_new = 4, eos = NEVER_EOS, chunks = (4, 1))
        got_bf = Vallmo.generate(mbf, c.prompts; max_new = 4, eos = NEVER_EOS, chunks = (4, 1), paged = true, page_size = 4)
        @test got_bf == dense_bf
    end

    @testset "logits parity vs dense (Float64, rtol = 1e-12)" begin
        w = m64.weights
        cfg = c.cfg
        T, B, P = c.T, 3, 4
        tokens = Int32.(rand(MersenneTwister(31), 1:c.vocab, T, B))
        positions = repeat(Int32.(1:T), 1, B)

        s_dense = Vallmo.states(cfg, B, zeros(Float64, 0))
        logits_dense = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, s_dense, tokens, positions))

        pool = Vallmo.KVPool(m64; page_size = P, num_pages = 32)
        batch = Vallmo.PagedBatch(m64, pool, B)
        ps = Vallmo.prepare_step!(m64, batch, positions)
        logits_paged = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, ps, tokens, positions))
        Vallmo.commit_step!(m64, batch, tokens, positions)
        @test isapprox(logits_paged, logits_dense; rtol = 1e-12, atol = 1e-12)

        # Follow-up uneven decode step
        Vallmo.sync_seq_states!(m64, batch)
        tok2 = Int32.(rand(MersenneTwister(32), 1:c.vocab, 1, B))
        pos2 = Int32[T+1 T+1 0]  # sequence 3 is idle!
        idle_before = snapshot_seq_pages(batch.seqs[3])
        x_d2 = Vallmo.trunk!(w, cfg, s_dense, tok2, pos2)
        l_d2 = Vallmo.head(w, cfg, x_d2[:, 1, :])

        ps2 = Vallmo.prepare_step!(m64, batch, pos2)
        x_p2 = Vallmo.trunk!(w, cfg, ps2, tok2, pos2)
        Vallmo.commit_step!(m64, batch, tok2, pos2)
        Vallmo.sync_seq_states!(m64, batch)
        l_p2 = Vallmo.head(w, cfg, x_p2[:, 1, :])
        @test isapprox(l_p2[:, 1:2], l_d2[:, 1:2]; rtol = 1e-12, atol = 1e-12)
        # Idle sequence 3 pages + hybrid states bit-identical before and after step
        idle_after = snapshot_seq_pages(batch.seqs[3])
        @test all(a == b for (a, b) in zip(idle_after, idle_before))

        Vallmo.release!(batch)
        Vallmo.clear_prefix_cache!(pool)
        @test Vallmo.free_pages(pool) == pool.capacity
        @test all(==(0), pool.refcount)
    end

    @testset "padded prefill + EOS freeze parity" begin
        # Padded prefill with pad_cutoff = 1 on a prompt of length 5 into (8, 1)
        m_pad = Vallmo.Model(m64.weights, c.cfg; chunks = (8, 1), pad_cutoff = 1)
        p = c.prompts[3]
        ref_tok = Vallmo.prefill!(m64, Vallmo.states(m64, 1), p; chunks = (1,))

        pool = Vallmo.KVPool(m_pad; page_size = 4, num_pages = 16)
        b = Vallmo.PagedBatch(m_pad, pool, 1)
        tok_pad = fill(p[end], 8, 1); tok_pad[1:5, 1] .= p
        pos_pad = zeros(Int32, 8, 1); pos_pad[1:5, 1] .= Int32.(1:5)
        ps = Vallmo.prepare_step!(m_pad, b, pos_pad)
        got_tok = only(Vallmo.forward!(m_pad, ps, tok_pad, pos_pad))
        Vallmo.commit_step!(m_pad, b, tok_pad, pos_pad)
        @test got_tok == ref_tok
        @test b.seqs[1].len == 5
        Vallmo.release!(b)

        # Early EOS stop freezes sequence 1 while sequence 2 continues
        ahead = Vallmo.generate(m64, c.prompts[1:2]; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))
        eos_tok = ahead[1][2]
        got_eos = Vallmo.generate(m64, c.prompts[1:2]; max_new = 5, eos = eos_tok, chunks = (4, 1), paged = true, page_size = 4)
        ref_eos = Vallmo.generate(m64, c.prompts[1:2]; max_new = 5, eos = eos_tok, chunks = (4, 1))
        @test got_eos == ref_eos
    end

    @testset "prefix sharing, fork COW, and LRU eviction" begin
        P = 4
        prefix = Int32.(rand(MersenneTwister(99), 1:c.vocab, 2P))   # 8 tokens = 2 full pages
        pA = vcat(prefix, Int32.(rand(MersenneTwister(101), 1:c.vocab, 3)))
        pB = vcat(prefix, Int32.(rand(MersenneTwister(102), 1:c.vocab, 5)))
        ref = Vallmo.generate(m64, [pA, pB]; max_new = 4, eos = NEVER_EOS, chunks = (4, 1))

        pool = Vallmo.KVPool(m64; page_size = P, num_pages = 16)
        # Prefill pA first (chunks=(4, 1) lands cleanly on page boundaries 4 and 8)
        bA = Vallmo.PagedBatch(m64, pool, 1)
        nextA = Vallmo.prefill!(m64, bA, pA; chunks = (4, 1))
        @test Vallmo.cached_pages(pool) == 2

        # pB matches both cached full pages (8 tokens) and shares their exact physical pages!
        bB = Vallmo.PagedBatch(m64, pool, 1)
        @test Vallmo.peek_prefix_length(pool, pB) == 2P
        nextB = Vallmo.prefill!(m64, bB, pB; chunks = (4, 1))
        @test bB.seqs[1].pages[1:2] == bA.seqs[1].pages[1:2]
        @test pool.refcount[bA.seqs[1].pages[1]] == 2
        @test pool.refcount[bA.seqs[1].pages[2]] == 2
        # Private tail pages must be distinct
        @test bB.seqs[1].pages[3] != bA.seqs[1].pages[3]

        # Decode both together in one zero-copy batch and verify exact match to dense
        together = Vallmo.PagedBatch(m64, [bA.seqs[1], bB.seqs[1]])
        outs = [Int32[], Int32[]]
        Vallmo.decode!((b, t) -> push!(outs[b], t), m64, together, [nextA, nextB], [length(pA), length(pB)]; max_new = 4, eos = NEVER_EOS)
        @test outs == ref

        # Fork mid-page (len = 11 -> 2 full pages + partial tail of 3 tokens):
        # full pages shared, tail page copied privately, divergent continuations match dense.
        bF1 = Vallmo.PagedBatch(m64, pool, 1)
        Vallmo.prefill!(m64, bF1, pA; chunks = (4, 1))
        seqF2 = Vallmo.fork_sequence(m64, bF1.seqs[1])
        @test seqF2.pages[1:2] == bF1.seqs[1].pages[1:2]
        @test seqF2.pages[3] != bF1.seqs[1].pages[3]
        bF2 = Vallmo.PagedBatch(m64, [seqF2])
        tail1 = Int32[mod1(1, c.vocab), mod1(2, c.vocab)]
        tail2 = Int32[mod1(3, c.vocab), mod1(4, c.vocab)]
        t1 = Vallmo.prefill!(m64, bF1, tail1; from = length(pA), chunks = (1,), prefix_cache = false)
        t2 = Vallmo.prefill!(m64, bF2, tail2; from = length(pA), chunks = (1,), prefix_cache = false)
        @test t1 == Vallmo.prefill!(m64, Vallmo.states(m64, 1), vcat(pA, tail1); chunks = (1,))
        @test t2 == Vallmo.prefill!(m64, Vallmo.states(m64, 1), vcat(pA, tail2); chunks = (1,))

        Vallmo.release!(together)
        Vallmo.release!(bF1)
        Vallmo.release!(bF2)
        @test all(==(0), pool.refcount)
        @test Vallmo.free_pages(pool) == pool.capacity
    end
end

@testset "KVPool tree-aware LRU eviction and OOM" begin
    l = CORPUS[1]
    m = corpus_model(l, Float64)
    P = 4
    # Tiny pool of 3 usable pages: filling 3 full pages fills the pool completely.
    pool = Vallmo.KVPool(m; page_size = P, num_pages = 3)
    b = Vallmo.PagedBatch(m, pool, 1)
    p12 = Int32.(1:12)   # 3 full pages
    Vallmo.prefill!(m, b, p12; chunks = (4, 1))
    @test Vallmo.free_pages(pool) == 0
    @test Vallmo.cached_pages(pool) == 3
    # Pool full with all refcount == 1 -> allocating 1 more page throws OOM
    @test_throws ErrorException Vallmo.allocate_page!(pool)

    # Release puts pages into evictable in reverse order (leaf page 3 evicted first, root page 1 kept!)
    root_page = b.seqs[1].pages[1]
    leaf_page = b.seqs[1].pages[3]
    Vallmo.release!(b)
    @test Vallmo.free_pages(pool) == 3
    p_new = Vallmo.allocate_page!(pool)
    @test p_new == leaf_page
    @test pool.page_key[root_page] !== nothing
    @test Vallmo.peek_prefix_length(pool, Int32.(1:13)) == 8   # pages 1 & 2 still cached!
    Vallmo.release_page!(pool, p_new)
    Vallmo.clear_prefix_cache!(pool)
    @test Vallmo.free_pages(pool) == 3
    @test Vallmo.cached_pages(pool) == 0
end

@testset "multi-device KVPool placement" begin
    q = CORPUS[2]
    i = CORPUS[3]

    # Inkling-2 across 3 devices (0, 1, 2): `KVPool` and `seq_states` switch to
    # each application's physical layer device via `with_device_of`.
    bi = FakeMultiBackend((0, 1, 2))
    wi = Vallmo.place_weights(bi, Vallmo.model_weights(i.st, i.cfg), i.cfg)
    mi = Vallmo.Model(wi, i.cfg; backend = bi)
    expected_dev(l) = (0, 1, 2)[(l - 1) * 3 ÷ 6 + 1]
    apps = Vallmo.Inkling2.applications(i.cfg)

    empty!(bi.touched)
    pool_i = Vallmo.KVPool(mi; page_size = 4, num_pages = 8)
    @test last.(bi.touched) == [expected_dev(l) for l in apps if !i.cfg.sliding[l] for _ in 1:2]
    for (app, l) in enumerate(apps)
        pl = pool_i.layers[app]
        if i.cfg.sliding[l]
            @test pl === nothing
        else
            @test size(pl.K, 2) == 4 * (8 + 1)
            @test size(pl.V, 2) == 4 * (8 + 1)
        end
    end

    empty!(bi.touched)
    ss_i = Vallmo.seq_states(mi, 2)
    @test last.(bi.touched) == [expected_dev(l) for l in apps for _ in 1:(i.cfg.sliding[l] ? 6 : 4)]

    # Qwen3.5 across 2 devices (0, 1)
    bq = FakeMultiBackend((0, 1))
    wq = Vallmo.place_weights(bq, Vallmo.model_weights(q.st, q.cfg), q.cfg)
    mq = Vallmo.Model(wq, q.cfg; backend = bq)
    empty!(bq.touched)
    pool_q = Vallmo.KVPool(mq; page_size = 4, num_pages = 8)
    q_dev(l) = (0, 1)[(l - 1) * 2 ÷ 4 + 1]
    @test last.(bq.touched) == [q_dev(l) for (l, kind) in enumerate(q.cfg.layer_types) if kind == "full_attention" for _ in 1:2]
    for (l, kind) in enumerate(q.cfg.layer_types)
        @test (pool_q.layers[l] === nothing) == (kind != "full_attention")
    end
end

@testset "bounded hybrid snapshot pool (stride, LRU cap, junction checkpoint)" begin
    # 1. `seq_state_bytes` matches actual allocated `seq_states(m, 1)` byte size for all families & dtypes
    for c in CORPUS, T in (Float32, BFloat16)
        m = corpus_model(c, T)
        actual = sum(sizeof(eltype(x)) * length(x) for x in Vallmo.arrays(Vallmo.seq_states(m, 1)); init = 0)
        @test Vallmo.seq_state_bytes(m.config, T) == actual
    end
    # Pure-attention Llama keeps zero snapshots
    ml = corpus_model(CORPUS[1], Float32)
    pl = Vallmo.KVPool(ml; page_size = 4, num_pages = 16)
    @test !pl.hybrid && pl.max_snapshots == 0 && Vallmo.cached_snapshots(pl) == 0

    # 2. Hybrid models (Qwen3.5 & Inkling-2): stride, LRU cap, MRU refresh, junction checkpoint, max_snapshots=0
    for c in CORPUS[2:3]
        m = corpus_model(c, Float64)
        P = 2

        # Stride = 3 pages (6 tokens), hard cap = 2 snapshots
        pool = Vallmo.KVPool(m; page_size = P, num_pages = 32, max_snapshots = 2, snapshot_stride = 3)
        @test pool.hybrid && pool.max_snapshots == 2 && pool.snapshot_stride == 3

        # Prefill 3 tokens (odd -> ends mid-page, no junction snapshot), then decode 15 tokens (len = 18 = 9 pages)
        p0 = Int32[2, 3, 4]
        b = Vallmo.PagedBatch(m, pool, 1)
        first_tok = Vallmo.prefill!(m, b, p0; chunks = (4, 1), prefix_cache = false)
        @test Vallmo.cached_snapshots(pool) == 0   # 3 tokens: page 1 not on stride 3 and prompt ended mid-page

        gen = Int32[]
        Vallmo.decode!(m, b, [first_tok], [length(p0)]; max_new = 16, eos = NEVER_EOS) do _, t
            push!(gen, t)
        end
        # seq now has 3 + 15 = 18 tokens (9 full pages). Only stride multiples (pages 3, 6, 9) snapshotted,
        # and cap=2 evicted page 3's snapshot while retaining all 9 KV pages!
        @test b.seqs[1].len == 18
        @test Vallmo.cached_pages(pool) == 9
        @test Vallmo.cached_snapshots(pool) == 2
        @test count(e -> e.seq_snapshot !== nothing, values(pool.prefix_index)) == 2
        # Page 3's snapshot was evicted, so a prefix of length 7 (<= page 3) cannot resume via Tb,
        # while a prefix sharing 13 tokens resumes at page 6 (12 tokens) and 19 tokens resumes at page 9 (18 tokens)!
        full_toks = copy(b.seqs[1].tokens)
        @test Vallmo.peek_prefix_length(pool, vcat(full_toks[1:7], Int32[5])) == 0
        @test Vallmo.peek_prefix_length(pool, vcat(full_toks[1:13], Int32[5])) == 12
        @test Vallmo.peek_prefix_length(pool, vcat(full_toks[1:18], Int32[5])) == 18
        Vallmo.release!(b)

        # Touch page 6 via match_prefix! -> promotes page 6 to MRU, so next snapshot evicts page 9 (not page 6)!
        b2 = Vallmo.PagedBatch(m, pool, 1)
        prompt2 = vcat(full_toks[1:12], Int32[7, 8, 9, 10])  # 16 tokens, ends on page 8 (junction checkpoint!)
        matched = Vallmo.match_prefix!(m, b2.seqs[1], prompt2)
        @test matched == 12
        next2 = Vallmo.prefill!(m, b2, prompt2[13:end]; from = 12, chunks = (4, 1), prefix_cache = false)
        # prefill! called checkpoint_prefix! at len=16 (page 8, not a multiple of stride 3!)
        @test Vallmo.cached_snapshots(pool) == 2
        @test count(e -> e.seq_snapshot !== nothing, values(pool.prefix_index)) == 2
        # Page 6 survived (was refreshed to MRU), page 8 was added, page 9 was evicted!
        @test Vallmo.peek_prefix_length(pool, vcat(prompt2, Int32[5])) == 16
        @test Vallmo.peek_prefix_length(pool, vcat(full_toks[1:13], Int32[5])) == 12
        @test Vallmo.peek_prefix_length(pool, vcat(full_toks[1:18], Int32[5])) == 12
        # Exact parity against dense generate for prompt2!
        dense_next2 = Vallmo.generate(m, [prompt2]; max_new = 1, eos = NEVER_EOS, chunks = (4, 1))[1][1]
        @test next2 == dense_next2
        Vallmo.release!(b2)

        # clear_prefix_cache! drops both KV pages and snapshot_lru cleanly
        Vallmo.clear_prefix_cache!(pool)
        @test Vallmo.cached_pages(pool) == 0
        @test Vallmo.cached_snapshots(pool) == 0

        # max_snapshots = 0 disables hybrid prefix snapshots while preserving exact generation parity
        pool0 = Vallmo.KVPool(m; page_size = P, num_pages = 32, max_snapshots = 0)
        dense_out = Vallmo.generate(m, c.prompts; max_new = 4, eos = NEVER_EOS, chunks = (4, 1))
        paged_out = Vallmo.generate(m, c.prompts; max_new = 4, eos = NEVER_EOS, chunks = (4, 1), paged = true, pool = pool0)
        @test paged_out == dense_out
        @test Vallmo.cached_snapshots(pool0) == 0
        @test Vallmo.peek_prefix_length(pool0, c.prompts[1]) == 0
    end
end

@testset "rewind truncation, reset!, sparse jumps, and validation" begin
    # 1. Pure-attention Llama: mid-page rewind truncates pages past `from`,
    # preserves COW safety for the old cached prefix, and never poisons `prefix_index`.
    ml = corpus_model(CORPUS[1], Float64)
    P = 4
    pool = Vallmo.KVPool(ml; page_size = P, num_pages = 16)
    b = Vallmo.PagedBatch(ml, pool, 1)
    p_old = Int32[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]   # 3 full pages
    Vallmo.prefill!(ml, b, p_old; chunks = (4, 1), prefix_cache = false)
    @test b.seqs[1].len == 12 && length(b.seqs[1].pages) == 3
    old_p1, old_p2, old_p3 = copy(b.seqs[1].pages)

    # Rewind mid-page to from = 6 (inside page 2) and write a shorter new suffix [13, 14] (len = 8)
    new_suffix = Int32[13, 14]
    p_new = vcat(p_old[1:6], new_suffix)
    next_rew = Vallmo.prefill!(ml, b, new_suffix; from = 6, chunks = (4, 1), prefix_cache = false)
    @test b.seqs[1].len == 8 && length(b.seqs[1].pages) == 2
    @test b.seqs[1].tokens == p_new
    @test b.seqs[1].pages[1] == old_p1                 # page 1 still shared
    @test b.seqs[1].pages[2] != old_p2                 # page 2 COW-copied privately
    @test pool.refcount[old_p2] == 0 && pool.refcount[old_p3] == 0   # old tail pages released!
    @test next_rew == Vallmo.prefill!(ml, Vallmo.states(ml, 1), p_new; chunks = (1,))

    # Both the old prefix AND the new rewound prefix remain intact and uncorrupted in `prefix_index`!
    b_old_check = Vallmo.PagedBatch(ml, pool, 1)
    @test Vallmo.peek_prefix_length(pool, vcat(p_old, Int32[1])) == 12
    t_old = Vallmo.prefill!(ml, b_old_check, vcat(p_old, Int32[1]); chunks = (1,))
    @test t_old == Vallmo.prefill!(ml, Vallmo.states(ml, 1), vcat(p_old, Int32[1]); chunks = (1,))
    b_new_check = Vallmo.PagedBatch(ml, pool, 1)
    @test Vallmo.peek_prefix_length(pool, vcat(p_new, Int32[1])) == 8
    t_new = Vallmo.prefill!(ml, b_new_check, vcat(p_new, Int32[1]); chunks = (1,))
    @test t_new == Vallmo.prefill!(ml, Vallmo.states(ml, 1), vcat(p_new, Int32[1]); chunks = (1,))

    # Rewind to from = 0 releases everything cleanly
    next_zero = Vallmo.prefill!(ml, b, p_new[1:3]; from = 0, chunks = (1,), prefix_cache = false)
    @test b.seqs[1].len == 3 && length(b.seqs[1].pages) == 1
    @test next_zero == Vallmo.prefill!(ml, Vallmo.states(ml, 1), p_new[1:3]; chunks = (1,))

    # reset! clears sequences cleanly; sparse from > len marks non-contiguous
    Vallmo.reset!(ml, b)
    @test b.seqs[1].len == 0 && isempty(b.seqs[1].pages)
    Vallmo.prefill!(ml, b, Int32[1, 2]; from = 3, chunks = (1,), prefix_cache = false)
    @test !b.seqs[1].contiguous && b.seqs[1].len == 5

    Vallmo.release!(b); Vallmo.release!(b_old_check); Vallmo.release!(b_new_check)
    @test all(==(0), pool.refcount)

    # 2. Hybrid models (Qwen3.5 & Inkling-2): rewind to from = 0 resets hybrid state;
    # rewind to a snapshotted page boundary restores the snapshot; unsnapshotted rewind errors.
    for c in CORPUS[2:3]
        mh = corpus_model(c, Float64)
        ph = Vallmo.KVPool(mh; page_size = 4, num_pages = 16, max_snapshots = 4, snapshot_stride = 1)
        bh = Vallmo.PagedBatch(mh, ph, 1)
        p8 = Int32[1, 2, 3, 4, 5, 6, 7, 8]
        Vallmo.prefill!(mh, bh, p8; chunks = (4, 1), prefix_cache = false)
        @test bh.seqs[1].len == 8
        # Mid-page (unsnapshotted) rewind refuses cleanly
        @test_throws ArgumentError Vallmo.prefill!(mh, bh, Int32[9, 10]; from = 6, chunks = (1,), prefix_cache = false)
        # Rewind to snapshotted page 1 boundary (from = 4) restores exact state and matches dense!
        alt_suffix = Int32[2, 3, 4]
        t_snap = Vallmo.prefill!(mh, bh, alt_suffix; from = 4, chunks = (1,), prefix_cache = false)
        @test bh.seqs[1].len == 7 && bh.seqs[1].tokens == vcat(p8[1:4], alt_suffix)
        @test t_snap == Vallmo.prefill!(mh, Vallmo.states(mh, 1), vcat(p8[1:4], alt_suffix); chunks = (1,))
        # Rewind to from = 0 resets hybrid state cleanly and matches fresh dense prefill
        t_rst = Vallmo.prefill!(mh, bh, Int32[3, 4, 5]; from = 0, chunks = (1,), prefix_cache = false)
        @test t_rst == Vallmo.prefill!(mh, Vallmo.states(mh, 1), Int32[3, 4, 5]; chunks = (1,))
        Vallmo.reset!(mh, bh)
        @test bh.seqs[1].len == 0 && all(==(0), ph.refcount)
    end

    # 3. Validation errors & distinct ProgramKey across pool shapes
    @test_throws ArgumentError Vallmo.KVPool(ml; page_size = 0, num_pages = 4)
    @test_throws ArgumentError Vallmo.KVPool(ml; page_size = 4, num_pages = 0)
    mq = corpus_model(CORPUS[2], Float64)
    @test_throws ArgumentError Vallmo.KVPool(mq; page_size = 4, num_pages = 4, max_snapshots = -1)
    @test_throws ArgumentError Vallmo.KVPool(mq; page_size = 4, num_pages = 4, snapshot_stride = 0)
    @test_throws ArgumentError Vallmo.PagedBatch(ml, Vallmo.PagedSequence[])
    p1 = Vallmo.KVPool(ml; page_size = 4, num_pages = 8)
    p2 = Vallmo.KVPool(ml; page_size = 4, num_pages = 12)
    @test_throws ArgumentError Vallmo.PagedBatch(ml, [Vallmo.PagedSequence(ml, p1), Vallmo.PagedSequence(ml, p2)])
    b2 = Vallmo.PagedBatch(ml, p1, 2)
    @test_throws ArgumentError Vallmo.prefill!(ml, b2, Int32[1, 2]; chunks = (1,))
    @test_throws ArgumentError Vallmo.decode!((b, t) -> nothing, ml, b2, Int32[1], [1]; max_new = 2)
    @test_throws ErrorException Vallmo.release_page!(p1, Int32(1))
    # Distinct pool capacities produce distinct program keys on the same model
    b_a = Vallmo.PagedBatch(ml, p1, 1); b_b = Vallmo.PagedBatch(ml, p2, 1)
    tok = Int32[1;;]; pos = Int32[1;;]
    @test Vallmo.program_key(Vallmo.prepare_step!(ml, b_a, pos), tok) !=
          Vallmo.program_key(Vallmo.prepare_step!(ml, b_b, pos), tok)
    Vallmo.release!(b_a); Vallmo.release!(b_b); Vallmo.release!(b2)
end
