# paging.jl — host-side paged KV pool, ref-counted page allocator, content-
# addressed prefix-sharing cache, and paged batch management.
#
# Physical KV layout (see model.jl): each full-attention layer holds one 3D
# buffer `(Dh, P * (capacity + 1), Hkv)` where pages `1:capacity` are usable
# and page `capacity + 1` is the reserved scratch page absorbing writes from
# padded/idle tokens (`positions == 0`). Hybrid per-sequence states (Qwen3.5
# DeltaNet `(S, conv)`, Inkling-2 sliding-window rings and short convs) remain
# per-sequence and are merged with the shared pool layers into `PagedStates`.
#
# Invariant: a physical page `p` is written to ONLY when `refcount[p] == 1` and
# `page_key[p] === nothing` (i.e. an uncached private page). Once a page reaches
# `page_size` tokens it becomes immutable and is indexed in `prefix_index` for
# zero-copy prefix sharing; refcount-0 cached pages stay resident and are
# evicted LRU on demand.

const DEFAULT_PAGE_SIZE = 32

# Whether a model family carries per-sequence non-KV state (DeltaNet / SWA /
# short convolutions) beside full-attention KV caches, and the byte footprint
# of one B = 1 sequence's non-KV state (used to size default snapshot stride
# and LRU budget).
has_seq_state(::Llama.Config) = false
has_seq_state(cfg::Qwen35.Config) = any(!=("full_attention"), cfg.layer_types)
has_seq_state(::Inkling2.Config) = true

seq_state_bytes(::Llama.Config, ::Type) = 0
function seq_state_bytes(cfg::Qwen35.Config, ::Type{T}) where {T}
    (; DkL, HkL, DvL, HvL, convK, layer_types) = cfg
    high = promote_type(T, Float32)
    n = 2 * DkL * HkL + DvL * HvL
    count(!=("full_attention"), layer_types) * (DkL * DvL * HvL * sizeof(high) + n * convK * sizeof(T))
end
function seq_state_bytes(cfg::Inkling2.Config, ::Type{T}) where {T}
    (; D, convK) = cfg
    L_swa = Inkling2.ring(cfg, true)
    bytes = 0
    for l in Inkling2.applications(cfg)
        _, Hkv, Dh = cfg.sliding[l] ? cfg.swa : cfg.full
        if cfg.sliding[l]
            bytes += 2 * Dh * Hkv * L_swa * sizeof(T)
        end
        bytes += 2 * (Dh * Hkv + D) * (convK - 1) * sizeof(T)
    end
    bytes
end

function kv_page_bytes(layers, page_size::Int)
    bytes = 0
    for l in layers
        l === nothing && continue
        for buf in (l.K, l.V)
            bytes += size(buf, 1) * page_size * size(buf, 3) * sizeof(eltype(buf))
        end
    end
    bytes
end

const PrefixKey = Tuple{UInt64, Vector{Int32}}

struct PrefixEntry
    page::Int32
    node::UInt64
    seq_snapshot::Any   # `nothing` for pure-attention models or non-checkpoint pages
end

"""
    KVPool(model; page_size = 32, num_pages = 4 * cld(model.config.Ctx, page_size),
                  max_snapshots = nothing, snapshot_stride = nothing)

A shared physical KV page pool for `model`, allocated across the model's
devices. Holds `num_pages` usable pages (`1:num_pages`) plus one reserved
scratch page (`num_pages + 1`) for padded/idle slots, with reference-counted
allocation and an LRU content-addressed prefix cache over completed pages.

For hybrid models (Qwen3.5 DeltaNet, Inkling-2 SWA/conv), prefix-cache resume
snapshots are budgeted independently from full-attention KV pages:
- `max_snapshots`: LRU cap on cached `seq_state` snapshots (defaults to a
  ~1× KV-pool byte budget clamped to `4..32`, or `0` for pure-attention models;
  pass `0` to disable hybrid prefix snapshots).
- `snapshot_stride`: page spacing between automatic step snapshots (defaults to
  the equal-byte ratio `cld(seq_state_bytes, kv_page_bytes)` capped at `Ctx/4`
  pages so recurrent snapshots do not grow linearly every `page_size` tokens).
  Explicit turn/prompt boundaries may still checkpoint via [`checkpoint_prefix!`](@ref).
"""
mutable struct KVPool{L}
    layers::L
    page_size::Int
    capacity::Int
    scratch_page::Int32
    scratch_slot::Int32
    hybrid::Bool
    max_snapshots::Int
    snapshot_stride::Int                      # in pages (>= 1)
    refcount::Vector{Int}
    free_list::Vector{Int32}
    evictable::Vector{Int32}                  # refcount == 0 cached pages, oldest first (LRU)
    page_key::Vector{Union{Nothing, PrefixKey}}
    prefix_index::Dict{PrefixKey, PrefixEntry}
    snapshot_lru::Vector{PrefixKey}           # keys in `prefix_index` holding a seq_snapshot, oldest first
    next_node::UInt64
end

function layer_alloc(m::Model)
    emb = embedding(m.weights, m.config)
    if !hasproperty(m.weights, :layers)
        return (_, T, dims...) -> with_device_of(m.backend, emb) do
            fill!(similar(emb, T, dims), zero(T))
        end
    end
    layer_leaves = [first_leaf(l) for l in m.weights.layers]
    (l, T, dims...) -> begin
        ref = layer_leaves[l]
        with_device_of(m.backend, ref) do
            fill!(similar(ref, T, dims), zero(T))
        end
    end
end

function KVPool(m::Model; page_size::Int = DEFAULT_PAGE_SIZE,
                num_pages::Int = max(4, 4 * cld(m.config.Ctx, page_size)),
                max_snapshots::Union{Nothing, Int} = nothing,
                snapshot_stride::Union{Nothing, Int} = nothing)
    page_size >= 1 || throw(ArgumentError("page_size must be >= 1, got $page_size"))
    num_pages >= 1 || throw(ArgumentError("num_pages must be >= 1, got $num_pages"))
    emb = embedding(m.weights, m.config)
    layers = kv_pool_layers(m.config, emb; page_size, num_pages = num_pages + 1, alloc = layer_alloc(m))
    hybrid = has_seq_state(m.config)
    snap_cap, snap_stride = if hybrid
        sbytes = seq_state_bytes(m.config, eltype(emb))
        pbytes = kv_page_bytes(layers, page_size)
        auto_cap = sbytes > 0 ? clamp(fld(pbytes * num_pages, sbytes), 4, 32) : 16
        max_auto_stride = max(1, fld(cld(m.config.Ctx, page_size), 4))
        auto_stride = pbytes > 0 ? clamp(cld(sbytes, pbytes), 1, max_auto_stride) : 1
        cap = something(max_snapshots, auto_cap)
        stride = something(snapshot_stride, auto_stride)
        cap >= 0 || throw(ArgumentError("max_snapshots must be >= 0, got $cap"))
        stride >= 1 || throw(ArgumentError("snapshot_stride must be >= 1, got $stride"))
        (cap, stride)
    else
        (0, 1)
    end
    KVPool(
        layers,
        page_size,
        num_pages,
        Int32(num_pages + 1),
        Int32(num_pages * page_size + 1),
        hybrid,
        snap_cap,
        snap_stride,
        zeros(Int, num_pages),
        Int32.(num_pages:-1:1),   # pop! yields 1, 2, ...
        Int32[],
        Union{Nothing, PrefixKey}[nothing for _ in 1:num_pages],
        Dict{PrefixKey, PrefixEntry}(),
        PrefixKey[],
        UInt64(0),
    )
end

free_pages(pool::KVPool) = length(pool.free_list) + length(pool.evictable)
cached_pages(pool::KVPool) = length(pool.prefix_index)
cached_snapshots(pool::KVPool) = length(pool.snapshot_lru)

function _drop_snapshot!(pool::KVPool, key::PrefixKey)
    idx = findfirst(==(key), pool.snapshot_lru)
    idx === nothing || deleteat!(pool.snapshot_lru, idx)
    nothing
end

function _touch_snapshot!(pool::KVPool, key::PrefixKey)
    idx = findfirst(==(key), pool.snapshot_lru)
    if idx !== nothing && idx != length(pool.snapshot_lru)
        deleteat!(pool.snapshot_lru, idx)
        push!(pool.snapshot_lru, key)
    end
    nothing
end

# Attach a cloned hybrid `seq_state` snapshot to an existing `prefix_index`
# entry, enforcing `pool.max_snapshots` via LRU eviction of older snapshots
# (leaving those pages' full-attention KV entries intact in `prefix_index`).
function attach_snapshot!(m::Model, pool::KVPool, key::PrefixKey, seq_state)
    (pool.hybrid && pool.max_snapshots > 0) || return nothing
    entry = get(pool.prefix_index, key, nothing)
    entry === nothing && return nothing
    if entry.seq_snapshot !== nothing
        _touch_snapshot!(pool, key)
        return nothing
    end
    while length(pool.snapshot_lru) >= pool.max_snapshots
        old_key = popfirst!(pool.snapshot_lru)
        old_entry = get(pool.prefix_index, old_key, nothing)
        if old_entry !== nothing && old_entry.seq_snapshot !== nothing
            pool.prefix_index[old_key] = PrefixEntry(old_entry.page, old_entry.node, nothing)
        end
    end
    pool.prefix_index[key] = PrefixEntry(entry.page, entry.node, clone_seq_states(m, seq_state))
    push!(pool.snapshot_lru, key)
    nothing
end

# Drop all unreferenced (refcount == 0) cached prefix pages back to `free_list`.
function clear_prefix_cache!(pool::KVPool)
    while !isempty(pool.evictable)
        p = pop!(pool.evictable)
        key = pool.page_key[p]
        if key !== nothing
            delete!(pool.prefix_index, key)
            _drop_snapshot!(pool, key)
            pool.page_key[p] = nothing
        end
        push!(pool.free_list, p)
    end
    pool
end

function _remove_evictable!(pool::KVPool, p::Int32)
    idx = findfirst(==(p), pool.evictable)
    idx === nothing || deleteat!(pool.evictable, idx)
    nothing
end

function retain_page!(pool::KVPool, p::Int32)
    if pool.refcount[p] == 0
        _remove_evictable!(pool, p)
    end
    pool.refcount[p] += 1
    p
end

function release_page!(pool::KVPool, p::Int32)
    pool.refcount[p] > 0 || error("KVPool: double release of page $p")
    pool.refcount[p] -= 1
    if pool.refcount[p] == 0
        if pool.page_key[p] === nothing
            push!(pool.free_list, p)
        else
            push!(pool.evictable, p)   # most recently used at the back
        end
    end
    nothing
end

function allocate_page!(pool::KVPool)
    if !isempty(pool.free_list)
        p = pop!(pool.free_list)
        pool.refcount[p] = 1
        return p
    end
    if !isempty(pool.evictable)
        p = popfirst!(pool.evictable)  # LRU eviction
        key = pool.page_key[p]
        if key !== nothing
            delete!(pool.prefix_index, key)
            _drop_snapshot!(pool, key)
            pool.page_key[p] = nothing
        end
        pool.refcount[p] = 1
        return p
    end
    error("KVPool out of free pages (capacity = $(pool.capacity), cached = $(cached_pages(pool)))")
end

# Copy one physical page `src -> dst` across every full-attention layer in `pool`.
function copy_page!(m::Model, pool::KVPool, dst::Int32, src::Int32)
    P = pool.page_size
    dr = ((Int(dst) - 1) * P + 1):(Int(dst) * P)
    sr = ((Int(src) - 1) * P + 1):(Int(src) * P)
    for l in pool.layers
        l === nothing && continue
        for buf in (l.K, l.V)
            with_device_of(m.backend, buf) do
                view(buf, :, dr, :) .= view(buf, :, sr, :)
            end
        end
    end
    nothing
end

function seq_states(m::Model, B::Int)
    emb = embedding(m.weights, m.config)
    seq_states(m.config, B, emb; alloc = layer_alloc(m))
end

function clone_seq_states(m::Model, src)
    map(src) do l
        map(l) do x
            with_device_of(m.backend, x) do
                copy(x)
            end
        end
    end
end

# ── sequences and batches ────────────────────────────────────────────────────

"""
    PagedSequence

Host-side handle for one logical sequence backed by pages in a [`KVPool`](@ref).
"""
mutable struct PagedSequence{P <: KVPool, S}
    pool::P
    pages::Vector{Int32}
    nodes::Vector{UInt64}      # prefix-tree node id for each registered full page (0 if unregistered)
    len::Int
    contiguous::Bool           # false if populated with sparse `from` jumps; skips prefix indexing
    tokens::Vector{Int32}
    seq_state::S               # per-sequence hybrid state for B = 1
end

function PagedSequence(m::Model, pool::KVPool)
    PagedSequence(pool, Int32[], UInt64[], 0, true, Int32[], seq_states(m, 1))
end

# Release pages in reverse order so leaf pages sit at the front of `evictable`
# (evicted first) while shared prefix root pages stay longest.
function release!(seq::PagedSequence)
    for p in Iterators.reverse(seq.pages)
        release_page!(seq.pool, p)
    end
    empty!(seq.pages)
    empty!(seq.nodes)
    empty!(seq.tokens)
    seq.len = 0
    seq.contiguous = true
    seq
end

# Fork a sequence: full pages are shared via refcounts (zero KV copy); at most
# one partial tail page is copied into a fresh private page, and any hybrid
# per-sequence state is cloned.
function fork_sequence(m::Model, src::PagedSequence)
    pool, P = src.pool, src.pool.page_size
    n_pages = length(src.pages)
    has_partial = src.len % P != 0
    # Allocate the private tail page first so an OOM leaves refcounts untouched.
    tail_dst = has_partial ? allocate_page!(pool) : Int32(0)
    pages = Vector{Int32}(undef, n_pages)
    nodes = copy(src.nodes)
    full_count = has_partial ? n_pages - 1 : n_pages
    for i in 1:full_count
        pages[i] = retain_page!(pool, src.pages[i])
    end
    if has_partial
        copy_page!(m, pool, tail_dst, src.pages[n_pages])
        pages[n_pages] = tail_dst
        nodes[n_pages] = UInt64(0)
    end
    PagedSequence(pool, pages, nodes, src.len, src.contiguous, copy(src.tokens), clone_seq_states(m, src.seq_state))
end

# Longest reusable cached full-page prefix of `ids` in `pool` (leaving at least
# one token unprefilled so `prefill!` produces next-token logits), without
# mutating refcounts.
function peek_prefix_length(pool::KVPool, ids::AbstractVector{Int32})
    P = pool.page_size
    max_pages = fld(max(0, length(ids) - 1), P)
    max_pages == 0 && return 0
    parent = UInt64(0)
    usable = 0
    for k in 1:max_pages
        tok = Int32[ids[(k - 1) * P + j] for j in 1:P]
        entry = get(pool.prefix_index, (parent, tok), nothing)
        entry === nothing && break
        if !pool.hybrid || entry.seq_snapshot !== nothing
            usable = k
        end
        parent = entry.node
    end
    usable * P
end

# Match the longest reusable cached full-page prefix of `ids` (leaving at least
# one token unprefilled so `prefill!` produces next-token logits). On pure full-
# attention models every matched full page is reusable; on hybrid models we stop
# at the deepest matched page carrying a saved `seq_snapshot`.
function match_prefix!(m::Model, seq::PagedSequence, ids::AbstractVector{Int32})
    seq.len == 0 && isempty(seq.pages) || error("match_prefix! requires an empty PagedSequence")
    pool, P = seq.pool, seq.pool.page_size
    max_pages = fld(max(0, length(ids) - 1), P)
    max_pages == 0 && return 0

    matched_entries = PrefixEntry[]
    parent = UInt64(0)
    for k in 1:max_pages
        tok = Int32[ids[(k - 1) * P + j] for j in 1:P]
        entry = get(pool.prefix_index, (parent, tok), nothing)
        entry === nothing && break
        push!(matched_entries, entry)
        parent = entry.node
    end
    isempty(matched_entries) && return 0

    usable = if pool.hybrid
        j = findlast(e -> e.seq_snapshot !== nothing, matched_entries)
        j === nothing ? 0 : j
    else
        length(matched_entries)
    end
    usable == 0 && return 0

    for k in 1:usable
        e = matched_entries[k]
        push!(seq.pages, retain_page!(pool, e.page))
        push!(seq.nodes, e.node)
    end
    if pool.hybrid
        copy_states!(m, seq.seq_state, matched_entries[usable].seq_snapshot)
        key = pool.page_key[matched_entries[usable].page]
        key === nothing || _touch_snapshot!(pool, key)
    end
    seq.len = usable * P
    append!(seq.tokens, @view ids[1:seq.len])
    seq.len
end

# Register any newly completed full pages of `seq` into `pool.prefix_index`.
# When `snapshot_seq_state !== nothing` (e.g. a strided step or explicit
# junction checkpoint landed on a page boundary for a hybrid model), attach a
# bounded-LRU cloned snapshot to the final full page.
function register_full_pages!(m::Model, seq::PagedSequence; snapshot_seq_state = nothing)
    seq.contiguous || return nothing
    pool, P = seq.pool, seq.pool.page_size
    n_full = fld(seq.len, P)
    n_full == 0 && return nothing
    parent = UInt64(0)
    for k in 1:n_full
        if seq.nodes[k] != 0
            parent = seq.nodes[k]
            if k == n_full && snapshot_seq_state !== nothing
                key = pool.page_key[seq.pages[k]]
                key === nothing || attach_snapshot!(m, pool, key, snapshot_seq_state)
            end
            continue
        end
        tok = Int32[seq.tokens[(k - 1) * P + j] for j in 1:P]
        key = (parent, tok)
        existing = get(pool.prefix_index, key, nothing)
        if existing !== nothing
            # Deduplicate identical physical page immediately.
            old_p = seq.pages[k]
            if old_p != existing.page
                retain_page!(pool, existing.page)
                release_page!(pool, old_p)
                seq.pages[k] = existing.page
            end
            if k == n_full && snapshot_seq_state !== nothing
                attach_snapshot!(m, pool, key, snapshot_seq_state)
            end
            seq.nodes[k] = existing.node
            parent = existing.node
        else
            p = seq.pages[k]
            node = (pool.next_node += UInt64(1))
            pool.page_key[p] = key
            pool.prefix_index[key] = PrefixEntry(p, node, nothing)
            if k == n_full && snapshot_seq_state !== nothing
                attach_snapshot!(m, pool, key, snapshot_seq_state)
            end
            seq.nodes[k] = node
            parent = node
        end
    end
    nothing
end

"""
    checkpoint_prefix!(model, seq::PagedSequence)

If `model` is a hybrid model and `seq` currently ends on an exact full-page
boundary, attach its `seq_state` snapshot to that page in `seq.pool`'s bounded
snapshot cache (even if the page index is not a multiple of `snapshot_stride`).
Useful at natural turn/prompt boundaries (`snap_at`, end of prefill, end of turn).
"""
function checkpoint_prefix!(m::Model, seq::PagedSequence)
    pool, P = seq.pool, seq.pool.page_size
    (pool.hybrid && pool.max_snapshots > 0 && seq.contiguous && seq.len > 0 && seq.len % P == 0) || return nothing
    register_full_pages!(m, seq; snapshot_seq_state = seq.seq_state)
    nothing
end

# Ensure `seq` has a writable private page for logical page `lp`, enforcing the
# pool's copy-on-write invariant (never mutate a shared or cached page).
function ensure_writable_page!(m::Model, seq::PagedSequence, lp::Int)
    pool = seq.pool
    while length(seq.pages) < lp
        push!(seq.pages, allocate_page!(pool))
        push!(seq.nodes, UInt64(0))
    end
    p = seq.pages[lp]
    if pool.refcount[p] > 1 || pool.page_key[p] !== nothing
        dst = allocate_page!(pool)
        copy_page!(m, pool, dst, p)
        release_page!(pool, p)
        seq.pages[lp] = dst
        seq.nodes[lp] = UInt64(0)
        return dst
    end
    p
end

"""
    PagedBatch

A batch of `B` [`PagedSequence`](@ref)s sharing a [`KVPool`](@ref), along with
their per-sequence hybrid states (if any) and device `block_table` / `slots`
buffers. Passed directly to `prefill!`, `decode!`, and `forward!`.
"""
mutable struct PagedBatch{P <: KVPool, S, BT}
    pool::P
    seqs::Vector{PagedSequence}
    seq_state::S
    block_table::BT               # (Mp, B) Int32 on device
    bt_host::Matrix{Int32}        # (Mp, B) Int32 on host
    slot_bufs::Dict{Int, Any}     # T -> (T * B,) Int32 on device
end

function PagedBatch(m::Model, pool::KVPool, B::Int)
    seqs = PagedSequence[PagedSequence(m, pool) for _ in 1:B]
    seq_state = B == 1 ? seqs[1].seq_state : seq_states(m, B)
    Mp = cld(m.config.Ctx, pool.page_size)
    bt_host = fill(pool.scratch_page, Mp, B)
    block_table = on_device(m, bt_host)
    PagedBatch(pool, seqs, seq_state, block_table, bt_host, Dict{Int, Any}())
end

# Assemble a `PagedBatch` from existing `PagedSequence`s sharing `pool` with
# zero full-attention KV copying (copies only tiny hybrid states, if any).
function PagedBatch(m::Model, seqs::AbstractVector{<:PagedSequence})
    isempty(seqs) && throw(ArgumentError("PagedBatch requires at least one sequence"))
    pool = first(seqs).pool
    all(s -> s.pool === pool, seqs) || throw(ArgumentError("all sequences in a PagedBatch must share one KVPool"))
    B = length(seqs)
    seq_state = if B == 1
        seqs[1].seq_state
    else
        st = seq_states(m, B)
        if pool.hybrid
            for (b, s) in enumerate(seqs)
                set!(m, st, b, s.seq_state)
            end
        end
        st
    end
    Mp = cld(m.config.Ctx, pool.page_size)
    bt_host = fill(pool.scratch_page, Mp, B)
    block_table = on_device(m, bt_host)
    PagedBatch(pool, PagedSequence[s for s in seqs], seq_state, block_table, bt_host, Dict{Int, Any}())
end

function release!(batch::PagedBatch)
    foreach(release!, batch.seqs)
    batch
end

function reset!(m::Model, batch::PagedBatch)
    foreach(release!, batch.seqs)
    if batch.pool.hybrid
        zero_states!(m, batch.seq_state)
    end
    batch
end

# Synchronize batch-B hybrid states back into each sequence's B=1 `seq_state`
# (only needed when extracting a sequence from a multi-sequence hybrid batch).
function sync_seq_states!(m::Model, batch::PagedBatch)
    B = length(batch.seqs)
    (B == 1 || !batch.pool.hybrid) && return batch
    for (b, seq) in enumerate(batch.seqs)
        for (dst, src) in zip(arrays(seq.seq_state), arrays(batch.seq_state))
            with_device_of(m.backend, dst) do
                selectdim(dst, ndims(dst), 1) .= selectdim(src, ndims(src), b)
            end
        end
    end
    batch
end

function paged_states_view(batch::PagedBatch, slots_dev)
    combined = map((p, s) -> p === nothing ? s : merge(p, s), batch.pool.layers, batch.seq_state)
    PagedStates(combined, batch.block_table, slots_dev, batch.pool.page_size)
end

# Prepare `block_table` and `slots` for a `(T, B)` step with host `pos_host`,
# allocate any needed writable pages, and return `(PagedStates, slots_dev)`.
function prepare_step!(m::Model, batch::PagedBatch, pos_host::AbstractMatrix{Int32})
    pool, P = batch.pool, batch.pool.page_size
    T, B = size(pos_host)
    B == length(batch.seqs) || throw(ArgumentError("batch has $(length(batch.seqs)) sequences, got positions with B = $B"))
    slots_host = fill(pool.scratch_slot, T * B)
    for b in 1:B
        seq = batch.seqs[b]
        for t in 1:T
            pos = Int(pos_host[t, b])
            pos <= 0 && continue
            pos <= m.config.Ctx || throw(ArgumentError("position $pos exceeds Ctx = $(m.config.Ctx)"))
            lp = fld1(pos, P)
            phys = ensure_writable_page!(m, seq, lp)
            slots_host[(b - 1) * T + t] = Int32((Int(phys) - 1) * P + mod1(pos, P))
        end
        n_p = length(seq.pages)
        @inbounds for p in 1:n_p
            batch.bt_host[p, b] = seq.pages[p]
        end
        @inbounds for p in (n_p + 1):size(batch.bt_host, 1)
            batch.bt_host[p, b] = pool.scratch_page
        end
    end
    slots_dev = get!(batch.slot_bufs, T) do
        on_device(m, slots_host)
    end
    with_device_of(m.backend, batch.block_table) do
        copyto!(batch.block_table, batch.bt_host)
    end
    with_device_of(m.backend, slots_dev) do
        copyto!(slots_dev, slots_host)
    end
    paged_states_view(batch, slots_dev)
end

# Record committed tokens after a `(T, B)` step and register newly full pages.
function commit_step!(m::Model, batch::PagedBatch, tok_host::AbstractMatrix{Int32}, pos_host::AbstractMatrix{Int32})
    pool, P = batch.pool, batch.pool.page_size
    T, B = size(pos_host)
    for b in 1:B
        seq = batch.seqs[b]
        for t in 1:T
            pos = Int(pos_host[t, b])
            pos <= 0 && continue
            if pos == seq.len + 1
                push!(seq.tokens, tok_host[t, b])
                seq.len = pos
            elseif pos <= seq.len
                seq.tokens[pos] = tok_host[t, b]
            else
                # Sparse jump (e.g. caller passed `from > 0` without prior tokens)
                seq.contiguous = false
                resize!(seq.tokens, pos)
                seq.tokens[pos] = tok_host[t, b]
                seq.len = pos
            end
        end
        # Snapshot hybrid state on strided page boundaries when B == 1
        # (so long decodes do not allocate a snapshot every `page_size` tokens).
        on_stride = pool.hybrid && pool.max_snapshots > 0 && B == 1 &&
                    seq.len > 0 && seq.len % P == 0 &&
                    fld(seq.len, P) % pool.snapshot_stride == 0
        snap = on_stride ? batch.seq_state : nothing
        register_full_pages!(m, seq; snapshot_seq_state = snap)
    end
    nothing
end

arrays(p::KVPool) = Iterators.flatten(l === nothing ? () : values(l) for l in p.layers)
arrays(b::PagedBatch) = Iterators.flatten((arrays(b.pool), arrays(b.seq_state), (b.block_table,), values(b.slot_bufs)))

function prefill!(m::Model, batch::PagedBatch, prompt; from = 0, chunks = m.chunks, prefix_cache::Bool = true)
    length(batch.seqs) == 1 || throw(ArgumentError("prefill! requires a single-sequence PagedBatch (got B = $(length(batch.seqs)))"))
    from + length(prompt) <= m.config.Ctx || throw(ArgumentError("$from + $(length(prompt)) tokens do not fit Ctx = $(m.config.Ctx)"))
    if prefix_cache && from == 0 && batch.seqs[1].len == 0
        matched = match_prefix!(m, batch.seqs[1], Int32.(prompt))
        if matched > 0
            from = matched
            prompt = @view prompt[matched+1:end]
        end
    end
    at, next = 0, nothing
    for (T, valid) in prefill_steps(length(prompt), chunks; pad = pads_prefill(m.backend), pad_cutoff = m.pad_cutoff[])
        if valid == T
            tok_host = reshape(Int32.(prompt[at+1:at+T]), T, 1)
            pos_host = reshape(Int32.(from+at+1:from+at+T), T, 1)
        else
            tok_host = fill(Int32(prompt[at+valid]), T, 1)
            tok_host[1:valid, 1] .= Int32.(prompt[at+1:at+valid])
            pos_host = zeros(Int32, T, 1)
            pos_host[1:valid, 1] .= Int32.(from+at+1:from+at+valid)
        end
        ps = prepare_step!(m, batch, pos_host)
        tokens = on_device(m, tok_host)
        positions = on_device(m, pos_host)
        next = forward!(m, ps, tokens, positions)
        commit_step!(m, batch, tok_host, pos_host)
        at += valid
    end
    checkpoint_prefix!(m, batch.seqs[1])
    with_device_of(m.backend, next) do
        Int32(only(Array(next)))
    end
end

function prefill_paged(m::Model, prompts; chunks = m.chunks, pool = nothing,
                       page_size::Int = DEFAULT_PAGE_SIZE, num_pages = nothing, prefix_cache::Bool = true)
    B, Ctx = length(prompts), m.config.Ctx
    all(p -> 1 <= length(p) <= Ctx, prompts) || throw(ArgumentError("each prompt must hold 1 to Ctx = $Ctx tokens"))
    kvpool = pool === nothing ? KVPool(m; page_size, num_pages = something(num_pages, max(4, B * cld(Ctx, page_size)))) : pool
    seqs = Vector{PagedSequence}(undef, B)
    next = Vector{Int32}(undef, B)
    first_one = nothing
    for (b, prompt) in enumerate(prompts)
        one = PagedBatch(m, kvpool, 1)
        next[b] = prefill!(m, one, prompt; chunks, prefix_cache)
        seqs[b] = one.seqs[1]
        b == 1 && (first_one = one)
    end
    batch = B == 1 ? first_one : PagedBatch(m, seqs)
    batch, next
end

function decode!(f, m::Model, batch::PagedBatch, next, fed; max_new, eos = m.config.eos)
    B, Ctx = length(next), m.config.Ctx
    B == length(batch.seqs) || throw(ArgumentError("batch has $(length(batch.seqs)) sequences, got $(B) next tokens"))
    last, new = collect(Int32, next), ones(Int, B)
    foreach(b -> f(b, last[b]), 1:B)
    at(b) = fed[b] + new[b]
    stopped(b) = last[b] == eos || new[b] >= max_new || at(b) > Ctx
    tokens, positions = on_device(m, zeros(Int32, 1, B)), on_device(m, zeros(Int32, 1, B))
    while !all(stopped, 1:B)
        pos = Int32[stopped(b) ? 0 : min(at(b), Ctx) for b in 1:B]
        tok_host = reshape(last, 1, B)
        pos_host = reshape(pos, 1, B)
        ps = prepare_step!(m, batch, pos_host)
        with_device_of(m.backend, tokens) do
            copyto!(tokens, tok_host)
            copyto!(positions, pos_host)
        end
        raw = forward!(m, ps, tokens, positions)
        commit_step!(m, batch, tok_host, pos_host)
        out = with_device_of(m.backend, raw) do
            Array(raw)
        end
        for b in 1:B
            stopped(b) && continue
            last[b], new[b] = out[b], new[b] + 1
            f(b, last[b])
        end
    end
    sync_seq_states!(m, batch)
    batch
end
