# The Tempest backend on the CPU target: every model family in the corpus
# generates what it does eagerly, one program for each call shape, and the
# loss's gradient compiled agrees with central finite differences. Runs after
# corpus.jl, whose `CORPUS` fixtures it takes.

using Tempest

@testset "Tempest backend: $(c.name)" for c in CORPUS
    two = c.prompts[[1, 3]]
    eager = Vallmo.generate(corpus_model(c, Float32), two; max_new = 4, eos = NEVER_EOS, chunks = (4, 1))
    compiled = corpus_model(c, Float32; backend = Vallmo.TempestBackend())
    @test Vallmo.generate(compiled, two; max_new = 4, eos = NEVER_EOS, chunks = (4, 1)) == eager
    @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
end

@testset "Tempest topk(x, 8) recurrence" begin
    x = randn(MersenneTwister(0), Float32, 32, 8, 1)
    @test compile(x -> Vallmo.topk(x, 8), x)(x) == Vallmo.topk(x, 8)
end

@testset "Tempest padded prefill: $(c.name)" for c in CORPUS
    p = c.prompts[3]   # length 5 -> pads into (8, 1) when pad_cutoff = 1
    eager_m = corpus_model(c, Float32)
    s_ref = Vallmo.states(eager_m, 1)
    tok_ref = Vallmo.prefill!(eager_m, s_ref, p; chunks = (1,))

    compiled = Vallmo.Model(corpus_model(c, Float32).weights, c.cfg;
                            backend = Vallmo.TempestBackend(), chunks = (8, 1), pad_cutoff = 1)
    s_pad = Vallmo.states(compiled, 1)
    tok_pad = Vallmo.prefill!(compiled, s_pad, p)
    @test tok_pad == tok_ref
    @test agree_states(s_pad, s_ref; rtol = 1e-4)
    @test sort(collect(keys(compiled.programs))) == [(8, 1)]
end

@testset "Tempest attention early-exit mask reads: $(c.name)" for c in CORPUS[1:2]
    compiled = corpus_model(c, Float32; backend = Vallmo.TempestBackend())
    s = Vallmo.states(compiled, 1)
    Vallmo.prefill!(compiled, s, Int32[1]; chunks = (1,))
    lines = split(sprint(Tempest.explain, compiled.programs[(1, 1)]), '\n')
    n_full = c.cfg isa Vallmo.Llama.Config ? c.cfg.L : count(==("full_attention"), c.cfg.layer_types)
    @test count(l -> occursin("online softmax", l), lines) == n_full
    # Every full-attention layer compares `axes(K, 3) .<= positions` directly
    # (either inlined in the online-softmax fold or stored once as `Bool(Ctx,)`).
    # Tempest's observed-mask analysis must attach that `%pos` input to both the
    # online-softmax kernel and its preceding Q·Kᵀ reduction so GPU kernels skip
    # KV tiles past `positions`. A computed proxy like `max.(positions, 1)` drops
    # `%pos` from `reads`.
    stored_pos = let m = nothing
        for l in lines
            m = match(r"writes %\d+ Bool\(\d+,\) = <=\(Int64\(i\d+ \+ 1\), (%\d+)\[", l)
            m !== nothing && break
        end
        m === nothing ? nothing : m.captures[1]
    end
    matched = 0
    for i in eachindex(lines)
        occursin("sum relative to the maximum", lines[i]) || continue
        m = match(r"<=\(Int64\(i\d+ \+ 1\), (%\d+)\[", lines[i])
        pos_id = m === nothing ? stored_pos : m.captures[1]
        @test pos_id !== nothing
        k_hdr = findprev(l -> startswith(l, "kernel "), lines, i)
        qk_hdr = k_hdr === nothing ? nothing : findprev(l -> startswith(l, "kernel ") && occursin("reduction", l), lines, k_hdr - 1)
        @test k_hdr !== nothing && pos_id in split(lines[k_hdr])
        @test qk_hdr !== nothing && pos_id in split(lines[qk_hdr])
        matched += 1
    end
    @test matched == n_full
end

@testset "Tempest loss gradient: $(c.name)" for c in CORPUS[1:2]
    cfg = c.cfg
    w = typed_weights(c, Float64)
    tokens = Int32.(rand(MersenneTwister(1), 1:c.vocab, 6, 3))
    f(w) = Vallmo.loss(w, cfg, tokens)
    l, (g,) = compile((w, tokens) -> Tempest.withgradient(w -> Vallmo.loss(w, cfg, tokens), w), w, tokens)(w, tokens)
    @test l ≈ f(w) rtol = 1e-12
    arrays(t::Vallmo.Tree) = arrays(getfield(t, :fields))
    arrays(t::NamedTuple) = reduce(vcat, map(arrays, values(t)))
    arrays(v::Vector{<:Union{Vallmo.Tree, NamedTuple}}) = reduce(vcat, map(arrays, v))
    arrays(x::AbstractArray{<:Number}) = [x]
    moved(k, d) = (j = Ref(0); Vallmo.mapleaves(x -> (j[] += 1) == k ? x .+ d : x, w))
    rng = MersenneTwister(2)
    @test length(arrays(g)) == length(arrays(w)) == length(c.st)
    for (k, (x, gx)) in enumerate(zip(arrays(w), arrays(g)))
        d = randn(rng, size(x)...)
        ε = 1e-6
        fd = (f(moved(k, ε .* d)) - f(moved(k, -ε .* d))) / (2ε)
        @test sum(gx .* d) ≈ fd rtol = 1e-5 atol = 1e-7
    end
end

@testset "Tempest masked write_kv! bit-for-bit against Eager" begin
    rng = MersenneTwister(11)
    for El in (Float32, BFloat16), ring in (true, false), (T, B) in ((1, 1), (1, 4), (4, 1), (4, 4))
        L = ring ? 8 : 16
        K0 = El.(randn(rng, Float32, 4, 2, L, B))
        x = El.(randn(rng, Float32, 4, 2, T, B))
        pos = zeros(Int32, T, B)
        for b in 1:B
            B > 1 && b == 2 && continue   # idle sequence starting from non-empty cache
            nv = b == 1 ? T : max(1, T - 1)
            pos[1:nv, b] .= Int32.(ring ? (6 .+ (0:nv-1)) : (3 .+ (0:nv-1)))
        end
        f(K, x, p) = Vallmo.write_kv!(K, x, p; ring)
        Kc = copy(K0)
        prog = compile(f, Kc, x, pos)
        got = prog(Kc, x, pos)
        ref = f(copy(K0), x, pos)
        @test got == ref
        @test Kc == ref
        B > 1 && @test Kc[:, :, :, 2] == K0[:, :, :, 2]
        st = prog.executable.storage
        @test length(st.donated) == 1 && isempty(st.staged) && length(st.overwrites) == 1
    end
end

@testset "Tempest idle sequence cache bit-identical: $(c.name)" for c in CORPUS
    kv_caches(s) = [getfield(l, f) for l in s for f in (:K, :V) if hasproperty(l, f)]
    eager = corpus_model(c, Float32)
    compiled = corpus_model(c, Float32; backend = Vallmo.TempestBackend())

    # Prefill B = 2 sequences from non-empty prompts so both sequences have populated caches.
    p1, p2 = c.prompts[1], c.prompts[3]
    s_eager = together_states(
        (s = Vallmo.states(eager, 1); Vallmo.prefill!(eager, s, p1; chunks = (1,)); s),
        (s = Vallmo.states(eager, 1); Vallmo.prefill!(eager, s, p2; chunks = (1,)); s),
    )
    s_comp = deepcopy(s_eager)

    for (nT, n_valid_1) in ((1, 1), (4, 2))
        before_idle = [copy(selectdim(k, ndims(k), 2)) for k in kv_caches(s_comp)]
        tok = ones(Int32, nT, 2)
        tok[1:n_valid_1, 1] .= Int32.(1:n_valid_1)
        pos = zeros(Int32, nT, 2)
        base_pos = length(p1) + (nT == 1 ? 1 : 2)
        pos[1:n_valid_1, 1] .= Int32.(base_pos:(base_pos + n_valid_1 - 1))

        next_e = Vallmo.forward!(eager.weights, c.cfg, s_eager, tok, pos)
        prog = get!(compiled.programs, (nT, 2)) do
            compile(Vallmo.forward!, compiled.weights, c.cfg, s_comp, tok, pos)
        end
        next_c = prog(compiled.weights, c.cfg, s_comp, tok, pos)
        @test next_c[1] == next_e[1]
        # Idle sequence (b = 2) cache must be bit-identical before and after the step.
        after_idle = [selectdim(k, ndims(k), 2) for k in kv_caches(s_comp)]
        @test all(a == b for (a, b) in zip(after_idle, before_idle))
    end
end

@testset "Tempest K/V cache donation: $(c.name)" for c in CORPUS
    kv_ids(s) = Set(objectid(getfield(l, f)) for l in s for f in (:K, :V) if hasproperty(l, f))
    function kv_donation(compiled, s, tok, pos)
        prog = compile(Vallmo.forward!, compiled.weights, c.cfg, s, tok, pos)
        g = prog.executable.plan.graph
        st = prog.executable.storage
        inputs = filter(Tempest.Compiler.is_input, Tempest.Compiler.leaves((Vallmo.forward!, compiled.weights, c.cfg, s, tok, pos)))
        kvs = kv_ids(s)
        kv_args = Set(i for (i, x) in enumerate(inputs) if objectid(x) in kvs)
        donated_kv = count(((_, a),) -> g.values[a].definition.argument in kv_args, st.donated)
        staged_kv = count(((_, a),) -> g.values[a].definition.argument in kv_args, st.staged)
        (total = length(kv_args), donated = donated_kv, staged = staged_kv)
    end
    compiled = corpus_model(c, Float32; backend = Vallmo.TempestBackend())
    for (nT, B) in ((1, 1), (4, 1), (1, 2))
        s = Vallmo.states(compiled, B)
        tok = ones(Int32, nT, B)
        pos = repeat(Int32.(1:nT), 1, B)
        d = kv_donation(compiled, s, tok, pos)
        @test d.donated + d.staged == d.total
        # Write-first models (Llama, Qwen3.5) and multi-token prefill donate every K/V cache;
        # read-first Inkling-2 at T = 1 donates the non-fused half (the rest await ordering-cycle splitting).
        if !(c.cfg isa Vallmo.Inkling2.Config) || nT > 1
            @test d.donated == d.total && d.staged == 0
        else
            @test d.donated == 8
            @test_broken d.donated == d.total
        end
    end
end

@testset "Tempest AD through write_kv!" begin
    rng = MersenneTwister(19)
    for ring in (true, false), nT in (1, 4)
        L, B = ring ? 8 : 16, 2
        K0 = randn(rng, Float64, 2, 2, L, B)
        x0 = randn(rng, Float64, 2, 2, nT, B)
        w = randn(rng, Float64, 2, 2, L, B)
        pos = zeros(Int32, nT, B)
        nv = nT == 1 ? 1 : 2
        pos[1:nv, 1] .= Int32.(ring ? (7 .+ (0:nv-1)) : (3 .+ (0:nv-1)))
        # Sequence 2 is idle (positions == 0).
        f(K, x) = (K2 = copy(K); Vallmo.write_kv!(K2, x, pos; ring); sum(K2 .* w))
        l, (gK, gx) = compile((K, x) -> Tempest.withgradient(f, K, x), K0, x0)(K0, x0)
        @test l ≈ f(K0, x0) rtol = 1e-12
        dK, dx, ε = randn(rng, size(K0)...), randn(rng, size(x0)...), 1e-6
        @test sum(gK .* dK) ≈ (f(K0 .+ ε .* dK, x0) - f(K0 .- ε .* dK, x0)) / (2ε) rtol = 1e-6
        @test sum(gx .* dx) ≈ (f(K0, x0 .+ ε .* dx) - f(K0, x0 .- ε .* dx)) / (2ε) rtol = 1e-6
        @test gK[:, :, :, 2] ≈ w[:, :, :, 2] rtol = 1e-12
        @test gx[:, :, :, 2] == zeros(2, 2, nT)
    end
end
