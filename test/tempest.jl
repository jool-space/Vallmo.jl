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
