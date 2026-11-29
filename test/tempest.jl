# The Tempest backend on the CPU target: both Qwen3.5 and Inkling-2 compiled
# generate what they do eagerly, one program for each call shape, and the
# loss's gradient compiled agrees with central differences. Runs after
# engine.jl, whose tiny checkpoint and prompts it takes.

using Tempest
include("tiny_inkling.jl")

@testset "the Tempest backend" begin
    two = prompts[[1, 3]]
    eager = Vallmo.generate(tiny(Float32), two; max_new = 4, eos = never, chunks = (4, 1))
    compiled = tiny(Float32; backend = Vallmo.TempestBackend())
    @test Vallmo.generate(compiled, two; max_new = 4, eos = never, chunks = (4, 1)) == eager
    @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
end

@testset "Inkling-2 through Tempest" begin
    icj, ist = tiny_inkling_checkpoint()
    icfg = Vallmo.config(icj; Ctx = 16)
    iw = Vallmo.model_weights(Dict(k => Float32.(x) for (k, x) in ist), icfg)
    iprompts = [Int32[1, 3, 5, 2, 4], Int32[2, 6, 1]]
    eager = Vallmo.generate(Vallmo.Model(iw, icfg; backend = Vallmo.Eager()), iprompts; max_new = 3, eos = Int32(0), chunks = (4, 1))
    compiled = Vallmo.Model(iw, icfg; backend = Vallmo.TempestBackend())
    @test Vallmo.generate(compiled, iprompts; max_new = 3, eos = Int32(0), chunks = (4, 1)) == eager
    @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
end

@testset "the loss's gradient, compiled" begin
    w = Vallmo.model_weights(Dict(k => Float64.(x) for (k, x) in st), cfg)
    tokens = Int32.(rand(MersenneTwister(1), 1:vocab, 6, 3))
    f(w) = Vallmo.loss(w, cfg, tokens)
    l, (g,) = compile((w, tokens) -> Tempest.withgradient(w -> Vallmo.loss(w, cfg, tokens), w), w, tokens)(w, tokens)
    @test l ≈ f(w) rtol = 1e-12
    arrays(t::Vallmo.Tree) = arrays(getfield(t, :fields))
    arrays(t::NamedTuple) = reduce(vcat, map(arrays, values(t)))
    arrays(v::Vector{<:Union{Vallmo.Tree, NamedTuple}}) = reduce(vcat, map(arrays, v))
    arrays(x::AbstractArray{<:Number}) = [x]
    moved(k, d) = (j = Ref(0); Vallmo.mapleaves(x -> (j[] += 1) == k ? x .+ d : x, w))
    rng = MersenneTwister(2)
    @test length(arrays(g)) == length(arrays(w)) == length(st)
    for (k, (x, gx)) in enumerate(zip(arrays(w), arrays(g)))
        d = randn(rng, size(x)...)
        ε = 1e-6
        fd = (f(moved(k, ε .* d)) - f(moved(k, -ε .* d))) / (2ε)
        @test sum(gx .* d) ≈ fd rtol = 1e-5 atol = 1e-7
    end
end
