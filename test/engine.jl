# The engine held to the model, on the CPU and the tiny checkpoint: a batch
# generates what its prompts generate alone, each new token is the model's
# over the whole sequence read from empty states, the stops stop, and the
# model compiled by Tempest generates what it does eagerly.

using Test
using Random
using Vallmo
include("tiny.jl")

cj, st = tiny_qwen35_checkpoint()
cfg = Vallmo.config(cj; Ctx = 24)
vocab = size(st["model.language_model.embed_tokens.weight"], 2)
tiny(T; compiled = false) = Vallmo.Model(Vallmo.tree(Dict(k => T.(x) for (k, x) in st)).model.language_model, cfg; compiled)
prompt(rng, n) = Int32.(rand(rng, 1:vocab, n))
prompts = [prompt(MersenneTwister(b), n) for (b, n) in enumerate((7, 2, 5))]
never = Int32(0)    # an eos no token is

@testset "the engine" begin
    m = tiny(Float64)

    @testset "a batch generates what its prompts generate alone" begin
        together = Vallmo.generate(m, prompts; max_new = 6, eos = never, chunks = (4, 1))
        @test together == [only(Vallmo.generate(m, [p]; max_new = 6, eos = never, chunks = (4, 1))) for p in prompts]
        @test together == Vallmo.generate(m, prompts; max_new = 6, eos = never, chunks = (1,))
        @test all(length.(together) .== 6)
    end

    @testset "each token is the model's over the whole sequence from empty states" begin
        p = prompts[1]
        new = only(Vallmo.generate(m, [p]; max_new = 5, eos = never))
        for k in eachindex(new)
            seq = [p; new[1:k-1]]
            n = length(seq)
            s = Vallmo.states(m, 1)
            @test only(Vallmo.forward!(m.weights, cfg, s, reshape(seq, n, 1), reshape(Int32.(1:n), n, 1))) == new[k]
        end
    end

    @testset "a sequence stops at eos, at max_new, and when its cache is full" begin
        ahead = Vallmo.generate(m, prompts; max_new = 6, eos = never)
        eos = ahead[1][3]
        stops = Vallmo.generate(m, prompts; max_new = 6, eos)
        for (a, s) in zip(ahead, stops)
            at = findfirst(==(eos), a)
            @test s == (at === nothing ? a : a[1:at])
        end
        @test length.(Vallmo.generate(m, prompts; max_new = 2, eos = never)) == [2, 2, 2]
        # 22 of the cache's 24 positions prompted: 3 tokens, the third never fed.
        long = [prompt(MersenneTwister(9), 22), prompts[2]]
        @test length.(Vallmo.generate(m, long; max_new = 10, eos = never)) == [3, 10]
    end

    @testset "compiled, it generates what it does eagerly" begin
        two = prompts[[1, 3]]
        eager = Vallmo.generate(tiny(Float32), two; max_new = 4, eos = never, chunks = (4, 1))
        compiled = tiny(Float32; compiled = true)
        @test Vallmo.generate(compiled, two; max_new = 4, eos = never, chunks = (4, 1)) == eager
        @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
    end
end
