# The engine held to the model, on the CPU and the tiny checkpoint: a batch
# generates what its prompts generate alone, each new token is the model's
# over the whole sequence read from empty states, and the stops stop, on the
# eager backend with no compiler loaded. tempest.jl and reactant.jl hold the
# compiled backends to it.

using Test
using Random
using Vallmo
include("tiny.jl")

cj, st = tiny_qwen35_checkpoint()
cfg = Vallmo.config(cj; Ctx = 24)
vocab = size(st["model.language_model.embed_tokens.weight"], 2)
tiny(T; backend = Vallmo.Eager()) = Vallmo.Model(Vallmo.tree(Dict(k => T.(x) for (k, x) in st)).model.language_model, cfg; backend)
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

    @testset "a prompt prefilled in two parts, the second from the first's end" begin
        p = [prompts[1]; prompts[3]]
        whole = Vallmo.states(m, 1)
        token = Vallmo.prefill!(m, whole, p; chunks = (4, 1))
        parts = Vallmo.states(m, 1)
        Vallmo.prefill!(m, parts, p[1:7]; chunks = (4, 1))
        @test Vallmo.prefill!(m, parts, p[8:end]; from = 7, chunks = (4, 1)) == token
        @test all(collect(Vallmo.arrays(parts)) .≈ collect(Vallmo.arrays(whole)))
    end

    @testset "generate given f calls it with each new token as it is made" begin
        seen = Tuple{Int, Int32}[]
        @test Vallmo.generate((b, t) -> push!(seen, (b, t)), m, prompts; max_new = 3, eos = never) === nothing
        @test [last.(filter(s -> first(s) == b, seen)) for b in 1:3] == Vallmo.generate(m, prompts; max_new = 3, eos = never)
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
end
