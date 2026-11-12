# The Reactant backend, where Reactant can be loaded (it is no dependency of
# these tests): the model compiled generates what it does eagerly, the
# weights Reactant's arrays. Runs after engine.jl, whose tiny checkpoint and
# prompts it takes.

using Reactant

@testset "the Reactant backend" begin
    two = prompts[[1, 3]]
    eager = Vallmo.generate(tiny(Float32), two; max_new = 4, eos = never, chunks = (4, 1))
    backend = Vallmo.ReactantBackend()
    w = Vallmo.mapleaves(x -> Vallmo.place(backend, x), tiny(Float32).weights)
    compiled = Vallmo.Model(w, cfg; backend)
    @test Vallmo.generate(compiled, two; max_new = 4, eos = never, chunks = (4, 1)) == eager
    @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
end
