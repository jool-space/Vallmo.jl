# The Tempest backend on the CPU target: the model compiled generates what it
# does eagerly, one program for each call shape. Runs after engine.jl, whose
# tiny checkpoint and prompts it takes.

using Tempest

@testset "the Tempest backend" begin
    two = prompts[[1, 3]]
    eager = Vallmo.generate(tiny(Float32), two; max_new = 4, eos = never, chunks = (4, 1))
    compiled = tiny(Float32; backend = Vallmo.TempestBackend())
    @test Vallmo.generate(compiled, two; max_new = 4, eos = never, chunks = (4, 1)) == eager
    @test sort(collect(keys(compiled.programs))) == [(1, 1), (1, 2), (4, 1)]
end
