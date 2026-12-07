# The Reactant backend, where Reactant can be loaded (it is no dependency of
# these tests): every model family in the corpus compiled generates what it
# does eagerly, on Reactant's arrays. Runs after corpus.jl.

using Reactant

@testset "Reactant backend: $(c.name)" for c in CORPUS
    two = c.prompts[[1, 3]]
    eager_m = corpus_model(c, Float32)
    eager = Vallmo.generate(eager_m, two; max_new = 4, eos = NEVER_EOS, chunks = (4, 1))
    backend = Vallmo.ReactantBackend()
    w = Vallmo.mapleaves(x -> Vallmo.place(backend, x), eager_m.weights)
    compiled = Vallmo.Model(w, c.cfg; backend)
    @test Vallmo.generate(compiled, two; max_new = 4, eos = NEVER_EOS, chunks = (4, 1)) == eager
    @test sort(first.(collect(keys(compiled.programs)))) == [(1, 1), (1, 2), (4, 1)]
    @test Vallmo.generate(compiled, two; max_new = 4, eos = NEVER_EOS, chunks = (4, 1), paged = true, page_size = 4) == eager
end
