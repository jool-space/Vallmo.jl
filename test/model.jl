# The model held to itself, eagerly on plain Arrays: no compiler, no device,
# and nothing of Vallmo loaded but the files the model needs.
#
# The reference is the model in Float64. Each sequence of a batch must be that
# sequence run alone, also when the sequences sit at different lengths; a
# prefill of T tokens, the same tokens one at a time, and a prefill resumed
# over kept states must give the same tokens and leave the same states; the
# model in Float32 must follow the reference to rounding. The model writes its
# states, so each run starts from states of its own.

using Test
using Random

include("../src/safetensors/tree.jl")
include("../src/microscaling.jl")
include("../src/checkpoint.jl")
include("../src/model.jl")
include("tiny.jl")

# The model's weights: the tiny checkpoint's tree, every array in element type T.
weights(st, T) = tree(Dict(name => T.(x) for (name, x) in st)).model.language_model

# Empty states of B sequences, in element type T, as the model lays them out.
empty_states(cfg, T, B) = states(cfg, B, zeros(T, 0))

# Sequence b of a batch's states, as the states of a batch of one; and the
# states of batches side by side, as one batch.
sequence(states, b) = map(s -> map(x -> selectdim(x, ndims(x), b:b), s), states)
together(states...) = map((s...) -> map((x...) -> cat(x...; dims = ndims(first(x))), s...), states...)

# The model run into `states`, returning the tokens with them.
run!(w, cfg, states, tokens, positions) = (forward!(w, cfg, states, tokens, positions), states)

# The tokens one at a time, each over the states the one before left.
function decoded!(w, cfg, states, tokens, positions)
    next = nothing
    for t in axes(tokens, 1)
        next = forward!(w, cfg, states, tokens[t:t, :], positions[t:t, :])
    end
    next, states
end

arrays(states) = collect(Iterators.flatten(states))
agree(a, b; rtol) = all(isapprox(x, y; rtol) for (x, y) in zip(arrays(a), arrays(b)))

cj, st = tiny_qwen35_checkpoint()
cfg = config(cj; Ctx = 16)
T, B = 6, 3
vocab = size(st["model.language_model.embed_tokens.weight"], 2)
tokens = Int32.(rand(MersenneTwister(1), 1:vocab, T, B))
positions = repeat(Int32.(1:T), 1, B)

@testset "the model, eagerly" begin
    w = weights(st, Float64)
    next, states = run!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)

    @testset "each sequence of a batch is that sequence alone" begin
        for b in 1:B
            next1, states1 = run!(w, cfg, empty_states(cfg, Float64, 1), tokens[:, b:b], positions[:, b:b])
            @test next1 == next[b:b]
            @test agree(states1, sequence(states, b); rtol = 1e-12)
        end
    end

    @testset "sequences of different lengths step together" begin
        # Prompts of 6, 2 and 4 tokens, each prefilled alone, then 3 more
        # tokens of each decoded together, each sequence at its own positions.
        lengths = (6, 2, 4)
        alone = [last(run!(w, cfg, empty_states(cfg, Float64, 1), tokens[1:n, b:b], positions[1:n, b:b]))
                 for (b, n) in enumerate(lengths)]
        more = Int32.(rand(MersenneTwister(2), 1:vocab, 3, B))
        at = Int32.(reduce(hcat, [n+1:n+3 for n in lengths]))
        next3, states3 = decoded!(w, cfg, together(alone...), more, at)
        for b in 1:B
            next1, states1 = decoded!(w, cfg, alone[b], more[:, b:b], at[:, b:b])
            @test next1 == next3[b:b]
            @test agree(states1, sequence(states3, b); rtol = 1e-12)
        end
    end

    @testset "a prefill is its tokens one at a time" begin
        next1, states1 = decoded!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
        @test next1 == next
        @test agree(states1, states; rtol = 1e-10)
    end

    @testset "a prefill resumed over kept states is the whole prefill" begin
        P = 4
        _, kept = run!(w, cfg, empty_states(cfg, Float64, B), tokens[1:P, :], positions[1:P, :])
        next2, states2 = run!(w, cfg, kept, tokens[P+1:T, :], positions[P+1:T, :])
        @test next2 == next
        @test agree(states2, states; rtol = 1e-10)
    end

    @testset "Float32 follows Float64" begin
        w32 = weights(st, Float32)
        next32, states32 = run!(w32, cfg, empty_states(cfg, Float32, B), tokens, positions)
        @test next32 == next
        @test agree(states32, states; rtol = 1e-4)
        @test loss(w32, cfg, tokens) ≈ loss(w, cfg, tokens) rtol = 1e-5
    end

    @testset "the loss scores each token's logits against the token that follows" begin
        logits = head(w, cfg, trunk!(w, cfg, empty_states(cfg, Float64, B), tokens, positions))
        for t in 1:T
            upto, _ = run!(w, cfg, empty_states(cfg, Float64, B), tokens[1:t, :], positions[1:t, :])
            @test upto == [argmax(logits[:, t, b]) for b in 1:B]
        end
        entropy(t, b) = log(sum(exp, logits[:, t, b])) - logits[tokens[t+1, b], t, b]
        @test loss(w, cfg, tokens) ≈ sum(entropy(t, b) for t in 1:T-1, b in 1:B) / ((T - 1) * B) rtol = 1e-12
        @test loss(w, cfg, tokens) ≈ sum(loss(w, cfg, tokens[:, b:b]) for b in 1:B) / B rtol = 1e-12
    end

    @testset "a head apart from the embedding" begin
        untied = merge(cj, Dict("tie_word_embeddings" => false))
        emb = st["model.language_model.embed_tokens.weight"]
        tensors = merge(st, Dict("lm_head.weight" => emb[:, end:-1:1]))
        cfgu = config(untied; Ctx = 16)
        wu = model_weights(Dict(name => Float64.(x) for (name, x) in tensors), cfgu)
        tied = forward!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
        @test forward!(wu, cfgu, empty_states(cfgu, Float64, B), tokens, positions) == Int32(vocab + 1) .- tied
        @test model_weights(Dict(name => Float64.(x) for (name, x) in st), cfg) == w
    end
end
