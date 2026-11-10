# The model held to itself, eagerly on plain Arrays: no compiler, no device,
# and nothing of Vallmo loaded but the files the model needs.
#
# The reference is the model in Float64. A prefill of T tokens, the same
# tokens one at a time, and a prefill resumed over kept states must give the
# same token and leave the same states; the model in Float32 must follow the
# reference to rounding. The model writes its states, so each run starts from
# empty states of its own.

using Test
using Random

include("../src/safetensors/tree.jl")
include("../src/checkpoint.jl")
include("../src/model.jl")
include("tiny.jl")

# The model's weights: the tiny checkpoint's tree, every array in element type T.
weights(st, T) = tree(Dict(name => T.(x) for (name, x) in st)).model.language_model

function empty_state(kind, cfg, T)
    (; Dh, Hkv, Ctx, DkL, HkL, DvL, HvL, convK) = cfg
    kind == "full_attention" && return (K = zeros(T, Dh, Ctx, Hkv), V = zeros(T, Dh, Ctx, Hkv))
    n = 2DkL * HkL + DvL * HvL
    (S = zeros(T, DkL, DvL, HvL), conv = zeros(T, n, convK))
end

empty_states(cfg, T) = Tuple(empty_state(kind, cfg, T) for kind in cfg.layer_types)

# The model run into `states`, returning the token with them.
run!(w, cfg, states, tokens, positions) = (forward!(w, cfg, states, tokens, positions), states)

# The tokens one at a time, each over the states the one before left.
function decoded!(w, cfg, states, tokens, positions)
    token = nothing
    for (t, p) in zip(tokens, positions)
        token = forward!(w, cfg, states, [t], [p])
    end
    token, states
end

arrays(states) = collect(Iterators.flatten(states))
agree(a, b; rtol) = all(isapprox(x, y; rtol) for (x, y) in zip(arrays(a), arrays(b)))

cj, st = tiny_qwen35_checkpoint()
cfg = config(cj; Ctx = 16)
T = 6
vocab = size(st["model.language_model.embed_tokens.weight"], 2)
tokens = Int32.(rand(MersenneTwister(1), 1:vocab, T))
positions = Int32.(1:T)

@testset "the model, eagerly" begin
    w = weights(st, Float64)
    token, states = run!(w, cfg, empty_states(cfg, Float64), tokens, positions)

    @testset "a prefill is its tokens one at a time" begin
        token1, states1 = decoded!(w, cfg, empty_states(cfg, Float64), tokens, positions)
        @test token1 == token
        @test agree(states1, states; rtol = 1e-10)
    end

    @testset "a prefill resumed over kept states is the whole prefill" begin
        P = 4
        _, kept = run!(w, cfg, empty_states(cfg, Float64), tokens[1:P], positions[1:P])
        token2, states2 = run!(w, cfg, kept, tokens[P+1:T], positions[P+1:T])
        @test token2 == token
        @test agree(states2, states; rtol = 1e-10)
    end

    @testset "Float32 follows Float64" begin
        w32 = weights(st, Float32)
        token32, states32 = run!(w32, cfg, empty_states(cfg, Float32), tokens, positions)
        @test token32 == token
        @test agree(states32, states; rtol = 1e-4)
    end
end
