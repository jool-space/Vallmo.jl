# Inkling 2 Loop held to itself, eagerly on plain Arrays, as test/model.jl holds
# Qwen3.5: each sequence of a batch is that sequence alone; a prefill, its
# tokens one at a time and a prefill resumed give the same tokens and states;
# Float32 follows Float64. And the block-scaled experts of the real checkpoint
# decode as an element-at-a-time reading of their formats says. (Against
# transformers, on lane A's toy checkpoint, the model agreed to 1.5e-11 in
# Float64; that checkpoint lives outside this repository.)

using Test
using Random
using BFloat16s: BFloat16
using Microfloats: Float8_E4M3FN

include("../src/safetensors/tree.jl")
include("../src/microscaling.jl")
include("../src/checkpoint.jl")
include("../src/model.jl")
include("../src/chat.jl")
include("tiny_inkling.jl")

weights(st, cfg, T) = model_weights(Dict(name => T.(x) for (name, x) in st), cfg)
empty_states(cfg, T, B) = states(cfg, B, zeros(T, 0))
sequence(states, b) = map(s -> map(x -> selectdim(x, ndims(x), b:b), s), states)
run!(w, cfg, states, tokens, positions) = (forward!(w, cfg, states, tokens, positions), states)
function decoded!(w, cfg, states, tokens, positions)
    next = nothing
    for t in axes(tokens, 1)
        next = forward!(w, cfg, states, tokens[t:t, :], positions[t:t, :])
    end
    next, states
end
arrays(states) = collect(Iterators.flatten(states))
agree(a, b; rtol) = all(isapprox(x, y; rtol) for (x, y) in zip(arrays(a), arrays(b)))

cj, st = tiny_inkling_checkpoint()
cfg = config(cj; Ctx = 16)
T, B = 9, 3
tokens = Int32.(rand(MersenneTwister(1), 1:cfg.vocab, T, B))
positions = repeat(Int32.(1:T), 1, B)

@testset "Inkling 2 Loop, eagerly" begin
    w = weights(st, cfg, Float64)
    next, states = run!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
    @test length(states) == length(Inkling2.applications(cfg)) == 2 + 2 * 2 + 2

    @testset "each sequence of a batch is that sequence alone" begin
        for b in 1:B
            next1, states1 = run!(w, cfg, empty_states(cfg, Float64, 1), tokens[:, b:b], positions[:, b:b])
            @test next1 == next[b:b]
            @test agree(states1, sequence(states, b); rtol = 1e-12)
        end
    end

    @testset "a prefill is its tokens one at a time" begin
        next1, states1 = decoded!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
        @test next1 == next
        @test agree(states1, states; rtol = 1e-10)
    end

    @testset "a prefill resumed over kept states is the whole prefill" begin
        P = 5
        _, kept = run!(w, cfg, empty_states(cfg, Float64, B), tokens[1:P, :], positions[1:P, :])
        next2, states2 = run!(w, cfg, kept, tokens[P+1:T, :], positions[P+1:T, :])
        @test next2 == next
        @test agree(states2, states; rtol = 1e-10)
    end

    @testset "Float32 follows Float64" begin
        logits = Inkling2.logits!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
        logits32 = Inkling2.logits!(weights(st, cfg, Float32), cfg, empty_states(cfg, Float32, B), tokens, positions)
        @test maximum(abs.(logits32 .- logits)) <= 1e-4 * maximum(abs.(logits))
        @test loss(weights(st, cfg, Float32), cfg, tokens) ≈ loss(w, cfg, tokens) rtol = 1e-4
    end

    @testset "the loss scores each token's logits against the token that follows" begin
        logits = Inkling2.logits!(w, cfg, empty_states(cfg, Float64, B), tokens, positions)
        entropy(t, b) = log(sum(exp, logits[:, t, b])) - logits[tokens[t+1, b], t, b]
        @test loss(w, cfg, tokens) ≈ sum(entropy(t, b) for t in 1:T-1, b in 1:B) / ((T - 1) * B) rtol = 1e-12
    end
end

# As transformers renders the checkpoint's chat_template.jinja (lane A's
# reference prompts): the effort a system line before the user's message.
@testset "the chat as Inkling's template renders it" begin
    ask = [Dict("role" => "user", "content" => "What is the capital of France? Answer in one sentence.")]
    @test chat_prompt(cfg, ask) == "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" *
        "<|message_user|><|content_text|>What is the capital of France? Answer in one sentence.<|end_message|>"
    @test startswith(chat_prompt(cfg, ask; reasoning_effort = "none", stream = true),
                     "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|>")
    turn = [ask; Dict("role" => "assistant", "content" => "Paris.", "reasoning_content" => "Easy.")]
    @test endswith(chat_prompt(cfg, turn), "<|message_model|><|content_thinking|>Easy.<|end_message|>" *
        "<|message_model|><|content_text|>Paris.<|end_message|><|content_model_end_sampling|>")
end

# The formats read an element at a time, apart from `dense`'s broadcasts.
const E2M1 = Float32[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
nvfp4(q, j, r, e) = (byte = q.codes[(j + 1) ÷ 2, r, e]; code = isodd(j) ? byte & 0x0f : byte >> 4;
    BFloat16(E2M1[code + 1] * Float32(q.scales[(j - 1) ÷ 16 + 1, r, e]) * q.factor[e]))
mxfp8(q, j, r, e) = BFloat16(Float32(q.values[j, r, e]) * exp2(Float32(q.scales[(j - 1) ÷ 32 + 1, r, e]) - 127))

@testset "block-scaled experts" begin
    rng = MersenneTwister(3)
    cols, rows, E = 64, 5, 3
    scale = reinterpret(Float8_E4M3FN, rand(rng, 0x30:0x60, cols ÷ 16, rows, E))
    q = NVFP4{BFloat16}(rand(rng, UInt8, cols ÷ 2, rows, E), scale, rand(rng, Float32, E))
    @test dense(q) == [nvfp4(q, j, r, e) for j in 1:cols, r in 1:rows, e in 1:E]
    m = MXFP8{BFloat16}(reinterpret(Float8_E4M3FN, rand(rng, 0x00:0x7e, cols, rows, E)), rand(rng, 0x70:0x80, cols ÷ 32, rows, E))
    @test dense(m) == [mxfp8(m, j, r, e) for j in 1:cols, r in 1:rows, e in 1:E]

    # A checkpoint's experts stored so are read as the format their scales name.
    node = tree(Dict("w" => q.codes, "w_scale" => q.scales, "w_amax" => 2q.factor,
                     "w_outer_scale_denominator" => Float32[2], "v" => m.values, "v_scale" => m.scales, "u" => [1.0]))
    @test dense(stored(node, :w, BFloat16)) == dense(q)
    @test dense(stored(node, :v, BFloat16)) == dense(m)
    @test stored(node, :u, BFloat16) == [1.0]
end
