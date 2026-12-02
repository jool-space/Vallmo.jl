# corpus.jl — parameterized conformance suite run identically over every model
# family in Vallmo's corpus, plus family-specific checks (untied heads, chat
# templates, block-scaled weights, checkpoint dispatch).

using Test
using Random
using BFloat16s: BFloat16
using Vallmo
using Vallmo: Float8_E4M3FN

include("models/llama.jl")
include("models/qwen35.jl")
include("models/inkling2.jl")

struct CorpusCase
    name::String
    cj::Dict{String, Any}
    st::Dict{String, Array}
    cfg::Any
    vocab::Int
    T::Int
    P::Int
    lengths::NTuple{3, Int}
    prompts::Vector{Vector{Int32}}
end

function build_corpus()
    cases = CorpusCase[]

    lcj, lst = tiny_llama_checkpoint()
    lcfg = Vallmo.config(lcj; Ctx = 24)
    lvocab = size(lst["model.embed_tokens.weight"], 2)
    lprompts = [Int32.(rand(MersenneTwister(b + 20), 1:lvocab, n)) for (b, n) in enumerate((7, 2, 5))]
    push!(cases, CorpusCase("Llama", lcj, lst, lcfg, lvocab, 6, 4, (6, 2, 4), lprompts))

    qcj, qst = tiny_qwen35_checkpoint()
    qcfg = Vallmo.config(qcj; Ctx = 24)
    qvocab = size(qst["model.language_model.embed_tokens.weight"], 2)
    qprompts = [Int32.(rand(MersenneTwister(b), 1:qvocab, n)) for (b, n) in enumerate((7, 2, 5))]
    push!(cases, CorpusCase("Qwen3.5", qcj, qst, qcfg, qvocab, 6, 4, (6, 2, 4), qprompts))

    icj, ist = tiny_inkling_checkpoint()
    icfg = Vallmo.config(icj; Ctx = 24)
    ivocab = icfg.vocab
    iprompts = [Int32.(rand(MersenneTwister(b + 10), 1:ivocab, n)) for (b, n) in enumerate((7, 2, 5))]
    push!(cases, CorpusCase("Inkling-2", icj, ist, icfg, ivocab, 9, 5, (6, 2, 4), iprompts))

    cases
end

const CORPUS = build_corpus()
const NEVER_EOS = Int32(0)

typed_weights(c::CorpusCase, T) = Vallmo.model_weights(Dict(k => T.(x) for (k, x) in c.st), c.cfg)
corpus_model(c::CorpusCase, T; backend = Vallmo.Eager()) = Vallmo.Model(typed_weights(c, T), c.cfg; backend)

sequence_states(s, b) = map(l -> map(x -> selectdim(x, ndims(x), b:b), l), s)
together_states(ss...) = map((ls...) -> map((xs...) -> cat(xs...; dims = ndims(first(xs))), ls...), ss...)
agree_states(a, b; rtol) = all(isapprox(x, y; rtol) for (x, y) in zip(Vallmo.arrays(a), Vallmo.arrays(b)))

function run_step!(w, cfg, s, tokens, positions)
    (Vallmo.forward!(w, cfg, s, tokens, positions), s)
end

function run_decoded!(w, cfg, s, tokens, positions)
    next = nothing
    for t in axes(tokens, 1)
        next = Vallmo.forward!(w, cfg, s, tokens[t:t, :], positions[t:t, :])
    end
    next, s
end

@testset "corpus semantics (eager)" for c in CORPUS
    w = typed_weights(c, Float64)
    cfg, T, B = c.cfg, c.T, 3
    empty_s(El, nB) = Vallmo.states(cfg, nB, zeros(El, 0))
    tokens = Int32.(rand(MersenneTwister(1), 1:c.vocab, T, B))
    positions = repeat(Int32.(1:T), 1, B)

    next, st_whole = run_step!(w, cfg, empty_s(Float64, B), tokens, positions)

    @testset "each sequence of a batch is that sequence alone" begin
        for b in 1:B
            next1, s1 = run_step!(w, cfg, empty_s(Float64, 1), tokens[:, b:b], positions[:, b:b])
            @test next1 == next[b:b]
            @test agree_states(s1, sequence_states(st_whole, b); rtol = 1e-12)
        end
    end

    @testset "sequences of different lengths step together" begin
        alone = [last(run_step!(w, cfg, empty_s(Float64, 1), tokens[1:n, b:b], positions[1:n, b:b]))
                 for (b, n) in enumerate(c.lengths)]
        more = Int32.(rand(MersenneTwister(2), 1:c.vocab, 3, B))
        at = Int32.(reduce(hcat, [n+1:n+3 for n in c.lengths]))
        next3, s3 = run_decoded!(w, cfg, together_states(alone...), more, at)
        for b in 1:B
            next1, s1 = run_decoded!(w, cfg, alone[b], more[:, b:b], at[:, b:b])
            @test next1 == next3[b:b]
            @test agree_states(s1, sequence_states(s3, b); rtol = 1e-12)
        end
    end

    @testset "a prefill is its tokens one at a time" begin
        next1, s1 = run_decoded!(w, cfg, empty_s(Float64, B), tokens, positions)
        @test next1 == next
        @test agree_states(s1, st_whole; rtol = 1e-10)
    end

    @testset "a prefill resumed over kept states is the whole prefill" begin
        _, kept = run_step!(w, cfg, empty_s(Float64, B), tokens[1:c.P, :], positions[1:c.P, :])
        next2, s2 = run_step!(w, cfg, kept, tokens[c.P+1:T, :], positions[c.P+1:T, :])
        @test next2 == next
        @test agree_states(s2, st_whole; rtol = 1e-10)
    end

    @testset "Float32 follows Float64" begin
        w32 = typed_weights(c, Float32)
        logits64 = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, empty_s(Float64, B), tokens, positions))
        logits32 = Vallmo.head(w32, cfg, Vallmo.trunk!(w32, cfg, empty_s(Float32, B), tokens, positions))
        @test maximum(abs.(logits32 .- logits64)) <= 1e-4 * maximum(abs.(logits64))
        @test Vallmo.loss(w32, cfg, tokens) ≈ Vallmo.loss(w, cfg, tokens) rtol = 1e-4
    end

    @testset "loss matches cross-entropy of logits" begin
        logits = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, empty_s(Float64, B), tokens, positions))
        entropy(t, b) = log(sum(exp, logits[:, t, b])) - logits[tokens[t+1, b], t, b]
        @test Vallmo.loss(w, cfg, tokens) ≈ sum(entropy(t, b) for t in 1:T-1, b in 1:B) / ((T - 1) * B) rtol = 1e-12
        @test Vallmo.loss(w, cfg, tokens) ≈ sum(Vallmo.loss(w, cfg, tokens[:, b:b]) for b in 1:B) / B rtol = 1e-12
    end
end

@testset "corpus engine" for c in CORPUS
    m = corpus_model(c, Float64)

    @testset "batch matches individual generation and chunk=(1,)" begin
        together = Vallmo.generate(m, c.prompts; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))
        @test together == [only(Vallmo.generate(m, [p]; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))) for p in c.prompts]
        @test together == Vallmo.generate(m, c.prompts; max_new = 5, eos = NEVER_EOS, chunks = (1,))
        @test all(length.(together) .== 5)
    end

    @testset "each generated token matches forward! from empty states" begin
        p = c.prompts[1]
        new = only(Vallmo.generate(m, [p]; max_new = 4, eos = NEVER_EOS, chunks = (4, 1)))
        for k in eachindex(new)
            seq = [p; new[1:k-1]]
            n = length(seq)
            s = Vallmo.states(m, 1)
            @test only(Vallmo.forward!(m.weights, c.cfg, s, reshape(seq, n, 1), reshape(Int32.(1:n), n, 1))) == new[k]
        end
    end

    @testset "prefill resumed from kept states" begin
        p = [c.prompts[1]; c.prompts[3]]
        whole = Vallmo.states(m, 1)
        token = Vallmo.prefill!(m, whole, p; chunks = (4, 1))
        parts = Vallmo.states(m, 1)
        Vallmo.prefill!(m, parts, p[1:7]; chunks = (4, 1))
        @test Vallmo.prefill!(m, parts, p[8:end]; from = 7, chunks = (4, 1)) == token
        @test all(collect(Vallmo.arrays(parts)) .≈ collect(Vallmo.arrays(whole)))
    end

    @testset "streaming callback and stop conditions" begin
        seen = Tuple{Int, Int32}[]
        @test Vallmo.generate((b, t) -> push!(seen, (b, t)), m, c.prompts; max_new = 3, eos = NEVER_EOS, chunks = (4, 1)) === nothing
        @test [last.(filter(s -> first(s) == b, seen)) for b in 1:3] ==
              Vallmo.generate(m, c.prompts; max_new = 3, eos = NEVER_EOS, chunks = (4, 1))

        ahead = Vallmo.generate(m, c.prompts; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))
        eos = ahead[1][3]
        stops = Vallmo.generate(m, c.prompts; max_new = 5, eos, chunks = (4, 1))
        for (a, s) in zip(ahead, stops)
            at = findfirst(==(eos), a)
            @test s == (at === nothing ? a : a[1:at])
        end
        @test length.(Vallmo.generate(m, c.prompts; max_new = 2, eos = NEVER_EOS, chunks = (4, 1))) == [2, 2, 2]
        long = [Int32.(rand(MersenneTwister(9), 1:c.vocab, 22)), c.prompts[2]]
        @test length.(Vallmo.generate(m, long; max_new = 10, eos = NEVER_EOS, chunks = (4, 1))) == [3, 10]
    end
end

@testset "family registry and family-specific checks" begin
    l = CORPUS[1]
    q = CORPUS[2]
    i = CORPUS[3]

    @testset "Llama untied head, RoPE variants, eos vector, and chat template" begin
        untied = merge(l.cj, Dict("tie_word_embeddings" => false, "eos_token_id" => [128001, 128009]))
        emb = l.st["model.embed_tokens.weight"]
        tensors = merge(l.st, Dict("lm_head.weight" => emb[:, end:-1:1]))
        cfgu = Vallmo.config(untied; Ctx = 16)
        @test cfgu.eos == Int32(128002)
        w = typed_weights(l, Float64)
        wu = Vallmo.model_weights(Dict(k => Float64.(x) for (k, x) in tensors), cfgu)
        tokens = Int32.(rand(MersenneTwister(1), 1:l.vocab, 6, 3))
        positions = repeat(Int32.(1:6), 1, 3)
        tied = Vallmo.forward!(w, l.cfg, Vallmo.states(l.cfg, 3, zeros(Float64, 0)), tokens, positions)
        @test Vallmo.forward!(wu, cfgu, Vallmo.states(cfgu, 3, zeros(Float64, 0)), tokens, positions) == Int32(l.vocab + 1) .- tied

        # Unscaled RoPE (Llama 2 / 3.0) runs cleanly too.
        plain_cj = delete!(copy(l.cj), "rope_scaling")
        plain_cfg = Vallmo.config(plain_cj; Ctx = 16)
        @test plain_cfg.rope_factor == 1.0
        @test length(Vallmo.forward!(w, plain_cfg, Vallmo.states(plain_cfg, 3, zeros(Float64, 0)), tokens, positions)) == 3

        msgs = [Dict("role" => "user", "content" => "Hi")]
        @test Vallmo.chat_prompt(l.cfg, msgs) ==
              "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    end

    @testset "architectures guard and flat text_config" begin
        bad = merge(q.cj, Dict("architectures" => ["DFlashDraftModel"]))
        @test_throws ErrorException Vallmo.config(bad; Ctx = 16)

        flat = merge(q.cj["text_config"], Dict("model_type" => "qwen3_5_text", "tie_word_embeddings" => true))
        @test Vallmo.config(flat; Ctx = 16) == Vallmo.config(q.cj; Ctx = 16)
    end

    @testset "Qwen3.5 untied lm_head and chat template" begin
        untied = merge(q.cj, Dict("tie_word_embeddings" => false))
        emb = q.st["model.language_model.embed_tokens.weight"]
        tensors = merge(q.st, Dict("lm_head.weight" => emb[:, end:-1:1]))
        cfgu = Vallmo.config(untied; Ctx = 16)
        w = typed_weights(q, Float64)
        wu = Vallmo.model_weights(Dict(k => Float64.(x) for (k, x) in tensors), cfgu)
        tokens = Int32.(rand(MersenneTwister(1), 1:q.vocab, 6, 3))
        positions = repeat(Int32.(1:6), 1, 3)
        tied = Vallmo.forward!(w, q.cfg, Vallmo.states(q.cfg, 3, zeros(Float64, 0)), tokens, positions)
        @test Vallmo.forward!(wu, cfgu, Vallmo.states(cfgu, 3, zeros(Float64, 0)), tokens, positions) == Int32(q.vocab + 1) .- tied

        msgs = [Dict("role" => "user", "content" => "Hi")]
        @test endswith(Vallmo.chat_prompt(q.cfg, msgs), "<|im_start|>assistant\n")
        p_nothink = Vallmo.chat_prompt(q.cfg, msgs; enable_thinking = false)
        @test endswith(p_nothink, "<think>\n\n</think>\n\n")
        @test Vallmo.chat_prompt(q.cfg, msgs; reasoning_effort = "none") == p_nothink
        @test Vallmo.chat_prompt(q.cfg, msgs; reasoning_effort = 0) == p_nothink
        @test endswith(Vallmo.chat_prompt(q.cfg, msgs; reasoning_effort = "low"), "<|im_start|>assistant\n")
        turn2 = [msgs; Dict("role" => "assistant", "content" => "Hello!"); Dict("role" => "user", "content" => "Bye")]
        @test startswith(Vallmo.chat_prompt(q.cfg, turn2; enable_thinking = false), Vallmo.prompt_cache_prefix(q.cfg, p_nothink))
        @test Vallmo.reply_channels(q.cfg).start === :content
    end

    @testset "Inkling-2 applications, chat template, and block-scaled experts" begin
        @test length(Vallmo.states(i.cfg, 1, zeros(Float64, 0))) == length(Vallmo.Inkling2.applications(i.cfg)) == 2 + 2 * 2 + 2

        ask = [Dict("role" => "user", "content" => "What is the capital of France? Answer in one sentence.")]
        p_default = Vallmo.chat_prompt(i.cfg, ask)
        @test p_default == "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" *
            "<|message_user|><|content_text|>What is the capital of France? Answer in one sentence.<|end_message|>"
        @test Vallmo.prompt_cache_prefix(i.cfg, p_default) == p_default
        @test startswith(Vallmo.chat_prompt(i.cfg, ask; reasoning_effort = "none", stream = true),
                         "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|>")
        @test startswith(Vallmo.chat_prompt(i.cfg, ask; enable_thinking = false),
                         "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|>")
        @test Vallmo.chat_prompt(i.cfg, ask; enable_thinking = true) == p_default
        @test startswith(Vallmo.chat_prompt(i.cfg, ask; enable_thinking = false, reasoning_effort = "low"),
                         "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|>")
        turn = [ask; Dict("role" => "assistant", "content" => "Paris.", "reasoning_content" => "Easy.")]
        @test endswith(Vallmo.chat_prompt(i.cfg, turn), "<|message_model|><|content_thinking|>Easy.<|end_message|>" *
            "<|message_model|><|content_text|>Paris.<|end_message|><|content_model_end_sampling|>")
        @test Vallmo.reply_channels(i.cfg).start === :none

        E2M1 = Float32[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        nvfp4(q, j, r, e) = (byte = q.codes[(j + 1) ÷ 2, r, e]; code = isodd(j) ? byte & 0x0f : byte >> 4;
            BFloat16(E2M1[code + 1] * Float32(q.scales[(j - 1) ÷ 16 + 1, r, e]) * q.factor[e]))
        mxfp8(q, j, r, e) = BFloat16(Float32(q.values[j, r, e]) * exp2(Float32(q.scales[(j - 1) ÷ 32 + 1, r, e]) - 127))

        rng = MersenneTwister(3)
        cols, rows, E = 64, 5, 3
        scale = reinterpret(Float8_E4M3FN, rand(rng, 0x30:0x60, cols ÷ 16, rows, E))
        qblk = Vallmo.NVFP4{BFloat16}(rand(rng, UInt8, cols ÷ 2, rows, E), scale, rand(rng, Float32, E))
        @test Vallmo.dense(qblk) == [nvfp4(qblk, j, r, e) for j in 1:cols, r in 1:rows, e in 1:E]
        mblk = Vallmo.MXFP8{BFloat16}(reinterpret(Float8_E4M3FN, rand(rng, 0x00:0x7e, cols, rows, E)), rand(rng, 0x70:0x80, cols ÷ 32, rows, E))
        @test Vallmo.dense(mblk) == [mxfp8(mblk, j, r, e) for j in 1:cols, r in 1:rows, e in 1:E]

        node = Vallmo.tree(Dict("w" => qblk.codes, "w_scale" => qblk.scales, "w_amax" => 2qblk.factor,
                                "w_outer_scale_denominator" => Float32[2], "v" => mblk.values, "v_scale" => mblk.scales, "u" => [1.0]))
        @test Vallmo.dense(Vallmo.stored(node, :w, BFloat16)) == Vallmo.dense(qblk)
        @test Vallmo.dense(Vallmo.stored(node, :v, BFloat16)) == Vallmo.dense(mblk)
        @test Vallmo.stored(node, :u, BFloat16) == [1.0]
    end
end

struct FakeMultiBackend <: Vallmo.Backend
    devs::Tuple{Vararg{Int}}
    current::Base.RefValue{Int}
    owners::IdDict{Any, Int}
    touched::Vector{Tuple{Int, Int}}
end
FakeMultiBackend(devs) = FakeMultiBackend(Tuple(Int.(devs)), Ref(-1), IdDict{Any, Int}(), Tuple{Int, Int}[])
Vallmo.devices(b::FakeMultiBackend) = b.devs
function Vallmo.with_device(f, b::FakeMultiBackend, dev)
    prev = b.current[]
    b.current[] = dev
    try
        return f()
    finally
        b.current[] = prev
    end
end
function Vallmo.with_device_of(f, b::FakeMultiBackend, x)
    dev = b.owners[x]
    push!(b.touched, (b.current[], dev))
    Vallmo.with_device(f, b, dev)
end
function Vallmo.place(b::FakeMultiBackend, x)
    y = copy(x)
    b.owners[y] = b.current[]
    y
end

@testset "multi-device placement" begin
    q = CORPUS[2]
    i = CORPUS[3]
    @test_throws ArgumentError Vallmo.TempestBackend(Array; devices = ())
    @test Vallmo.TempestBackend(Array; devices = [0, 2]).devices === (0, 2)

    # Inkling-2: 6 layers across 3 devices (0, 1, 2)
    bi = FakeMultiBackend((0, 1, 2))
    wi = Vallmo.place_weights(bi, Vallmo.model_weights(i.st, i.cfg), i.cfg)
    mi = Vallmo.Model(wi, i.cfg; backend = bi)
    @test bi.owners[wi.embed.weight] == 0
    @test bi.owners[wi.norm.weight] == 2
    @test bi.owners[wi.unembed.weight] == 2
    @test bi.owners[wi.attn_res.output_query] == 2
    expected_dev(l) = (0, 1, 2)[(l - 1) * 3 ÷ 6 + 1]
    for l in 1:6
        @test bi.owners[Vallmo.first_leaf(wi.layers[l])] == expected_dev(l)
        @test bi.owners[wi.attn_res.mlp_queries[l]] == expected_dev(l)
    end
    for k in 1:5
        @test bi.owners[wi.attn_res.attn_queries[k]] == expected_dev(k + 1)
    end

    # States allocate each application on its layer's device
    alloc_devs = Int[]
    si = Vallmo.states(i.cfg, 1, Vallmo.embedding(wi, i.cfg); alloc = (l, T, dims...) -> begin
        ref = Vallmo.first_leaf(wi.layers[l])
        Vallmo.with_device_of(bi, ref) do
            push!(alloc_devs, bi.current[])
            y = fill!(similar(ref, T, dims), zero(T))
            bi.owners[y] = bi.current[]
            y
        end
    end)
    apps = Vallmo.Inkling2.applications(i.cfg)
    @test alloc_devs == [expected_dev(l) for l in apps for _ in 1:6]

    # zero_states! switches to each state's owner device
    empty!(bi.touched)
    Vallmo.zero_states!(mi, si)
    @test length(bi.touched) == length(collect(Vallmo.arrays(si)))
    @test all(d == bi.owners[x] for ((_, d), x) in zip(bi.touched, Vallmo.arrays(si)))

    # Qwen3.5: 4 layers across 2 devices (0, 1)
    bq = FakeMultiBackend((0, 1))
    wq = Vallmo.place_weights(bq, Vallmo.model_weights(q.st, q.cfg), q.cfg)
    @test bq.owners[wq.embed_tokens.weight] == 0
    @test bq.owners[wq.norm.weight] == 1
    @test [bq.owners[Vallmo.first_leaf(wq.layers[l])] for l in 1:4] == [0, 0, 1, 1]
end

@testset "padded prefill and positions == 0 masking" begin
    # Policy & chunking helpers
    @test !Vallmo.pads_prefill(Vallmo.Eager())
    @test Vallmo.pads_prefill(Vallmo.TempestBackend())
    @test Vallmo.pads_prefill(Vallmo.ReactantBackend())
    @test Vallmo.cap_chunks((256, 1), 64) == (64, 1)
    @test Vallmo.cap_chunks((256, 1), 4096) == (256, 1)
    @test Vallmo.prefill_steps(63, (256, 1); pad = true, pad_cutoff = 7) == [(256, 63)]
    @test Vallmo.prefill_steps(5, (256, 1); pad = true, pad_cutoff = 7) == fill((1, 1), 5)
    @test Vallmo.prefill_steps(63, (256, 1); pad = false, pad_cutoff = 7) == fill((1, 1), 63)
    @test Vallmo.prefill_steps(63, (64, 16, 1); pad = true, pad_cutoff = 7) == [(16, 16), (16, 16), (16, 16), (16, 15)]
    @test Vallmo.prefill_steps(19, (64, 16, 1); pad = true, pad_cutoff = 7) == [(16, 16), (1, 1), (1, 1), (1, 1)]

    # Build interleaved Qwen3.5 (full_attention before linear_attention) to test DeltaNet NaN-safety
    qicj, qist = tiny_qwen35_checkpoint(; layer_types = ["full_attention", "linear_attention", "full_attention", "linear_attention"])
    qicfg = Vallmo.config(qicj; Ctx = 24)
    qivocab = size(qist["model.language_model.embed_tokens.weight"], 2)
    qicase = CorpusCase("Qwen3.5-interleaved", qicj, qist, qicfg, qivocab, 6, 4, (6, 2, 4),
                        [Int32.(rand(MersenneTwister(b + 50), 1:qivocab, n)) for (b, n) in enumerate((7, 2, 5))])

    for c in [CORPUS; qicase], (El, rtol) in ((Float64, 1e-11), (BFloat16, 2e-2))
        w = typed_weights(c, El)
        cfg = c.cfg
        rng = MersenneTwister(77)

        # 1. Right-padded (T, 1) vs unpadded (n, 1) + subsequent decode steps
        T = c.name == "Inkling-2" ? 9 : 6     # T = 9 > window = 4 exercises Inkling-2 SWA ring wrap
        valid_lens = c.name == "Inkling-2" ? (1, 3, 7, 8) : (1, 3, 5)
        for n in valid_lens
            p = Int32.(rand(rng, 1:c.vocab, n))
            s_ref = Vallmo.states(cfg, 1, zeros(El, 0))
            x_ref = Vallmo.trunk!(w, cfg, s_ref, reshape(p, n, 1), reshape(Int32.(1:n), n, 1))
            logits_ref = Vallmo.head(w, cfg, x_ref[:, end, :])

            tok_pad = fill(p[end], T, 1)
            tok_pad[1:n, 1] .= p
            pos_pad = zeros(Int32, T, 1)
            pos_pad[1:n, 1] .= Int32.(1:n)
            s_pad = Vallmo.states(cfg, 1, zeros(El, 0))
            x_pad = Vallmo.trunk!(w, cfg, s_pad, tok_pad, pos_pad)
            logits_pad = Vallmo.head(w, cfg, Vallmo.gather_last(x_pad, pos_pad))

            @test all(isfinite, logits_pad)
            @test isapprox(logits_pad, logits_ref; rtol)
            @test agree_states(s_pad, s_ref; rtol)

            # Decode 2 steps after padded vs unpadded prefill
            for step in 1:2
                tok = Int32[mod1(step + 3, c.vocab);;]
                pos = Int32[n + step;;]
                lr = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, s_ref, tok, pos)[:, 1, :])
                lp = Vallmo.head(w, cfg, Vallmo.trunk!(w, cfg, s_pad, tok, pos)[:, 1, :])
                @test isapprox(lp, lr; rtol)
            end
            @test agree_states(s_pad, s_ref; rtol)
        end

        # 2. B = 3 mixed batch starting from NON-EMPTY state with an idle slot (n_valid = (6, 2, 0))
        init_toks = [Int32.(rand(rng, 1:c.vocab, 3)) for _ in 1:3]
        s_each = map(init_toks) do p
            s1 = Vallmo.states(cfg, 1, zeros(El, 0))
            Vallmo.trunk!(w, cfg, s1, reshape(p, 3, 1), reshape(Int32.(1:3), 3, 1))
            s1
        end
        s_batch = together_states(s_each...)
        idle_before = deepcopy(sequence_states(s_batch, 3))

        p1 = Int32.(rand(rng, 1:c.vocab, 6))
        p2 = Int32.(rand(rng, 1:c.vocab, 2))
        tok_b = ones(Int32, 6, 3)
        tok_b[1:6, 1] .= p1
        tok_b[1:2, 2] .= p2
        pos_b = zeros(Int32, 6, 3)
        pos_b[1:6, 1] .= Int32.(4:9)
        pos_b[1:2, 2] .= Int32.(4:5)
        # column 3 stays all 0 (idle)

        xb = Vallmo.trunk!(w, cfg, s_batch, tok_b, pos_b)
        lb = Vallmo.head(w, cfg, Vallmo.gather_last(xb, pos_b))

        # Reference unpadded runs for slots 1 and 2 from their same non-empty states
        x1 = Vallmo.trunk!(w, cfg, s_each[1], reshape(p1, 6, 1), reshape(Int32.(4:9), 6, 1))
        l1 = Vallmo.head(w, cfg, x1[:, end, :])
        x2 = Vallmo.trunk!(w, cfg, s_each[2], reshape(p2, 2, 1), reshape(Int32.(4:5), 2, 1))
        l2 = Vallmo.head(w, cfg, x2[:, end, :])

        @test isapprox(lb[:, 1:1], l1; rtol)
        @test isapprox(lb[:, 2:2], l2; rtol)
        @test agree_states(sequence_states(s_batch, 1), s_each[1]; rtol)
        @test agree_states(sequence_states(s_batch, 2), s_each[2]; rtol)
        # Idle slot 3 must be exact == to its pre-call non-empty state
        idle_after = sequence_states(s_batch, 3)
        @test all(x == y for (x, y) in zip(Vallmo.arrays(idle_after), Vallmo.arrays(idle_before)))
    end

    # 3. decode! freezes stopped sequence's state when another sequence keeps generating
    c = CORPUS[1]
    m = corpus_model(c, Float64)
    ahead = Vallmo.generate(m, c.prompts[1:2]; max_new = 5, eos = NEVER_EOS, chunks = (4, 1))
    eos_tok = ahead[1][2]  # force seq 1 to stop after 2 generated tokens while seq 2 keeps going
    s_short, n_short = Vallmo.prefill(m, [c.prompts[1]]; chunks = (4, 1))
    Vallmo.decode!((_, _) -> nothing, m, s_short, n_short, [length(c.prompts[1])]; max_new = 2, eos = eos_tok)
    s_both, n_both = Vallmo.prefill(m, c.prompts[1:2]; chunks = (4, 1))
    Vallmo.decode!((_, _) -> nothing, m, s_both, n_both, length.(c.prompts[1:2]); max_new = 5, eos = eos_tok)
    @test agree_states(sequence_states(s_both, 1), s_short; rtol = 1e-12)
end
