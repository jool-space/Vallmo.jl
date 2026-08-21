# Engine tests on a tiny random Qwen3.5-shaped model (test/tiny.jl) — no
# checkpoint needed. Greedy speculative decoding is exact, so autoregression
# is the oracle for everything: eager vs captured, chunked prefill, and the
# block engine with a perfect draft (full acceptance) and a useless one
# (~none) — both must reproduce AR token for token, eager and captured.

using CUDACore
using Random

const TINY = tiny_qwen35_checkpoint()

# draft: block[t, b] = table[positions[b] + t − 1, b] for t = 2..T — a device
# gather, capturable. With the AR output as the table it is a perfect oracle;
# with random ids it is noise.
function table_draft(table, gen)
    T, B = size(gen.block)
    idx = CuMatrix{Int32}(undef, T - 1, B)
    coloff = CuMatrix{Int32}(reshape(Int32.((0:B-1) .* size(table, 1)), 1, B))
    return function (gen)
        idx .= Int32.(1:T-1) .+ transpose(gen.positions) .+ coloff
        view(gen.block, 2:T, :) .= Vallmo.uview(vec(table), idx)
        return
    end
end

@testset "engine on a tiny model" begin
    B, max_new = 2, 40
    m = Vallmo.qwen35(TINY...; Ctx = 256, B)
    prompts = (Int32[5, 17, 3, 99, 42, 7, 8, 1], Int32[200, 201, 202, 9, 10, 11, 12, 13])
    ids = CuMatrix{Int32}(reduce(hcat, prompts))
    P = size(ids, 1)

    gen = Vallmo.Generation(B, max_new)
    Vallmo.reset!(m)
    ref = Vallmo.generate!(m, gen, ids; max_new_tokens = max_new)
    @test size(ref.tokens) == (max_new, B)
    # a model, not a pass-through: varied tokens
    @test length(unique(ref.tokens[:, 1])) > 10

    @testset "captured == eager" begin
        Vallmo.reset!(m)
        cap = Vallmo.generate_captured!(m, gen, ids; max_new_tokens = max_new)
        @test cap.tokens == ref.tokens
    end

    @testset "chunked prefill == full prefill" begin
        # prefix then suffix over the recurrent-state snapshot must generate
        # the same continuation (exercises the in-kernel conv left context)
        Vallmo.reset!(m)
        pre = Vallmo.generate!(m, gen, ids[1:5, :]; max_new_tokens = 1)
        snap = Vallmo.snapshot(m)
        Vallmo.restore!(m, snap)
        suf = Vallmo.generate!(m, gen, ids[6:end, :]; max_new_tokens = max_new,
                               prefill_offset = 5)
        @test suf.tokens == ref.tokens
    end

    @testset "speculative T=$T" for T in (1, 4, 8)
        L = P + max_new + 2T + 2                  # the table covers every lookahead
        full = ones(Int32, L, B)
        full[1:P, :] .= Array(ids)
        full[P+1:P+max_new, :] .= ref.tokens
        oracle = CuMatrix{Int32}(full)
        noise = CuMatrix{Int32}(rand(MersenneTwister(7), Int32(1):Int32(512), L, B))
        sgen = Vallmo.Generation(B, max_new; T)

        # a DFlash draft with random weights guesses garbage — the engine
        # must still reproduce AR exactly (taps, ctx append, NAR forward,
        # and the trash-column masking all run for real)
        @testset "dflash (random weights)" begin
            dcj, dst = tiny_dflash_checkpoint()
            d = Vallmo.dflash(dcj, dst, m, sgen)
            Vallmo.reset!(m)
            r = Vallmo.generate_dflash!(m, d, sgen, ids; max_new_tokens = max_new)
            @test r.tokens == ref.tokens
            Vallmo.reset!(m)
            rc = Vallmo.generate_dflash_captured!(m, d, sgen, ids; max_new_tokens = max_new)
            @test rc.tokens == ref.tokens
            m.tap[] = nothing               # detach
        end

        # DFlash2: grouped dynamic convs + top-K/selector path — same
        # engine invariant, exact vs AR with random draft weights
        @testset "dflash2 (random weights)" begin
            dcj, dst = tiny_dflash2_checkpoint()
            d = Vallmo.dflash(dcj, dst, m, sgen)
            Vallmo.reset!(m)
            r = Vallmo.generate_dflash!(m, d, sgen, ids; max_new_tokens = max_new)
            @test r.tokens == ref.tokens
            Vallmo.reset!(m)
            rc = Vallmo.generate_dflash_captured!(m, d, sgen, ids; max_new_tokens = max_new)
            @test rc.tokens == ref.tokens
            m.tap[] = nothing               # detach
        end

        for (name, table, full_acceptance) in (("oracle", oracle, true), ("noise", noise, false))
            @testset "$name draft, eager" begin
                Vallmo.reset!(m)
                r = Vallmo.generate_spec!(m, sgen, ids; draft! = table_draft(table, sgen),
                                          max_new_tokens = max_new)
                @test r.tokens == ref.tokens
                T == 1 && continue
                if full_acceptance
                    @test r.timing.rounds == cld(max_new - 1, T)
                else
                    @test r.timing.rounds > (max_new - 1) ÷ 2
                end
            end
            @testset "$name draft, captured" begin
                Vallmo.reset!(m)
                r = Vallmo.generate_spec_captured!(m, sgen, ids;
                        draft! = table_draft(table, sgen), max_new_tokens = max_new)
                @test r.tokens == ref.tokens
            end
        end
    end
end

@testset "engine on a quantized tiny model" begin
    B, max_new, T = 2, 40, 8
    qcj, qst = tiny_quantized_checkpoint()
    mq = Vallmo.qwen35(qcj, qst; Ctx = 256, B)
    prompts = (Int32[5, 17, 3, 99, 42, 7, 8, 1], Int32[200, 201, 202, 9, 10, 11, 12, 13])
    ids = CuMatrix{Int32}(reduce(hcat, prompts))

    # the quantized model is a different target — its own AR is the oracle
    gen = Vallmo.Generation(B, max_new)
    Vallmo.reset!(mq)
    ref = Vallmo.generate!(mq, gen, ids; max_new_tokens = max_new)
    @test length(unique(ref.tokens[:, 1])) > 10

    Vallmo.reset!(mq)
    cap = Vallmo.generate_captured!(mq, gen, ids; max_new_tokens = max_new)
    @test cap.tokens == ref.tokens

    sgen = Vallmo.Generation(B, max_new; T)
    dcj, dst = tiny_dflash2_checkpoint()
    dq = Vallmo.dflash(dcj, dst, mq, sgen)
    Vallmo.reset!(mq)
    r = Vallmo.generate_dflash!(mq, dq, sgen, ids; max_new_tokens = max_new)
    @test r.tokens == ref.tokens
    Vallmo.reset!(mq)
    rc = Vallmo.generate_dflash_captured!(mq, dq, sgen, ids; max_new_tokens = max_new)
    @test rc.tokens == ref.tokens
    mq.tap[] = nothing
end

# The draft's sliding window is a k_starts lower bound in mha_fwd — the one
# engine feature the AR-oracle tests cannot see (draft quality never affects
# output). So it gets a direct kernel test against naive attention.
@testset "attention sliding-window lower bound" begin
    Dk = Dv = 32; L = 8; Lk = 200; H = 4; Hk = 2; B = 2
    rng = MersenneTwister(3)
    Qh = BFloat16.(randn(rng, Float32, Dk, L, H, B) .* 0.3f0)
    Kh = BFloat16.(randn(rng, Float32, Dk, Lk, Hk, B) .* 0.3f0)
    Vh = BFloat16.(randn(rng, Float32, Dk, Lk, Hk, B) .* 0.3f0)
    klen = Int32[150, 199]
    kstart = Int32[0, 130]                  # b=1 unwindowed, b=2 deep window
    Q, K, V = CuArray(Qh), CuArray(Kh), CuArray(Vh)
    for causal in (false, true)
        O = CUDACore.zeros(BFloat16, Dv, L, H, B)
        Vallmo.attention!((; O), Q, K, V; causal,
            k_lengths = CuVector(klen), k_starts = CuVector(kstart))
        Oh = Float32.(Array(O))
        for b in 1:B, h in 1:H, qi in 1:L
            hk = cld(h, H ÷ Hk)
            off = klen[b] - L
            vis = [j for j in 1:klen[b] if j > kstart[b] && (!causal || j <= off + qi)]
            s = [sum(Float32.(Qh[:, qi, h, b]) .* Float32.(Kh[:, j, hk, b])) /
                 sqrt(Float32(Dk)) for j in vis]
            p = exp.(s .- maximum(s)); p ./= sum(p)
            o = sum(p[t] .* Float32.(Vh[:, vis[t], hk, b]) for t in eachindex(vis))
            @test isapprox(Oh[:, qi, h, b], o; atol = 5e-2)
        end
    end
end
