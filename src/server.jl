# server.jl — `/v1/chat/completions` over the captured decode; what
# `vallmo serve` runs. The engine's canonical interface, vLLM-style:
# HTTP + the Bop tokenizer over generate_captured!, nothing else.
#
# One model, one GPU worker, one queue: requests serialize through a
# `Channel{Job}` into the worker task that owns the model, so the HTTP
# layer never touches the GPU. The worker holds a single `CaptureSession` —
# warmup and graph capture are paid on the first request, every later
# request replays the same graph from token 1 (same buffers, same
# addresses). Decoding is greedy (lm_head_argmax!); sampling params are
# accepted and ignored. The tokenizer (Bop) is pure Julia and safe to
# share across handler threads; the GPU stays serialized via the queue.

import CUDACore
import HTTP
import JSON
import Bop

# ── chat template (Qwen3.5) ──────────────────────────────────────────────────

content_text(c::AbstractString) = String(c)
content_text(parts::AbstractVector) =
    join(p["text"] for p in parts if get(p, "type", "text") == "text")

# History never carries thought: the template strips assistant think blocks.
strip_think(s) = replace(s, r"<think>.*?</think>\s*"s => "")

# enable_think=false prefills an empty think block after the assistant
# header — the model sees thinking as already over and answers directly
# (the same trick the official template's enable_thinking=false uses).
#
# `system_extra` is the reasoning-effort instruction Qwen3.8's official
# template injects: prefixed onto a leading system message if the request
# has one, emitted as its own system block otherwise.
function render_chat(messages; enable_think::Bool=true, system_extra=nothing,
                     tail::Bool=true)
    io = IOBuffer()
    injected = system_extra === nothing
    for (i, m) in enumerate(messages)
        role = m["role"]
        text = content_text(m["content"])
        role == "assistant" && (text = strip_think(text))
        if !injected
            if i == 1 && role in ("system", "developer")
                role, text = "system", system_extra * "\n\n" * text
            else
                print(io, "<|im_start|>system\n", system_extra, "<|im_end|>\n")
            end
            injected = true
        end
        print(io, "<|im_start|>", role, "\n", text, "<|im_end|>\n")
    end
    injected || print(io, "<|im_start|>system\n", system_extra, "<|im_end|>\n")
    if tail
        print(io, "<|im_start|>assistant\n")
        enable_think || print(io, "<think>\n\n</think>\n\n")
    end
    return String(take!(io))
end

# The official Qwen3.8 template's reasoning-effort lines ("medium" sets
# no instruction there, so it maps to nothing, like "off").
const REASONING_INSTRUCTIONS = Dict(
    "xhigh" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "low"   => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
)

# --reasoning auto: inject the xhigh default iff the checkpoint's own chat
# template speaks reasoning_effort (Qwen3.8 does, Qwen3.5 doesn't).
function resolve_reasoning(mode, model_path)
    if mode == "auto"
        tpl = joinpath(isfile(model_path) ? dirname(model_path) : model_path,
                       "chat_template.jinja")
        return isfile(tpl) && occursin("reasoning_effort", read(tpl, String)) ?
            REASONING_INSTRUCTIONS["xhigh"] : nothing
    end
    return get(REASONING_INSTRUCTIONS, mode, nothing)
end

# Stop ids: generation_config.json's eos list (Qwen3.8: [im_end, endoftext])
# when present, else the model's config eos. 1-based.
function resolve_eos(model_path, model)
    gc = joinpath(isfile(model_path) ? dirname(model_path) : model_path,
                  "generation_config.json")
    isfile(gc) || return (model.eos,)
    ids = get(JSON.parsefile(gc), "eos_token_id", nothing)
    ids === nothing && return (model.eos,)
    return Tuple(Int32.(ids isa Vector ? ids : [ids]) .+ Int32(1))
end

# ── the GPU worker ───────────────────────────────────────────────────────────

struct Job
    ids     :: Matrix{Int32}   # (T, 1) host, 1-based; the worker moves it over
    split   :: Int             # tokens of stable history prefix (through the
                               #   last <|im_end|>\n) — the cacheable region;
                               #   0 when no stable prefix could be verified
    max_new :: Int
    out     :: Channel{Any}    # (:delta, str)… then (:done, meta) | (:error, msg)
end

# Streaming decodes the whole accumulated sequence each poll and emits the
# byte-suffix beyond what was already sent — append-only for byte-level BPE,
# except a trailing replacement char (a token split mid-UTF-8), which is
# withheld until its partner token lands.
function serve_worker(model, gencall, eos, tok, jobs)
    # Prefix cache, one conversation slot, keyed on the HISTORY boundary
    # (through the last <|im_end|>\n): the generation tail
    # ("<|im_start|>assistant\n" + optional empty think block) is NOT what
    # the next prompt contains at those positions, so caching the full
    # prompt misses every turn. The history prefix ends against a special
    # token, so its encoding is stable inside any longer prompt. Prefill
    # runs in two stages: extend the snapshot to the new history boundary
    # (max_new = 1 ⇒ prefill only), then prefill the volatile tail and
    # generate. Rollbacks/regenerations hit too — same history prefix.
    cached = Int32[]
    snap = nothing
    for job in jobs
        try
            ids_h = vec(job.ids)
            Tc = length(cached)
            hit = snap !== nothing && 0 < Tc <= job.split &&
                  Base.view(ids_h, 1:Tc) == cached   # Base.: Tachikoma claims `view`
            if hit
                Vallmo.restore!(model, snap)
            else
                if snap !== nothing && !isempty(cached)
                    d = findfirst(i -> ids_h[i] != cached[i], 1:min(Tc, length(ids_h)))
                    d === nothing ||
                        @info "cache miss: prompts diverge at token $d of $Tc" cached_id = cached[d] got_id = ids_h[d]
                end
                Vallmo.reset!(model)
                cached = Int32[]
                Tc = 0
            end
            reused = Tc
            if job.split > Tc                  # stage 1: history → snapshot
                seg = CUDACore.CuMatrix{Int32}(reshape(ids_h[Tc+1:job.split], :, 1))
                gencall(seg; max_new_tokens = 1, prefill_offset = Tc)
                snap = snap === nothing ? Vallmo.snapshot(model) :
                                          Vallmo.snapshot!(snap, model)
                cached = ids_h[1:job.split]
                Tc = job.split
            end
            ids = CUDACore.CuMatrix{Int32}(reshape(ids_h[Tc+1:end], :, 1))
            acc = Int32[]
            hit_eos = false
            sent = ""
            emit! = function ()
                full = Bop.decode(tok, acc .- 1)
                # Byte-level BPE token boundaries can split a codepoint:
                # Bop.decode then passes the raw incomplete bytes through
                # (no '�' substitution), so trim by validity, not by char.
                safe = full
                while !isempty(safe)
                    c = safe[lastindex(safe)]
                    (c == '�' || !isvalid(c)) || break
                    safe = safe[1:prevind(safe, lastindex(safe))]
                end
                if startswith(safe, sent) && ncodeunits(safe) > ncodeunits(sent)
                    put!(job.out, (:delta, safe[ncodeunits(sent)+1:end]))
                    sent = safe
                end
            end
            on_tokens = function (chunk)
                hit_eos && return
                for t in vec(chunk)
                    t in eos && (hit_eos = true; break)
                    push!(acc, t)
                end
                emit!()
            end
            out = gencall(ids; on_tokens, max_new_tokens = job.max_new,
                          prefill_offset = Tc)
            reused > 0 ?
                @info("prefix cache: reused $reused tokens, prefilled $(length(ids_h) - reused)") :
                @info("prefix cache: miss (new conversation), prefilled $(length(ids_h))")
            tpr = get(out.timing, :tokens_per_round, nothing)
            @info string("generated ", length(acc), " tokens @ ",
                round(out.timing.tok_s; digits = 1), " tok/s decode",
                tpr === nothing ? "" : string(" (", round(tpr; digits = 2), " tok/round)"),
                hit_eos ? "" : " [length-capped]")
            emit!()                                    # flush a withheld tail
            put!(job.out, (:done, (;
                finish = hit_eos ? "stop" : "length",
                completion_tokens = length(acc),
                reused,
                timing = out.timing)))
        catch err
            cached = Int32[]        # model state is mid-something — don't reuse
            if err isa InvalidStateException      # handler closed `out`: client gone
                @info "generation aborted (client disconnected)"
            else
                @error "generation failed" exception = (err, catch_backtrace())
                try
                    put!(job.out, (:error, sprint(showerror, err)))
                catch
                end
            end
        finally
            close(job.out)
        end
    end
end

# ── HTTP ─────────────────────────────────────────────────────────────────────

function respond_json(http, status, obj)
    HTTP.setstatus(http, status)
    HTTP.setheader(http, "Content-Type" => "application/json")
    HTTP.startwrite(http)
    write(http, JSON.json(obj))
    return
end

function handle_chat(http, st)
    body = JSON.parse(String(read(http)))
    enable_think = get(body, "enable_thinking", true) === true
    prompt = render_chat(body["messages"]; st.system_extra, enable_think)
    ids = Bop.encode(st.tok, prompt).ids .+ 1            # 0-based → 1-based
    T = length(ids)
    # The cacheable history prefix (everything before the generation tail);
    # verified against the full encoding — the boundary sits on a special
    # token so this always holds, but a mismatch degrades to no caching
    # rather than a wrong restore.
    hist = render_chat(body["messages"]; st.system_extra, enable_think, tail = false)
    ids_hist = Bop.encode(st.tok, hist).ids .+ 1
    split = length(ids_hist)
    (0 < split < T && view(ids, 1:split) == ids_hist) || (split = 0)
    room = st.ctx - T - 1 - st.spec_slack
    room >= 1 || return respond_json(http, 400,
        (; error = (; message = "prompt is $T tokens; context is $(st.ctx)")))
    req_max = get(body, "max_tokens", nothing)
    max_new = clamp(isnothing(req_max) ? st.max_new : Int(req_max),
                    1, min(st.max_new, room))

    out = Channel{Any}(64)
    put!(st.jobs, Job(reshape(Int32.(ids), :, 1), split, max_new, out))
    id = "chatcmpl-" * string(st.counter[] += 1)
    created = round(Int, time())

    # If the client disconnects, the SSE write below throws and this
    # handler dies — closing `out` turns the worker's next put! into an
    # exception (its abort path) instead of a forever-block on a full
    # channel nobody drains.
    try
    if get(body, "stream", false) === true
        HTTP.setstatus(http, 200)
        HTTP.setheader(http, "Content-Type" => "text/event-stream")
        HTTP.setheader(http, "Cache-Control" => "no-cache")
        HTTP.startwrite(http)
        sse(obj) = write(http, "data: ", JSON.json(obj), "\n\n")
        chunk(delta, finish) = (; id, object = "chat.completion.chunk", created,
            model = st.model_id,
            choices = [(; index = 0, delta, finish_reason = finish)])
        sse(chunk((; role = "assistant", content = ""), nothing))
        finish = "stop"
        for (kind, payload) in out
            kind === :delta && sse(chunk((; content = payload), nothing))
            kind === :done && (finish = payload.finish)
            kind === :error && sse((; error = (; message = payload)))
        end
        sse(chunk((;), finish))
        write(http, "data: [DONE]\n\n")
    else
        parts = String[]
        finish, completion_tokens = "stop", 0
        vallmo = (;)
        for (kind, payload) in out
            kind === :delta && push!(parts, payload)
            kind === :done && begin
                finish, completion_tokens = payload.finish, payload.completion_tokens
                vallmo = (; payload.reused, prefill_s = payload.timing.prefill_s,
                    tok_s = payload.timing.tok_s,
                    tokens_per_round = get(payload.timing, :tokens_per_round, nothing))
            end
            kind === :error && return respond_json(http, 500,
                (; error = (; message = payload)))
        end
        respond_json(http, 200, (;
            id, object = "chat.completion", created, model = st.model_id,
            choices = [(; index = 0, finish_reason = finish,
                message = (; role = "assistant", content = join(parts)))],
            usage = (; prompt_tokens = T, completion_tokens,
                total_tokens = T + completion_tokens),
            vallmo))
    end
    finally
        close(out)
    end
    return
end

function handle(http, st)
    req = http.message
    target = String(HTTP.URI(req.target).path)
    if req.method == "POST" && target == "/v1/chat/completions"
        handle_chat(http, st)
    elseif req.method == "GET" && target in ("/v1/models", "/health")
        respond_json(http, 200, target == "/health" ? (; status = "ok") :
            (; object = "list", data = [(; id = st.model_id, object = "model",
                created = st.created, owned_by = "vallmo")]))
    else
        respond_json(http, 404,
            (; error = (; message = "no route: $(req.method) $target")))
    end
end

# ── main ─────────────────────────────────────────────────────────────────────

function parse_args(args)
    cfg = Dict("--model" => joinpath(pkgdir(Vallmo), "models", "Qwen3.5-4B"),
               "--host" => "127.0.0.1", "--port" => "8080",
               "--ctx" => "8192", "--max-new" => "4096",
               "--tokenizer" => "", "--draft" => "", "--spec-t" => "8",
               "--reasoning" => "auto")
    for i in 1:2:length(args)
        haskey(cfg, args[i]) || error("unknown flag $(args[i]); knows $(keys(cfg))")
        cfg[args[i]] = args[i+1]
    end
    return (; model_path = abspath(expanduser(cfg["--model"])), host = cfg["--host"],
        port = parse(Int, cfg["--port"]), ctx = parse(Int, cfg["--ctx"]),
        max_new = parse(Int, cfg["--max-new"]),
        tokenizer = isempty(cfg["--tokenizer"]) ? nothing :
                    abspath(expanduser(cfg["--tokenizer"])),
        draft_path = isempty(cfg["--draft"]) ? nothing :
                     abspath(expanduser(cfg["--draft"])),
        spec_t = parse(Int, cfg["--spec-t"]),
        reasoning = cfg["--reasoning"])
end

# Resolution order: --tokenizer flag, then tokenizer.json in the
# checkpoint directory / beside the .gguf, then the GGUF's own metadata
# (Bop reads tokens/merges/pre-tokenizer straight from the header, so a
# bare .gguf serves self-contained).
function load_tokenizer(model_path, tokenizer)
    tokenizer === nothing || return Bop.from_file(tokenizer)
    path = joinpath(isfile(model_path) ? dirname(model_path) : model_path, "tokenizer.json")
    isfile(path) && return Bop.from_file(path)
    isfile(model_path) && endswith(model_path, ".gguf") && return Bop.from_gguf(model_path)
    error("no tokenizer at $path — pass --tokenizer path/to/tokenizer.json")
end

"""
    serve(args)

Run the server; `args` are the CLI flags: `--model`, `--tokenizer`,
`--host`, `--port`, `--ctx`, `--max-new`, and speculative decoding via
`--draft DFLASH_DIR` (block size `--spec-t`, default 8). `--reasoning`
(auto|xhigh|low|off) controls the Qwen3.8 reasoning-effort system line;
auto injects xhigh iff the checkpoint's chat template knows the knob.
"""
function serve(args::AbstractVector{<:AbstractString})
    cfg = parse_args(args)
    @info "loading tokenizer…"
    tok = load_tokenizer(cfg.model_path, cfg.tokenizer)

    ctx = cfg.ctx
    @info "loading model…" cfg.model_path ctx
    # The draft's seed! appends context for a whole prompt suffix in one
    # eager pass — ~40 KB/token of arena scratch — so the arena scales
    # with ctx (chunked seeding would bound this; until then, size for
    # the worst case: a full-context prompt).
    arena_bytes = max(256 << 20, 64 << 10 * ctx)
    t = @elapsed model = qwen35(cfg.model_path; Ctx = ctx, B = 1, arena_bytes)
    @info "model loaded" seconds = round(t; digits = 1)

    session = CaptureSession()
    eos = resolve_eos(cfg.model_path, model)
    system_extra = resolve_reasoning(cfg.reasoning, cfg.model_path)
    system_extra === nothing || @info "reasoning instruction active" cfg.reasoning
    if cfg.draft_path === nothing
        gen = Generation(1, cfg.max_new)
        spec_slack = 0
        gencall = (ids; kws...) ->
            generate_captured!(model, gen, ids; session, eos, kws...)
    else
        gen = Generation(1, cfg.max_new; T = cfg.spec_t)
        spec_slack = cfg.spec_t                 # the noise block writes T ahead
        @info "loading draft…" cfg.draft_path cfg.spec_t
        draft = dflash(cfg.draft_path, model, gen)
        gencall = (ids; kws...) ->
            generate_dflash_captured!(model, draft, gen, ids; session, eos, kws...)
    end

    # Warm before listening: the first generation ever pays the cuTile
    # prefill-kernel compiles (one per shape/divisibility class), the
    # cuDNN matmul plan compiles, eager warmup decode steps, and graph capture
    # — ~25 s that has nothing to do with any real prompt. Spend it at
    # boot on synthetic prompts covering the shape classes (odd, /2, /4,
    # /8, /16 — full and suffix prefill both), so the first request pays
    # only its own prefill and replays the graph.
    @info "warming up (kernel compiles, plan sieve, graph capture)…"
    wids(T) = CUDACore.CuMatrix{Int32}(fill(Int32(5), T, 1))
    warm_new = cfg.draft_path === nothing ? 4 : 2cfg.spec_t + 2   # past warmup rounds into replay
    t = @elapsed begin
        for T in (17, 18, 20, 24, 32)
            Vallmo.reset!(model)
            gencall(wids(T); max_new_tokens = warm_new)
        end
        snap = Ref{Any}(nothing)
        Vallmo.reset!(model)
        gencall(wids(17); max_new_tokens = warm_new,
            on_prefilled = () -> (snap[] = Vallmo.snapshot(model)))
        for Ts in (19, 20, 22, 26, 31)          # suffix classes, offset 17
            Vallmo.restore!(model, snap[])
            gencall(wids(Ts); max_new_tokens = warm_new, prefill_offset = 17)
        end
        Vallmo.reset!(model)
        CUDACore.synchronize()
    end
    @info "warm" seconds = round(t; digits = 1)

    jobs = Channel{Job}(16)
    st = (; tok, jobs, ctx, cfg.max_new, spec_slack, system_extra,
        counter = Ref(0),
        model_id = replace(basename(cfg.model_path), r"\.gguf$" => ""),
        created = round(Int, time()))
    errormonitor(@async serve_worker(model, gencall, eos, tok, jobs))

    @info "serving" cfg.host cfg.port
    # Ctrl+C: threaded SIGINT delivery is unsafe in 1.12 — the
    # InterruptException can land in a thread that's inside the scheduler
    # (task_done_hook of a finished connection task), where no handler
    # exists: "fatal: error thrown and no exception handler available".
    # So on a TTY we take SIGINT out of the picture: cbreak mode reads
    # the ^C byte ourselves for a quiet, graceful shutdown. Off-TTY (or
    # `kill -INT`), exit_on_sigint(true) exits directly from the signal
    # thread — Julia's standard interrupt printout, but never the crash.
    Base.exit_on_sigint(true)
    server = HTTP.serve!(cfg.host, cfg.port; stream = true) do http
        try
            handle(http, st)
        catch err
            @error "handler failed" exception = (err, catch_backtrace())
            try   # best-effort: headers may already be on the wire
                respond_json(http, 500, (; error = (; message = sprint(showerror, err))))
            catch
            end
        end
    end
    stop = Ref(false)
    old = stdin isa Base.TTY ? _cbreak!() : nothing
    old === nothing || errormonitor(@async try
        while !stop[]
            read(stdin, UInt8) == 0x03 || continue
            stop[] = true
        end
    catch                       # stdin closed — SIGINT fallback still works
    end)
    try
        while isopen(server) && !stop[]
            sleep(0.2)
        end
        stop[] && @info "^C — shutting down"
    catch err
        err isa InterruptException || rethrow()
    finally
        old === nothing || _restore_tty!(old)
        close(server)
    end
end

# ── stdin cbreak mode ───────────────────────────────────────────────
# Clear ISIG|ICANON|ECHO on the local-mode flags only: ^C arrives as a
# readable 0x03 instead of SIGINT, bytes come unbuffered, and — unlike
# full raw mode — OPOST stays on so log lines keep their newlines.

mutable struct Termios      # struct termios, linux
    c_iflag::UInt32; c_oflag::UInt32; c_cflag::UInt32; c_lflag::UInt32
    c_line::UInt8
    c_cc::NTuple{32,UInt8}
    c_ispeed::UInt32; c_ospeed::UInt32
    Termios() = new(0, 0, 0, 0, 0, ntuple(_ -> 0x00, 32), 0, 0)
end

function _cbreak!()
    t = Termios()
    ccall(:tcgetattr, Cint, (Cint, Ref{Termios}), 0, t) == 0 || return nothing
    old = deepcopy(t)
    t.c_lflag &= ~UInt32(0x1 | 0x2 | 0x8)       # ISIG | ICANON | ECHO
    cc = collect(t.c_cc)
    cc[6+1], cc[5+1] = 0x01, 0x00               # VMIN = 1, VTIME = 0
    t.c_cc = Tuple(cc)
    ccall(:tcsetattr, Cint, (Cint, Cint, Ref{Termios}), 0, 0, t) == 0 ||
        return nothing
    return old
end

_restore_tty!(old::Termios) =
    ccall(:tcsetattr, Cint, (Cint, Cint, Ref{Termios}), 0, 0, old)
