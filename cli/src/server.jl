# server.jl — `/v1/chat/completions` over Vallmo's engine; what `vallmo
# serve` runs. HTTP and the Bop tokenizer over `Vallmo.prefill!` and
# `Vallmo.decode!`, nothing else: the model is compiled by whichever backend
# the engine is given.
#
# One model, one worker, one queue: requests serialize through a
# `Channel{Job}` into the worker task that owns the model, so the HTTP layer
# never touches the device. Decoding is greedy; sampling parameters are
# accepted and ignored. The tokenizer (Bop) is pure Julia and safe to share
# across handler threads.

import Vallmo
import HTTP
import JSON
import Bop

# ── the worker ───────────────────────────────────────────────────────────────

struct Job
    ids     :: Vector{Int32}   # 1-based
    snap_at :: Int             # reusable prefix length (<= length(ids))
    max_new :: Int
    out     :: Channel{Any}    # (:delta, str)… then (:done, meta) | (:error, msg)
end

copy_states!(model, to, from) = Vallmo.copy_states!(model, to, from)
empty_states!(model, s) = Vallmo.zero_states!(model, s)

# Streaming decodes the whole accumulated sequence each token and emits the
# byte-suffix beyond what was already sent — append-only for byte-level BPE,
# except a trailing incomplete codepoint (a token split mid-UTF-8), which is
# withheld until its partner token lands.
# The reply is read into its family's channels (`Vallmo.reply_channels`):
# a marker token switches the channel, and each channel streams its own text.
function serve_worker(model, tok, jobs; pool = nothing)
    eos = model.config.eos
    channels = Vallmo.reply_channels(model.config)
    marker = Dict(Int32(only(Bop.encode(tok, text).ids) + 1) => channel for (text, channel) in channels.markers)

    # Dense mode keeps two full-context state slots (`states` and `snap`);
    # paged mode shares one `KVPool` with content-addressed full-page prefix
    # caching across turns and conversations, plus lightweight `last_seq` and
    # `snap_seq` handles (sharing full KV pages via refcounts).
    dense = pool === nothing
    states = dense ? Vallmo.states(model, 1) : nothing
    snap = dense ? Vallmo.states(model, 1) : nothing
    cached_full = Int32[]
    cached_prompt = Int32[]
    last_seq = nothing
    snap_seq = nothing

    try
    for job in jobs
        batch = nothing
        try
            ids = job.ids
            if dense
                Tf, Tp = length(cached_full), length(cached_prompt)
                Tc = if 0 < Tf < length(ids) && Base.view(ids, 1:Tf) == cached_full   # Base.: Tachikoma claims `view`
                    Tf
                elseif 0 < Tp < length(ids) && Base.view(ids, 1:Tp) == cached_prompt
                    copy_states!(model, states, snap)
                    Tp
                else
                    empty_states!(model, states)
                    0
                end
                cached_full = Int32[]   # `states` is about to advance
                t0 = time()
                if job.snap_at < length(ids)
                    if Tc < job.snap_at
                        Vallmo.prefill!(model, states, ids[Tc+1:job.snap_at]; from = Tc)
                        cached_prompt = Int32[]
                        copy_states!(model, snap, states)
                        cached_prompt = ids[1:job.snap_at]
                        next = Vallmo.prefill!(model, states, ids[job.snap_at+1:end]; from = job.snap_at)
                    else
                        next = Vallmo.prefill!(model, states, ids[Tc+1:end]; from = Tc)
                    end
                else
                    next = Vallmo.prefill!(model, states, ids[Tc+1:end]; from = Tc)
                    cached_prompt = Int32[]
                    copy_states!(model, snap, states)
                    cached_prompt = ids
                end
                prefill_s = time() - t0
            else
                Tf = (last_seq !== nothing && 0 < last_seq.len < length(ids) && Base.view(ids, 1:last_seq.len) == last_seq.tokens) ? last_seq.len : 0
                Tp = (snap_seq !== nothing && 0 < snap_seq.len < length(ids) && Base.view(ids, 1:snap_seq.len) == snap_seq.tokens) ? snap_seq.len : 0
                Tb = Vallmo.peek_prefix_length(pool, ids)
                if Tf > 0 && Tf >= Tp && Tf >= Tb
                    batch = Vallmo.PagedBatch(model, [last_seq])
                    last_seq = nothing
                    Tc = Tf
                else
                    last_seq === nothing || (Vallmo.release!(last_seq); last_seq = nothing)
                    if Tp > 0 && Tp >= Tb
                        batch = Vallmo.PagedBatch(model, [Vallmo.fork_sequence(model, snap_seq)])
                        Tc = Tp
                    else
                        batch = Vallmo.PagedBatch(model, pool, 1)
                        Tc = Vallmo.match_prefix!(model, batch.seqs[1], ids)
                    end
                end
                t0 = time()
                if job.snap_at < length(ids)
                    if Tc < job.snap_at
                        Vallmo.prefill!(model, batch, ids[Tc+1:job.snap_at]; from = Tc, prefix_cache = false)
                        snap_seq === nothing || (Vallmo.release!(snap_seq); snap_seq = nothing)
                        snap_seq = Vallmo.fork_sequence(model, batch.seqs[1])
                        next = Vallmo.prefill!(model, batch, ids[job.snap_at+1:end]; from = job.snap_at, prefix_cache = false)
                    else
                        next = Vallmo.prefill!(model, batch, ids[Tc+1:end]; from = Tc, prefix_cache = false)
                    end
                else
                    next = Vallmo.prefill!(model, batch, ids[Tc+1:end]; from = Tc, prefix_cache = false)
                    snap_seq === nothing || (Vallmo.release!(snap_seq); snap_seq = nothing)
                    snap_seq = Vallmo.fork_sequence(model, batch.seqs[1])
                end
                prefill_s = time() - t0
            end
            Tc > 0 && @info "prefix cache: reused $Tc tokens, prefilled $(length(ids) - Tc)"

            said = Dict(:reasoning => Int32[], :content => Int32[])
            sent = Dict(:reasoning => "", :content => "")
            channel, made, hit_eos = channels.start, 0, false
            gen = Int32[]
            emit! = function (channel)
                full = Bop.decode(tok, said[channel] .- 1)
                # Byte-level BPE token boundaries can split a codepoint:
                # Bop.decode then passes the raw incomplete bytes through,
                # so trim by validity, not by char.
                safe = full
                while !isempty(safe)
                    c = safe[lastindex(safe)]
                    (c == '�' || !isvalid(c)) || break
                    safe = safe[1:prevind(safe, lastindex(safe))]
                end
                if startswith(safe, sent[channel]) && ncodeunits(safe) > ncodeunits(sent[channel])
                    put!(job.out, (:delta, channel => safe[ncodeunits(sent[channel])+1:end]))
                    sent[channel] = safe
                end
            end
            t1 = time()
            target_states = dense ? states : batch
            Vallmo.decode!(model, target_states, [next], [length(ids)]; max_new = job.max_new, eos) do _, t
                push!(gen, t)
                t == eos && (hit_eos = true; return)
                made += 1
                if haskey(marker, t)
                    channel = marker[t]
                elseif channel !== :none
                    push!(said[channel], t)
                    emit!(channel)
                end
            end
            decode_s = time() - t1
            if dense
                cached_full = isempty(gen) ? ids : vcat(ids, Base.view(gen, 1:length(gen)-1))
            else
                Vallmo.checkpoint_prefix!(model, batch.seqs[1])
                last_seq = batch.seqs[1]
                batch = nothing
            end
            foreach(emit!, keys(said))                # flush a withheld tail
            put!(job.out, (:done, (;
                finish = hit_eos ? "stop" : "length",
                completion_tokens = made,
                reused = Tc,
                timing = (; prefill_s, tok_s = made / decode_s))))
        catch err
            if err isa InvalidStateException      # handler closed `out`: client gone
                @info "generation aborted (client disconnected)"
            else
                @error "generation failed" exception = (err, catch_backtrace())
                try
                    put!(job.out, (:error, sprint(showerror, err)))
                catch
                end
            end
            cached_full = Int32[]                 # `states` may be half written; `snap` stays valid
            batch === nothing || (Vallmo.release!(batch); batch = nothing)
        finally
            close(job.out)
        end
    end
    finally
        last_seq === nothing || Vallmo.release!(last_seq)
        snap_seq === nothing || Vallmo.release!(snap_seq)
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

# A piece of a reply as a streamed delta: the answer's `content` or the
# reasoning's `reasoning_content`.
delta((channel, text)) = channel === :reasoning ? (; reasoning_content = text) : (; content = text)

# The worker's account of a request, which both responses carry as `vallmo`:
# the prompt's tokens, how many the prefix cache held, and the timings.
account(T, done) = (; prompt_tokens = T, done.reused, done.timing.prefill_s, done.timing.tok_s)

function handle_chat(http, st)
    body = JSON.parse(String(read(http)))
    # The model's family renders the chat as its template does; the request's
    # other fields are the template's variables (`enable_thinking` for
    # Qwen3.5, `reasoning_effort` for Inkling 2), each family reading its own.
    prompt = Vallmo.chat_prompt(st.config, body["messages"];
                                (Symbol(k) => v for (k, v) in body if k != "messages")...)
    ids = Int32.(Bop.encode(st.tok, prompt).ids .+ 1)     # 0-based → 1-based
    T = length(ids)
    cache_prefix = Vallmo.prompt_cache_prefix(st.config, prompt)
    snap_at = if length(cache_prefix) < length(prompt)
        pids = Int32.(Bop.encode(st.tok, cache_prefix).ids .+ 1)
        length(pids) < T && Base.view(ids, 1:length(pids)) == pids ? length(pids) : T
    else
        T
    end
    room = st.ctx - T - 1
    room >= 1 || return respond_json(http, 400,
        (; error = (; message = "prompt is $T tokens; context is $(st.ctx)")))
    req_max = get(body, "max_tokens", nothing)
    max_new = clamp(isnothing(req_max) ? st.max_new : Int(req_max),
                    1, min(st.max_new, room))

    out = Channel{Any}(64)
    put!(st.jobs, Job(ids, snap_at, max_new, out))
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
        finish, vallmo = "stop", (;)
        for (kind, payload) in out
            kind === :delta && sse(chunk(delta(payload), nothing))
            kind === :done && ((finish, vallmo) = (payload.finish, account(T, payload)))
            kind === :error && sse((; error = (; message = payload)))
        end
        sse(merge(chunk((;), finish), (; vallmo)))
        write(http, "data: [DONE]\n\n")
    else
        parts = Dict(:reasoning => String[], :content => String[])
        finish, completion_tokens = "stop", 0
        vallmo = (;)
        for (kind, payload) in out
            kind === :delta && push!(parts[first(payload)], last(payload))
            kind === :done && begin
                finish, completion_tokens = payload.finish, payload.completion_tokens
                vallmo = account(T, payload)
            end
            kind === :error && return respond_json(http, 500,
                (; error = (; message = payload)))
        end
        respond_json(http, 200, (;
            id, object = "chat.completion", created, model = st.model_id,
            choices = [(; index = 0, finish_reason = finish,
                message = (; role = "assistant", content = join(parts[:content]),
                    (isempty(parts[:reasoning]) ? (;) : (; reasoning_content = join(parts[:reasoning])))...))],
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

# ── backends ─────────────────────────────────────────────────────────────────

# What each `--backend` loads, and the backend made once they are loaded.
# Their packages are imported only by `serve`, so the chat client never loads
# a device stack.
const BACKENDS = Dict(
    "tempest"  => ([:Tempest, :CUDACore, :cuTile, :cuBLAS, :cuDNN],
                   (M, devices) -> Vallmo.TempestBackend(M.CUDACore.CuArray; devices)),
    "reactant" => ([:Reactant], (M, _) -> Vallmo.ReactantBackend()),
    "eager"    => ([:CUDA], (M, _) -> Vallmo.Eager(M.CUDA.CuArray)),
    "cpu"      => (Symbol[], (M, _) -> Vallmo.Eager()))

function load_backend(name; devices = nothing)
    haskey(BACKENDS, name) || error("--backend is one of $(join(sort(collect(keys(BACKENDS))), ", ")), not $name")
    devices !== nothing && name != "tempest" && error("--devices is only supported with --backend tempest")
    packages, make = BACKENDS[name]
    for p in packages
        try
            @eval import $p
        catch err
            error("--backend $name needs $p in the environment vallmo runs in ($(Base.active_project())): $(sprint(showerror, err))")
        end
    end
    Base.invokelatest(make, @__MODULE__, devices)
end

# ── main ─────────────────────────────────────────────────────────────────────

function parse_args(args)
    cfg = Dict("--model" => joinpath(homedir(), "models", "Qwen", "Qwen3.5-4B"),
               "--host" => "127.0.0.1", "--port" => "8080",
               "--ctx" => "4096", "--max-new" => "2048",
               "--tokenizer" => "", "--backend" => "tempest",
               "--devices" => "",
               "--page-size" => "32", "--kv-pages" => "",
               "--kv-snapshots" => "", "--snapshot-stride" => "")
    paged = false
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--paged"
            paged = true
            i += 1
        elseif haskey(cfg, flag)
            i + 1 <= length(args) || error("$flag needs a value")
            cfg[flag] = args[i+1]
            i += 2
        else
            error("unknown flag $flag; knows --paged, $(join(sort(collect(keys(cfg))), ", "))")
        end
    end
    devices = isempty(cfg["--devices"]) ? nothing : Tuple(parse.(Int, split(cfg["--devices"], ',')))
    kv_pages = isempty(cfg["--kv-pages"]) ? nothing : parse(Int, cfg["--kv-pages"])
    kv_snapshots = isempty(cfg["--kv-snapshots"]) ? nothing : parse(Int, cfg["--kv-snapshots"])
    snapshot_stride = isempty(cfg["--snapshot-stride"]) ? nothing : parse(Int, cfg["--snapshot-stride"])
    return (; model_path = abspath(expanduser(cfg["--model"])), host = cfg["--host"],
        port = parse(Int, cfg["--port"]), ctx = parse(Int, cfg["--ctx"]),
        max_new = parse(Int, cfg["--max-new"]), backend = cfg["--backend"],
        devices, paged, page_size = parse(Int, cfg["--page-size"]), kv_pages,
        kv_snapshots, snapshot_stride,
        tokenizer = isempty(cfg["--tokenizer"]) ? nothing :
                    abspath(expanduser(cfg["--tokenizer"])))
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
`--backend`, `--host`, `--port`, `--ctx`, `--max-new`, `--paged`,
`--page-size`, `--kv-pages`, `--kv-snapshots`, `--snapshot-stride`.
"""
function serve(args::AbstractVector{<:AbstractString})
    cfg = parse_args(args)
    @info "loading backend…" cfg.backend cfg.devices
    backend = load_backend(cfg.backend; devices = cfg.devices)
    @info "loading tokenizer…"
    tok = load_tokenizer(cfg.model_path, cfg.tokenizer)
    @info "loading model…" cfg.model_path cfg.ctx cfg.paged
    t = @elapsed model = Base.invokelatest(Vallmo.load, cfg.model_path; Ctx = cfg.ctx, backend)
    @info "model loaded" seconds = round(t; digits = 1)

    pool = if cfg.paged
        num_pages = something(cfg.kv_pages, max(4, 4 * cld(cfg.ctx, cfg.page_size)))
        p = Base.invokelatest(() -> Vallmo.KVPool(model; page_size = cfg.page_size, num_pages,
                                                  max_snapshots = cfg.kv_snapshots,
                                                  snapshot_stride = cfg.snapshot_stride))
        if p.hybrid
            @info "allocated paged KV pool" page_size = p.page_size num_pages = p.capacity max_snapshots = p.max_snapshots snapshot_stride = p.snapshot_stride
        else
            @info "allocated paged KV pool" page_size = p.page_size num_pages = p.capacity
        end
        p
    else
        nothing
    end

    # Warm before listening: each call shape the engine makes is a program
    # its backend prepares the first time it is called, so each chunk size in
    # `model.chunks` plus `(1, 1)` decode prepares here, not on the first
    # request (keeping every warmup call within `cfg.ctx`).
    @info "preparing the programs (prefill chunks of $(join(model.chunks, ", ")), decode)…"
    t = @elapsed Base.invokelatest() do
        s = pool === nothing ? Vallmo.states(model, 1) : Vallmo.PagedBatch(model, pool, 1)
        reset_s!() = pool === nothing ? Vallmo.zero_states!(model, s) : Vallmo.reset!(model, s)
        warm_prefill!(toks; chunks) = pool === nothing ?
            Vallmo.prefill!(model, s, toks; chunks) :
            Vallmo.prefill!(model, s, toks; chunks, prefix_cache = false)
        big = filter(>(1), collect(model.chunks))
        for c in big
            reset_s!()
            warm_prefill!(fill(Int32(5), c); chunks = (c, 1))
        end
        reset_s!()
        next = warm_prefill!(Int32[5]; chunks = (1,))
        if cfg.ctx >= 2
            Vallmo.decode!((_, _) -> nothing, model, s, [next], [1]; max_new = 2, eos = Int32(0))
        end
        Vallmo.synchronize(model.backend, s)
        if Vallmo.pads_prefill(model.backend) && !isempty(big)
            T_min = last(big)
            reset_s!()
            Vallmo.synchronize(model.backend, s)
            t_big = @elapsed begin
                warm_prefill!(fill(Int32(5), T_min); chunks = (T_min, 1))
                Vallmo.synchronize(model.backend, s)
            end
            reset_s!()
            Vallmo.synchronize(model.backend, s)
            t_one = @elapsed begin
                warm_prefill!(Int32[5]; chunks = (1,))
                Vallmo.synchronize(model.backend, s)
            end
            model.pad_cutoff[] = clamp(floor(Int, t_big / max(t_one, 1e-6)), 1, T_min - 1)
        end
        if pool !== nothing
            Vallmo.release!(s)
            Vallmo.clear_prefix_cache!(pool)
        end
    end
    @info "programs ready" seconds = round(t; digits = 1) pad_cutoff = model.pad_cutoff[]

    jobs = Channel{Job}(16)
    st = (; tok, jobs, model.config, cfg.ctx, cfg.max_new, counter = Ref(0),
        model_id = replace(basename(cfg.model_path), r"\.gguf$" => ""),
        created = round(Int, time()))
    errormonitor(@async Base.invokelatest(serve_worker, model, tok, jobs; pool))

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
