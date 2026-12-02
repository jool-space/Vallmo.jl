# bench/decode.jl — Vallmo's scoreboard: one model through one backend, the
# same script for every backend, through the engine's interface alone.
#
#     julia --project=ENV bench/decode.jl BACKEND CHECKPOINT [options]
#
#   BACKEND        tempest   TempestBackend(CuArray): Tempest, CUDACore, cuTile,
#                            cuBLAS and cuDNN loaded
#                  reactant  ReactantBackend(): Reactant loaded
#                  eager     Eager(CuArray): CUDA.jl loaded, whose OMEinsum
#                            extension Einops' products need on the GPU
#   CHECKPOINT     a Qwen3.5 or Inkling-2 checkpoint directory or .gguf
#   --ctx N        the caches' positions (512)
#   --steps N      decode steps timed after a warm-up step (62)
#   --chunks LIST  prefill chunk sizes, comma-separated (model's prefill_chunks)
#   --batches LIST decode batch sizes, comma-separated (1,4,16)
#   --reference D  a directory holding prompts.jls (name => 1-based ids) and
#                  vallmo.jls (name => (; stepped)), the recorded tokens of
#                  the prompts, to hold B = 1 to; without it the prompts are
#                  drawn at random
#   --tsv FILE     where rows are appended (bench/decode.tsv)
#
# ENV is an environment with Vallmo and the backend's packages. Reported, and
# appended to the TSV a row each with the date, the backend and its version,
# Vallmo's commit and the device:
#   - each program's first call, compile and run, at the call shapes (1, 1),
#     (16, 1), (64, 1), (1, 4), (1, 16), the first in the process marked;
#   - B = 1 tokens of each prompt against the reference, 64 greedy;
#   - a chunk of 64 at fills 0 to 256;
#   - a decode step at B = 1, 4 and 16, the mean and the median over the
#     timed steps, each step's tokens read back (which waits for the step) and
#     the states synchronised after the last;
#   - the device memory the process holds, as the driver reports it.

using Dates, Printf, Random, Serialization, Statistics

args = copy(ARGS)
length(args) >= 2 || error("usage: bench/decode.jl BACKEND CHECKPOINT [--ctx N] [--steps N] [--reference DIR] [--tsv FILE]")
const NAME, CKPT = popfirst!(args), popfirst!(args)
option(key, default) = (i = findfirst(==(key), args); i === nothing ? default : args[i+1])
const CTX = parse(Int, option("--ctx", "512"))
const STEPS = parse(Int, option("--steps", "62"))
const CHUNKS_ARG = option("--chunks", nothing)
const CHUNKS_OPT = CHUNKS_ARG === nothing ? nothing : Tuple(parse.(Int, split(CHUNKS_ARG, ',')))
const BATCHES = parse.(Int, split(option("--batches", "1,4,16"), ','))
const DEVICES_ARG = option("--devices", nothing)
const DEVICES_OPT = DEVICES_ARG === nothing ? nothing : Tuple(parse.(Int, split(DEVICES_ARG, ',')))
const REFERENCE = option("--reference", nothing)
const TSV = option("--tsv", joinpath(@__DIR__, "decode.tsv"))
const NEW = 64

using Vallmo
const PACKAGES = get(Dict("tempest" => [:Tempest, :CUDACore, :cuTile, :cuBLAS, :cuDNN], "reactant" => [:Reactant], "eager" => [:CUDA]),
    NAME) do
    error("backend is tempest, reactant or eager, not $NAME")
end
foreach(p -> @eval(using $p), PACKAGES)
backend() = NAME == "tempest" ? Vallmo.TempestBackend(CUDACore.CuArray; devices = DEVICES_OPT) :
    NAME == "reactant" ? Vallmo.ReactantBackend() : Vallmo.Eager(CUDA.CuArray)
const VERSION_OF = getglobal(Main, first(PACKAGES))

say(x...) = (println(x...); flush(stdout))
shell(cmd) = try readchomp(pipeline(cmd; stderr = devnull)) catch; "" end
# A package's version, and its commit where it is a checkout.
function version(mod)
    v = string(pkgversion(mod))
    dir = pkgdir(mod)
    commit = shell(`git -C $dir rev-parse --short HEAD`)
    isempty(commit) ? v : string(v, "@", commit, isempty(shell(`git -C $dir status --porcelain --untracked-files=no`)) ? "" : "+")
end
function held()
    GC.gc(true)
    mib = shell(`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`)
    total = 0
    found = false
    for l in split(mib, '\n')
        p = split(l, ", ")
        if length(p) == 2 && parse(Int, p[1]) == getpid()
            total += parse(Int, p[2])
            found = true
        end
    end
    found ? total : -1
end
const ROW = (; date = string(now()), backend = NAME, version = version(VERSION_OF), vallmo = version(Vallmo),
    device = first(split(shell(`nvidia-smi --query-gpu=name --format=csv,noheader`), '\n')))
function record(what, shape, value, unit)
    new = !isfile(TSV)
    open(TSV, "a") do io
        new && println(io, join(("date", "backend", "version", "vallmo", "device", "what", "shape", "value", "unit"), '\t'))
        println(io, join((ROW..., what, shape, value, unit), '\t'))
    end
end
say("backend ", NAME, " ", ROW.version, "; Vallmo ", ROW.vallmo, "; ", ROW.device, "; Ctx ", CTX)

t = @elapsed m = Vallmo.load(CKPT; Ctx = CTX, backend = backend(), chunks = CHUNKS_OPT)
say(@sprintf("load: %.1f s; device memory held %d MiB", t, held()))

const CHUNK_SIZES = sort(collect(m.chunks))
const SHAPES = vcat([(T, 1) for T in CHUNK_SIZES], [(1, B) for B in BATCHES if B != 1])
const PREFILL_CHUNKS = filter(>(1), CHUNK_SIZES)

vocab = size(Vallmo.embedding(m.weights, m.config), 2)
prompts = if REFERENCE === nothing
    rng = MersenneTwister(0)
    ["random-$n" => Int32.(rand(rng, 1:vocab, n)) for n in (7, 59, min(367, CTX - 1))]
else
    deserialize(joinpath(REFERENCE, "prompts.jls"))
end
ids(n) = Vallmo.on_device(m, n)

# ── each program's first call ───────────────────────────────────────────────
for (i, (T, B)) in enumerate(SHAPES)
    s = Vallmo.states(m, B)
    local t_first = @elapsed Array(Vallmo.forward!(m, s, ids(ones(Int32, T, B)), ids(repeat(Int32.(1:T), 1, B))))
    say(@sprintf("program (%d, %d): first call %.1f s%s", T, B, t_first, i == 1 ? ", the first in the process" : ""))
    record(i == 1 ? "first call, first in process" : "first call", "($T, $B)", round(t_first; digits = 2), "s")
end
record("device memory with programs", "", held(), "MiB")

# ── B = 1 tokens against the reference ──────────────────────────────────────
if REFERENCE !== nothing
    old = deserialize(joinpath(REFERENCE, "vallmo.jls"))
    for (name, p) in prompts
        got = only(Vallmo.generate(m, [p]; max_new = NEW, eos = Int32(0)))
        ref = old[name].stepped[1:NEW]
        k = findfirst(got .!= ref)
        say(name, ": ", k === nothing ? "$NEW/$NEW equal to the reference" : "parts from the reference at token $k")
        record("tokens equal to the reference before parting", name, k === nothing ? NEW : k - 1, "tokens")
    end
end

# ── prefill chunks ──────────────────────────────────────────────────────────
long = last(last(prompts))
for C in PREFILL_CHUNKS
    C <= CTX || continue
    src = length(long) >= C ? long : Int32.(rand(MersenneTwister(1), 1:vocab, C))
    s = Vallmo.states(m, 1)
    n_fills = min(5, length(src) ÷ C)
    chunk = if n_fills == 1
        tokens = ids(reshape(src[1:C], C, 1))
        positions = ids(reshape(Int32.(1:C), C, 1))
        map(1:3) do _
            1e3 * @elapsed Array(Vallmo.forward!(m, s, tokens, positions))
        end
    else
        map(0:n_fills-1) do j
            tokens = ids(reshape(src[C*j+1:C*j+C], C, 1))
            positions = ids(reshape(Int32.(C*j+1:C*j+C), C, 1))
            1e3 * @elapsed Array(Vallmo.forward!(m, s, tokens, positions))
        end
    end
    steady = n_fills == 1 ? median(chunk) : median(chunk[2:end])
    label = n_fills == 1 ? "fill 0 (×3)" : "fills 0, $C, …"
    say(@sprintf("chunk of %d at %s: %s ms (%.1f tok/s)", C, label, join(round.(chunk; digits = 1), ", "), 1e3 * C / steady))
    foreach(((j, tc),) -> record("chunk of $C", n_fills == 1 ? "fill 0 #$j" : "fill $(C*(j-1))", round(tc; digits = 2), "ms"), enumerate(chunk))
end

# ── decode ──────────────────────────────────────────────────────────────────
for B in BATCHES
    ps = [last(prompts[mod1(b, 3)]) for b in 1:B]
    batch, next = Vallmo.prefill(m, ps)
    fed = length.(ps)
    tokens, positions = ids(zeros(Int32, 1, B)), ids(zeros(Int32, 1, B))
    function step!()
        fed .+= 1
        Vallmo.with_device_of(m.backend, tokens) do
            copyto!(tokens, reshape(next, 1, B))
            copyto!(positions, reshape(Int32.(fed), 1, B))
        end
        raw = Vallmo.forward!(m, batch, tokens, positions)
        next = Vallmo.with_device_of(m.backend, raw) do
            Array(raw)
        end
    end
    step!()                                   # the warm-up
    Vallmo.synchronize(m.backend, batch)
    each = Float64[]
    total = @elapsed begin
        for _ in 1:STEPS
            push!(each, @elapsed step!())
        end
        Vallmo.synchronize(m.backend, batch)
    end
    mean_ms, median_ms = 1e3 * total / STEPS, 1e3 * median(each)
    say(@sprintf("decode B = %2d: %.2f ms a step (median %.2f) over %d steps, %.1f tokens/s in all", B, mean_ms, median_ms, STEPS, B / (total / STEPS)))
    record("decode step, mean", "B = $B", round(mean_ms; digits = 2), "ms")
    record("decode step, median", "B = $B", round(median_ms; digits = 2), "ms")
end
say("device memory held at the end: ", held(), " MiB")
record("device memory at the end", "", held(), "MiB")
