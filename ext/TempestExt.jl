# Vallmo's Tempest backend: `forward!` compiled by Tempest for each call shape.
module TempestExt

using Vallmo: Vallmo, TempestBackend
using Tempest: Tempest, compile

const CUDA_TARGET = Tempest.CUDATarget(:full, true, ())

Vallmo.program(b::TempestBackend, f, args...) = compile(f, args...; b.options...)

Vallmo.logsumexp(x::Tempest.Compiler.TracedArray; dims = :) = Tempest.logsumexp(x; dims)

function Vallmo.with_device(f, ::TempestBackend, dev)
    dev === nothing && return f()
    Tempest.Compiler.on_device(f, CUDA_TARGET, dev)
end

function Vallmo.with_device_of(f, ::TempestBackend, x)
    dev = Tempest.Compiler.device_of(x)
    dev === nothing && return f()
    Tempest.Compiler.on_device(f, Tempest.Compiler.target_for(x), dev)
end

end
