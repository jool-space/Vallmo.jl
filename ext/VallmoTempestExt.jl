# Vallmo's Tempest backend: `forward!` compiled by Tempest for each call shape.
module VallmoTempestExt

using Vallmo: Vallmo, TempestBackend
using Tempest: compile

Vallmo.program(b::TempestBackend, f, args...) = compile(f, args...; b.options...)

end
