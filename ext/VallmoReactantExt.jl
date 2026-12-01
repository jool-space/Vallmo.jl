# Vallmo's Reactant backend: the weights as Reactant's arrays, `forward!`
# compiled by `@compile` for each call shape.
module VallmoReactantExt

using Vallmo: Vallmo, ReactantBackend
using Reactant: Reactant, @compile

Vallmo.place(::ReactantBackend, x) = Reactant.to_rarray(x)
Vallmo.program(::ReactantBackend, f, args...) = @compile f(args...)
# A result read back waits for its own buffer only: the states are waited on apart.
Vallmo.synchronize(::ReactantBackend, x) = foreach(Reactant.synchronize, Vallmo.arrays(x))

# Reactant's `findmax(x; dims = 1)` returns 1-based linear indices rather than
# `CartesianIndex`es, and scalar `Float32(::TracedRNumber{BFloat16})` inside a
# broadcast goes through `TypeCast`.
Vallmo.row_index(at::Reactant.TracedRArray, n) = mod1.(at, n)
Vallmo.wide(x::Reactant.TracedRNumber{T}) where {T} =
    promote_type(T, Float32) === T ? x : Reactant.TracedUtils.TypeCast{promote_type(T, Float32)}()(x)

end
