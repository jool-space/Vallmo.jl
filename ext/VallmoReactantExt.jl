# Vallmo's Reactant backend: the weights as Reactant's arrays, `forward!`
# compiled by `@compile` for each call shape.
module VallmoReactantExt

using Vallmo: Vallmo, ReactantBackend
using Reactant: Reactant, @compile

Vallmo.place(::ReactantBackend, x) = Reactant.to_rarray(x)
Vallmo.program(::ReactantBackend, f, args...) = @compile f(args...)
# A result read back waits for its own buffer only: the states are waited on apart.
Vallmo.synchronize(::ReactantBackend, x) = foreach(Reactant.synchronize, Vallmo.arrays(x))

end
