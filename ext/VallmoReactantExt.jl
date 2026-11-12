# Vallmo's Reactant backend: the weights as Reactant's arrays, `forward!`
# compiled by `@compile` for each call shape.
module VallmoReactantExt

using Vallmo: Vallmo, ReactantBackend
using Reactant: Reactant, @compile

Vallmo.place(::ReactantBackend, x) = Reactant.to_rarray(x)
Vallmo.program(::ReactantBackend, f, args...) = @compile f(args...)

end
