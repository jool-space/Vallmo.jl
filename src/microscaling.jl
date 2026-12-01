# microscaling.jl — block-scaled tensors as NVIDIA's modelopt stores them in a
# checkpoint, and their dense values. A block-scaled tensor `X` is stored as
# `X` beside `X_scale` (and, for NVFP4, `X_amax` and
# `X_outer_scale_denominator`); each block of consecutive elements along the
# first axis (a linear's input) shares one scale.
#
#   NVFP4   two E2M1 codes a byte, the even element in the low nibble; an
#           E4M3 scale a block of 16; and a factor amax / denominator for each
#           index of the last axis (an expert)
#   MXFP8   E4M3 values; an E8M0 power of two a block of 32
#
# `dense(q)` is the values, computed where q's arrays are: the engine places a
# block-scaled leaf's stored arrays and makes it dense there, so the dense
# copy is the only one held.

using Microfloats: Float4_E2M1FN, Float8_E8M0FNU

abstract type BlockScaled{T} end

struct NVFP4{T, C, S, F} <: BlockScaled{T}
    codes::C
    scales::S
    factor::F
end
NVFP4{T}(codes::C, scales::S, factor::F) where {T, C, S, F} = NVFP4{T, C, S, F}(codes, scales, factor)

struct MXFP8{T, V, S} <: BlockScaled{T}
    values::V
    scales::S
end
MXFP8{T}(values::V, scales::S) where {T, V, S} = MXFP8{T, V, S}(values, scales)

# The same tensor, each stored array put through f (placed on a device).
mapstored(f, q::NVFP4{T}) where {T} = NVFP4{T}(f(q.codes), f(q.scales), f(q.factor))
mapstored(f, q::MXFP8{T}) where {T} = MXFP8{T}(f(q.values), f(q.scales))

# The values in T, rounded once from Float32 as transformers rounds them.
function dense(q::NVFP4{T}) where {T}
    codes = stack((q.codes .& 0x0f, q.codes .>> 4); dims = 1)
    rows = size(q.codes)[2:end]
    blocks = reshape(codes, 16, size(q.scales, 1), rows...)
    scales = reshape(q.scales, 1, size(q.scales)...)
    factor = reshape(q.factor, ntuple(_ -> 1, ndims(blocks) - 1)..., :)
    values = T.(Float32.(reinterpret.(Float4_E2M1FN, blocks)) .* Float32.(scales) .* factor)
    reshape(values, 2size(q.codes, 1), rows...)
end

function dense(q::MXFP8{T}) where {T}
    blocks = reshape(q.values, 32, size(q.scales)...)
    scales = reshape(reinterpret.(Float8_E8M0FNU, q.scales), 1, size(q.scales)...)
    reshape(T.(Float32.(blocks) .* Float32.(scales)), size(q.values))
end

# Tensor `name` of a checkpoint's tree node, as stored: block-scaled where
# its scales sit beside it, its dense values to be in T.
function stored(node, name::Symbol, T)
    has(suffix) = Symbol(name, suffix) in propertynames(node)
    part(suffix) = getproperty(node, Symbol(name, suffix))
    if has(:_amax)
        NVFP4{T}(part(""), part(:_scale), part(:_amax) ./ only(part(:_outer_scale_denominator)))
    elseif has(:_scale)
        MXFP8{T}(part(""), part(:_scale))
    else
        part("")
    end
end
