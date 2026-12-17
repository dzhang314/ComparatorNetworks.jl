module ComparatorNetworks

using Random: AbstractRNG

############################################################ GATE DATA STRUCTURE


export Gate


struct Gate{T,I}
    op::T
    i::I
    j::I
end


@inline Base.:(==)(g::Gate, h::Gate) =
    (g.op == h.op) & (g.i == h.i) & (g.j == h.j)

@inline Base.isequal(g::Gate, h::Gate) =
    isequal(g.op, h.op) & isequal(g.i, h.i) & isequal(g.j, h.j)

@inline Base.hash(g::Gate, h::UInt) = hash(g.j, hash(g.i, hash(g.op, h)))


############################################## COMPARATOR NETWORK DATA STRUCTURE


export ComparatorNetwork


struct ComparatorNetwork{N,T,I}
    gates::Vector{Gate{T,I}}
end

ComparatorNetwork{N}(gates::AbstractVector{Gate{T,I}}) where {N,T,I} =
    ComparatorNetwork{N,T,I}(gates)


@inline Base.:(==)(
    a::ComparatorNetwork{N},
    b::ComparatorNetwork{N},
) where {N} = (a.gates == b.gates)

@inline Base.isequal(
    a::ComparatorNetwork{N},
    b::ComparatorNetwork{N},
) where {N} = isequal(a.gates, b.gates)

@inline Base.hash(network::ComparatorNetwork{N}, h::UInt) where {N} =
    hash(network.gates, hash(N, h))


@inline Base.isempty(network::ComparatorNetwork) = isempty(network.gates)

@inline Base.length(network::ComparatorNetwork) = length(network.gates)


Base.copy(network::ComparatorNetwork{N,T,I}) where {N,T,I} =
    ComparatorNetwork{N,T,I}(copy(network.gates))

function Base.copy!(
    dst::ComparatorNetwork{N,T,I},
    src::ComparatorNetwork{N,T,I},
) where {N,T,I}
    copy!(dst.gates, src.gates)
    return dst
end


@inline function Base.empty!(network::ComparatorNetwork)
    empty!(network.gates)
    return network
end


################################################## COMPARATOR NETWORK EVALUATION


export evaluate!, evaluate, depth!, depth


function evaluate!(
    f::F,
    data::AbstractVector,
    network::ComparatorNetwork{N},
) where {F,N}
    Base.require_one_based_indexing(data)
    @assert length(data) == N
    for g in network.gates
        data[g.i], data[g.j] = f(g.op, data[g.i], data[g.j])
    end
    return data
end

evaluate!(data::AbstractVector, network::ComparatorNetwork) =
    evaluate!((op, x, y) -> op(x, y), data, network)


function evaluate(
    f::F,
    data::NTuple{N},
    network::ComparatorNetwork{N},
) where {F,N}
    for g in network.gates
        x, y = f(g.op, data[g.i], data[g.j])
        prev = data
        data = ntuple(Val{N}()) do k
            return ifelse(k == g.j, y, ifelse(k == g.i, x, @inbounds(prev[k])))
        end
    end
    return data
end

evaluate(data::NTuple{N}, network::ComparatorNetwork{N}) where {N} =
    evaluate((op, x, y) -> op(x, y), data, network)


function depth!(
    f::F,
    depths::AbstractVector{I},
    network::ComparatorNetwork,
) where {F,I}
    fill!(depths, zero(I))
    evaluate!(f, depths, network)
    return maximum(depths; init=zero(I))
end

function depth!(
    depths::AbstractVector{I},
    network::ComparatorNetwork,
) where {I}
    return depth!(depths, network) do _, x, y
        d = max(x, y) + one(I)
        return (d, d)
    end
end


@inline function depth(f::F, network::ComparatorNetwork{N}) where {F,N}
    depths = evaluate(f, ntuple(_ -> 0, Val{N}()), network)
    return maximum(depths; init=0)
end

@inline function depth(network::ComparatorNetwork)
    return depth(network) do _, x, y
        d = max(x, y) + 1
        return (d, d)
    end
end


############################################################### PARETO FRONTIERS


export pareto_dominates, pareto_dominated, pareto_insert!, pareto_merge!


@inline pareto_dominates(s::NTuple{D,Any}, t::NTuple{D,Any}) where {D} =
    all(s .<= t) & any(s .< t)

@inline pareto_dominated(s::Tuple, scores::Any) =
    any(t -> pareto_dominates(t, s), scores)


@inline _remove_dominated!(frontier::Dict{S,Set{T}}, s::S) where {S,T} =
    filter!(((t, _),) -> !pareto_dominates(s, t), frontier)


function pareto_insert!(frontier::Dict{S,Set{T}}, s::S, x::T) where {S,T}
    xs = get(frontier, s, nothing)
    if !isnothing(xs)
        return !Base.in!(x, xs)
    end
    if pareto_dominated(s, keys(frontier))
        return false
    end
    _remove_dominated!(frontier, s)
    frontier[s] = push!(Set{T}(), x)
    return true
end


function pareto_merge!(dst::Dict{S,Set{T}}, src::Dict{S,Set{T}}) where {S,T}
    changed = false
    for (s, xs) in src
        if isempty(xs)
            continue
        end
        ys = get(dst, s, nothing)
        if !isnothing(ys)
            for x in xs
                changed |= !Base.in!(x, ys)
            end
        elseif !pareto_dominated(s, keys(dst))
            _remove_dominated!(dst, s)
            dst[s] = copy(xs)
            changed = true
        end
    end
    return changed
end


################################################################################

end
