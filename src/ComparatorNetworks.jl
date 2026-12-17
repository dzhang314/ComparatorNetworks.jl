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


##################################################################### EVALUATION


export evaluate!, evaluate, depth!, depth


@inline function evaluate!(
    items::AbstractVector,
    network::ComparatorNetwork{N},
    f::F=((op, x, y) -> op(x, y)),
) where {N,F}
    Base.require_one_based_indexing(items)
    @assert length(items) == N
    for g in network.gates
        items[g.i], items[g.j] = f(g.op, items[g.i], items[g.j])
    end
    return items
end


@inline function evaluate(
    items::NTuple{N},
    network::ComparatorNetwork{N},
    f::F=((op, x, y) -> op(x, y)),
) where {N,F}
    for g in network.gates
        x, y = f(g.op, items[g.i], items[g.j])
        prev = items
        items = ntuple(Val{N}()) do k
            return ifelse(k == g.j, y, ifelse(k == g.i, x, @inbounds(prev[k])))
        end
    end
    return items
end


@inline function _unit_delay(::Any, x::I, y::I) where {I}
    d = max(x, y) + one(I)
    return (d, d)
end


@inline function depth!(
    depths::AbstractVector{I},
    network::ComparatorNetwork,
    f::F=_unit_delay,
) where {I,F}
    fill!(depths, zero(I))
    evaluate!(depths, network, f)
    return reduce(max, depths; init=zero(I))
end


@inline function depth(
    network::ComparatorNetwork{N},
    f::F=_unit_delay,
) where {N,F}
    depths = evaluate(ntuple(_ -> 0, Val{N}()), network, f)
    return maximum(depths; init=0)
end


######################################################################## TESTING


export adaptive_all!, passes_all_tests!


@inline function _move_to_front!(
    items::AbstractVector{T},
    index::Integer,
    item::T,
) where {T}
    @boundscheck checkbounds(items, index)
    _one = firstindex(items)
    @inbounds if index != _one
        if (items isa Vector) & isbitstype(T)
            copyto!(items, nextind(items, _one), items, _one, index - _one)
        else
            # Work around https://github.com/JuliaLang/julia/issues/56424
            # which still exists on Julia LTS 1.10.14.
            while index != _one
                prev = prevind(items, index)
                items[index] = items[prev]
                index = prev
            end
        end
        items[_one] = item
    end
    return items
end


@inline function adaptive_all!(predicate::P, items::AbstractVector) where {P}
    for i in eachindex(items)
        if !predicate(@inbounds(items[i]))
            @inbounds _move_to_front!(items, i, items[i])
            return false
        end
    end
    return true
end


function passes_all_tests!(
    cases::AbstractVector{T},
    network::ComparatorNetwork{N},
    predicate::P,
    f::F=((op, x, y) -> op(x, y));
    workspace::AbstractVector=Vector{eltype(T)}(undef, N),
) where {T,N,P,F}
    Base.require_one_based_indexing(workspace)
    @assert length(workspace) == N
    return adaptive_all!(cases) do items
        @inline
        @assert length(items) == N
        copyto!(workspace, items)
        return predicate(evaluate!(workspace, network, f))
    end
end


############################################################ GREEDY OPTIMIZATION


export prune!, grow!


@inline function _move!(items::AbstractVector, i::Integer, j::Integer)
    @boundscheck checkbounds(items, i)
    @boundscheck checkbounds(items, j)
    x = @inbounds items[i]
    if i == j
        return false
    elseif i > j
        @inbounds while i != j
            k = prevind(items, i)
            items[i] = items[k]
            i = k
        end
    else
        @inbounds while i != j
            k = nextind(items, i)
            items[i] = items[k]
            i = k
        end
    end
    @inbounds items[j] = x
    return true
end


@inline function prune!(
    predicate::P,
    network::ComparatorNetwork;
    rev::Bool=true,
) where {P}
    gates = network.gates
    while !isempty(gates)
        n = length(gates)
        if !rev
            @inbounds _move!(gates, 1, n)
        end
        g = pop!(gates)
        for k = (n-1):-1:1
            i = rev ? k : length(gates) - (k - 1)
            if predicate(network)
                g = @inbounds gates[i]
                @inbounds deleteat!(gates, i)
            else
                @inbounds g, gates[i] = gates[i], g
            end
        end
        if !predicate(network)
            push!(gates, g)
            if rev
                @inbounds _move!(gates, length(gates), 1)
            end
        end
        if length(gates) == n
            break
        end
    end
    return network
end


function grow!(predicate::P, network::ComparatorNetwork, gates::Any) where {P}
    if predicate(network)
        return true
    end
    for g in gates
        push!(network.gates, g)
        if predicate(network)
            return true
        end
    end
    return false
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
