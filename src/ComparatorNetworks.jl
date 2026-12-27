module ComparatorNetworks

############################################################ GATE DATA STRUCTURE


export Gate


struct Gate{T,I}
    op::T
    i::I
    j::I
end


@inline Base.:(==)(g::Gate, h::Gate) =
    (g.op == h.op) & (g.i == h.i) & (g.j == h.j)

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


################################################################# GATE ITERATORS


export forward_gates, all_gates


@inline forward_gates(
    ::Type{ComparatorNetwork{N,T,I}},
    op::T=T.instance,
) where {N,T,I} =
    (Gate{T,I}(op, i, j) for j = one(I):I(N) for i = one(I):(j-one(I)))


@inline all_gates(
    ::Type{ComparatorNetwork{N,T,I}},
    op::T=T.instance,
) where {N,T,I} =
    (Gate{T,I}(op, i, j) for i = one(I):I(N) for j = one(I):I(N) if i != j)


##################################################################### EVALUATION


export evaluate!, evaluate, depth!, depth


@inline _apply_gate(op::T, x::Any, y::Any) where {T} = op(x, y)


@inline function evaluate!(
    items::AbstractVector,
    network::ComparatorNetwork{N},
    f::F=_apply_gate,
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
    f::F=_apply_gate,
) where {N,F}
    for g in network.gates
        x, y = f(g.op, items[g.i], items[g.j])
        prev = items
        items = ntuple(
            k -> ifelse(k == g.i, x, ifelse(k == g.j, y, @inbounds(prev[k]))),
            Val{N}())
    end
    return items
end


@inline function _unit_delay(::Any, x::I, y::I) where {I}
    d = max(x, y) + one(I)
    return (d, d)
end


@inline function depth!(
    wire_depths::AbstractVector{I},
    network::ComparatorNetwork,
    f::F=_unit_delay,
) where {I,F}
    fill!(wire_depths, zero(I))
    evaluate!(wire_depths, network, f)
    return reduce(max, wire_depths; init=zero(I))
end


@inline function depth(
    network::ComparatorNetwork{N},
    f::F=_unit_delay,
) where {N,F}
    wire_depths = evaluate(ntuple(_ -> 0, Val{N}()), network, f)
    return maximum(wire_depths; init=0)
end


######################################################################## TESTING


export adaptive_all!, passes_all_tests!


@inline function _move!(
    items::AbstractVector{T},
    i::Integer,
    j::Integer,
) where {T}
    @boundscheck checkbounds(items, i)
    @boundscheck checkbounds(items, j)
    x = @inbounds items[i]
    if i == j
        return false
    elseif (items isa Vector) & isbitstype(T)
        @inbounds if i > j
            copyto!(items, j + 1, items, j, i - j)
        else
            copyto!(items, i, items, i + 1, j - i)
        end
        # https://github.com/JuliaLang/julia/issues/56424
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


@inline function adaptive_all!(predicate::P, items::AbstractVector) where {P}
    for i in eachindex(items)
        if !predicate(@inbounds(items[i]))
            @inbounds _move!(items, i, firstindex(items))
            return false
        end
    end
    return true
end


function passes_all_tests!(
    cases::AbstractVector{T},
    network::ComparatorNetwork{N},
    predicate::P,
    f::F=_apply_gate;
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
            i = ifelse(rev, k, length(gates) - (k - 1))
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


################################################################### CANONIZATION


export gate_depths!, canonize!


@inline function gate_depths!(
    gate_depths::AbstractVector{I},
    wire_depths::AbstractVector{I},
    network::ComparatorNetwork{N},
) where {N,I}
    Base.require_one_based_indexing(gate_depths, wire_depths)
    @assert length(gate_depths) == length(network)
    @assert length(wire_depths) == N
    fill!(wire_depths, zero(I))
    for (k, g) in enumerate(network.gates)
        d = max(wire_depths[g.i], wire_depths[g.j]) + one(I)
        @inbounds gate_depths[k] = d
        @inbounds wire_depths[g.i], wire_depths[g.j] = d, d
    end
    return gate_depths
end


@inline function canonize!(
    network::ComparatorNetwork,
    gate_depths::AbstractVector{I},
    wire_depths::AbstractVector{I},
) where {I}
    gate_depths!(gate_depths, wire_depths, network)
    gates = network.gates
    @inbounds for i = 2:length(gates)
        g = gates[i]
        d = gate_depths[i]
        j = i
        while (j > 1) && ((d, g.i) < (gate_depths[j-1], gates[j-1].i))
            gates[j] = gates[j-1]
            gate_depths[j] = gate_depths[j-1]
            j -= 1
        end
        gates[j] = g
        gate_depths[j] = d
    end
    return network
end

canonize!(network::ComparatorNetwork{N}) where {N} = canonize!(
    network, Vector{Int}(undef, length(network)), Vector{Int}(undef, N))


#################################################################### COST MODELS


export GateCost, unit_cost, primitive_cost


struct GateCost
    work::NTuple{3,Int} # (first output, second output, both outputs)
    delays::NTuple{2,NTuple{2,Int}} # delay[j][i] from input i to output j

    @inline function GateCost(
        work::NTuple{3,Int},
        delays::NTuple{2,NTuple{2,Int}},
    )
        w1, w2, w12 = work
        @assert !signbit(w1) & !signbit(w2)
        @assert max(w1, w2) <= w12
        @assert minimum(minimum.(delays)) >= -1
        return new(work, delays)
    end
end

@inline GateCost(work::NTuple{3,Int}, (d1, d2)::NTuple{2,Int}) =
    GateCost(work, ((d1, d1), (d2, d2)))


@inline unit_cost(::T) where {T} = GateCost((1, 1, 1), (1, 1))

@inline primitive_cost(::typeof(minmax)) = GateCost((1, 1, 2), (1, 1))


struct _SuffixCost{N}
    work::Int
    delays::NTuple{N,Int} # delay -1 means no live output depends on this wire
end

@inline _SuffixCost(live_outputs::NTuple{N,Bool}) where {N} =
    _SuffixCost(0, ifelse.(live_outputs, 0, -1))


@inline _add_delays(d1::Int, d2::Int) =
    ifelse(signbit(d1) | signbit(d2), -1, d1 + d2)


@inline _gate_work((w1, w2, w12)::NTuple{3,Int}, live1::Bool, live2::Bool) =
    ifelse(live1, ifelse(live2, w12, w1), ifelse(live2, w2, 0))


@inline _input_delays((row1, row2)::NTuple{2,NTuple{2,Int}}, d1::Int, d2::Int) =
    max.(_add_delays.(row1, d1), _add_delays.(row2, d2))


@inline function _prepend_cost(
    cost_model::GateCost,
    suffix_cost::_SuffixCost{N},
    g::Gate,
) where {N}
    di, dj = suffix_cost.delays[g.i], suffix_cost.delays[g.j]
    work = _gate_work(cost_model.work, !signbit(di), !signbit(dj))
    x, y = _input_delays(cost_model.delays, di, dj)
    delays = ntuple(
        k -> ifelse(k == g.i, x, ifelse(k == g.j, y, suffix_cost.delays[k])),
        Val{N}())
    return _SuffixCost(work + suffix_cost.work, delays)
end


############################################################### PARETO FRONTIERS


export pareto_dominates, pareto_dominated, pareto_insert!, pareto_merge!


@inline pareto_dominates(s::NTuple{D,Any}, t::NTuple{D,Any}) where {D} =
    all(s .<= t) & any(s .< t)

@inline pareto_dominated(s::Tuple, scores::Any) =
    any(t -> pareto_dominates(t, s), scores)


@inline _remove_dominated!(frontier::Dict{S,Set{T}}, s::S) where {S,T} =
    filter!(((t, _),) -> !pareto_dominates(s, t), frontier)


const _ParetoWorkspace{C,I} = Tuple{C,AbstractVector{I},AbstractVector{I}}

function pareto_insert!(
    frontier::Dict{S,Set{C}},
    score::S,
    network::C;
    workspace::Union{Nothing,_ParetoWorkspace{C}}=nothing,
) where {S,C<:ComparatorNetwork}
    networks = get(frontier, score, nothing)
    if isnothing(networks) && pareto_dominated(score, keys(frontier))
        return false
    end
    if isnothing(workspace)
        canonized = canonize!(copy(network))
    else
        canonized, gate_depths, wire_depths = workspace
        Base.require_one_based_indexing(gate_depths)
        copy!(canonized, network)
        if length(gate_depths) < length(network)
            resize!(gate_depths, length(network))
        end
        gate_depths_view = @inbounds(view(gate_depths, 1:length(network)))
        canonize!(canonized, gate_depths_view, wire_depths)
        if (!isnothing(networks)) && (canonized in networks)
            return false
        end
        canonized = copy(canonized)
    end
    if !isnothing(networks)
        return !Base.in!(canonized, networks)
    end
    _remove_dominated!(frontier, score)
    frontier[score] = push!(Set{C}(), canonized)
    return true
end


function pareto_merge!(
    dst::Dict{S,Set{T}},
    src::Dict{S,Set{T}},
) where {S,T}
    changed = false
    for (score, candidates) in src
        if isempty(candidates)
            continue
        end
        stored = get(dst, score, nothing)
        if !isnothing(stored)
            for candidate in candidates
                changed |= !Base.in!(candidate, stored)
            end
        elseif !pareto_dominated(score, keys(dst))
            _remove_dominated!(dst, score)
            dst[score] = copy(candidates)
            changed = true
        end
    end
    return changed
end


################################################ DECISION DIAGRAM DATA STRUCTURE


export DecisionDiagram


struct DecisionDiagram{K}
    layers::Vector{Vector{NTuple{K,Int}}}
    accept_states::BitVector
end

DecisionDiagram{K}(n::Integer) where {K} =
    DecisionDiagram{K}([[ntuple(_ -> 1, Val{K}())] for _ = 1:n], trues(1))


@inline Base.:(==)(a::DecisionDiagram{K}, b::DecisionDiagram{K}) where {K} =
    (a.accept_states == b.accept_states) && (a.layers == b.layers)

@inline Base.hash(diagram::DecisionDiagram{K}, h::UInt) where {K} =
    hash(diagram.accept_states, hash(diagram.layers, hash(K, h)))


@inline Base.length(diagram::DecisionDiagram) = length(diagram.layers)


Base.copy(diagram::DecisionDiagram{K}) where {K} =
    DecisionDiagram{K}(copy.(diagram.layers), copy(diagram.accept_states))


################################################################################

end
