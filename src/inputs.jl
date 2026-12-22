# What every estimator checks about its arguments, for either layout.

# The population point's three blocks have the layout's lengths.
function _check_point(layout, θ, σ, ω)
    _check_length("θ", θ, layout.ntheta)
    _check_length("σ", σ, layout.nsigma)
    _check_length("ω", ω, nomega(layout))
    return nothing
end

# A ragged layout lists the model's `n` subjects; an equal-size one names none.
_check_layout_subjects(layout::NLMELayout, n; fail = nothing) = nothing
function _check_layout_subjects(layout::RaggedNLMELayout, n;
        fail = message -> throw(DimensionMismatch(message)))
    length(layout.subject_families) == n || fail(
        "the layout lists $(length(layout.subject_families)) subjects; the model has $n")
    return nothing
end

# The subjects an estimator works on: all of them, or the given distinct ones.
function _subject_ids(layout, model, subjects; allow_empty::Bool = false)
    n = nsubjects(model)
    _check_layout_subjects(layout, n)
    ids = subjects === nothing ? collect(1:n) : collect(Int, subjects)
    allow_empty || !isempty(ids) ||
        throw(ArgumentError("subjects is empty; expected at least one of 1:$n"))
    allunique(ids) && all(i -> 1 <= i <= n, ids) ||
        throw(ArgumentError("subjects $ids are not distinct model subjects in 1:$n"))
    return ids
end

# The model's population log prior, or `nothing` for a maximum-likelihood objective.
function _checked_logprior(model, θ, σ, ω)
    lp = population_logprior(model, θ, σ, ω)
    lp === nothing || lp isa Real || throw(ArgumentError(
        "population_logprior must return a real log density or nothing"))
    return lp
end

_objective(::Nothing) = :ML
_objective(::Real) = :MAP
