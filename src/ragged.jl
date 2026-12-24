# Nested, variable-size random-effect batches. The vector-of-vectors protocol
# keeps each subject's η compact; families carry one covariance shared by all
# their instances, including repeated instances within a subject.

function _complete_values(model, subjects, θ, σ, prior::RaggedNormalREPrior, H)
    ℓ = _proposal_loglikelihoods(model, subjects, θ, σ, H)
    length(ℓ) == length(subjects) || throw(DimensionMismatch(
        "conditional likelihood returned $(length(ℓ)) values for $(length(subjects)) subjects"))
    return ℓ, [ℓ[k] + re_logprior(prior, i, H[k]) for (k, i) in enumerate(subjects)]
end

function _complete_gradients(model, subjects, θ, σ, prior::RaggedNormalREPrior, H)
    ℓ, Gc = conditional_loglikelihoods_and_gradients(model, subjects, θ, σ, H)
    length(ℓ) == length(Gc) == length(subjects) || throw(DimensionMismatch(
        "conditional gradient batch must return one value and gradient per subject"))
    f = similar(ℓ)
    G = Vector{Vector{Float64}}(undef, length(subjects))
    for (k, i) in enumerate(subjects)
        _check_length("subject $i conditional gradient", Gc[k], neta(prior.layout, i))
        p = _subject_prior(prior, i)
        f[k] = ℓ[k] + re_logprior(p, H[k])
        G[k] = Gc[k] - _precision_times(p, H[k])
    end
    return ℓ, f, G
end

function _model_complete_hessians(model, subjects, θ, σ, prior::RaggedNormalREPrior, H)
    blocks = conditional_loglikelihood_hessian_blocks(model, subjects, θ, σ, H)
    length(blocks) == length(subjects) || throw(DimensionMismatch(
        "conditional Hessian batch must return one block per subject"))
    return [begin
        _, _, Hp = re_logprior_gradient_and_hessian(prior, i, H[k])
        size(blocks[k]) == size(Hp) || throw(DimensionMismatch(
            "subject $i conditional Hessian has size $(size(blocks[k])), expected $(size(Hp))"))
        blocks[k] + Hp
    end for (k, i) in enumerate(subjects)]
end

_prior_eltype(::RaggedNormalREPrior{T}) where {T} = T

# Block diagonal: one family factor per block instance. Dense, for the solver
# steps that work on a dense Hessian block.
function _prior_factor(p::_RaggedSubjectPrior{T}) where {T}
    n = neta(p)
    L = zeros(T, n, n)
    for (family, r) in p.blocks
        L[r, r] = p.prior.cholesky_factors[family]
    end
    return LowerTriangular(L)
end

# The running statistics of a ragged fit: per subject the mean of φ and, for
# each of its blocks in η order, the second moment of that block alone. The
# M-step reads only those blocks (a family's covariance pools its instances), so
# the subject's off-block second moments, n_k² entries for a subject with n_k
# nested effects, are never formed.
function _saem_statistics(layout::RaggedNLMELayout, subjects, H)
    mean_phi = [zeros(length(h)) for h in H]
    second_phi = [[zeros(length(r), length(r)) for (_, r) in _ragged_subject_blocks(layout, i)]
        for i in subjects]
    return mean_phi, second_phi
end

# The η ranges of a subject's blocks, from its block second moments.
function _moment_block_ranges(blocks::AbstractVector{<:AbstractMatrix})
    ends = cumsum(size.(blocks, 1))
    return [(e - size(S, 1) + 1):e for (S, e) in zip(blocks, ends)]
end

# The coordinate sweep of a ragged layout has one scale per family coordinate,
# shared by every instance of the family (coordinate `r` of family `f` is entry
# `sum(family_sizes[1:f-1]) + r`). Each proposal moves that coordinate in all of
# a subject's instances of the family, among the subjects that have one.
function _saem_mh_component_sweep!(rng, model, subjects, θ, σ,
        prior::RaggedNormalREPrior, H::AbstractVector{<:AbstractVector}, ℓ, scales)
    layout = prior.layout
    offsets = cumsum(vcat(0, layout.family_sizes[1:end-1]))
    accepted = zeros(Int, sum(layout.family_sizes))
    proposed = zeros(Int, length(accepted))
    for (f, width) in enumerate(layout.family_sizes)
        sd = sqrt.(vec(sum(abs2, Matrix(prior.cholesky_factors[f]); dims = 2)))
        members = [k for (k, i) in enumerate(subjects) if f in layout.subject_families[i]]
        isempty(members) && continue
        for r in 1:width
            c = offsets[f] + r
            proposal = map(members) do k
                η = copy(H[k])
                for (family, block) in _ragged_subject_blocks(layout, subjects[k])
                    family == f && (η[block[r]] += scales[c] * sd[r] * randn(rng))
                end
                η
            end
            accepted[c] = _saem_mh_step!(rng, "coordinate random-walk", model,
                subjects[members], θ, σ, prior, H, ℓ, proposal, members)
            proposed[c] = length(members)
        end
    end
    return accepted, proposed
end

# The ragged parts of `_saem`, which runs every kernel on both layouts.
# The MH coordinate sweep has one scale per family coordinate.
_saem_ncoordinates(layout::RaggedNLMELayout) = sum(layout.family_sizes)
_saem_result(::RaggedNLMELayout, fields...) = RaggedSAEMResult(fields...)

_saem_mala_cache(H::AbstractVector{<:AbstractVector}) =
    _MALACache(zeros(length(H)), [zeros(length(h)) for h in H], falses(length(H)))

# One standard normal vector per subject, drawn as one vector of all their
# coordinates; for subjects of equal size these are the columns the matrix
# layout draws.
function _saem_mala_noise(rng, H::AbstractVector{<:AbstractVector})
    z = randn(rng, sum(length, H))
    ends = cumsum(length.(H))
    return [z[(e - length(h) + 1):e] for (h, e) in zip(H, ends)]
end

function _saem_mala_refresh_prior!(cache::_MALACache, H::AbstractVector{<:AbstractVector},
        old_prior, new_prior, subjects)
    any(cache.valid) || return nothing
    for (j, i) in enumerate(subjects)
        cache.valid[j] || continue
        old, new = _subject_prior(old_prior, i), _subject_prior(new_prior, i)
        cache.f[j] += re_logprior(new, H[j]) - re_logprior(old, H[j])
        cache.G[j] = cache.G[j] + _precision_times(old, H[j]) - _precision_times(new, H[j])
    end
    return nothing
end
