"""
    ProtocolViolation(model_type, message)

Thrown by [`check_protocol`](@ref) when a model breaks the protocol contract.
"""
struct ProtocolViolation <: Exception
    model_type::Type
    message::String
end
Base.showerror(io::IO, e::ProtocolViolation) =
    print(io, "ProtocolViolation for ", e.model_type, ": ", e.message)

"""
    check_protocol(model, θ, σ, ω; subjects = 1:nsubjects(model), η = nothing,
                   reference_backend = nothing, reference_hessian_backend = reference_backend,
                   check_extra_hessian_blocks = false,
                   population_gradient = false, rtol = 1e-8,
                   integrated = integrated_families(model), threads = false) -> true

Check that `model` implements the protocol consistently at the given parameters,
and throw a [`ProtocolViolation`](@ref) naming the first violation otherwise.

Checked for the batch `subjects` (distinct, at least one) at random effects `η`
(zeros by default; one vector per subject, or for an [`NLMELayout`](@ref) also a
`neta × length(subjects)` matrix or one vector for all subjects):

- the layout matches the lengths of θ, σ and ω, and `evaluation_style` is an
  [`EvaluationStyle`](@ref);
- the batched log-densities are finite reals and equal the per-subject ones;
- the batched gradients equal the per-subject gradients, and the values returned
  alongside derivatives equal the plain values;
- subjects are separable: changing one subject's η leaves every other subject's
  log-density unchanged;
- when [`provides_eta_hessian`](@ref) is true and no sparsity pattern is declared,
  the Hessian blocks are square, symmetric and equal the per-subject Hessians;
- a declared [`eta_hessian_sparsity`](@ref) pattern exists for every checked subject,
  has its size, and covers every nonzero entry of the η Hessian: the sparse Hessian
  recovered from it, times a random direction, equals the Hessian-vector product
  along that direction (central differences of the batched gradients, within
  `max(rtol, 1e-5)`);
- a declared [`mu_referencing`](@ref) trait has one design per subject of the right
  size, and the density is invariant under the mu-referencing shift;
- a declared [`observation_model`](@ref) reproduces the conditional log-density.
- a declared Gaussian model's batched moments equal its per-subject ones, and its
  first-order η Jacobians have the promised per-subject shape and, times a random
  direction, equal a central difference of the batched moments along it (within
  `max(rtol, 1e-5)`);
- a declared [`fixed_omega`](@ref) is valid for the layout, and `ω` holds its
  fixed values;
- with [`provides_laplace_gradient`](@ref): [`laplace_marginals_and_gradient`](@ref)
  returns one value per subject and gradients of the lengths of θ, σ and ω, its
  values are finite and equal `marginal_loglikelihood` with
  `AdaptiveGaussHermite(nodes = 1)` (within `max(rtol, 1e-6)`), and its gradient
  along a random direction equals a central difference of its values (within
  `max(rtol, 1e-5)`). A subject's
  complete-data density can have several local modes, each with its own Laplace
  value, so the reference is taken at the model's own modes where the model
  implements [`laplace_conditional_moments`](@ref) for every family integrated:
  its values must equal the hook's, and its modes must be modes (the package's
  search from them stays within `max(rtol, 1e-5)`). Otherwise the reference
  starts its search from `η`;
- with `integrated` families (by default [`integrated_families`](@ref)):
  [`laplace_conditionals_and_gradients`](@ref), [`laplace_conditionals`](@ref)
  and [`laplace_conditional_moments`](@ref) agree in their values and shapes; the
  values, modes and covariance blocks equal the package's own Laplace
  approximation of the integrated effects given the others (within
  `max(rtol, 1e-6)` for values and `max(rtol, 1e-5)` for modes and covariances;
  a dense check meant for small subjects); the gradient is zero in the
  integrated entries and, along a random direction of the sampled ones, equals a
  central difference of the values; and where SAEM's numerical M-step would run,
  [`laplace_conditionals_and_population_gradient`](@ref) agrees with the values
  and with a central difference along a random direction of θ, σ and ω.

A subject whose mode lies on a kink of its complete-data density (section "Modes at
kinks" of [`empirical_bayes`](@ref)) has no curvature there and so no Laplace
approximation to compare a model's with. The last two checks leave such subjects out
of every comparison with the package's Laplace approximation and of the directional
derivatives, compare the others, and name in a warning the subjects left out. The
model's own Laplace values there are then unchecked, and so is what uses them: a
`covariance_step` with `AdaptiveGaussHermite(nodes = 1)`, and SAEM with integrated
families.

With a declared pattern, the validator skips
[`conditional_loglikelihood_hessian_blocks`](@ref) by default. To also check
advertised blocks on small subjects, pass `check_extra_hessian_blocks = true`.
Declaring [`ad_backend`](@ref) alone can advertise blocks because
[`hessian_ad_backend`](@ref) inherits it. A dense block needs storage quadratic
in the subject's number of effects. The separate dense check for integrated
families is unaffected.

With `reference_backend` (an AD backend), the model's η gradients are also compared
against that backend, and its Hessian blocks (when checked) against
`reference_hessian_backend` (for Enzyme, a forward-over-reverse
`DifferentiationInterface.SecondOrder`). Setting `reference_hessian_backend = nothing`
skips the reference comparison alone. With
`population_gradient = true`, the optional θ/σ gradient is checked as well (against
`reference_backend` when given). Where [`saem_population_gradient_style`](@ref)
returns [`BatchedEvaluation`](@ref) for some numerical M-step mode,
[`conditional_loglikelihood_sum_and_population_gradient`](@ref) on the checked batch
must then return a real value and gradients of the lengths of θ and σ that equal
the sums of the per-subject values and gradients.

With `threads = true`, which needs a Julia process with several threads, all
`subjects` are evaluated at once on Julia's threads, 20 times over, and every value
and η gradient must equal its one-at-a-time result. With `integrated` families the same
is asked of [`laplace_conditionals_and_gradients`](@ref), one subject per call, which
SAEM's chains then evaluate in place of the model's own density. That tries out what
`WarmupHMCNUTS(threads = true)` asks of a model. A pass is evidence, not proof: a race
shows only if it happens during these calls.
"""
function check_protocol(model, θ::AbstractVector, σ::AbstractVector, ω::AbstractVector;
        subjects = nothing, η = nothing, reference_backend = nothing,
        reference_hessian_backend = reference_backend, check_extra_hessian_blocks::Bool = false,
        population_gradient::Bool = false, rtol::Real = 1.0e-8,
        integrated = integrated_families(model), threads::Bool = false)
    violation(msg) = throw(ProtocolViolation(typeof(model), msg))
    n = nsubjects(model)
    n isa Integer && n >= 1 || violation("nsubjects returned $(repr(n)); expected a positive integer")
    layout = nlme_layout(model)
    threads && Threads.nthreads() == 1 && throw(ArgumentError(
        "check_protocol(...; threads = true) needs several threads; start Julia with `-t <n>`"))
    layout isa Union{NLMELayout, RaggedNLMELayout} || violation(
        "nlme_layout returned a $(typeof(layout)); expected an NLMELayout or a RaggedNLMELayout")
    _check_layout_subjects(layout, n; fail = violation)
    evaluation_style(model) isa EvaluationStyle ||
        violation("evaluation_style returned $(repr(evaluation_style(model))); expected an EvaluationStyle")
    saem_population_gradient_style(model) isa EvaluationStyle ||
        violation("saem_population_gradient_style returned $(repr(saem_population_gradient_style(model))); expected an EvaluationStyle")
    for mode in (Val(:online), Val(:score), Val(:mixture))
        saem_population_gradient_style(model, mode) isa EvaluationStyle ||
            violation("saem_population_gradient_style with $mode returned $(repr(saem_population_gradient_style(model, mode))); expected an EvaluationStyle")
    end
    length(θ) == layout.ntheta || violation("θ has length $(length(θ)), the layout declares ntheta = $(layout.ntheta)")
    length(σ) == layout.nsigma || violation("σ has length $(length(σ)), the layout declares nsigma = $(layout.nsigma)")
    length(ω) == nomega(layout) || violation("ω has length $(length(ω)), the layout requires nomega = $(nomega(layout))")
    _check_fixed_omega(violation, model, layout, ω)
    subjects = subjects === nothing ? collect(1:n) : collect(Int, subjects)
    !isempty(subjects) && allunique(subjects) && all(i -> 1 <= i <= n, subjects) ||
        violation("subjects $subjects are not distinct model subjects in 1:$n")
    H = _check_eta(violation, layout, η, subjects)
    mr = mu_referencing(model)
    _check_mu_layout(violation, mr, layout, n)
    reference = reference_backend === nothing ? nothing :
        (gradient = _checked_backend(model, reference_backend, :check_protocol),
            hessian = reference_hessian_backend === nothing ? nothing :
                _checked_backend(model, reference_hessian_backend, :check_protocol))
    agrees(a, b) = isapprox(a, b; rtol = rtol, atol = rtol * (1 + maximum(abs, a; init = 0.0)))

    ℓb = conditional_loglikelihoods(model, subjects, θ, σ, H)
    length(ℓb) == length(subjects) ||
        violation("conditional_loglikelihoods returned $(length(ℓb)) values for $(length(subjects)) subjects")
    for (k, i) in enumerate(subjects)
        ℓb[k] isa Real && isfinite(ℓb[k]) ||
            violation("the conditional log-density of subject $i is $(repr(ℓb[k])) at the checked point; expected a finite real")
    end
    ℓg, G = conditional_loglikelihoods_and_gradients(model, subjects, θ, σ, H)
    length(ℓg) == length(subjects) ||
        violation("conditional_loglikelihoods_and_gradients returned $(length(ℓg)) values for $(length(subjects)) subjects")
    agrees(ℓg, ℓb) || violation("conditional_loglikelihoods_and_gradients values $ℓg ≠ conditional_loglikelihoods $ℓb")
    _same_shape(G, H) || violation(
        "batched η gradients have size $(_batch_shape(G)); expected η's, $(_batch_shape(H))")
    _check_separability(violation, agrees, model, subjects, θ, σ, H, ℓb)
    has_pattern = _declares_eta_hessian_sparsity(model)
    blocks = if (!has_pattern || check_extra_hessian_blocks) && provides_eta_hessian(model)
        conditional_loglikelihood_hessian_blocks(model, subjects, θ, σ, H)
    end
    _check_block_shapes(violation, agrees, blocks, layout, subjects)
    has_pattern && _check_eta_hessian_sparsity(violation, model, layout, subjects, θ, σ, H, rtol)
    _check_laplace_gradient(violation, model, subjects, θ, σ, ω, H, rtol)
    _check_integrated(violation, model, integrated, subjects, θ, σ, ω, H, rtol)

    for (k, i) in enumerate(subjects)
        ηi = _eta_column(H, k)
        ℓ = conditional_loglikelihood(model, i, θ, σ, ηi)
        agrees(ℓ, ℓb[k]) || violation("subject $i: per-subject log-density $ℓ ≠ batched $(ℓb[k])")
        ℓi, g = conditional_loglikelihood_and_gradient(model, i, θ, σ, ηi)
        agrees(ℓi, ℓ) || violation("subject $i: conditional_loglikelihood_and_gradient value $ℓi ≠ $ℓ")
        agrees(g, _column(G, k)) || violation("subject $i: per-subject η gradient $g ≠ batched $(_column(G, k))")
        _check_subject_hessian(violation, agrees, blocks, model, k, i, θ, σ, ηi, ℓ, g)
        _check_reference(violation, agrees, reference, model, i, θ, σ, ηi, g, blocks === nothing ? nothing : blocks[k])
        _check_mu_invariance(violation, agrees, mr, model, i, θ, σ, ηi, ℓ)
        _check_observation_model(violation, agrees, observation_model(model), model, i, θ, σ, ηi, ℓ)
        population_gradient &&
            _check_population_gradient(violation, agrees, reference, model, i, θ, σ, ηi, ℓ, layout)
    end
    population_gradient &&
        _check_batch_population_gradient(violation, agrees, model, subjects, θ, σ, H, layout)
    observation_model(model) isa GaussianObservations &&
        _check_observation_batch(violation, agrees, model, layout, subjects, θ, σ, H, rtol)
    if threads
        _check_concurrent_evaluation(violation, agrees, model, subjects, θ, σ, H, "")
        families = _checked_integrated(layout, integrated)
        # With every family integrated no chain runs.
        isempty(families) || families == _families(layout) || _check_concurrent_evaluation(
            violation, agrees, _IntegratedModel(model, families, collect(Float64, ω)),
            subjects, θ, σ, H,
            " with families $families integrated (laplace_conditionals_and_gradients)")
    end
    return true
end

# A batch's size as a violation reports it: the matrix's, or each subject's length.
_batch_shape(X::AbstractMatrix) = size(X)
_batch_shape(X::AbstractVector{<:AbstractVector}) = length.(X)
_batch_shape(X) = typeof(X)

# All subjects at once, repeatedly, against their one-at-a-time results. `what`
# says which of the model's densities is evaluated.
function _check_concurrent_evaluation(violation, agrees, model, subjects, θ, σ, H, what)
    evaluate(k) = conditional_loglikelihood_and_gradient(model, subjects[k], θ, σ,
        _eta_column(H, k))
    serial = map(evaluate, eachindex(subjects))
    for _ in 1:20
        tasks = [Threads.@spawn(evaluate(k)) for k in eachindex(subjects)]
        results = [try fetch(task) catch err; err end for task in tasks]
        for (k, result) in enumerate(results)
            i = subjects[k]
            result isa Exception && violation("subject $i threw when evaluated concurrently " *
                "with other subjects$what: " * sprint(showerror, result))
            agrees(first(result), first(serial[k])) && agrees(last(result), last(serial[k])) ||
                violation("subject $i: a concurrent evaluation$what differs from a serial " *
                    "one; this model cannot take WarmupHMCNUTS(threads = true)$what")
        end
    end
    return nothing
end

# The checked random effects in the layout's own storage.
_check_eta(violation, layout, ::Nothing, subjects) =
    _eta_batch(layout, [zeros(_subject_neta(layout, i)) for i in subjects])
function _check_eta(violation, layout, η::AbstractVector{<:AbstractVector}, subjects)
    length(η) == length(subjects) ||
        violation("η holds $(length(η)) vectors for $(length(subjects)) subjects")
    for (v, i) in zip(η, subjects)
        m = _subject_neta(layout, i)
        length(v) == m || violation("subject $i: η has length $(length(v)); neta = $m")
    end
    return _eta_batch(layout, [Vector{Float64}(v) for v in η])
end
function _check_eta(violation, layout::NLMELayout, η::AbstractMatrix{<:Real}, subjects)
    shape = (neta(layout), length(subjects))
    size(η) == shape || violation("η has size $(size(η)); expected $shape")
    return Matrix{Float64}(η)
end
_check_eta(violation, layout::NLMELayout, η::AbstractVector{<:Real}, subjects) =
    _check_eta(violation, layout, [η for _ in subjects], subjects)
_check_eta(violation, layout, η, subjects) = violation(
    "η is a $(typeof(η)); expected one vector per subject" *
    (layout isa NLMELayout ? ", a matrix or one vector for all subjects" : ""))

# Conditional independence: one subject's η moves only that subject's density.
function _check_separability(violation, agrees, model, subjects, θ, σ, H, ℓb)
    n = length(subjects)
    n >= 2 || return nothing
    moved(ks) = conditional_loglikelihoods(model, subjects, θ, σ,
        _from_columns(H, [_column(H, k) .+ (k in ks ? 0.1 : 0.0) for k in 1:n]))
    agrees(moved(1:1)[2:end], ℓb[2:end]) || violation(
        "changing subject $(subjects[1])'s η changed other subjects' log-densities; subjects must be conditionally independent")
    agrees(moved(2:n)[1], ℓb[1]) || violation(
        "changing the other subjects' η changed subject $(subjects[1])'s log-density; subjects must be conditionally independent")
    return nothing
end

# A declared η Hessian pattern must cover every nonzero entry. A coupling it omits
# makes the sparse Hessian recovered from it differ from the Hessian-vector product
# along a random direction (unless the direction happens to miss it).
function _check_eta_hessian_sparsity(violation, model, layout, subjects, θ, σ, H, rtol)
    points = [Vector{Float64}(_eta_column(H, k)) for k in eachindex(subjects)]
    colorings = map(enumerate(subjects)) do (k, i)
        pattern = try
            _eta_hessian_pattern(model, i, length(points[k]))
        catch err
            err isa Union{ArgumentError, DimensionMismatch} || rethrow()
            violation(sprint(showerror, err))
        end
        _eta_hessian_coloring(pattern)
    end
    hessians = _colored_differences(model, layout, subjects, θ, σ, points, colorings)
    rng = Xoshiro(0)
    directions = [randn(rng, length(η)) for η in points]
    products = _gradient_differences(model, layout, subjects, θ, σ, points, directions)
    tol = max(rtol, 1.0e-5)
    for (k, i) in enumerate(subjects)
        recovered = hessians[k] * directions[k]
        isapprox(recovered, products[k]; rtol = tol,
                atol = tol * (1 + maximum(abs, products[k]; init = 0.0))) || violation(
            "subject $i: its η Hessian has nonzero entries outside eta_hessian_sparsity(model, $i): " *
            "along a random direction the Hessian recovered from the pattern differs from the " *
            "Hessian-vector product by up to $(maximum(abs, recovered - products[k])) " *
            "(largest at η component $(argmax(abs.(recovered - products[k]))))")
    end
    return nothing
end

function _check_laplace_gradient(violation, model, subjects, θ, σ, ω, H, rtol)
    provides_laplace_gradient(model) || return nothing
    ids = collect(Int, subjects)
    result = laplace_marginals_and_gradient(model, ids, θ, σ, ω, H)
    terms, gθ, gσ, gω = result
    length(terms) == length(ids) || violation(
        "laplace_marginals_and_gradient returned $(length(terms)) values for $(length(ids)) subjects")
    map(length, (gθ, gσ, gω)) == map(length, (θ, σ, ω)) || violation(
        "laplace_marginals_and_gradient returned gradients of lengths " *
        "$(map(length, (gθ, gσ, gω))); expected $(map(length, (θ, σ, ω)))")
    tol = max(rtol, 1.0e-6)
    # A subject whose complete-data density has several local modes has a Laplace
    # value at each, so the reference starts where the model's own search ended
    # when the model reports it, and from the checked η otherwise.
    modes = _laplace_hook_modes(violation, model, ids, θ, σ, ω, H, terms, tol)
    ebe = empirical_bayes(model, θ, σ, ω; subjects = ids,
        η0 = modes === nothing ? H : modes)
    smooth, checked, start = _smooth_subjects("laplace_marginals_and_gradient", ids, ebe.nonsmooth, H)
    isempty(checked) && return nothing
    # Before any mode is compared: where the model's own search failed there is none.
    failed = filter(k -> !_is_finite_real(terms[k]), smooth)
    isempty(failed) || violation(
        "laplace_marginals_and_gradient returned no finite value for subject(s) " *
        "$(ids[failed]), but $(terms[failed]): the model's own Laplace approximation failed " *
        "there. The package's search from the checked η found a smooth mode of each, with " *
        "complete-data log-density $(ebe.complete_data_loglikelihood[failed])")
    reference = marginal_loglikelihood(model, θ, σ, ω; subjects = checked, η0 = ebe,
        approximation = AdaptiveGaussHermite(nodes = 1)).subject_loglikelihoods
    mtol = max(rtol, 1.0e-5)
    for (k, i) in zip(smooth, checked)
        modes === nothing && continue
        m, e = _column(modes, k), _eta_column(ebe.modes, k)
        isapprox(e, m; rtol = mtol, atol = mtol) || violation(
            "subject $i: the mode laplace_conditional_moments reports for every family " *
            "integrated is not a mode of the complete-data density: the package's search " *
            "from it moved by up to $(maximum(abs, e - m)), from complete-data log-density " *
            "$(complete_data_loglikelihood(model, i, θ, σ, ω, m)) to " *
            "$(ebe.complete_data_loglikelihood[k])")
    end
    for (j, k) in enumerate(smooth)
        i = ids[k]
        isapprox(terms[k], reference[j]; rtol = tol, atol = tol) && continue
        modes === nothing || violation(
            "subject $i: laplace_marginals_and_gradient value $(terms[k]) differs from the " *
            "package's Laplace approximation $(reference[j]) at the model's own mode " *
            "(from laplace_conditional_moments, complete-data log-density " *
            "$(ebe.complete_data_loglikelihood[k]))")
        violation("subject $i: laplace_marginals_and_gradient value $(terms[k]) differs " *
            "from the package's Laplace approximation $(reference[j]) at the mode its search " *
            "reached from the checked η (complete-data log-density " *
            "$(ebe.complete_data_loglikelihood[k])). Where the complete-data density has " *
            "several local modes, the model's search may have ended at another one: a model " *
            "that implements laplace_conditional_moments for every family integrated is " *
            "compared at its own modes, and otherwise η can start the check near them")
    end
    # A hook's gradient is for the sum over its entire batch.
    if length(checked) < length(ids)
        result = laplace_marginals_and_gradient(model, checked, θ, σ, ω, start)
    end
    _check_population_direction(violation, "laplace_marginals_and_gradient",
            Xoshiro(0), nlme_layout(model), (θ, σ, ω), result, mtol) do θt, σt, ωt
        first(laplace_marginals_and_gradient(model, checked, θt, σt, ωt, start))
    end
end

# Draw and perturb the same population coordinates for marginal and integrated
# hooks. Only the way to evaluate their per-subject values differs.
function _check_population_direction(values_at, violation, method, rng, layout, parameters,
        result, tol)
    θ, σ, ω = parameters
    terms, gθ, gσ, gω = result
    dθ = randn(rng, length(θ))
    dσ = randn(rng, length(σ))
    dω = randn(rng, length(ω)) .* _omega_direction_scales(layout, ω)
    summed(t) = sum(values_at(θ .+ t .* dθ, σ .+ t .* dσ, ω .+ t .* dω))
    directional = dot(gθ, dθ) + dot(gσ, dσ) + dot(gω, dω)
    return _check_directional_difference(violation,
        "$method's gradient along a random direction", summed, sum(terms), directional, tol)
end

const _DIRECTIONAL_STEP = 1.0e-4
const _DIRECTIONAL_MAX_HALVINGS = 16

# Scale of each log-Cholesky coordinate in `ω`: 1 for the logarithmic diagonal
# entries, and row j's standard deviation (the Euclidean norm of row j of L) for
# off-diagonal entries L[j, l] (j > l), which live on that row's natural scale.
# Since sd_j ≥ |L[j, l]|, perturbing L[j, l] by h * sd_j neither overshoots small
# standard deviations nor cancels against a large correlated entry when L[j, j] is
# tiny.
function _omega_direction_scales(layout, ω)
    scales = ones(Float64, length(ω))
    for (k, range) in zip(_omega_family_sizes(layout), _omega_family_ranges(layout))
        c = first(range)
        for j in 1:k
            sd = exp(float(ω[c + j - 1]))
            for l in 1:(j - 1)
                sd = hypot(sd, float(ω[c + l - 1]))
            end
            scale = isfinite(sd) && sd > 0 ? Float64(sd) : 1.0
            for l in 1:(j - 1)
                scales[c + l - 1] = scale
            end
            c += j
        end
    end
    return scales
end

# Compare an analytical directional derivative against a central difference of
# `value_at(t)` at `t = 0`. A passing first difference at `h = _DIRECTIONAL_STEP`
# costs two evaluations. On a mismatch, halve `h` and apply Richardson
# extrapolation `(4 D(h/2) - D(h)) / 3`: a coarse step loses its truncation error
# rapidly (O(h²) for D, O(h⁴) for R), while a wrong gradient keeps its gap once
# the difference converges. Stop as soon as the difference converges away from
# `directional`, hits floating-point cancellation, or stops shrinking.
function _check_directional_difference(violation, label, value_at, center, directional, tol;
        h0 = _DIRECTIONAL_STEP, max_halvings = _DIRECTIONAL_MAX_HALVINGS)
    isfinite(directional) || violation("$label is $directional; expected a finite real")
    agrees(a, b) = isapprox(a, b; rtol = tol, atol = tol)
    h = float(h0)
    up, down = value_at(h), value_at(-h)
    D = (up - down) / (2h)
    if isfinite(D) && agrees(directional, D)
        return nothing
    end
    center_mag = isfinite(center) ? abs(float(center)) : 0.0
    prev_D, prev_h = D, h
    prev_R = nothing
    prev_gap = Inf
    stalls = 0
    best_D, best_h = D, h
    best_prev_D, best_prev_h = NaN, NaN
    best_err = Inf
    for _ in 1:max_halvings
        h /= 2
        up, down = value_at(h), value_at(-h)
        D = (up - down) / (2h)
        if !isfinite(D)
            isfinite(best_D) && break
            best_D, best_h = D, h
            prev_D, prev_h = D, h
            continue
        end
        mag = max(1.0, center_mag, abs(float(up)), abs(float(down)))
        roundoff = eps(mag) / h
        if !isfinite(prev_D)
            best_D, best_h = D, h
            scale = max(1.0, abs(float(directional)), abs(float(D)))
            roundoff <= tol * scale && agrees(directional, D) && return nothing
            prev_D, prev_h = D, h
            continue
        end
        R = (4 * D - prev_D) / 3
        gap = abs(D - prev_D)
        trunc_est = gap / 3
        scale = max(1.0, abs(float(directional)), abs(float(R)), abs(float(D)))
        if roundoff > tol * scale
            break
        end
        if trunc_est < best_err
            best_err = trunc_est
            best_D, best_h = D, h
            best_prev_D, best_prev_h = prev_D, prev_h
        end
        if agrees(directional, D)
            return nothing
        end
        if agrees(directional, R) && prev_R !== nothing && agrees(R, prev_R)
            return nothing
        end
        if trunc_est <= (tol / 4) * scale && !agrees(directional, R)
            break
        end
        if gap >= prev_gap
            stalls += 1
            stalls >= 3 && break
        else
            stalls = 0
        end
        prev_D, prev_h = D, h
        prev_R = R
        prev_gap = gap
    end
    detail = isfinite(best_prev_h) ?
        "gives $best_D at step $best_h ($best_prev_D at step $best_prev_h)" :
        "gives $best_D at step $best_h"
    violation("$label is $directional, but a central difference of its values $detail")
end

# A mode on a kink has no curvature, so no Laplace approximation to compare the
# model's `method` with: say which subjects the check leaves out.
function _smooth_subjects(method, ids, nonsmooth, H)
    any(nonsmooth) || return eachindex(ids), ids, H
    smooth = findall(!, nonsmooth)
    kinked = ids[nonsmooth]
    nchecked = length(smooth)
    @warn "check_protocol: the mode of subject(s) $kinked lies on a kink of the complete-data " *
        "log-density, where it has no curvature and so no Laplace approximation. $method " *
        (nchecked == 0 ? "was not compared with the package's Laplace approximation for any subject" :
            "was compared with the package's Laplace approximation for the other $nchecked " *
            "subject(s) only") * ". Results that use the model's Laplace approximation of the " *
        "subject(s) named here are unchecked."
    return smooth, ids[smooth], _columns(H, smooth)
end

_is_finite_real(x) = x isa Real && isfinite(x)

# The modes behind a model's own Laplace marginals, where it reports them:
# `laplace_conditional_moments` with every family integrated, whose values are
# the same marginals. `nothing` for a model that does not implement it. A subject
# without a finite marginal has no mode either, whatever the hook returns there:
# its column is that of `H`.
function _laplace_hook_modes(violation, model, ids, θ, σ, ω, H, terms, tol)
    args = (model, _families(nlme_layout(model)), ids, θ, σ, ω, H)
    which(laplace_conditional_moments, Tuple{map(typeof, args)...}) ===
        which(laplace_conditional_moments, NTuple{length(args), Any}) && return nothing
    values, modes, _ = laplace_conditional_moments(args...)
    length(values) == _nchains(modes) == length(ids) || violation(
        "laplace_conditional_moments with every family integrated returned " *
        "$(length(values)) values and $(_nchains(modes)) modes for $(length(ids)) subjects")
    for (k, i) in enumerate(ids)
        length(_column(modes, k)) == length(_column(H, k)) || violation(
            "subject $i: laplace_conditional_moments returned a mode of length " *
            "$(length(_column(modes, k))); expected $(length(_column(H, k)))")
        isequal(values[k], terms[k]) ||
            isapprox(values[k], terms[k]; rtol = tol, atol = tol) || violation(
            "subject $i: laplace_conditional_moments with every family integrated gives " *
            "$(values[k]), laplace_marginals_and_gradient gives $(terms[k]); with every " *
            "family integrated both are the subject's Laplace marginal")
    end
    all(_is_finite_real, terms) && return modes
    return _from_columns(H, [_column(_is_finite_real(terms[k]) ? modes : H, k)
        for k in eachindex(ids)])
end

_check_block_shapes(violation, agrees, ::Nothing, layout, subjects) = nothing
function _check_block_shapes(violation, agrees, blocks, layout, subjects)
    length(blocks) == length(subjects) ||
        violation("conditional_loglikelihood_hessian_blocks returned $(length(blocks)) blocks for $(length(subjects)) subjects")
    for (i, B) in zip(subjects, blocks)
        m = _subject_neta(layout, i)
        size(B) == (m, m) || violation("subject $i: η Hessian block has size $(size(B)); expected ($m, $m)")
        agrees(B, B') || violation("subject $i: η Hessian block is not symmetric")
    end
    return nothing
end

_check_subject_hessian(violation, agrees, ::Nothing, model, k, i, θ, σ, η, ℓ, g) = nothing
function _check_subject_hessian(violation, agrees, blocks, model, k, i, θ, σ, η, ℓ, g)
    ℓh, gh, Hi = conditional_loglikelihood_gradient_and_hessian(model, i, θ, σ, η)
    agrees(ℓh, ℓ) || violation("subject $i: conditional_loglikelihood_gradient_and_hessian value $ℓh ≠ $ℓ")
    agrees(gh, g) || violation("subject $i: the gradients of the two derivative methods disagree: $gh vs $g")
    agrees(Hi, blocks[k]) || violation("subject $i: per-subject η Hessian disagrees with its batched block")
    return nothing
end

_check_reference(violation, agrees, ::Nothing, model, i, θ, σ, η, g, block) = nothing
function _check_reference(violation, agrees, reference, model, i, θ, σ, η, g, block)
    gref = DI.gradient(_eta_objective, reference.gradient, η, _eta_contexts(model, i, θ, σ)...)
    agrees(g, gref) || violation("subject $i: η gradient $g disagrees with the reference backend's $gref")
    (block === nothing || reference.hessian === nothing) && return nothing
    Href = DI.hessian(_eta_objective, reference.hessian, η, _eta_contexts(model, i, θ, σ)...)
    agrees(block, Href) || violation("subject $i: η Hessian disagrees with the reference backend's")
    return nothing
end

_check_mu_layout(violation, ::Nothing, layout, n) = nothing
function _check_mu_layout(violation, mr::MuReferencing, layout, n)
    length(mr.design) == n ||
        violation("mu_referencing declares $(length(mr.design)) designs for $n subjects")
    all(j -> 1 <= j <= layout.ntheta, mr.theta_indices) ||
        violation("mu_referencing names θ coordinates $(mr.theta_indices); the layout has 1:$(layout.ntheta)")
    for (i, X) in enumerate(mr.design)
        m = _subject_neta(layout, i)
        size(X, 1) == m || violation("mu_referencing design[$i] has $(size(X, 1)) rows; neta = $m")
    end
    return nothing
end

_check_mu_invariance(violation, agrees, ::Nothing, model, i, θ, σ, η, ℓ) = nothing
function _check_mu_invariance(violation, agrees, mr::MuReferencing, model, i, θ, σ, η, ℓ)
    k = length(mr.theta_indices)
    k == 0 && return nothing
    δ = [0.1 * (-1)^j * j / k for j in 1:k]
    θs = collect(float.(θ))
    θs[mr.theta_indices] .+= δ
    ηs = η - mr.design[i] * δ
    ℓs = conditional_loglikelihood(model, i, θs, σ, ηs)
    agrees(ℓs, ℓ) || violation(
        "subject $i: the conditional log-density changes from $ℓ to $ℓs under the declared mu-referencing " *
        "shift (θ[$(mr.theta_indices)] += δ, η -= X_i δ), so it does not depend on them only through X_i θ + η")
    return nothing
end

_check_observation_model(violation, agrees, ::Nothing, model, i, θ, σ, η, ℓ) = nothing
function _check_observation_model(violation, agrees, ::GaussianObservations, model, i, θ, σ, η, ℓ)
    y = observations(model, i)
    μ, v = observation_moments(model, i, θ, σ, η)
    length(μ) == length(y) == length(v) || violation(
        "subject $i: observation_moments returned $(length(μ)) means and $(length(v)) variances for $(length(y)) observations")
    all(>(0), v) || violation("subject $i: observation_moments returned non-positive variances")
    ℓobs = sum(j -> -(log(2π * v[j]) + (y[j] - μ[j])^2 / v[j]) / 2, eachindex(y); init = zero(ℓ))
    agrees(ℓobs, ℓ) || violation(
        "subject $i: the declared Gaussian observation model gives log-density $ℓobs, conditional_loglikelihood gives $ℓ")
    return nothing
end

# The batched moments and Jacobians against the per-subject moments, and the Jacobians
# along a random direction per subject against a central difference of the batched
# moments: FOCE linearizes with them, so a wrong one gives a wrong objective silently.
function _check_observation_batch(violation, agrees, model, layout, subjects, θ, σ, H, rtol)
    ys = observations(model, subjects)
    parts = observation_moments_and_jacobians(model, subjects, θ, σ, H)
    length(ys) == length(subjects) || violation("batched observations returned $(length(ys)) entries for $(length(subjects)) subjects")
    length(parts) == length(subjects) || violation("batched observation moments and Jacobians returned $(length(parts)) entries for $(length(subjects)) subjects")
    for (k, i) in enumerate(subjects)
        y = observations(model, i)
        agrees(ys[k], y) || violation("subject $i: batched observations disagree with per-subject observations")
        μ, v, Jμ, Jv = parts[k]
        μi, vi = observation_moments(model, i, θ, σ, _eta_column(H, k))
        agrees(μ, μi) && agrees(v, vi) || violation("subject $i: batched observation moments disagree with per-subject moments")
        shape = (length(y), _subject_neta(layout, i))
        size(Jμ) == size(Jv) == shape || violation(
            "subject $i: observation Jacobians have sizes $(size(Jμ)) and $(size(Jv)); expected $shape")
        all(isfinite, Jμ) && all(isfinite, Jv) || violation("subject $i: observation Jacobians contain non-finite entries")
    end
    rng, step, tol = Xoshiro(0), 1.0e-4, max(rtol, 1.0e-5)
    directions = [randn(rng, _subject_neta(layout, i)) for i in subjects]
    moments(t) = observation_moments(model, subjects, θ, σ, _from_columns(H,
        [_column(H, k) .+ (t * step) .* directions[k] for k in eachindex(subjects)]))
    up, down = moments(1), moments(-1)
    for (k, i) in enumerate(subjects), (j, what) in enumerate(("mean", "variance"))
        moment, J = parts[k][j], parts[k][j + 2]
        product, difference = J * directions[k], (up[k][j] - down[k][j]) / 2step
        isapprox(product, difference; rtol = tol,
                atol = tol * maximum(abs, moment; init = 0.0)) || violation(
            "subject $i: the η Jacobian of the observation $(what)s does not match " *
            "observation_moments: along a random direction it gives a change that differs " *
            "from a central difference of the $(what)s by up to " *
            "$(maximum(abs, product - difference))")
    end
    return nothing
end

function _check_population_gradient(violation, agrees, reference, model, i, θ, σ, η, ℓ, layout)
    ℓp, gθ, gσ = conditional_loglikelihood_and_population_gradient(model, i, θ, σ, η)
    agrees(ℓp, ℓ) || violation("subject $i: conditional_loglikelihood_and_population_gradient value $ℓp ≠ $ℓ")
    length(gθ) == layout.ntheta || violation("subject $i: θ gradient has length $(length(gθ))")
    length(gσ) == layout.nsigma || violation("subject $i: σ gradient has length $(length(gσ))")
    reference === nothing && return nothing
    x = vcat(θ, σ)
    gref = DI.gradient(_population_objective, reference.gradient, x,
        DI.Constant(model), DI.Constant(i), DI.Constant(η), DI.Constant(length(θ)))
    agrees(vcat(gθ, gσ), gref) || violation("subject $i: θ/σ gradient disagrees with the reference backend's")
    return nothing
end

# The batched population gradient against the sum of the per-subject ones, where some
# numerical M-step mode would ask for it (SAEM never calls it otherwise, and a model
# that routes every mode per subject need not provide it).
function _check_batch_population_gradient(violation, agrees, model, subjects, θ, σ, H, layout)
    any(mode -> saem_population_gradient_style(model, mode) isa BatchedEvaluation,
        (Val(:online), Val(:score), Val(:mixture))) || return nothing
    ℓ, gθ, gσ = conditional_loglikelihood_sum_and_population_gradient(model, subjects, θ, σ, H)
    ℓ isa Real || violation("conditional_loglikelihood_sum_and_population_gradient returned " *
        "the value $(repr(ℓ)); expected the batch's summed log-density, a real number")
    length(gθ) == layout.ntheta || violation(
        "conditional_loglikelihood_sum_and_population_gradient's θ gradient has length $(length(gθ))")
    length(gσ) == layout.nsigma || violation(
        "conditional_loglikelihood_sum_and_population_gradient's σ gradient has length $(length(gσ))")
    total, sθ, sσ = 0.0, zeros(layout.ntheta), zeros(layout.nsigma)
    for (k, i) in enumerate(subjects)
        a, b, c = conditional_loglikelihood_and_population_gradient(model, i, θ, σ,
            _eta_column(H, k))
        total += a
        sθ .+= b
        sσ .+= c
    end
    agrees(ℓ, total) || violation("conditional_loglikelihood_sum_and_population_gradient " *
        "value $ℓ ≠ $total, the sum of the subjects' conditional_loglikelihood_and_population_gradient values")
    agrees(vcat(gθ, gσ), vcat(sθ, sσ)) || violation(
        "conditional_loglikelihood_sum_and_population_gradient's θ/σ gradient " *
        "$(vcat(gθ, gσ)) ≠ $(vcat(sθ, sσ)), the sum of the subjects' population gradients")
    return nothing
end
