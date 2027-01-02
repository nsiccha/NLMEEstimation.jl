using NLMEEstimation
import NLMEEstimation as NE
using LinearAlgebra
import ForwardDiff
using Random
using Test
import Optim

# Empirical Bayes modes on kinks of a piecewise-smooth complete-data density
# (NLMEEstimation 0.2.10, snag `empirical-bayes-8e0ba5a2`): there the gradient does
# not vanish and the smooth solvers stop with no step accepted.

# ℓ_i(η) = -c|y_i - η₁|, one Laplace-distributed observation per subject; with the
# unit prior the mode is the kink η₁ = y_i whenever |y_i| < c. `calls` counts
# per-subject evaluations, `batches` the subjects in each batched gradient call.
struct LaplaceObservation
    y::Vector{Float64}
    c::Float64
    hessian::Bool
end
NE.nsubjects(m::LaplaceObservation) = length(m.y)
NE.nlme_layout(::LaplaceObservation) = NLMELayout(0, 0, [1])
NE.conditional_loglikelihood(m::LaplaceObservation, i, θ, σ, η) = -m.c * abs(m.y[i] - η[1])
NE.conditional_loglikelihood_and_gradient(m::LaplaceObservation, i, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η), [m.c * sign(m.y[i] - η[1])])
NE.conditional_loglikelihood_gradient_and_hessian(m::LaplaceObservation, i, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., zeros(1, 1))
NE.provides_eta_hessian(m::LaplaceObservation) = m.hessian

# Two effects, ℓ_i(η) = -c|η₁ - η₂²/2 - y_i| + bη₂ - D(η₂ - 1)²/2: the kink is the
# parabola η₁ = η₂²/2 + y_i, and the mode lies on it away from where a search first
# meets it, so a point where the smooth search stalls still has an ascent direction
# along the kink.
struct KinkedRidge
    y::Vector{Float64}
    c::Float64
    b::Float64
    D::Float64
    hessian::Bool
end
KinkedRidge(y; hessian = true) = KinkedRidge(y, 2.0, 0.5, 1.0, hessian)
NE.nsubjects(m::KinkedRidge) = length(m.y)
NE.nlme_layout(::KinkedRidge) = NLMELayout(0, 0, [2])
ridge(m, i, η) = η[1] - η[2]^2 / 2 - m.y[i]
NE.conditional_loglikelihood(m::KinkedRidge, i, θ, σ, η) =
    -m.c * abs(ridge(m, i, η)) + m.b * η[2] - m.D * (η[2] - 1)^2 / 2
function NE.conditional_loglikelihood_and_gradient(m::KinkedRidge, i, θ, σ, η)
    s = sign(ridge(m, i, η))
    return NE.conditional_loglikelihood(m, i, θ, σ, η), [-m.c * s, m.c * s * η[2] + m.b - m.D * (η[2] - 1)]
end
function NE.conditional_loglikelihood_gradient_and_hessian(m::KinkedRidge, i, θ, σ, η)
    s = sign(ridge(m, i, η))
    return NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., [0.0 0.0; 0.0 m.c * s - m.D]
end
NE.provides_eta_hessian(m::KinkedRidge) = m.hessian

# The exact mode of a KinkedRidge subject with unit prior variances: on the kink,
# maximizing over η₂ alone.
function ridge_mode(m::KinkedRidge, i)
    along(e) = (e1 = e^2 / 2 + m.y[i]; m.b * e - m.D * (e - 1)^2 / 2 - (e1^2 + e^2) / 2)
    e = Optim.minimizer(Optim.optimize(e -> -along(e), -3.0, 3.0, Optim.Brent(); abs_tol = 1.0e-14))
    return [e^2 / 2 + m.y[i], e]
end

# A batched view of a per-subject model that records how many subjects each call lists.
struct Batched{M}
    inner::M
    batches::Vector{Int}
end
Batched(inner) = Batched(inner, Int[])
NE.evaluation_style(::Batched) = BatchedEvaluation()
NE.nsubjects(m::Batched) = nsubjects(m.inner)
NE.nlme_layout(m::Batched) = nlme_layout(m.inner)
NE.provides_eta_hessian(m::Batched) = provides_eta_hessian(m.inner)
NE.conditional_loglikelihoods(m::Batched, subjects, θ, σ, H) =
    [conditional_loglikelihood(m.inner, i, θ, σ, view(H, :, k)) for (k, i) in enumerate(subjects)]
function NE.conditional_loglikelihoods_and_gradients(m::Batched, subjects, θ, σ, H)
    push!(m.batches, length(subjects))
    parts = [conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, H[:, k]) for (k, i) in enumerate(subjects)]
    return first.(parts), reduce(hcat, last.(parts))
end
NE.conditional_loglikelihood_hessian_blocks(m::Batched, subjects, θ, σ, H) =
    [last(conditional_loglikelihood_gradient_and_hessian(m.inner, i, θ, σ, H[:, k])) for (k, i) in enumerate(subjects)]

# A Gaussian observation whose mean has a kink: y_i ~ N(-s|η₁|, 1), y_i > 0, so the
# complete-data density's mode is the kink η₁ = 0.
struct KinkedMean
    y::Vector{Float64}
    s::Float64
end
NE.nsubjects(m::KinkedMean) = length(m.y)
NE.nlme_layout(::KinkedMean) = NLMELayout(0, 0, [1])
NE.observation_model(::KinkedMean) = GaussianObservations()
NE.observations(m::KinkedMean, i) = [m.y[i]]
NE.observation_moments(m::KinkedMean, i, θ, σ, η) = ([-m.s * abs(η[1])], [1.0])
NE.observation_moments_and_jacobians(m::KinkedMean, i, θ, σ, η) =
    ([-m.s * abs(η[1])], [1.0], fill(-m.s * sign(η[1]), 1, 1), zeros(1, 1))
NE.conditional_loglikelihood(m::KinkedMean, i, θ, σ, η) = -(m.y[i] + m.s * abs(η[1]))^2 / 2 - log(2π) / 2
NE.conditional_loglikelihood_and_gradient(m::KinkedMean, i, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η), [-(m.y[i] + m.s * abs(η[1])) * m.s * sign(η[1])])
NE.conditional_loglikelihood_gradient_and_hessian(m::KinkedMean, i, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., fill(-m.s^2, 1, 1))
NE.provides_eta_hessian(::KinkedMean) = true

# Throws a DomainError beyond `limit` above each subject's kink.
struct RightBounded
    inner::LaplaceObservation
    limit::Float64
end
NE.nsubjects(m::RightBounded) = nsubjects(m.inner)
NE.nlme_layout(m::RightBounded) = nlme_layout(m.inner)
check_domain(m::RightBounded, i, η) =
    η[1] > m.inner.y[i] + m.limit && throw(DomainError(η[1], "outside the model's domain"))
NE.conditional_loglikelihood(m::RightBounded, i, θ, σ, η) =
    (check_domain(m, i, η); conditional_loglikelihood(m.inner, i, θ, σ, η))
NE.conditional_loglikelihood_and_gradient(m::RightBounded, i, θ, σ, η) =
    (check_domain(m, i, η); conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η))
NE.conditional_loglikelihood_gradient_and_hessian(m::RightBounded, i, θ, σ, η) =
    (check_domain(m, i, η); conditional_loglikelihood_gradient_and_hessian(m.inner, i, θ, σ, η))
NE.provides_eta_hessian(::RightBounded) = true

# A ragged layout: family 1 is a KinkedRidge pair, family 2 smooth units with one
# observation y_u ~ N(η_u, 1) each.
struct RaggedRidge
    layout::RaggedNLMELayout
    ridge::KinkedRidge
    units::Vector{Vector{Float64}}
end
NE.nsubjects(::RaggedRidge) = 3
NE.nlme_layout(m::RaggedRidge) = m.layout
NE.conditional_loglikelihood(m::RaggedRidge, i, θ, σ, η) =
    conditional_loglikelihood(m.ridge, i, θ, σ, η[1:2]) - sum(abs2, η[3:end] - m.units[i]; init = 0.0) / 2
function NE.conditional_loglikelihood_and_gradient(m::RaggedRidge, i, θ, σ, η)
    _, g = conditional_loglikelihood_and_gradient(m.ridge, i, θ, σ, η[1:2])
    return NE.conditional_loglikelihood(m, i, θ, σ, η), [g; m.units[i] - η[3:end]]
end
function NE.conditional_loglikelihood_gradient_and_hessian(m::RaggedRidge, i, θ, σ, η)
    _, _, Hr = conditional_loglikelihood_gradient_and_hessian(m.ridge, i, θ, σ, η[1:2])
    n = length(η)
    Hk = zeros(n, n)
    Hk[1:2, 1:2] = Hr
    Hk[3:n, 3:n] = -I(n - 2)
    return NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., Hk
end
NE.provides_eta_hessian(::RaggedRidge) = true

# A model with its own Laplace approximation and a kink: with η = (s, u),
# ℓ_i(η) = min(θu + s, b_i - u) - s²/2. Where b_i is large the mode lies on the first
# piece, which with the prior is quadratic, so its Laplace approximation is exact and
# closed; where b_i is small the mode lies on the kink. The model's search is a smooth
# one that knows the first piece alone: at a kinked subject its mode is not a mode, and
# there `total` doubles the values it differentiates, so its gradient is not that of its
# values either. For negative controls `shift` distorts the values and `scale` the
# gradients of every subject, `inflate` the covariances. `integrated` names the
# families: 1 is s, 2 is u, with variances exp(2ω₁) and exp(2ω₂). `failed` maps a
# subject whose own search fails to the value it is left with: its mode is then the
# start, or NaN with a NaN value, and a sum with that subject has no gradient.
struct KinkedLaplace{L}
    layout::L
    b::Vector{Float64}
    hook::Bool
    integrated::Vector{Int}
    shift::Float64
    scale::Float64
    inflate::Float64
    failed::Dict{Int, Float64}
end
KinkedLaplace(layout, b; hook = false, integrated = Int[], shift = 0.0, scale = 1.0,
    inflate = 1.0, failed = Dict{Int, Float64}()) =
    KinkedLaplace(layout, b, hook, integrated, shift, scale, inflate, failed)
NE.nsubjects(m::KinkedLaplace) = length(m.b)
NE.nlme_layout(m::KinkedLaplace) = m.layout
NE.provides_eta_hessian(::KinkedLaplace) = true
NE.provides_laplace_gradient(m::KinkedLaplace) = m.hook
NE.integrated_families(m::KinkedLaplace) = m.integrated
on_first(m::KinkedLaplace, i, θ, η) = θ[1] * η[2] + η[1] <= m.b[i] - η[2]
NE.conditional_loglikelihood(m::KinkedLaplace, i, θ, σ, η) =
    min(θ[1] * η[2] + η[1], m.b[i] - η[2]) - η[1]^2 / 2
NE.conditional_loglikelihood_and_gradient(m::KinkedLaplace, i, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η),
        on_first(m, i, θ, η) ? [1 - η[1], θ[1]] : [-η[1], -1.0])
NE.conditional_loglikelihood_gradient_and_hessian(m::KinkedLaplace, i, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., [-1.0 0.0; 0.0 0.0])

# The first piece's Laplace approximation given the entries of η outside F: its value,
# the full η at its mode and the integrated effects' variances.
function first_piece(F, θ, ω, η)
    Ωs, Ωu = exp(2ω[1]), exp(2ω[2])
    value, s, variances = if 1 in F
        P = 1 + 1 / Ωs
        1 / (2P) - (log(Ωs) + log(P)) / 2, 1 / P, [1 / P]
    else
        η[1] - η[1]^2 / 2, η[1], typeof(1 / Ωs)[]
    end
    return value + θ[1]^2 * Ωu / 2, [s, θ[1] * Ωu], [variances; Ωu]
end
kinked_at(m::KinkedLaplace, F, i, θ, ω, η) = !on_first(m, i, θ, first_piece(F, θ, ω, η)[2])

NE.laplace_conditionals(m::KinkedLaplace, F, subjects, θ, σ, ω, H) =
    [get(m.failed, i, first_piece(F, θ, ω, NE._eta_column(H, k))[1] + m.shift)
        for (k, i) in enumerate(subjects)]
function NE.laplace_conditionals_and_gradients(m::KinkedLaplace, F, subjects, θ, σ, ω, H)
    G = [begin
        η = NE._eta_column(H, k)
        weight = kinked_at(m, F, i, θ, ω, η) ? 2 : 1
        [1 in F ? 0.0 : weight * m.scale * (1 - η[1]), 0.0]
    end for (k, i) in enumerate(subjects)]
    return NE.laplace_conditionals(m, F, subjects, θ, σ, ω, H), NE._eta_batch(m.layout, G)
end
function NE.laplace_conditional_moments(m::KinkedLaplace, F, subjects, θ, σ, ω, H)
    pieces = [first_piece(F, θ, ω, NE._eta_column(H, k)) for k in eachindex(subjects)]
    modes = [haskey(m.failed, i) ? NE._eta_column(H, k) .+ (isnan(m.failed[i]) ? NaN : 0.0) :
        pieces[k][2] for (k, i) in enumerate(subjects)]
    return NE.laplace_conditionals(m, F, subjects, θ, σ, ω, H), NE._eta_batch(m.layout, modes),
        [[fill(m.inflate * v, 1, 1) for v in p[3]] for p in pieces]
end
function NE.laplace_conditionals_and_population_gradient(m::KinkedLaplace, F, subjects, θ, σ, ω, H)
    weights = [kinked_at(m, F, i, θ, ω, NE._eta_column(H, k)) ? 2 : 1
        for (k, i) in enumerate(subjects)]
    total(x) = sum(weights[k] * first_piece(F, x[1:1], x[2:3], NE._eta_column(H, k))[1]
        for k in eachindex(subjects))
    g = m.scale .* ForwardDiff.gradient(total, vcat(θ, ω))
    any(i -> haskey(m.failed, i), subjects) && fill!(g, NaN)
    return NE.laplace_conditionals(m, F, subjects, θ, σ, ω, H), g[1:1], Float64[], g[2:3]
end

const METHODS = (NewtonEBE(), QuasiNewtonEBE())

@testset "modes at kinks" begin
    @testset "a Laplace observation: the mode is the kink" begin
        y = [0.5, -0.3, 0.9]
        for hessian in (true, false), method in METHODS
            hessian || method isa QuasiNewtonEBE || continue
            model = LaplaceObservation(y, 1.0, hessian)
            r = empirical_bayes(model, Float64[], Float64[], [0.0]; method)
            @test all(r.converged)
            @test all(r.nonsmooth)
            @test vec(r.modes) ≈ y atol = 1.0e-8
            @test all(<(1.0e-6), r.gradient_norm)
            # Without the kink phase, as before 0.2.10: no mode, with the same error.
            err = try
                empirical_bayes(model, Float64[], Float64[], [0.0]; method,
                    options = EBEOptions(nonsmooth = false))
            catch e
                e
            end
            @test err isa EBEConvergenceError
            @test sort(err.subjects) == 1:3
            @test !any(err.result.nonsmooth)
        end
    end

    @testset "a kink whose mode lies along it" begin
        y = [0.0, 0.3, -0.2]
        for hessian in (true, false), method in METHODS
            hessian || method isa QuasiNewtonEBE || continue
            model = KinkedRidge(y; hessian)
            smooth_only = empirical_bayes(model, Float64[], Float64[], zeros(3); method,
                options = EBEOptions(nonsmooth = false), require_convergence = false)
            @test !any(smooth_only.converged)
            r = empirical_bayes(model, Float64[], Float64[], zeros(3); method)
            @test all(r.converged) && all(r.nonsmooth)
            for k in 1:3
                truth = ridge_mode(model, k)
                @test maximum(abs, r.modes[:, k] - truth) < 1.0e-5
                f(η) = complete_data_loglikelihood(model, k, Float64[], Float64[], zeros(3), η)
                @test f(truth) - f(r.modes[:, k]) < 1.0e-9
            end
            # The kink is not a mode where the smooth search stopped on it.
            @test maximum(abs, smooth_only.modes - r.modes) > 1.0e-3 || method isa QuasiNewtonEBE
            @test r.hessians === nothing || length(r.hessians) == 3
        end
    end

    @testset "lockstep: the stalled subjects share batched calls" begin
        y = [0.0, 0.3, -0.2]
        batched = Batched(KinkedRidge(y))
        r = empirical_bayes(batched, Float64[], Float64[], zeros(3); method = NewtonEBE())
        single = empirical_bayes(KinkedRidge(y), Float64[], Float64[], zeros(3); method = NewtonEBE())
        @test all(r.nonsmooth)
        @test r.modes ≈ single.modes atol = 1.0e-12
        @test count(>(1), batched.batches) > length(batched.batches) / 2
    end

    @testset "ragged layout" begin
        y = [0.0, 0.3, -0.2]
        units = [Float64[], [1.0, -2.0], [0.5]]
        layout = RaggedNLMELayout(ntheta = 0, nsigma = 0, family_sizes = [2, 1],
            subject_families = [[1], [1, 2, 2], [1, 2]])
        ridgepart = KinkedRidge(y)
        model = RaggedRidge(layout, ridgepart, units)
        ω = omega_parameters(layout, [Matrix(1.0I, 2, 2), ones(1, 1)])
        for method in METHODS
            r = empirical_bayes(model, Float64[], Float64[], ω; method)
            @test r isa RaggedEBEResult
            @test all(r.converged) && all(r.nonsmooth)
            for k in 1:3
                @test maximum(abs, r.modes[k][1:2] - ridge_mode(ridgepart, k)) < 1.0e-5
                @test r.modes[k][3:end] ≈ units[k] ./ 2 atol = 1.0e-5
            end
        end
    end

    @testset "trial points outside the model's domain" begin
        model = RightBounded(LaplaceObservation([0.5, 0.2], 1.0, true), 0.02)
        for method in METHODS
            r = empirical_bayes(model, Float64[], Float64[], [0.0]; method)
            @test all(r.converged) && all(r.nonsmooth)
            @test vec(r.modes) ≈ [0.5, 0.2] atol = 1.0e-8
        end
    end

    @testset "curvature at a kink is refused by name" begin
        model = LaplaceObservation([0.5, 0.0, 0.9], 1.0, true)
        r = empirical_bayes(model, Float64[], Float64[], [0.0]; subjects = [1, 3])
        @test all(r.nonsmooth)
        err = try
            ebe_covariances(r)
        catch e
            e
        end
        @test err isa NonsmoothModeError
        @test err.subjects == [1, 3]
        @test occursin("kink", sprint(showerror, err))
        for approximation in (ImportanceSampling(draws = 50), AdaptiveGaussHermite(nodes = 1))
            err = try
                marginal_loglikelihood(model, Float64[], Float64[], [0.0]; subjects = [1, 3], approximation)
            catch e
                e
            end
            @test err isa NonsmoothModeError
            @test err.subjects == [1, 3]
            @test occursin(string(nameof(typeof(approximation))), sprint(showerror, err))
        end
        # A Gaussian observation whose mean has the kink: FOCE(I) and CWRES refuse it,
        # and FOCE(I)'s search scores such a point as infeasible.
        kinked = KinkedMean([1.0, 2.0], 1.0)
        r = empirical_bayes(kinked, Float64[], Float64[], [0.0]; η0 = [0.3 -0.4])
        @test all(r.nonsmooth)
        @test vec(r.modes) ≈ [0.0, 0.0] atol = 1.0e-8
        @test_throws NonsmoothModeError focei_evaluate(kinked, Float64[], Float64[], [0.0]; η0 = [0.3 -0.4])
        @test_throws NonsmoothModeError residual_diagnostics(kinked, Float64[], Float64[], [0.0];
            η0 = [0.3 -0.4], replicates = 0)
    end

    @testset "check_protocol leaves kinked subjects out of the Laplace comparison" begin
        θ, σ, ω = [0.8], Float64[], [log(0.9), log(1.1)]
        b = [50.0, 0.5, 60.0, 0.4]   # subjects 2 and 4 have their mode on the kink
        for layout in (NLMELayout(1, 0, [1, 1]), RaggedNLMELayout(ntheta = 1, nsigma = 0,
                family_sizes = [1, 1], subject_families = [[1, 2] for _ in b]))
            r = empirical_bayes(KinkedLaplace(layout, b), θ, σ, ω)
            @test r.subjects[r.nonsmooth] == [2, 4]
            # The hook of a covariance step; SAEM with u integrated, given s; with both.
            for kw in ((; hook = true), (; integrated = [2]), (; integrated = [1, 2]))
                model(; more...) = KinkedLaplace(layout, b; kw..., more...)
                check(m; kwargs...) = check_protocol(m, θ, σ, ω; kwargs...)
                # Named, and the others are compared: one warning, no error.
                @test (@test_logs (:warn, r"subject\(s\) \[2, 4\].*the other 2 subject\(s\) only") check(model()))
                # In a batch that is not 1:n the names are still the model's subjects.
                @test (@test_logs (:warn, r"subject\(s\) \[4\].*the other 1 subject\(s\) only") check(
                    model(); subjects = [4, 3]))
                @test (@test_logs (:warn, r"subject\(s\) \[4, 2\].*the other 2 subject\(s\) only") check(
                    model(); subjects = [4, 3, 2, 1]))
                @test (@test_logs (:warn, r"subject\(s\) \[2, 4\].*not compared.*for any subject") check(
                    model(); subjects = [2, 4]))
                # Without a kinked subject nothing is left out and nothing is said.
                @test (@test_logs check(model(); subjects = [1, 3]))
                # The smooth subjects' values, gradients and moments are still checked.
                wrong = haskey(kw, :hook) ? ((; shift = 1e-3), (; scale = 1.01)) :
                    ((; shift = 1e-3), (; scale = 1.01), (; inflate = 1.01))
                for distortion in wrong
                    @test_logs (:warn,) @test_throws ProtocolViolation check(model(; distortion...))
                end
            end
        end

        # Subject 1 has no family 2. A kink in the restricted search has to
        # be mapped back to the batch position, even across that gap.
        layout = RaggedNLMELayout(1, 0, [1, 1], [[1, 1], [1, 2], [1, 2], [1, 2]])
        m = KinkedLaplace(layout, b)
        ids = [3, 1, 4, 2]
        H = [zeros(2) for _ in ids]
        values, _, covs, nonsmooth = NE._conditioned_laplace(m, [2], ids, θ, σ, ω, H)
        @test ids[nonsmooth] == [4, 2]
        @test isempty(covs[2])
        @test values[2] == conditional_loglikelihood(m, 1, θ, σ, H[2])
        absent = NE._conditioned_laplace(m, [2], [1], θ, σ, ω, H[2:2])
        @test last(absent) == [false]
    end

    @testset "check_protocol names the subjects a model's own Laplace search failed at" begin
        # Snag in-nlmeestimatio-cda173e0: both hooks left -Inf and the start they were
        # given, and the check called that start "not a mode".
        θ, σ, ω = [0.8], Float64[], [log(0.9), log(1.1)]
        b = [50.0, 0.5, 60.0, 0.4]   # subjects 2 and 4 have their mode on the kink
        for layout in (NLMELayout(1, 0, [1, 1]), RaggedNLMELayout(ntheta = 1, nsigma = 0,
                family_sizes = [1, 1], subject_families = [[1, 2] for _ in b])), value in (-Inf, NaN)
            check(failed; kwargs...) = check_protocol(KinkedLaplace(layout, b; hook = true,
                failed = Dict(i => value for i in failed)), θ, σ, ω; kwargs...)
            message(failed; kwargs...) = try
                check(failed; kwargs...)
                ""
            catch e
                e isa ProtocolViolation || rethrow()
                e.message
            end
            # Every smooth subject without a value is named, by the model's own index.
            for (failed, subjects, named) in (([1], 1:4, [1]), (1:4, 1:4, [1, 3]), ([3], [4, 3], [3]))
                text = @test_logs (:warn, r"lies on a kink") message(failed; subjects)
                @test occursin("no finite value for subject(s) $named, but $(fill(value, length(named)))", text)
                @test !occursin("is not a mode", text)
            end
            # A failed subject on a kink is left out with the others there.
            @test (@test_logs (:warn, r"subject\(s\) \[2, 4\].*the other 2 subject\(s\) only") check([2]))
            @test (@test_logs (:warn, r"subject\(s\) \[2, 4\].*not compared.*for any subject") check(
                [2, 4]; subjects = [2, 4]))
        end
    end

    @testset "the hull weights" begin
        rng = Xoshiro(7)
        for _ in 1:30
            m, n = rand(rng, 2:9), rand(rng, 1:6)
            P = randn(rng, n, m) .+ randn(rng, n)
            e = rand(rng) < 0.5 ? zeros(m) : abs.(randn(rng, m))
            Q = P' * P
            λ = NE._hull_weights(Q, e)
            @test all(>=(0), λ) && sum(λ) ≈ 1
            # Optimality: no vertex lowers ½λᵀQλ + eᵀλ to first order.
            gradient = Q * λ + e
            @test minimum(gradient) >= dot(λ, gradient) - 1.0e-10 * max(1, maximum(abs, Q))
        end
    end

    @testset "the restricted smallest eigenvalue" begin
        rng = Xoshiro(8)
        for _ in 1:20
            n, v = rand(rng, 2:12), rand(rng, 0:2)
            A = Symmetric(randn(rng, n, n))
            V = Matrix(qr(randn(rng, n, v)).Q)[:, 1:v]
            U = nullspace(V')
            products = (js, vs) -> [A * w for w in vs]
            μ = only(NE._restricted_min_eigenvalues(products, [V], [n], 36))
            @test μ ≈ eigmin(Symmetric(U' * A * U)) atol = 1.0e-8
        end
        @test only(NE._restricted_min_eigenvalues((js, vs) -> vs, [Matrix(1.0I, 2, 2)], [2], 36)) == Inf
    end
end
