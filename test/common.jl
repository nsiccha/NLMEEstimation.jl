# Shared fixtures: the reference model on simulated data and on R's Theoph data, a
# batched joint-program view of it, and the brute-force joint-optimization reference
# for the EBEs. The large joint oracle uses ForwardDiff; production paths use Enzyme.
module TestCommon

using NLMEEstimation
using NLMEEstimation.ReferenceModels
import NLMEEstimation as NE
import DifferentiationInterface as DI
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff
import Enzyme
import ForwardDiff
using DelimitedFiles
using LinearAlgebra
using Random
using SparseArrays: sparse
import Optim

export θ_SIM, σ_SIM, Ω_SIM, simulated_model, θ_THEOPH, σ_THEOPH, Ω_THEOPH, theoph_model,
    JointView, joint_reference, joint_logdensity, joint_conditional, REVERSE, RUNTIME_REVERSE, RUNTIME_HESSIAN, JOINT_HESSIAN,
    LinearGrowth, GROWTH_LAYOUT, growth_model, growth_exact, growth_exact_subject, LaplaceHooked,
    ModeHooked,
    RaggedOccasions, occasions_model, occasions_exact, occasions_exact_subject,
    occasions_exact_nested, occasions_unit_posterior, DoubleWell, SteepWell, GradientOnly,
    SparseDeclared, NestedWells, nested_wells, QuadraticEta, occasions_pattern, occasions_sparse, OccasionsBlocks, PoissonOccasions,
    poisson_model, poisson_sparse, poisson_exact, LinearIntegrated, Lockstep,
    gradient_batches, BoundedFirst, louis_information

# These fixtures estimate every coordinate. Read Louis's information and score
# before covariance_step tries to invert the noisy information matrix.
function louis_information(model, x, approximation::LouisInformation, rng)
    layout = nlme_layout(model)
    nθ = layout.ntheta
    nθσ = nθ + layout.nsigma
    split(y) = (y[1:nθ], y[nθ+1:nθσ], y[nθσ+1:end])
    prepared = NE._prepare_marginal(approximation, model, split(x)..., nothing, nothing, rng)
    lp = population_logprior(model, split(x)...)
    R, _, _, gradient = NE._covariance_matrices(prepared, split, x, eachindex(x),
        1e-3, :r, lp, prepared.subjects, model, nothing)
    return (; R, gradient)
end

# The promised configuration: Enzyme reverse mode with static activity analysis (DI
# selects forward-over-reverse for Hessians of `AutoEnzyme()`). The package's own
# code and the reference model are tested with it.
const REVERSE = AutoEnzyme()
# Test fixtures written as plain Julia that Enzyme's static activity analysis cannot
# prove (closures and comprehensions mixing constant model data with active η:
# `JointView`, the coupled negative control, the joint reference) declare Enzyme's
# documented runtime-activity mode. The same backends serve as an independently
# configured reference for the promised path.
const RUNTIME_REVERSE = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
const RUNTIME_HESSIAN = DI.SecondOrder(AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward)), RUNTIME_REVERSE)
# An independent joint-Hessian oracle uses forward-mode AD over all subjects.
# Enzyme's forward-over-reverse compiler on Julia prereleases can fail on this
# large reference expression even when the package's per-subject Hessians work.
const JOINT_HESSIAN = AutoForwardDiff()

const θ_SIM = [log(1.5), log(2.8), log(32.0), 0.75]
const σ_SIM = [log(0.3), log(0.1)]
const Ω_SIM = Matrix(Diagonal([0.4, 0.3, 0.2] .^ 2))

function simulated_model(; seed = 11, nsubjects = 24, Ω = Ω_SIM, eta_blocks = [1, 1, 1])
    subjects, η = simulate_one_compartment_oral(Xoshiro(seed), θ_SIM, σ_SIM, Ω; nsubjects)
    return OneCompartmentOral(subjects; backend = REVERSE, eta_blocks), η
end

# One η per subject, ℓ_i(η) = -(η² - a)²/4 + b_i η, with closed-form derivatives, for
# either layout. With a unit prior variance and a > 1 the complete-data density is
# convex near η = 0 and concave at its maximum, so the Newton step does not exist at
# a start near 0.
struct DoubleWell{L}
    layout::L
    a::Float64
    b::Vector{Float64}
end
NE.nsubjects(m::DoubleWell) = length(m.b)
NE.nlme_layout(m::DoubleWell) = m.layout
NE.conditional_loglikelihood(m::DoubleWell, i, θ, σ, η) = -(η[1]^2 - m.a)^2 / 4 + m.b[i] * η[1]
NE.conditional_loglikelihood_and_gradient(m::DoubleWell, i, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η), [-(η[1]^2 - m.a) * η[1] + m.b[i]])
NE.conditional_loglikelihood_gradient_and_hessian(m::DoubleWell, i, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., fill(m.a - 3 * η[1]^2, 1, 1))
NE.provides_eta_hessian(::DoubleWell) = true

# Two η per subject, a steep concave coordinate and a double well,
# ℓ_i(η) = -D(η₁ - c)²/2 - (η₂² - a)²/4 + b_i η₂, for either layout. With unit prior
# variances, a > 1 and a small |b_i|, a start with η₂ at or near 0 lies at or next to
# a saddle point of the complete-data density, which curves upward along η₂ with
# curvature a - 1. A Levenberg–Marquardt step (-H + λI)⁻¹g whose λ scales with the
# steep curvature D leaves that saddle only by a factor λ/(λ - a + 1) per iteration.
struct SteepWell{L}
    layout::L
    D::Float64
    a::Float64
    b::Vector{Float64}
    c::Float64
end
NE.nsubjects(m::SteepWell) = length(m.b)
NE.nlme_layout(m::SteepWell) = m.layout
NE.conditional_loglikelihood(m::SteepWell, i, θ, σ, η) =
    -m.D * (η[1] - m.c)^2 / 2 - (η[2]^2 - m.a)^2 / 4 + m.b[i] * η[2]
NE.conditional_loglikelihood_and_gradient(m::SteepWell, i, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η), [-m.D * (η[1] - m.c), -(η[2]^2 - m.a) * η[2] + m.b[i]])
NE.conditional_loglikelihood_gradient_and_hessian(m::SteepWell, i, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., [-m.D 0.0; 0.0 m.a - 3 * η[2]^2])
NE.provides_eta_hessian(::SteepWell) = true

# A gradient-only view of a per-subject model with closed-form gradients (such as
# `DoubleWell` or `SteepWell`): the same values and gradients, no Hessian blocks.
struct GradientOnly{M}
    inner::M
end
NE.nsubjects(m::GradientOnly) = NE.nsubjects(m.inner)
NE.nlme_layout(m::GradientOnly) = NE.nlme_layout(m.inner)
NE.conditional_loglikelihood(m::GradientOnly, i, θ, σ, η) = NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::GradientOnly, i, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.provides_eta_hessian(::GradientOnly) = false

# Gradients only, with no declared pattern: a subject effect η₁ and n units, where
# unit j adds -w_j(η₁ + η_{1+j})²/2 with its information w_j spread log-uniformly over
# `information`. The units in `wells[i]` are pairs (p, q) outside that sum: with
# u = (η_p + η_q)/√2 and v = (η_p - η_q)/√2 they add -(u² - a)²/4 - Dv²/2, so with unit
# prior variances, a > 1 and D > a, η = 0 is a saddle whose upward direction u the
# Hessian's diagonal does not show. `calls` counts per-subject evaluations.
struct NestedWells
    information::Vector{Vector{Float64}}
    wells::Vector{Vector{Tuple{Int, Int}}}
    a::Float64
    D::Float64
    calls::Base.RefValue{Int}
end
function nested_wells(; units, wells, information = (0.1, 1.0e4), a = 2.0, D = 20.0)
    lo, hi = information
    information = map(eachindex(units)) do i
        w = exp.(range(log(lo), log(hi); length = units[i]))
        shuffle!(Xoshiro(i), w)
        w[reduce(vcat, [[p, q] for (p, q) in wells[i]]; init = Int[])] .= 0.0
        w
    end
    return NestedWells(information, wells, a, D, Ref(0))
end
NE.nsubjects(m::NestedWells) = length(m.information)
NE.nlme_layout(m::NestedWells) = RaggedNLMELayout(0, 0, [1, 1],
    [[1; fill(2, length(w))] for w in m.information])
NE.provides_eta_hessian(::NestedWells) = false
function NE.conditional_loglikelihood_and_gradient(m::NestedWells, i, θ, σ, η)
    m.calls[] += 1
    w = m.information[i]
    r = η[1] .+ view(η, 2:length(η))
    value = -sum(w .* r .^ 2) / 2
    g = zeros(eltype(η), length(η))
    g[1] = -sum(w .* r)
    g[2:end] = -w .* r
    for (p, q) in m.wells[i]
        u, v = (η[1 + p] + η[1 + q]) / sqrt(2), (η[1 + p] - η[1 + q]) / sqrt(2)
        value += -(u^2 - m.a)^2 / 4 - m.D * v^2 / 2
        gu, gv = -(u^2 - m.a) * u, -m.D * v
        g[1 + p] += (gu + gv) / sqrt(2)
        g[1 + q] += (gu - gv) / sqrt(2)
    end
    return value, g
end
NE.conditional_loglikelihood(m::NestedWells, i, θ, σ, η) =
    first(NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η))

# Gradients only, ℓ(η) = ηᵀMη/2 for one subject per matrix.
struct QuadraticEta
    M::Vector{Matrix{Float64}}
end
NE.nsubjects(m::QuadraticEta) = length(m.M)
NE.nlme_layout(m::QuadraticEta) = NLMELayout(0, 0, [size(first(m.M), 1)])
NE.provides_eta_hessian(::QuadraticEta) = false
NE.conditional_loglikelihood_and_gradient(m::QuadraticEta, i, θ, σ, η) =
    (dot(η, m.M[i] * η) / 2, m.M[i] * η)
NE.conditional_loglikelihood(m::QuadraticEta, i, θ, σ, η) =
    first(NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η))

# A model with gradients only that declares its η Hessian pattern
# (`eta_hessian_sparsity`): `pattern(i)` gives subject i's. Everything else is the
# inner model's.
struct SparseDeclared{M, F}
    inner::M
    pattern::F
end
NE.nsubjects(m::SparseDeclared) = NE.nsubjects(m.inner)
NE.nlme_layout(m::SparseDeclared) = NE.nlme_layout(m.inner)
NE.mu_referencing(m::SparseDeclared) = NE.mu_referencing(m.inner)
NE.conditional_loglikelihood(m::SparseDeclared, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::SparseDeclared, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_population_gradient(m::SparseDeclared, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_population_gradient(m.inner, i, θ, σ, η)
NE.provides_eta_hessian(::SparseDeclared) = false
NE.eta_hessian_sparsity(m::SparseDeclared, i) = m.pattern(i)

# Typical-value parameters of the standard one-compartment Theoph fit (no weight
# effect), additive error.
const θ_THEOPH = [log(1.57), log(2.75), log(31.5), 0.0]
const σ_THEOPH = [log(0.7)]
const Ω_THEOPH = Matrix(Diagonal([0.6, 0.26, 0.14] .^ 2))

function theoph_model()
    data, header = readdlm(joinpath(@__DIR__, "data", "theoph.csv"), ','; header = true)
    col(name) = data[:, findfirst(==(name), vec(header))]
    id, wt, dose, time, conc = col("Subject"), col("Wt"), col("Dose"), col("Time"), col("conc")
    subjects = map(sort(unique(id))) do s
        rows = findall(==(s), id)
        PKSubject(dose[rows[1]] * wt[rows[1]], wt[rows[1]], time[rows], conc[rows])
    end
    return OneCompartmentOral(subjects; backend = REVERSE, error_model = AdditiveError())
end

# A joint-program view of a per-subject model, shaped like a BRM/RK backend: it
# declares BatchedEvaluation and implements only the batched log-density, by placing
# the requested subjects' η into a full N-subject matrix (other subjects at zero) and
# evaluating every subject. `hessian_backend = nothing` makes it gradient-only.
# `calls` counts batched evaluations.
struct JointView{M, B, HB}
    inner::M
    backend::B
    hessian_backend::HB
    calls::Base.RefValue{Int}
end
JointView(inner; backend = RUNTIME_REVERSE, hessian_backend = RUNTIME_HESSIAN) =
    JointView(inner, backend, hessian_backend, Ref(0))
NE.evaluation_style(::JointView) = BatchedEvaluation()
NE.nsubjects(v::JointView) = nsubjects(v.inner)
NE.nlme_layout(v::JointView) = nlme_layout(v.inner)
NE.ad_backend(v::JointView) = v.backend
NE.hessian_ad_backend(v::JointView) = v.hessian_backend
function NE.conditional_loglikelihoods(v::JointView, subjects, θ, σ, H)
    v.calls[] += 1
    n = nsubjects(v.inner)
    # Scalar scatter avoids Julia 1.13 Enzyme's unsupported indexed slice write.
    full = zeros(eltype(H), size(H, 1), n)
    for (k, i) in enumerate(subjects), r in axes(H, 1)
        full[r, i] = H[r, k]
    end
    all = [conditional_loglikelihood(v.inner, i, θ, σ, view(full, :, i)) for i in 1:n]
    return all[subjects]
end

# The joint complete-data log-density over every subject's η, stacked in x.
function joint_logdensity(x, model, θ, σ, prior, m)
    n = nsubjects(model)
    return sum(i -> complete_data_loglikelihood(model, i, θ, σ, prior, x[((i - 1) * m + 1):(i * m)]), 1:n)
end
_negative_joint(x, model, θ, σ, prior, m) = -joint_logdensity(x, model, θ, σ, prior, m)

# The joint conditional log-density (no η prior) over every subject's η, stacked in x.
# Its Hessian plus the prior's closed-form block-diagonal -Ω⁻¹ is the joint Hessian;
# AD never differentiates the prior's triangular solve in forward mode (Enzyme has no
# forward-mode rule for LAPACK `trtrs`).
function joint_conditional(x, model, θ, σ, m)
    n = nsubjects(model)
    return sum(i -> conditional_loglikelihood(model, i, θ, σ, x[((i - 1) * m + 1):(i * m)]), 1:n)
end

# The EBEs as one joint optimization: maximize the sum of all subjects' complete-data
# log-densities over all η at once with L-BFGS and an Enzyme gradient (runtime
# activity, see `RUNTIME_REVERSE`). It shares no
# code with the per-subject solvers beyond the log-density itself.
function joint_reference(model, θ, σ, ω)
    n = nsubjects(model)
    m = neta(nlme_layout(model))
    prior = re_prior(model, ω)
    contexts = (DI.Constant(model), DI.Constant(θ), DI.Constant(σ), DI.Constant(prior), DI.Constant(m))
    objective(x) = _negative_joint(x, model, θ, σ, prior, m)
    gradient!(G, x) = DI.gradient!(_negative_joint, G, RUNTIME_REVERSE, x, contexts...)
    result = Optim.optimize(objective, gradient!, zeros(n * m), Optim.LBFGS(),
        Optim.Options(g_tol = 1.0e-11, iterations = 100_000))
    Optim.converged(result) || error("joint reference did not converge: $result")
    return reshape(Optim.minimizer(result), m, n), prior
end

# Random intercepts and slopes with a dense 2 × 2 Ω and additive error. The model
# is linear and Gaussian in η, so FOCE(I) is exact and every subject's marginal
# log-likelihood is known in closed form: an oracle for both R and S.
struct LinearGrowth
    t::Vector{Vector{Float64}}
    y::Vector{Vector{Float64}}
    prior_sd::Union{Nothing, Float64}
end

const GROWTH_LAYOUT = NLMELayout(2, 1, [2])
NE.nsubjects(m::LinearGrowth) = length(m.y)
NE.nlme_layout(::LinearGrowth) = GROWTH_LAYOUT
NE.observation_model(::LinearGrowth) = GaussianObservations()
NE.observations(m::LinearGrowth, i::Integer) = m.y[i]
NE.provides_eta_hessian(::LinearGrowth) = true
NE.mu_referencing(m::LinearGrowth) =
    MuReferencing([1, 2], [Matrix(1.0I, 2, 2) for _ in m.y])
growth_mean(m, i, θ, η) = (θ[1] + η[1]) .+ (θ[2] + η[2]) .* m.t[i]

function NE.conditional_loglikelihood(m::LinearGrowth, i::Integer, θ, σ, η)
    r = m.y[i] .- growth_mean(m, i, θ, η)
    return -sum(abs2, r) / (2exp(2σ[1])) - length(r) * (log(2π) / 2 + σ[1])
end

function NE.conditional_loglikelihood_and_gradient(m::LinearGrowth, i::Integer, θ, σ, η)
    r = m.y[i] .- growth_mean(m, i, θ, η)
    v = exp(2σ[1])
    return NE.conditional_loglikelihood(m, i, θ, σ, η), [sum(r), dot(r, m.t[i])] ./ v
end

function NE.conditional_loglikelihood_gradient_and_hessian(m::LinearGrowth, i::Integer, θ, σ, η)
    ℓ, g = NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)
    t = m.t[i]
    return ℓ, g, -[length(t) sum(t); sum(t) dot(t, t)] ./ exp(2σ[1])
end

function NE.conditional_loglikelihood_and_population_gradient(m::LinearGrowth, i::Integer, θ, σ, η)
    ℓ, g = NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)
    r = m.y[i] .- growth_mean(m, i, θ, η)
    return ℓ, g, [sum(abs2, r) / exp(2σ[1]) - length(r)]
end

NE.observation_moments(m::LinearGrowth, i::Integer, θ, σ, η) =
    (growth_mean(m, i, θ, η), fill(exp(2σ[1]), length(m.y[i])))

function NE.observation_moments_and_jacobians(m::LinearGrowth, i::Integer, θ, σ, η)
    μ, v = NE.observation_moments(m, i, θ, σ, η)
    n = length(μ)
    return μ, v, hcat(ones(n), m.t[i]), zeros(n, 2)
end

NE.population_logprior(m::LinearGrowth, θ, σ, ω) = m.prior_sd === nothing ? nothing :
    -sum(abs2, vcat(θ, σ, ω)) / (2m.prior_sd^2)

function growth_exact_subject(m, i, x)
    θ, σ, ω = x[1:2], x[3], x[4:6]
    Z = hcat(ones(length(m.t[i])), m.t[i])
    C = Z * omega_matrix(GROWTH_LAYOUT, ω) * Z' + exp(2σ) * I
    L = cholesky(Symmetric(C)).L
    z = L \ (m.y[i] - Z * θ)
    return -(length(z) * log(2π) + 2sum(log, diag(L)) + dot(z, z)) / 2
end

growth_exact(m, x) = sum(i -> growth_exact_subject(m, i, x), 1:NE.nsubjects(m))

function growth_model(; seed = 5, n = 12, prior_sd = nothing)
    rng = Xoshiro(seed)
    Ω = [0.5 0.1; 0.1 0.2]
    L = cholesky(Ω).L
    t = [sort(3rand(rng, 3 + rand(rng, 0:3))) for _ in 1:n]
    y = map(t) do ti
        η = L * randn(rng, 2)
        (1.0 + η[1]) .+ (0.5 + η[2]) .* ti .+ 0.3 .* randn(rng, length(ti))
    end
    return LinearGrowth(t, y, prior_sd)
end

# A model that supplies its own Laplace marginals and their summed gradient
# (`provides_laplace_gradient`), the shape of a joint program with an embedded
# Laplace (BRM): the values from a closed-form per-subject marginal
# `marginal(inner, i, x)` at x = [θ; σ; ω], the gradient by ForwardDiff. Laplace is
# exact for a Gaussian `inner`, so the closed form is the value the package's own
# Laplace approximation computes. Everything else forwards to `inner`; `fixed` is
# the model's `fixed_omega`, `hook = false` turns the hook off, and `shift` and
# `scale` distort the values and the gradient for check_protocol's negative
# controls. `starts` records the starting batch each call receives.
struct LaplaceHooked{M, F}
    inner::M
    marginal::F
    fixed::Any
    hook::Bool
    shift::Float64
    scale::Float64
    starts::Vector{Any}
end
LaplaceHooked(inner, marginal; fixed = nothing, hook = true, shift = 0.0, scale = 1.0) =
    LaplaceHooked(inner, marginal, fixed, hook, shift, scale, Any[])
NE.nsubjects(m::LaplaceHooked) = NE.nsubjects(m.inner)
NE.nlme_layout(m::LaplaceHooked) = NE.nlme_layout(m.inner)
NE.mu_referencing(m::LaplaceHooked) = NE.mu_referencing(m.inner)
NE.fixed_omega(m::LaplaceHooked) = m.fixed
NE.provides_eta_hessian(m::LaplaceHooked) = NE.provides_eta_hessian(m.inner)
NE.conditional_loglikelihood(m::LaplaceHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::LaplaceHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_gradient_and_hessian(m::LaplaceHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_gradient_and_hessian(m.inner, i, θ, σ, η)
NE.population_logprior(m::LaplaceHooked, θ, σ, ω) = NE.population_logprior(m.inner, θ, σ, ω)
# For the population prior's gradient, which the hook leaves out.
NE.ad_backend(::LaplaceHooked) = AutoForwardDiff()
NE.provides_laplace_gradient(m::LaplaceHooked) = m.hook
function NE.laplace_marginals_and_gradient(m::LaplaceHooked, subjects, θ, σ, ω, H)
    push!(m.starts, H)
    x = vcat(θ, σ, ω)
    values = [m.marginal(m.inner, i, x) + m.shift for i in subjects]
    g = m.scale .* ForwardDiff.gradient(y -> sum(i -> m.marginal(m.inner, i, y), subjects), x)
    nθ, nσ = length(θ), length(σ)
    return values, g[1:nθ], g[nθ+1:nθ+nσ], g[nθ+nσ+1:end]
end

# A `DoubleWell` (one η per subject, two local modes of the complete-data density
# where b_i is small) behind its own Laplace marginals (`provides_laplace_gradient`),
# as a joint program with its own mode search supplies them: Newton's method from
# η = `from` whatever start it is given, so its mode can be another local mode than
# the one the package's search reaches from the checked η. `ModeHooked{true}` also
# reports its modes through `laplace_conditional_moments` with every family
# integrated, `ModeHooked{false}` implements no such method. For check_protocol's
# negative controls `shift` distorts the values, `drift` only the values the
# moments report and `misplace` the modes they report. The prior variance of the
# one family is exp(2ω₁).
struct ModeHooked{Moments, L}
    inner::DoubleWell{L}
    from::Float64
    shift::Float64
    drift::Float64
    misplace::Float64
end
ModeHooked(inner::DoubleWell{L}; moments = true, from = 1.0, shift = 0.0, drift = 0.0,
    misplace = 0.0) where {L} = ModeHooked{moments, L}(inner, from, shift, drift, misplace)
NE.nsubjects(m::ModeHooked) = NE.nsubjects(m.inner)
NE.nlme_layout(m::ModeHooked) = NE.nlme_layout(m.inner)
NE.provides_eta_hessian(::ModeHooked) = true
NE.conditional_loglikelihood(m::ModeHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::ModeHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_gradient_and_hessian(m::ModeHooked, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_gradient_and_hessian(m.inner, i, θ, σ, η)
NE.provides_laplace_gradient(::ModeHooked) = true

# Subject i's mode by Newton's method from `m.from`, its Laplace marginal and the
# Laplace variance at the mode.
function well_laplace(m::ModeHooked, i, ω)
    Ω = exp(2ω[1])
    η = m.from + zero(Ω)
    for _ in 1:100
        _, g, H = NE.conditional_loglikelihood_gradient_and_hessian(m.inner, i, (), (), [η])
        η -= (g[1] - η / Ω) / (H[1, 1] - 1 / Ω)
    end
    curvature = 1 / Ω - last(NE.conditional_loglikelihood_gradient_and_hessian(
        m.inner, i, (), (), [η]))[1, 1]
    complete = NE.conditional_loglikelihood(m.inner, i, (), (), [η]) - η^2 / (2Ω) -
        log(2π * Ω) / 2
    return η, complete + log(2π) / 2 - log(curvature) / 2 + m.shift, 1 / curvature
end

function NE.laplace_marginals_and_gradient(m::ModeHooked, subjects, θ, σ, ω, H)
    values = [well_laplace(m, i, ω)[2] for i in subjects]
    g = ForwardDiff.gradient(w -> sum(i -> well_laplace(m, i, w)[2], subjects), collect(ω))
    return values, zeros(length(θ)), zeros(length(σ)), g
end

function NE.laplace_conditional_moments(m::ModeHooked{true}, F, subjects, θ, σ, ω, H)
    F == [1] || throw(ArgumentError("ModeHooked has one family; integrated = $F"))
    parts = [well_laplace(m, i, ω) for i in subjects]
    return [p[2] + m.drift for p in parts],
        NE._eta_batch(NE.nlme_layout(m), [[p[1] + m.misplace] for p in parts]),
        [[fill(p[3], 1, 1)] for p in parts]
end

# Nested intercepts with unequal subject sizes: one subject-level effect a_i and
# one occasion-level effect b_ij per occasion, from two covariance families, with
# additive error. The θ intercept is mu-referenced through a_i. The model declares
# no observation model and no η Hessian, so the marginal approximations use
# finite-difference curvature. Every subject's marginal is Gaussian and exact.
struct RaggedOccasions
    y::Vector{Vector{Vector{Float64}}}
    calls::Base.RefValue{Int}
    gaussian::Bool
end

RaggedOccasions(y; gaussian = false) = RaggedOccasions(y, Ref(0), gaussian)
# `gaussian = true` declares the Gaussian observation protocol, for FOCE-style
# residual diagnostics on a ragged layout.
NE.observation_model(m::RaggedOccasions) = m.gaussian ? GaussianObservations() : nothing
NE.observations(m::RaggedOccasions, i::Integer) = reduce(vcat, m.y[i])
NE.observation_moments(m::RaggedOccasions, i::Integer, θ, σ, η) =
    (reduce(vcat, [fill(θ[1] + η[1] + η[1+j], length(o)) for (j, o) in enumerate(m.y[i])]),
        fill(exp(2σ[1]), sum(length, m.y[i])))
function NE.observation_moments_and_jacobians(m::RaggedOccasions, i::Integer, θ, σ, η)
    μ, v = NE.observation_moments(m, i, θ, σ, η)
    J = zeros(length(μ), length(η))
    J[:, 1] .= 1
    offset = 0
    for (j, o) in enumerate(m.y[i])
        J[offset+1:offset+length(o), 1+j] .= 1
        offset += length(o)
    end
    return μ, v, J, zeros(size(J))
end
NE.nsubjects(m::RaggedOccasions) = length(m.y)
NE.nlme_layout(m::RaggedOccasions) = RaggedNLMELayout(1, 1, [1, 1],
    [vcat(1, fill(2, length(occasions))) for occasions in m.y])
NE.mu_referencing(m::RaggedOccasions) =
    MuReferencing([1], [reshape(vcat(1.0, zeros(length(o))), :, 1) for o in m.y])

function occasion_residuals(m::RaggedOccasions, i, θ, η)
    return [m.y[i][j] .- (θ[1] + η[1] + η[1+j]) for j in eachindex(m.y[i])]
end

function NE.conditional_loglikelihood(m::RaggedOccasions, i::Integer, θ, σ, η)
    m.calls[] += 1
    r = reduce(vcat, occasion_residuals(m, i, θ, η))
    return -sum(abs2, r) / (2exp(2σ[1])) - length(r) * (log(2π) / 2 + σ[1])
end

function NE.conditional_loglikelihood_and_gradient(m::RaggedOccasions, i::Integer, θ, σ, η)
    rs = occasion_residuals(m, i, θ, η)
    v = exp(2σ[1])
    g = vcat(sum(sum, rs), [sum(r) for r in rs]) ./ v
    return NE.conditional_loglikelihood(m, i, θ, σ, η), g
end

function NE.conditional_loglikelihood_and_population_gradient(m::RaggedOccasions, i::Integer, θ, σ, η)
    ℓ, g = NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)
    r = reduce(vcat, occasion_residuals(m, i, θ, η))
    return ℓ, [g[1]], [sum(abs2, r) / exp(2σ[1]) - length(r)]
end

function occasions_exact_subject(m::RaggedOccasions, i, x)
    θ, σ, ω = x[1], x[2], x[3:4]
    sizes = length.(m.y[i])
    n = sum(sizes)
    Z = zeros(n, length(sizes))
    offset = 0
    for (j, s) in enumerate(sizes)
        Z[offset+1:offset+s, j] .= 1
        offset += s
    end
    C = exp(2ω[1]) * ones(n, n) + exp(2ω[2]) * Z * Z' + exp(2σ) * I
    L = cholesky(Symmetric(C)).L
    z = L \ (reduce(vcat, m.y[i]) .- θ)
    return -(n * log(2π) + 2sum(log, diag(L)) + dot(z, z)) / 2
end

occasions_exact(m::RaggedOccasions, x) =
    sum(i -> occasions_exact_subject(m, i, x), 1:NE.nsubjects(m))

# The same marginal log-likelihood, with each occasion effect and then the subject
# effect integrated out in closed form: O(observations) per subject, where
# `occasions_exact_subject` factors the dense covariance of all its observations.
function occasions_exact_nested(m::RaggedOccasions, x)
    θ, s2, a2, b2 = x[1], exp(2x[2]), exp(2x[3]), exp(2x[4])
    value = zero(θ)
    for occasions in m.y
        W = S = Q = zero(θ)
        for o in occasions
            n = length(o)
            ybar = sum(o) / n
            value -= (n * log(2π) + (n - 1) * log(s2) + log(s2 + n * b2) +
                sum(abs2, o .- ybar) / s2) / 2
            w = n / (s2 + n * b2)
            W += w
            S += w * (ybar - θ)
            Q += w * (ybar - θ)^2
        end
        value -= (log(1 + a2 * W) + Q - S^2 / (inv(a2) + W)) / 2
    end
    return value
end

# The exact posterior mean and standard deviation of subject i's occasion effects
# at x = [θ, σ, ω], integrating out the subject effect: given it, each occasion
# effect's posterior is Gaussian with shrinkage s_j = ω_b² w_j, where
# w_j = n_j / (σ² + n_j ω_b²) is the weight of occasion j's mean.
function occasions_unit_posterior(m::RaggedOccasions, i, x)
    θ, s2, a2, b2 = x[1], exp(2x[2]), exp(2x[3]), exp(2x[4])
    counts = length.(m.y[i])
    means = [sum(o) / length(o) for o in m.y[i]]
    w = counts ./ (s2 .+ counts .* b2)
    va = inv(inv(a2) + sum(w))
    ma = va * sum(w .* (means .- θ))
    shrink = b2 .* w
    return shrink .* (means .- θ .- ma),
        sqrt.(b2 .* s2 ./ (s2 .+ counts .* b2) .+ shrink .^ 2 .* va)
end

# The occasions model's η Hessian pattern for subject i: the subject effect (η₁)
# shares observations with every occasion effect, and occasion effects share none.
function occasions_pattern(m, i)
    n = 1 + length(m.y[i])
    return sparse(vcat(1:n, fill(1, n - 1), 2:n), vcat(1:n, 2:n, fill(1, n - 1)), true, n, n)
end
occasions_sparse(m::RaggedOccasions) = SparseDeclared(m, i -> occasions_pattern(m, i))

# The occasions model with dense η Hessians, per subject and as blocks, and with its
# pattern declared too unless `declared = false`: the shape of a model that provides
# Hessian blocks at one Hessian-vector product per coordinate (BRM's adapter), where
# every subject's Hessian is an n × n matrix. `dense_hessians` counts the Hessians
# formed.
struct OccasionsBlocks
    inner::RaggedOccasions
    declared::Bool
    dense_hessians::Base.RefValue{Int}
end
OccasionsBlocks(inner; declared = true) = OccasionsBlocks(inner, declared, Ref(0))
NE.nsubjects(m::OccasionsBlocks) = NE.nsubjects(m.inner)
NE.nlme_layout(m::OccasionsBlocks) = NE.nlme_layout(m.inner)
NE.mu_referencing(m::OccasionsBlocks) = NE.mu_referencing(m.inner)
NE.conditional_loglikelihood(m::OccasionsBlocks, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::OccasionsBlocks, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_population_gradient(m::OccasionsBlocks, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_population_gradient(m.inner, i, θ, σ, η)
NE.provides_eta_hessian(::OccasionsBlocks) = true
NE.eta_hessian_sparsity(m::OccasionsBlocks, i) = m.declared ? occasions_pattern(m.inner, i) : nothing
function occasions_dense_hessian(m::OccasionsBlocks, i, σ)
    m.dense_hessians[] += 1
    counts = length.(m.inner.y[i])
    B = Matrix(Diagonal(vcat(sum(counts), counts)))
    B[1, 2:end] .= counts
    B[2:end, 1] .= counts
    return B ./ -exp(2σ[1])
end
function NE.conditional_loglikelihood_gradient_and_hessian(m::OccasionsBlocks, i::Integer, θ, σ, η)
    ℓ, g = NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
    return ℓ, g, occasions_dense_hessian(m, i, σ)
end
NE.conditional_loglikelihood_hessian_blocks(m::OccasionsBlocks, subjects, θ, σ, H) =
    [occasions_dense_hessian(m, i, σ) for i in subjects]

# Nested Poisson counts, log λ_ijk = θ + a_i + b_ij, with a_i ~ N(0, ωa²) and
# b_ij ~ N(0, ωb²) from two covariance families and two to four counts per unit.
# The unit posteriors are far from Gaussian when counts are small. θ is
# mu-referenced through a_i and there is no σ, so the model provides only the
# conditional log-density and its η gradient: no population gradient and no η
# Hessian. `poisson_exact` integrates the effects out by nested quadrature.
struct PoissonOccasions
    y::Vector{Vector{Vector{Int}}}
end

NE.nsubjects(m::PoissonOccasions) = length(m.y)
NE.nlme_layout(m::PoissonOccasions) = RaggedNLMELayout(1, 0, [1, 1],
    [vcat(1, fill(2, length(units))) for units in m.y])
NE.mu_referencing(m::PoissonOccasions) =
    MuReferencing([1], [reshape(vcat(1.0, zeros(length(u))), :, 1) for u in m.y])

logfactorial(k) = sum(log, 2:k; init = 0.0)

function NE.conditional_loglikelihood_and_gradient(m::PoissonOccasions, i::Integer, θ, σ, η)
    ℓ = zero(θ[1] + η[1])
    g = zeros(typeof(ℓ), length(η))
    for (j, counts) in enumerate(m.y[i])
        c = θ[1] + η[1] + η[1+j]
        for k in counts
            ℓ += k * c - exp(c) - logfactorial(k)
            g[1+j] += k - exp(c)
        end
    end
    g[1] = sum(@view g[2:end])
    return ℓ, g
end
NE.conditional_loglikelihood(m::PoissonOccasions, i::Integer, θ, σ, η) =
    first(NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η))

poisson_sparse(m::PoissonOccasions) = SparseDeclared(m, i -> occasions_pattern(m, i))

# `units[i]` units for subject i; log λ = θ + a + b.
function poisson_model(; seed = 7, units = [10, 20, 40, 80], θ = 0.0, ωa = 0.5, ωb = 0.5)
    rng = Xoshiro(seed)
    y = map(units) do n
        a = ωa * randn(rng)
        map(1:n) do _
            λ = exp(θ + a + ωb * randn(rng))
            map(1:rand(rng, 2:4)) do _
                k, p = 0, rand(rng)  # Knuth's Poisson draw: λ is small here
                while p > exp(-λ)
                    k += 1
                    p *= rand(rng)
                end
                k
            end
        end
    end
    return PoissonOccasions(y)
end

# The exact log marginal at x = [θ, log ωa, log ωb] by nested Gauss–Hermite
# quadrature: over each unit effect b given a, and over the subject effect a, both
# centred and scaled at their own posteriors. `poisson_exact(m, x0)` places the
# nodes at x0; the returned function evaluates the marginal at any x on those
# fixed nodes, so it is smooth in x and ForwardDiff differentiates it exactly.
const GH_NODES = let n = 40
    e = eigen(SymTridiagonal(zeros(n), sqrt.((1:n-1) ./ 2)))
    e.values, sqrt(π) .* e.vectors[1, :] .^ 2
end

logsumexp(v) = (m = maximum(v); m + log(sum(x -> exp(x - m), v)))

# log ∫ N(b; 0, ωb²) Π_k Pois(k; exp(c + b)) db on nodes centred at b₀, scale s.
function poisson_unit(counts, c, ωb, (b0, s))
    x, w = GH_NODES
    return logsumexp(map(eachindex(x)) do q
        b = b0 + sqrt(2) * s * x[q]
        v = -b^2 / (2ωb^2) - log(ωb) - log(2π) / 2 + log(w[q]) + x[q]^2 + log(sqrt(2) * s)
        for k in counts
            v += k * (c + b) - exp(c + b) - logfactorial(k)
        end
        v
    end)
end

# The unit posterior's mode and its Laplace scale, by Newton.
function poisson_unit_center(counts, c, ωb)
    b, n, total = 0.0, length(counts), sum(counts)
    for _ in 1:50
        b -= (total - n * exp(c + b) - b / ωb^2) / (-n * exp(c + b) - 1 / ωb^2)
    end
    return b, sqrt(1 / (n * exp(c + b) + 1 / ωb^2))
end

function poisson_subject(units, θ, a, ωa, ωb, centers)
    v = -a^2 / (2ωa^2) - log(ωa) - log(2π) / 2
    for (counts, center) in zip(units, centers)
        v += poisson_unit(counts, θ + a, ωb, center)
    end
    return v
end

function poisson_exact(m::PoissonOccasions, x0)
    θ0, ωa0, ωb0 = x0[1], exp(x0[2]), exp(x0[3])
    x, w = GH_NODES
    nodes = map(m.y) do units
        f(a) = poisson_subject(units, θ0, a, ωa0, ωb0,
            [poisson_unit_center(u, θ0 + a, ωb0) for u in units])
        d2(a) = ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), a)
        a = 0.0
        for _ in 1:30
            a -= ForwardDiff.derivative(f, a) / d2(a)
        end
        s = sqrt(-1 / d2(a))
        a, s, [[poisson_unit_center(u, θ0 + a + sqrt(2) * s * x[q], ωb0) for u in units]
            for q in eachindex(x)]
    end
    return function (y)
        θ, ωa, ωb = y[1], exp(y[2]), exp(y[3])
        return sum(zip(m.y, nodes)) do (units, (a0, s, centers))
            logsumexp(map(eachindex(x)) do q
                a = a0 + sqrt(2) * s * x[q]
                poisson_subject(units, θ, a, ωa, ωb, centers[q]) + log(w[q]) + x[q]^2 +
                    log(sqrt(2) * s)
            end)
        end
    end
end

# `units[i]` occasions for subject i, when given; otherwise one to three.
function occasions_model(; seed = 9, n = 8, gaussian = false, units = nothing)
    rng = Xoshiro(seed)
    y = map(1:(units === nothing ? n : length(units))) do i
        a = 0.6 * randn(rng)
        map(1:(units === nothing ? rand(rng, 1:3) : units[i])) do _
            b = 0.4 * randn(rng)
            2.0 + a + b .+ 0.25 .* randn(rng, rand(rng, 2:4))
        end
    end
    return RaggedOccasions(y; gaussian)
end


# A model linear and Gaussian in its random effects that integrates any set of
# its covariance families itself, the shape of a joint program with an embedded
# Laplace approximation (BRM): given the sampled effects s, subject i's
# observations are Gaussian with mean μ₀ + Z_s s and covariance v I + Z_u D Z_uᵀ,
# where D is the integrated instances' prior covariance. Its Laplace
# conditionals, modes and covariance blocks are then exact closed forms; the
# population gradient is ForwardDiff's. Everything else forwards to `inner`.
# `shift`, `scale` and `inflate` distort the values, the sampled gradients and the
# covariance blocks for check_protocol's negative controls; `calls` counts the
# calls of each method.
struct LinearIntegrated{M}
    inner::M
    integrated::Vector{Int}
    shift::Float64
    scale::Float64
    inflate::Float64
    calls::Dict{Symbol, Int}
end
LinearIntegrated(inner, integrated; shift = 0.0, scale = 1.0, inflate = 1.0) =
    LinearIntegrated(inner, collect(Int, integrated), shift, scale, inflate, Dict{Symbol, Int}())
for f in (:nsubjects, :nlme_layout, :mu_referencing)
    @eval NE.$f(m::LinearIntegrated) = NE.$f(m.inner)
end
NE.conditional_loglikelihood(m::LinearIntegrated, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_gradient(m::LinearIntegrated, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, η)
NE.conditional_loglikelihood_and_population_gradient(m::LinearIntegrated, i::Integer, θ, σ, η) =
    NE.conditional_loglikelihood_and_population_gradient(m.inner, i, θ, σ, η)
NE.population_logprior(m::LinearIntegrated, θ, σ, ω) = NE.population_logprior(m.inner, θ, σ, ω)
NE.ad_backend(::LinearIntegrated) = AutoForwardDiff()
NE.integrated_families(m::LinearIntegrated) = m.integrated

const COUNTED_LOCK = ReentrantLock()   # WarmupHMCNUTS(threads = true) calls these at once
counted!(m, what) = lock(() -> m.calls[what] = get(m.calls, what, 0) + 1, COUNTED_LOCK)

# Subject i's observations y, their mean μ₀ at η = 0, the design Z of η and the
# residual variance v.
function linear_parts(m::RaggedOccasions, i, θ, σ)
    sizes = length.(m.y[i])
    Z = zeros(sum(sizes), 1 + length(sizes))
    Z[:, 1] .= 1
    offset = 0
    for (j, s) in enumerate(sizes)
        Z[offset+1:offset+s, 1+j] .= 1
        offset += s
    end
    return reduce(vcat, m.y[i]), fill(θ[1], sum(sizes)), Z, exp(2σ[1])
end
function linear_parts(m::LinearGrowth, i, θ, σ)
    Z = hcat(ones(length(m.t[i])), m.t[i])
    return m.y[i], Z * θ, Z, exp(2σ[1])
end

family_covariances(layout::RaggedNLMELayout, ω) = omega_matrix(layout, ω)
family_covariances(layout::NLMELayout, ω) = [omega_matrix(NLMELayout(0, 0, [k]), ω[r])
    for (k, r) in zip(layout.eta_blocks, last(NE._block_ranges(layout)))]

# Subject i's integrated entries U, sampled entries S, the observations' mean μ
# given the sampled effects and covariance C with the integrated ones integrated
# out, and the integrated instances' prior covariance D.
function integrated_parts(m::LinearIntegrated, F, i, θ, σ, ω, η)
    layout = NE.nlme_layout(m)
    y, μ0, Z, v = linear_parts(m.inner, i, θ, σ)
    Ωf = family_covariances(layout, ω)
    blocks = [(f, r) for (f, r) in NE._subject_blocks(layout, i) if f in F]
    U = reduce(vcat, [collect(r) for (_, r) in blocks]; init = Int[])
    S = setdiff(eachindex(η), U)
    T = promote_type(eltype(μ0), typeof(v), eltype(ω), eltype(η))
    D = zeros(T, length(U), length(U))
    offset = 0
    for (f, r) in blocks
        D[offset .+ (1:length(r)), offset .+ (1:length(r))] = Ωf[f]
        offset += length(r)
    end
    μ = μ0 .+ Z[:, S] * η[S]
    C = v * I + Z[:, U] * D * Z[:, U]'
    return (; y, μ, C, Z, U, S, D, v, blocks)
end

function integrated_value(m, F, i, θ, σ, ω, η)
    p = integrated_parts(m, F, i, θ, σ, ω, η)
    L = cholesky(Symmetric(p.C)).L
    z = L \ (p.y .- p.μ)
    return -(length(z) * log(2π) + 2sum(log, diag(L)) + dot(z, z)) / 2
end

function NE.laplace_conditionals_and_gradients(m::LinearIntegrated, F, subjects, θ, σ, ω, H)
    counted!(m, :gradients)
    layout = NE.nlme_layout(m)
    values = Float64[]
    gradients = Vector{Float64}[]
    for (k, i) in enumerate(subjects)
        η = NE._eta_column(H, k)
        p = integrated_parts(m, F, i, θ, σ, ω, η)
        g = zeros(length(η))
        g[p.S] = m.scale .* (p.Z[:, p.S]' * (cholesky(Symmetric(p.C)) \ (p.y .- p.μ)))
        push!(values, integrated_value(m, F, i, θ, σ, ω, η) + m.shift)
        push!(gradients, g)
    end
    return values, NE._eta_batch(layout, gradients)
end

function NE.laplace_conditionals(m::LinearIntegrated, F, subjects, θ, σ, ω, H)
    counted!(m, :values)
    return [integrated_value(m, F, i, θ, σ, ω, NE._eta_column(H, k)) + m.shift
        for (k, i) in enumerate(subjects)]
end

function NE.laplace_conditional_moments(m::LinearIntegrated, F, subjects, θ, σ, ω, H)
    counted!(m, :moments)
    layout = NE.nlme_layout(m)
    values = Float64[]
    modes = Vector{Float64}[]
    covariances = Vector{Matrix{Float64}}[]
    for (k, i) in enumerate(subjects)
        η = Vector{Float64}(NE._eta_column(H, k))
        p = integrated_parts(m, F, i, θ, σ, ω, η)
        ZU = p.Z[:, p.U]
        Σ = inv(Symmetric(ZU' * ZU / p.v + inv(Symmetric(p.D))))
        η[p.U] = Σ * (ZU' * (p.y .- p.μ)) / p.v
        offset = 0
        blocks = map(p.blocks) do (_, r)
            b = offset .+ (1:length(r))
            offset += length(r)
            m.inflate .* Matrix(Σ[b, b])
        end
        push!(values, integrated_value(m, F, i, θ, σ, ω, η) + m.shift)
        push!(modes, η)
        push!(covariances, blocks)
    end
    return values, NE._eta_batch(layout, modes), covariances
end

function NE.laplace_conditionals_and_population_gradient(m::LinearIntegrated, F, subjects,
        θ, σ, ω, H)
    counted!(m, :population)
    nθ, nσ = length(θ), length(σ)
    total(x) = sum(integrated_value(m, F, i, x[1:nθ], x[nθ+1:nθ+nσ], x[nθ+nσ+1:end],
        NE._eta_column(H, k)) for (k, i) in enumerate(subjects))
    x = vcat(θ, σ, ω)
    g = ForwardDiff.gradient(total, x)
    values = NE.laplace_conditionals(m, F, subjects, θ, σ, ω, H)
    return values, g[1:nθ], g[nθ+1:nθ+nσ], g[nθ+nσ+1:end]
end


# A per-subject model behind the batched protocol, as a joint program such as BRM's
# whole-model sweep presents one: each batched call evaluates the listed subjects
# with the inner model's per-subject functions and logs the subjects it was given,
# `:gradient` for values with η gradients and `:value` for values alone. Its numbers
# are the inner model's, so fitting either gives the same result.
struct Lockstep{M}
    inner::M
    log::Vector{Pair{Symbol, Vector{Int}}}
end
Lockstep(inner) = Lockstep(inner, Pair{Symbol, Vector{Int}}[])
gradient_batches(m::Lockstep) = [s for (kind, s) in m.log if kind === :gradient]
NE.evaluation_style(::Lockstep) = BatchedEvaluation()
NE.saem_population_gradient_style(::Lockstep) = PerSubjectEvaluation()
for f in (:nsubjects, :nlme_layout, :mu_referencing)
    @eval NE.$f(m::Lockstep) = NE.$f(m.inner)
end
for f in (:conditional_loglikelihood, :conditional_loglikelihood_and_gradient,
        :conditional_loglikelihood_and_population_gradient)
    @eval NE.$f(m::Lockstep, i::Integer, θ, σ, η) = NE.$f(m.inner, i, θ, σ, η)
end
function NE.conditional_loglikelihoods(m::Lockstep, subjects, θ, σ, H)
    push!(m.log, :value => collect(subjects))
    return [conditional_loglikelihood(m.inner, i, θ, σ, NE._eta_column(H, k))
        for (k, i) in enumerate(subjects)]
end
function NE.conditional_loglikelihoods_and_gradients(m::Lockstep, subjects, θ, σ, H)
    push!(m.log, :gradient => collect(subjects))
    pairs = [conditional_loglikelihood_and_gradient(m.inner, i, θ, σ, NE._eta_column(H, k))
        for (k, i) in enumerate(subjects)]
    G = last.(pairs)
    return first.(pairs), H isa AbstractMatrix ? stack(G) : G
end

# The inner model, except that subject 1's density throws a `DomainError` where its
# first random effect exceeds `bound` in magnitude, as a Stan-semantics model does
# outside its domain; `hits` counts those evaluations. It declares no mu-referencing,
# so a population update never moves a chain's η.
struct BoundedFirst{M}
    inner::M
    bound::Float64
    hits::Base.RefValue{Int}
end
BoundedFirst(inner, bound) = BoundedFirst(inner, bound, Ref(0))
NE.nsubjects(m::BoundedFirst) = nsubjects(m.inner)
NE.nlme_layout(m::BoundedFirst) = nlme_layout(m.inner)
for f in (:conditional_loglikelihood, :conditional_loglikelihood_and_gradient,
        :conditional_loglikelihood_and_population_gradient)
    @eval function NE.$f(m::BoundedFirst, i::Integer, θ, σ, η)
        if i == 1 && abs(η[1]) > m.bound
            m.hits[] += 1
            throw(DomainError(η[1], "outside the model's domain"))
        end
        return NE.$f(m.inner, i, θ, σ, η)
    end
end
end
