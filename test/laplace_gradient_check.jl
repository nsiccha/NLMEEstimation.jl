using LinearAlgebra
using Random
using Test
import NLMEEstimation as NE
using NLMEEstimation

# Focused tests for check_protocol's directional finite-difference gradient checks
# (laplace_marginals_and_gradient, laplace_conditionals_and_population_gradient,
# and laplace_conditionals_and_gradients), using exact closed-form first-order
# derivatives only.

module LaplaceGradientCheckFixture

using LinearAlgebra
using Random
import NLMEEstimation as NE

# Linear-Gaussian model with a dense k × k random-effect block (equal-size or
# ragged layout). Laplace is exact, so value and gradient are closed form.
struct ClosedLinearLaplace{L}
    layout::L
    Z::Matrix{Float64}
    Y::Matrix{Float64}
    hook::Bool
    integrated::Vector{Int}
    gθ_scale::Vector{Float64}
    gσ_scale::Vector{Float64}
    gω_scale::Vector{Float64}
    sampled_scale::Float64
    calls::Base.RefValue{Int}
end

function ClosedLinearLaplace(Z::Matrix{Float64}, Y::Matrix{Float64};
        ragged::Bool = false, extra_diag::Bool = false, hook::Bool = true,
        integrated::Vector{Int} = Int[], gθ_scale = nothing, gσ_scale = nothing,
        gω_scale = nothing, sampled_scale::Float64 = 1.0)
    k = size(Z, 2)
    n = size(Y, 2)
    blocks = extra_diag ? [1, k - 1] : [k]
    layout = ragged ?
        NE.RaggedNLMELayout(k, 1, blocks, [collect(eachindex(blocks)) for _ in 1:n]) :
        NE.NLMELayout(k, 1, blocks)
    nω = NE.nomega(layout)
    return ClosedLinearLaplace(layout, Z, Y, hook, integrated,
        gθ_scale === nothing ? ones(k) : Float64.(gθ_scale),
        gσ_scale === nothing ? ones(1) : Float64.(gσ_scale),
        gω_scale === nothing ? ones(nω) : Float64.(gω_scale),
        sampled_scale, Ref(0))
end

NE.nsubjects(m::ClosedLinearLaplace) = size(m.Y, 2)
NE.nlme_layout(m::ClosedLinearLaplace) = m.layout
NE.provides_eta_hessian(::ClosedLinearLaplace) = true
NE.provides_laplace_gradient(m::ClosedLinearLaplace) = m.hook
NE.integrated_families(m::ClosedLinearLaplace) = m.integrated
NE.mu_referencing(m::ClosedLinearLaplace) =
    NE.MuReferencing(collect(1:size(m.Z, 2)), [Matrix(1.0I, size(m.Z, 2), size(m.Z, 2)) for _ in 1:NE.nsubjects(m)])

_resid(m::ClosedLinearLaplace, i, θ, η) = m.Y[:, i] - m.Z * (θ + η)
function NE.conditional_loglikelihood(m::ClosedLinearLaplace, i::Integer, θ, σ, η)
    r = _resid(m, i, θ, η)
    return -sum(abs2, r) / (2exp(2σ[1])) - length(r) * (log(2π) / 2 + σ[1])
end
function NE.conditional_loglikelihood_and_gradient(m::ClosedLinearLaplace, i::Integer, θ, σ, η)
    r = _resid(m, i, θ, η)
    v = exp(2σ[1])
    return -sum(abs2, r) / (2v) - length(r) * (log(2π) / 2 + σ[1]), m.Z' * r ./ v
end
function NE.conditional_loglikelihood_gradient_and_hessian(m::ClosedLinearLaplace, i::Integer, θ, σ, η)
    ℓ, g = NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)
    return ℓ, g, -m.Z' * m.Z ./ exp(2σ[1])
end

function _block_L(layout, ω)
    if layout isa NE.NLMELayout
        return Matrix(NE.omega_cholesky(layout, ω))
    end
    blocks = NE.omega_cholesky(layout, ω)
    n = sum(size(B, 1) for B in blocks)
    L = zeros(Float64, n, n)
    offset = 0
    for B in blocks
        d = size(B, 1)
        L[offset .+ (1:d), offset .+ (1:d)] = Matrix(B)
        offset += d
    end
    return L
end

function _omega_grad_from_L(layout, L, G)
    sizes = NE._omega_family_sizes(layout)
    gω = Float64[]
    offset = 0
    for k in sizes
        for j in 1:k, l in 1:j
            r, c = offset + j, offset + l
            push!(gω, j == l ? G[r, c] * L[r, c] : G[r, c])
        end
        offset += k
    end
    return gω
end

# Exact marginal value and population gradient for all effects integrated, or
# exact conditional Laplace for a subset of families F given sampled entries.
function _exact_parts(m::ClosedLinearLaplace, F, i, θ, σ, ω, η)
    Z = m.Z
    Lfull = _block_L(m.layout, ω)
    blocks = NE._subject_blocks(m.layout, i)
    U = reduce(vcat, [collect(r) for (f, r) in blocks if f in F]; init = Int[])
    S = setdiff(1:size(Z, 2), U)
    s2 = exp(2σ[1])
    LU = Lfull[U, U]
    ZU = Z[:, U]
    ZS = Z[:, S]
    μ = Z * θ + (isempty(S) ? zeros(size(Z, 1)) : ZS * η[S])
    r = m.Y[:, i] - μ
    V = cholesky(Symmetric(ZU * LU * LU' * ZU' + s2 * I))
    a = V \ r
    val = -(length(r) * log(2π) + logdet(V) + dot(r, a)) / 2
    W = a * a' - inv(V)
    gθ = Z' * a
    gσ = [s2 * tr(W)]
    Gfull = zeros(size(Lfull))
    if !isempty(U)
        Gfull[U, U] = ZU' * W * ZU * LU
    end
    gω = _omega_grad_from_L(m.layout, Lfull, Gfull)
    gη = zeros(size(Z, 2))
    if !isempty(S)
        gη[S] = ZS' * a
    end
    return val, gθ, gσ, gω, gη, U, S, LU, ZU, r, s2
end

function NE.laplace_marginals_and_gradient(m::ClosedLinearLaplace, subjects, θ, σ, ω, H)
    m.calls[] += 1
    F = NE._families(m.layout)
    z = zeros(size(m.Z, 2))
    parts = [_exact_parts(m, F, i, θ, σ, ω, z) for i in subjects]
    gθ = m.gθ_scale .* sum(p[2] for p in parts)
    gσ = m.gσ_scale .* sum(p[3] for p in parts)
    gω = m.gω_scale .* sum(p[4] for p in parts)
    return first.(parts), gθ, gσ, gω
end

function NE.laplace_conditionals(m::ClosedLinearLaplace, F, subjects, θ, σ, ω, H)
    m.calls[] += 1
    return [_exact_parts(m, F, i, θ, σ, ω, NE._eta_column(H, k))[1]
        for (k, i) in enumerate(subjects)]
end

function NE.laplace_conditionals_and_gradients(m::ClosedLinearLaplace, F, subjects, θ, σ, ω, H)
    m.calls[] += 1
    vals = Float64[]
    grads = Vector{Float64}[]
    for (k, i) in enumerate(subjects)
        p = _exact_parts(m, F, i, θ, σ, ω, NE._eta_column(H, k))
        push!(vals, p[1])
        push!(grads, m.sampled_scale .* p[5])
    end
    return vals, NE._eta_batch(m.layout, grads)
end

function NE.laplace_conditional_moments(m::ClosedLinearLaplace, F, subjects, θ, σ, ω, H)
    vals = Float64[]
    modes = Vector{Float64}[]
    covs = Vector{Matrix{Float64}}[]
    for (k, i) in enumerate(subjects)
        η = Vector{Float64}(NE._eta_column(H, k))
        p = _exact_parts(m, F, i, θ, σ, ω, η)
        U, LU, ZU, r, s2 = p[6], p[8], p[9], p[10], p[11]
        if !isempty(U)
            Ωinv = inv(Symmetric(LU * LU'))
            Σ = inv(Symmetric(ZU' * ZU / s2 + Ωinv))
            η[U] = Σ * (ZU' * r / s2)
            blocks = NE._subject_blocks(m.layout, i)
            offset = 0
            cb = Matrix{Float64}[]
            for (f, br) in blocks
                f in F || continue
                d = length(br)
                push!(cb, Matrix(Σ[offset .+ (1:d), offset .+ (1:d)]))
                offset += d
            end
        else
            cb = Matrix{Float64}[]
        end
        push!(vals, p[1])
        push!(modes, η)
        push!(covs, cb)
    end
    return vals, NE._eta_batch(m.layout, modes), covs
end

function NE.laplace_conditionals_and_population_gradient(m::ClosedLinearLaplace, F, subjects, θ, σ, ω, H)
    m.calls[] += 1
    parts = [_exact_parts(m, F, i, θ, σ, ω, NE._eta_column(H, k))
        for (k, i) in enumerate(subjects)]
    gθ = m.gθ_scale .* sum(p[2] for p in parts)
    gσ = m.gσ_scale .* sum(p[3] for p in parts)
    gω = m.gω_scale .* sum(p[4] for p in parts)
    return first.(parts), gθ, gσ, gω
end

function growth_data(scale; n = 24, mean = [1.0, 0.5], rng = Xoshiro(1))
    t = [0.0, 1.0, 2.0, 3.0]
    Z = hcat(ones(4), t)
    L = scale .* [1.0 0.0; 0.5 0.8]
    Y = reduce(hcat, [Z * (mean + L * randn(rng, 2)) + scale .* randn(rng, 4) for _ in 1:n])
    return Z, Y
end

function cubic_growth_data(scale; n = 12, rng = Xoshiro(2))
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    Z = hcat(ones(5), t, t .^ 2 ./ 4)
    L = scale .* [1.0 0.0 0.0; 0.4 0.8 0.0; -0.2 0.3 0.7]
    Y = reduce(hcat, [Z * ([1.0, 0.5, -0.2] + L * randn(rng, 3)) + scale .* randn(rng, 5) for _ in 1:n])
    return Z, Y
end

# 1-D nonlinear-in-θ Gaussian model: y_i | η_i ~ N(sin(freq * θ) + η_i, 1),
# η_i ~ N(0, exp(2ω)). Exact marginal is Gaussian around μ(θ) = sin(freq * θ),
# whose third derivative in θ scales as freq³. At freq = 2000 a fixed h = 1e-4
# has large truncation error in θ alone, exercising step halving + Richardson.
struct SteepThetaLaplace
    y::Vector{Float64}
    freq::Float64
    gθ_scale::Float64
    calls::Base.RefValue{Int}
end
SteepThetaLaplace(y, freq, gθ_scale) = SteepThetaLaplace(y, freq, gθ_scale, Ref(0))
NE.nsubjects(m::SteepThetaLaplace) = length(m.y)
NE.nlme_layout(::SteepThetaLaplace) = NE.NLMELayout(1, 0, [1])
NE.provides_eta_hessian(::SteepThetaLaplace) = true
NE.provides_laplace_gradient(::SteepThetaLaplace) = true
NE.conditional_loglikelihood(m::SteepThetaLaplace, i::Integer, θ, σ, η) =
    -(m.y[i] - sin(m.freq * θ[1]) - η[1])^2 / 2 - log(2π) / 2
NE.conditional_loglikelihood_and_gradient(m::SteepThetaLaplace, i::Integer, θ, σ, η) =
    (NE.conditional_loglikelihood(m, i, θ, σ, η), [m.y[i] - sin(m.freq * θ[1]) - η[1]])
NE.conditional_loglikelihood_gradient_and_hessian(m::SteepThetaLaplace, i::Integer, θ, σ, η) =
    (NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η)..., fill(-1.0, 1, 1))
function NE.laplace_marginals_and_gradient(m::SteepThetaLaplace, subjects, θ, σ, ω, H)
    m.calls[] += 1
    μ = sin(m.freq * θ[1])
    dμ = m.freq * cos(m.freq * θ[1])
    τ2 = exp(2ω[1])
    v = 1.0 + τ2
    vals = [-(log(2π * v) + (m.y[i] - μ)^2 / v) / 2 for i in subjects]
    gθ = m.gθ_scale * sum((m.y[i] - μ) / v * dμ for i in subjects)
    gω = sum(((m.y[i] - μ)^2 / v - 1.0) * (τ2 / v) for i in subjects)
    return vals, [gθ], Float64[], [gω]
end

end

using .LaplaceGradientCheckFixture

@testset "check_protocol: small and large SDs in laplace_marginals_and_gradient" begin
    # Exact reporter MWE scales (0.5, 0.05, 0.005) plus extreme scales.
    for (scale, mean) in ((0.5, [1.0, 0.5]), (0.05, [1.0, 0.5]), (0.005, [1.0, 0.5]),
            (1.0e-5, [1.0, 0.5]), (1.0e-8, [0.0, 0.0]), (1.0e4, [1.0, 0.5]))
        Z, Y = LaplaceGradientCheckFixture.growth_data(scale; mean)
        m = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y)
        θ = mean .+ 0.3 * scale
        σ = [log(1.2 * scale)]
        ω = [log(1.3 * scale), 0.3 * scale, log(0.6 * scale)]
        m.calls[] = 0
        @test check_protocol(m, θ, σ, ω)
        # Off-diagonal scaling makes the initial step accurate down through 0.005 and up to 1e4
        # (1 center + 2 FD calls). At 1e-5 and 1e-8 the O(h²/scale) cross-term between unscaled
        # dθ and dσ/dω exceeds 1e-5 at h = 1e-4, and Richardson step halving resolves it cleanly.
        if scale >= 0.005
            @test m.calls[] == 3
        else
            @test m.calls[] <= 9
        end
    end

    # Ragged layout with a 2×2 correlated family at small SDs.
    for scale in (0.005, 1.0e-5)
        Z, Y = LaplaceGradientCheckFixture.growth_data(scale; n = 10)
        m = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y; ragged = true)
        θ = [1.0, 0.5] .+ 0.3 * scale
        σ = [log(1.2 * scale)]
        ω = [log(1.3 * scale), 0.3 * scale, log(0.6 * scale)]
        m.calls[] = 0
        @test check_protocol(m, θ, σ, ω)
        if scale >= 0.005
            @test m.calls[] == 3
        else
            @test m.calls[] <= 9
        end
    end

    # 3×3 correlated covariance block (three off-diagonal entries across rows 2 and 3).
    Z3, Y3 = LaplaceGradientCheckFixture.cubic_growth_data(0.005)
    m3 = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z3, Y3)
    θ3 = [1.0, 0.5, -0.2] .+ 0.001
    σ3 = [log(0.006)]
    ω3 = [log(0.006), 0.002, log(0.004), -0.001, 0.0015, log(0.0035)]
    m3.calls[] = 0
    @test check_protocol(m3, θ3, σ3, ω3)
    @test m3.calls[] == 3
end

@testset "check_protocol: extreme correlation, near-singular L22, and steep θ" begin
    # Extreme correlation where L[2,2] ≪ sd_2 and the data resolve L[2,2]:
    # row-SD scaling alone is too coarse at h = 1e-4, so step halving refines it.
    t = [0.0, 1.0, 2.0, 3.0]
    Z = hcat(ones(4), t)
    L_corr = [1.0 0.0; 1.0 0.002]
    rng = Xoshiro(7)
    Y_corr = reduce(hcat, [Z * ([1.0, 0.5] + L_corr * randn(rng, 2)) + 0.002 .* randn(rng, 4) for _ in 1:12])
    m_corr = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y_corr)
    @test check_protocol(m_corr, [1.0, 0.5], [log(0.002)], [log(1.0), 1.0, log(0.002)])
    @test m_corr.calls[] > 3

    # Tiny diagonal L[2,2] with a much larger L[2,1] = 0.5 (under residual noise 0.3):
    # row-SD scaling keeps ΔL[2,1] at 1e-4 * 0.5 instead of collapsing with L[2,2].
    Z0, Y0 = LaplaceGradientCheckFixture.growth_data(0.3; n = 8)
    m_sing = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z0, Y0)
    m_sing.calls[] = 0
    @test check_protocol(m_sing, [1.0, 0.5], [log(0.3)], [log(0.5), 0.5, log(1.0e-5)])
    @test m_sing.calls[] == 3

    # Exact 0.2.19 tiny-slope case (L[2,2] = 2.7e-18, L[2,1] = 20 * L[2,2]).
    s_tiny = 2.7e-18
    m_tiny = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z0, Y0[:, 1:1])
    m_tiny.calls[] = 0
    @test check_protocol(m_tiny, [1.0, 0.5], [log(0.3)], [log(0.5), 20 * s_tiny, log(s_tiny)])
    @test m_tiny.calls[] == 3

    # Steep curvature in θ alone (ω is 1×1 log-scale): step halving + Richardson passes
    # for the exact gradient and rejects a 0.1% wrong gradient.
    y_steep = [0.2, -0.4, 0.7, 0.1, -0.3, 0.5]
    m_steep = LaplaceGradientCheckFixture.SteepThetaLaplace(y_steep, 2000.0, 1.0)
    @test check_protocol(m_steep, [0.0003], Float64[], [log(0.4)])
    @test m_steep.calls[] > 3
    err = try
        check_protocol(LaplaceGradientCheckFixture.SteepThetaLaplace(y_steep, 2000.0, 1.001),
            [0.0003], Float64[], [log(0.4)])
        nothing
    catch e
        e
    end
    @test err isa ProtocolViolation
    @test occursin("central difference", err.message) && occursin("at step", err.message)
end

@testset "check_protocol: integrated_families at small SDs" begin
    for scale in (0.005, 1.0e-5)
        Z, Y = LaplaceGradientCheckFixture.growth_data(scale; n = 8)
        θ = [1.0, 0.5] .+ 0.3 * scale
        σ = [log(1.2 * scale)]
        ω = [log(1.3 * scale), 0.3 * scale, log(0.6 * scale)]
        m_full = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y; hook = false, integrated = [1])
        @test check_protocol(m_full, θ, σ, ω)

        # Negative control: wrong population gradient is still rejected and names the step.
        m_bad_pop = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y; hook = false,
            integrated = [1], gω_scale = [1.0, -1.0, 1.0])
        err = try
            check_protocol(m_bad_pop, θ, σ, ω)
            nothing
        catch e
            e
        end
        @test err isa ProtocolViolation
        @test occursin("central difference", err.message) && occursin("at step", err.message)
    end

    # Partial integration (family 1 sampled, family 2 is a 2×2 correlated block at small SD).
    Z3, Y3 = LaplaceGradientCheckFixture.cubic_growth_data(0.005; n = 6)
    θ3 = [1.0, 0.5, -0.2] .+ 0.001
    σ3 = [log(0.006)]
    ω3 = [log(0.006), log(0.004), 0.0015, log(0.0035)]
    m_part = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z3, Y3; extra_diag = true,
        hook = false, integrated = [2])
    @test check_protocol(m_part, θ3, σ3, ω3)

    m_bad_sampled = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z3, Y3; extra_diag = true,
        hook = false, integrated = [2], sampled_scale = 1.01)
    err = try
        check_protocol(m_bad_sampled, θ3, σ3, ω3)
        nothing
    catch e
        e
    end
    @test err isa ProtocolViolation
    @test occursin("sampled entries", err.message) && occursin("at step", err.message)
end

@testset "check_protocol: negative controls on wrong gradients at small SD" begin
    scale = 0.005
    Z, Y = LaplaceGradientCheckFixture.growth_data(scale)
    θ = [1.0, 0.5] .+ 0.3 * scale
    σ = [log(1.2 * scale)]
    ω = [log(1.3 * scale), 0.3 * scale, log(0.6 * scale)]

    for (label, kw) in (
        ("scaled all", (; gθ_scale = [1.001, 1.001], gσ_scale = [1.001], gω_scale = [1.001, 1.001, 1.001])),
        ("wrong L21 only", (; gω_scale = [1.0, -1.0, 1.0])),
        ("wrong log L11 only", (; gω_scale = [-1.0, 1.0, 1.0])),
        ("wrong log L22 only", (; gω_scale = [1.0, 1.0, -1.0])),
        ("wrong σ only", (; gσ_scale = [-1.0])),
        ("wrong θ1 only", (; gθ_scale = [1.001, 1.0])),
    )
        m = LaplaceGradientCheckFixture.ClosedLinearLaplace(Z, Y; kw...)
        m.calls[] = 0
        err = try
            check_protocol(m, θ, σ, ω)
            nothing
        catch e
            e
        end
        @test err isa ProtocolViolation
        @test occursin("central difference", err.message)
        @test occursin("at step 5.0e-5", err.message)
        @test occursin("at step 0.0001", err.message)
        # Converged at h = 1e-4, so stops after one halving: 1 center + 2 at 1e-4 + 2 at 5e-5.
        @test m.calls[] == 5
    end
end

@testset "directional difference helper and omega scales" begin
    # _omega_direction_scales on equal-size and ragged layouts, plus edge values.
    @test NE._omega_direction_scales(NLMELayout(1, 0, [1, 1]), [log(0.01), log(5.0)]) == [1.0, 1.0]
    s2 = NE._omega_direction_scales(NLMELayout(2, 1, [2]), [log(0.01), 0.003, log(0.004)])
    @test s2 ≈ [1.0, hypot(0.003, 0.004), 1.0]
    sr = NE._omega_direction_scales(
        RaggedNLMELayout(1, 0, [2, 3], [[1, 2]]),
        [log(0.1), 0.03, log(0.04), log(0.2), 0.06, log(0.08), 0.03, 0.04, log(0.12)])
    @test sr ≈ [1.0, hypot(0.03, 0.04), 1.0,
        1.0, hypot(0.06, 0.08), 1.0,
        hypot(0.03, 0.04, 0.12), hypot(0.03, 0.04, 0.12), 1.0]
    # Underflow guard: exp(-1000) == 0 with zero off-diagonal falls back to 1.0.
    @test NE._omega_direction_scales(NLMELayout(0, 0, [2]), [0.0, 0.0, -1000.0]) == [1.0, 1.0, 1.0]
    # Correlated entry keeps its scale when the diagonal is tiny.
    @test NE._omega_direction_scales(NLMELayout(0, 0, [2]), [0.0, 0.5, log(2.7e-18)]) == [1.0, 0.5, 1.0]

    fail(msg) = throw(ProtocolViolation(Nothing, msg))

    # Non-finite directional derivative is rejected immediately without calling value_at.
    calls = Ref(0)
    @test_throws ProtocolViolation NE._check_directional_difference(
        fail, "test", t -> (calls[] += 1; t), 0.0, NaN, 1.0e-5)
    @test calls[] == 0

    # Domain boundary at h0 = 1e-4: NaN outside |t| ≤ 3e-5, smooth inside.
    bounded(t) = abs(t) > 3.0e-5 ? NaN : sin(t)
    @test NE._check_directional_difference(fail, "test", bounded, 0.0, 1.0, 1.0e-5) === nothing
    @test_throws ProtocolViolation NE._check_directional_difference(
        fail, "test", bounded, 0.0, 1.01, 1.0e-5)

    # Noisy values: stops promptly via stall/roundoff guard rather than exhausting all halvings.
    noisy_calls = Ref(0)
    noisy(t) = (noisy_calls[] += 1; t + 1.0e-6 * (t > 0 ? 1.0 : -1.0))
    @test_throws ProtocolViolation NE._check_directional_difference(
        fail, "test", noisy, 0.0, 1.0, 1.0e-5)
    @test noisy_calls[] <= 12
end
