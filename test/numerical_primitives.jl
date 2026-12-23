using NLMEEstimation
using LinearAlgebra
using Random
using Test
import NLMEEstimation as NE

# Scripted observation replicates isolate the discrepancy conversion from fitting
# and simulation error. The two rows have zero mean and zero cross-covariance.
mutable struct PrimitiveObservationSource
    values::Matrix{Float64}
    calls::Int
end
function NE.observation_moments(m::PrimitiveObservationSource, ids, θ, σ, H)
    m.calls += 1
    return [(copy(m.values[:, m.calls]), zeros(size(m.values, 1))) for _ in ids]
end

@testset "prediction discrepancies: library quantiles and finite clamps" begin
    Y = [-3.0 -2 -1 0 0 1 2 3; 0 1 -1 2 -2 -1 1 0]
    model = PrimitiveObservationSource(Y, 0)
    layout = NLMELayout(0, 0, [1])
    prior = NormalREPrior(layout, [0.0])
    ys = [[-10.0, -10.0], [10.0, 10.0], [0.5, 0.5]]
    epred, npd, pde, npde = NE._prediction_discrepancies(
        model, layout, [3, 1, 2], Float64[], Float64[], prior, ys, 8, Xoshiro(42))
    @test model.calls == 8
    @test length(epred) == length(npd) == length(pde) == length(npde) == 3
    # Φ⁻¹(1/16), Φ⁻¹(15/16), Φ⁻¹(5/8); endpoints before clamping are 0 and 1.
    for (i, p, q) in ((1, 1/16, -1.5341205443525463),
            (2, 15/16, 1.5341205443525463), (3, 5/8, 0.31863936396437514))
        @test epred[i] == zeros(2)
        @test pde[i] == fill(p, 2)
        @test npd[i] ≈ fill(q, 2) atol=2e-14
        @test npde[i] ≈ fill(q, 2) atol=2e-14
        @test all(isfinite, npd[i]) && all(isfinite, npde[i])
    end
end

@testset "importance proposal: normalization, scale and random stream" begin
    K, logdet_A = 9, 0.37
    for (d, ν) in ((1, 1.0), (2, 4.0), (3, Inf)), scale in (0.7, 1.0, 2.0)
        a = ImportanceSampling(draws=K, df=ν, scale=scale)
        rng, control = Xoshiro(17), Xoshiro(17)
        Z, offset = NE._marginal_points(a, rng, d, logdet_A)
        base_draws = randn(control, d, K)
        if isfinite(ν)
            for j in 1:K
                base_draws[:, j] .*= sqrt(ν / sum(abs2, randn(control, Int(ν))))
            end
        end
        @test Z == scale .* base_draws
        @test randn(rng, 3) == randn(control, 3)
        for j in 1:K
            z = base_draws[:, j]
            # Independently known Cauchy, bivariate t4 and Gaussian densities.
            q = ν == 1 ? inv(π * (1 + z[1]^2)) :
                ν == 4 ? inv(2π) * (1 + sum(abs2, z)/4)^(-3) :
                exp(-sum(abs2, z)/2) / (2π)^(d/2)
            @test offset[j] ≈ -log(K*q) + logdet_A + d*log(scale) atol=2e-13
        end
    end
    # The extraction does not broaden the public df contract.
    @test_throws ArgumentError NE._check_approximation(ImportanceSampling(df=1.5))
    @test_throws ArgumentError NE._check_approximation(ImportanceSampling(df=0))
    @test NE._check_approximation(ImportanceSampling(df=Inf)) === nothing
end

@testset "adaptive quadrature: tensor order and normalization" begin
    # Three-node physicists' Hermite rule becomes standard-normal points
    # -sqrt(3), 0, sqrt(3), with masses 1/6, 2/3, 1/6.
    a = AdaptiveGaussHermite(nodes=3)
    logdet_A = 0.37
    Z, offset = NE._marginal_points(a, Xoshiro(1), 2, logdet_A)
    x, w = [-sqrt(3.0), 0.0, sqrt(3.0)], [1/6, 2/3, 1/6]
    expected_Z = hcat(([x[i], x[j]] for j in 1:3 for i in 1:3)...)
    @test Z ≈ expected_Z atol=2e-14
    expected_mass = [w[i]*w[j] for j in 1:3 for i in 1:3]
    mass = exp.(offset .- vec(sum(abs2, Z; dims=1))./2 .- log(2π) .- logdet_A)
    @test mass ≈ expected_mass atol=2e-14
    @test sum(mass) ≈ 1.0 atol=2e-14
    @test sum(mass .* Z[1, :].^2) ≈ 1.0 atol=2e-14
    @test sum(mass .* Z[1, :].^2 .* Z[2, :].^2) ≈ 1.0 atol=2e-14
    for d in (1, 2, 1000)
        point, weight = NE._marginal_points(AdaptiveGaussHermite(nodes=1), Xoshiro(1), d, logdet_A)
        @test point == zeros(d, 1)
        @test only(weight) ≈ d*log(2π)/2 + logdet_A rtol=2e-14
    end
    @test_throws ArgumentError NE._marginal_points(
        AdaptiveGaussHermite(nodes=3, max_points=8), Xoshiro(1), 2, 0.0)
    @test_throws ArgumentError NE._marginal_points(
        AdaptiveGaussHermite(nodes=2), Xoshiro(1), 64, 0.0)
end

@testset "50-node quadrature: independently referenced outer points" begin
    # mpmath 1.3.0 gauss_quadrature(50, "hermite"), 80 decimal digits.
    # The reference offset is log(w) + x^2 + log(2)/2 + 0.37.
    # FGQ 1.3.0 loses about 7.34e-10 per outer log weight; this explicit
    # 2e-9 bound covers the measured one- and two-dimensional cases.
    outer_node = 9.182406958129317366346629840239078615062
    outer_offset = 0.443909765423812186188823532021371183933
    for d in (1, 2)
        Z, offset = NE._marginal_points(
            AdaptiveGaussHermite(nodes=50), Xoshiro(1), d, 0.37)
        expected_offset = d * (outer_offset - 0.37) + 0.37
        @test Z[:, 1] ≈ fill(-sqrt(2) * outer_node, d) atol=3e-14 rtol=0
        @test Z[:, end] ≈ fill(sqrt(2) * outer_node, d) atol=3e-14 rtol=0
        @test all(isapprox.(offset[[1, end]], expected_offset; atol=2e-9, rtol=0))
    end
end
