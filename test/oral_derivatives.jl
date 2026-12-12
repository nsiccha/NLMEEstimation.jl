using NLMEEstimation, NLMEEstimation.ReferenceModels
using DifferentiationInterface: AutoEnzyme
import Enzyme
using Test

@testset "Oral model first derivatives through coincident rates" begin
    # Unit dose and volume. Differentiate the original difference of exponentials
    # in high precision, independently of the two numerical forms in bateman.
    function reference(ka, ke, t)
        a, e = BigFloat(ka), BigFloat(ke)
        if a == e
            b = t * exp(-a * t)
            da = de = -t * b / 2
        else
            b = (exp(-e * t) - exp(-a * t)) / (a - e)
            da = (t * exp(-a * t) - b) / (a - e)
            de = (b - t * exp(-e * t)) / (a - e)
        end
        μ = a * b
        return Float64(μ), Float64[μ + a^2 * da, a * e * de, -μ - a * e * de]
    end

    η, σ = zeros(3), zeros(1)
    # At t = 1 the small-gap switch is at |ka - ke| = 1/8.
    rates = [0.0, -eps(), eps(), -1e-12, 1e-12, -log(2), log(2), log(1000)]
    for sign in (-1, 1), offset in (-1e-10, 0.0, 1e-10)
        push!(rates, log1p(sign * (1/8 + offset)))
    end
    for t in (0.0, 1.0, 5.0)
        subject = PKSubject(1.0, 70.0, [t], [1.0])
        m = OneCompartmentOral([subject]; backend = AutoEnzyme(), error_model = AdditiveError())
        for (a, e) in vcat([(a, 0.0) for a in rates], [(0.0, log(1000))])
            θ = [a, e, 0.0, 0.0]
            μ, J = reference(exp(a), exp(e), t)
            means, _, Jμ, Jv = observation_moments_and_jacobians(m, 1, θ, σ, η)
            @test only(means) ≈ μ rtol = 2e-14
            @test vec(Jμ) ≈ J atol = 2e-14
            @test iszero(Jv)
            batch = only(observation_moments_and_jacobians(m, [1], θ, σ, reshape(η, 3, 1)))
            @test vec(batch[3]) ≈ J atol = 2e-14
            _, g = conditional_loglikelihood_and_gradient(m, 1, θ, σ, η)
            @test g ≈ (1 - μ) .* J atol = 2e-14
        end
    end

    # The proportional error term depends on the prediction too.
    m = OneCompartmentOral([PKSubject(1, 70, [1.0], [1.0])]; backend = AutoEnzyme())
    μ, J = reference(1, 1, 1)
    _, _, _, Jv = observation_moments_and_jacobians(m, 1, zeros(4), zeros(2), η)
    @test vec(Jv) ≈ 2μ .* J
    _, gθ, _ = conditional_loglikelihood_and_population_gradient(m, 1, zeros(4), zeros(2), η)
    v = 1 + μ^2
    @test gθ[1:3] ≈ ((1 - μ) / v + μ * ((1 - μ)^2 / v^2 - 1/v)) .* J
end
