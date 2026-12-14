# The IV-bolus NLME model of `research/pk-comparison`, written for BRM 0.3.0. Model code
# follows Julia there: each subject's `dv[i]` is a vector, so its law is dotted.
include(joinpath(@__DIR__, "..", "research", "pk-comparison", "pk_example_data.jl"))

function pk_brmi(data)
    @brm data begin
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        effect(log_CL, Intercept) ~ Normal(0.2, 1)
        effect(log_CL, weight) ~ Normal(0, 0.5)
        effect(log_V, Intercept) ~ Normal(1.6, 1)
        sd(:, pk) ~ Exponential(1)
        @plate for i in eachindex(log_CL)
            CL = exp(log_CL[i])
            V = exp(log_V[i])
            pred[i] = dose[i] / V .* exp.(-(CL / V) .* t[i])
            dv[i] .~ Normal.(pred[i], sigma .+ 0.03 .* pred[i])
        end
    end
end
