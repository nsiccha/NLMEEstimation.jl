# The IV-bolus NLME model of `research/pk-comparison`, written for BRM 0.3.0. Model code
# follows Julia there: each subject's `dv[i]` is a vector, so its law is dotted.
include(joinpath(@__DIR__, "..", "research", "pk-comparison", "pk_example_data.jl"))

function pk_brmi(data; p=PK_EXAMPLE, slope_sd=0.5)
    inputs = (; data..., cl_center=p.log_cl, v_center=p.log_v, slope_sd,
        proportional=p.proportional)
    @brm inputs begin
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        effect(log_CL, Intercept) ~ Normal(cl_center, 1)
        effect(log_CL, weight) ~ Normal(0, slope_sd)
        effect(log_V, Intercept) ~ Normal(v_center, 1)
        sd(:, pk) ~ Exponential(1)
        @plate for i in eachindex(log_CL)
            CL = exp(log_CL[i])
            V = exp(log_V[i])
            pred[i] = dose[i] / V .* exp.(-(CL / V) .* t[i])
            dv[i] .~ Normal.(pred[i], sigma .+ proportional .* pred[i])
        end
    end
end

# Address the generating point by the model's own predictors and covariance block.
pk_start(model; p=PK_EXAMPLE) = brm_nlme_start(model, (;
    log_CL=(; Intercept=p.log_cl, weight=p.slope), log_V=(; Intercept=p.log_v),
    sigma=p.additive, pk=[p.sd_cl^2 0.0; 0.0 p.sd_v^2]))
