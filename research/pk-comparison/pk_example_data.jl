# Synthetic public IV-bolus data, shared by this comparison and the SAEM benchmarks in
# `bench/`. Plain Julia: it does not depend on a BayesianRegressionModels version.
const PK_EXAMPLE = (; log_cl=0.2, slope=0.25, log_v=1.6, sd_cl=0.3, sd_v=0.15,
    additive=0.6, proportional=0.03)

function pk_example_data(n::Integer=8; seed::Integer=20261011, p=PK_EXAMPLE)
    rng = Xoshiro(seed)
    weight = collect(range(-0.8, 0.8; length=n))
    dose = fill(100.0, n)
    t = [Float64[0.5, 1, 2, 4, 8] for _ in 1:n]
    eta_cl_true = p.sd_cl .* randn(rng, n)
    eta_v_true = p.sd_v .* randn(rng, n)
    dv = map(1:n) do i
        cl = exp(p.log_cl + p.slope * weight[i] + eta_cl_true[i])
        v = exp(p.log_v + eta_v_true[i])
        pred = dose[i] / v .* exp.(-(cl / v) .* t[i])
        pred .+ (p.additive .+ p.proportional .* pred) .* randn(rng, length(t[i]))
    end
    return (; subject=["s$i" for i in 1:n], weight, dose, t, dv)
end
