isdefined(@__MODULE__, :TestCommon) || include("common.jl")

module FixedTargetTests
using Test
import ..TestCommon
include(joinpath(@__DIR__, "..", "bench", "saem_kernels.jl"))
include(joinpath(@__DIR__, "..", "bench", "saem_mala_nonlinear.jl"))

@testset "Fixed-target drivers use the fixture's subjects and the two joint MH moves" begin
    full, prior, truth = gaussian_fixture()
    ids = [2, 1]
    model = CorrelatedGaussianBatch(full.y[:, ids], full.Q[ids])
    L = prior.cholesky_factor
    ω = omega_parameters(nlme_layout(model), Matrix(L * L'))
    fixture = () -> (model, re_prior(model, ω), truth[:, ids])
    cfg = (scale = 0.5,)
    seed = 41
    trial = fixed_trial(:MH, cfg, seed; steps = 1, fixture)
    sample = standard_mh_draws(MersenneTwister(seed), model, Float64[], Float64[], ω;
        burnin = 0, n_draws = 1, rw_scale = cfg.scale)
    @test trial.mse ≈ mean(abs2, sample.draws[:, :, 1] - truth[:, ids])
    @test trial.acceptance == sample.acceptance.random_walk
    @test trial.independence_acceptance == sample.acceptance.prior
    @test trial.steps == fill(cfg.scale, length(ids))
    @test_throws DimensionMismatch fixed_trial(:MH, cfg, seed; steps = 1,
        fixture = () -> (model, prior, truth))

    mala = fixed_trial(:MALA, (metric = :prior, eps = 0.1, target = 0.574), seed;
        steps = 1, fixture)
    @test isfinite(mala.mse)
    @test length(mala.steps) == length(ids)
    @test nsubjects(nonlinear_model(1; subjects = 3)) == 3
end
end
