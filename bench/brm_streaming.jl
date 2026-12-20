# Compare the explicit online update or the default update with the mixture.
include("brm_setup.jl")
include("brm_pk_model.jl")

function streaming_runs(fit, mode)
    fit(:online, 4; warmup=true)
    fit(:mixture, 4; warmup=true)
    # BRM includes the weight slope in the closed-form update for this model.
    @assert fit(:auto, 4; warmup=true).numeric_mstep == :online
    for m in (mode, :mixture), iterations in (100, 200)
        fit(m, iterations)
    end
end

function benchmark_streaming(mode; n=80, p=PK_EXAMPLE)
    BLAS.set_num_threads(1)
    data = pk_example_data(n; p)
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    construction = @timed brm_nlme_model(RKBRMI(pk_brmi(data; p)); ad_backend)
    model = construction.value
    @printf("construction\tseconds=%.6f\tbytes=%d\n", construction.time, construction.bytes)
    flush(stdout)

    start = pk_start(model; p)
    @assert check_protocol(model, start.theta, start.sigma, start.omega; η=start.eta)

    function fit(m, iterations; warmup=false)
        options = SAEMOptions(; iterations, burnin=iterations ÷ 2,
            mcmc_burnin=15, mh_rounds=1, adapt_iterations=iterations ÷ 2,
            numeric_maxiter=12, mstep_interval=1, numeric_mstep=m)
        GC.gc()
        measured = @timed saem(model, start.theta, start.sigma, start.omega;
            rng=Xoshiro(5), options, kernel=StandardSAEMMH())
        result = measured.value
        all(isfinite, (result.theta..., result.sigma..., result.omega...)) ||
            error("non-finite SAEM estimate")
        @printf("fit\tmode=%s\tresolved=%s\titerations=%d\twarmup=%s\tseconds=%.6f\tbytes=%d\taccept_rw=%.4f\ttheta=%s\tsigma=%s\tomega_diag=%s\n",
            m, result.numeric_mstep, iterations, warmup, measured.time, measured.bytes,
            result.acceptance.random_walk, repr(result.theta), repr(result.sigma),
            repr(diag(result.omega_matrix)))
        flush(stdout)
        return result
    end
    streaming_runs(fit, mode)
end
