using Test

# Without an argument every file runs in this process. `runtests.jl k/n` runs the
# k-th of n groups, every n-th file from the k-th on: the parallel jobs of
# `.github/workflows/ci-test.yml`.
const TEST_FILES = ["changelog.jl", "docstrings.jl", "layout.jl", "covariance_inputs.jl",
    "oral_derivatives.jl", "protocol.jl", "empirical_bayes.jl", "ragged.jl",
    "ebe_large_subjects.jl", "kinks.jl", "focei.jl", "covariance.jl", "marginal.jl",
    "louis.jl", "ragged_covariance.jl", "diagnostics.jl", "numerical_primitives.jl",
    "saem.jl", "saem_nuts.jl", "saem_start_floor.jl", "saem_mala.jl",
    "saem_failure_contract.jl", "saem_nuts_reference.jl", "saem_nuts_lockstep.jl",
    "saem_orchestration.jl", "saem_nuts_threads.jl", "saem_minibatch.jl",
    "saem_ragged_kernels.jl", "integrated_saem.jl",
    "population_gradient_hook.jl", "population_prior.jl", "fixed_omega.jl",
    "infeasible.jl", "progress.jl"]

function selected_files(args)
    isempty(args) && return TEST_FILES
    group = length(args) == 1 ? match(r"^([1-9]\d*)/([1-9]\d*)$", only(args)) : nothing
    group === nothing && error("runtests.jl takes no argument or one group `k/n`, got $args")
    k, n = parse.(Int, group.captures)
    k <= n <= length(TEST_FILES) || error("no group $k of $n among $(length(TEST_FILES)) files")
    return TEST_FILES[k:n:end]
end

@testset "NLMEEstimation" begin
    @testset "runtests.jl lists every test file once" begin
        @test sort(TEST_FILES) == sort(filter(f -> endswith(f, ".jl") &&
            f ∉ ("runtests.jl", "common.jl"), readdir(@__DIR__)))
    end
    for file in selected_files(ARGS)
        include(file)
    end
end
