using Test

# Without an argument every file runs in this process. `runtests.jl k/n` runs the
# k-th of n groups, every n-th file from the k-th on: the parallel jobs of
# `.github/workflows/ci-test.yml`.
# readdir sorts the names, so every job sees the same partition.
const TEST_FILES = filter(readdir(@__DIR__)) do file
    endswith(file, ".jl") && file ∉ ("runtests.jl", "common.jl") && isfile(joinpath(@__DIR__, file))
end

function selected_files(args)
    isempty(args) && return TEST_FILES
    group = length(args) == 1 ? match(r"^([1-9]\d*)/([1-9]\d*)$", only(args)) : nothing
    group === nothing && error("runtests.jl takes no argument or one group `k/n`, got $args")
    k, n = parse.(Int, group.captures)
    k <= n <= length(TEST_FILES) || error("no group $k of $n among $(length(TEST_FILES)) files")
    return TEST_FILES[k:n:end]
end

@testset "NLMEEstimation" begin
    files = selected_files(ARGS)
    @test !isempty(files)
    for file in files
        include(file)
    end
end
