using NLMEEstimation
import NLMEEstimation as NE
using Test

@testset "Warm starts by column and by subject" begin
    layout = NLMELayout(0, 0, [2])
    columns = AbstractVector[Float32[1, 2], [3, 2^24 + 1]]
    H = NE._starting_batch(layout, columns, [3, 1])
    @test H isa Matrix{Float64}
    @test H == [1 3; 2 (2^24 + 1)]
    @test NE._starting_batch(layout, [[1, 2]], [1]) == H[:, 1:1]
    @test NE._starting_batch(layout, Vector{Int}[], Int[]) == zeros(2, 0)
    @test_throws DimensionMismatch NE._starting_batch(layout, [[1]], [1])
    @test_throws DimensionMismatch NE._starting_batch(layout, columns, [1])

    ragged = RaggedNLMELayout(0, 0, [1], [[1], [1], [1, 1]])
    for (l, modes) in ((layout, H), (ragged, [[1.0, 2.0], [3.0]]))
        result = NE._ebe_result(modes, [3, 1], nothing, zeros(2), zeros(2),
            fill(false, 2), [7, 9], zeros(2), fill(false, 2), QuasiNewtonEBE())
        @test NE._starting_batch(l, result, [1]) == NE._columns(modes, [2])
        reordered = NE._starting_batch(l, result, [1, 3])
        @test reordered == NE._columns(modes, [2, 1])
        NE._column(reordered, 2)[1] = -1
        @test NE._column(modes, 1)[1] == 1
        @test_throws ArgumentError NE._starting_batch(l, result, [3, 2])
        message = sprint(showerror, EBEConvergenceError([1, 3], result))
        @test occursin("subject 1: 9 iterations", message)
        @test occursin("subject 3: 7 iterations", message)
    end
end
