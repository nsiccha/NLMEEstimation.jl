using LinearAlgebra, Random, Test
using NLMEEstimation, NLMEEstimation.ReferenceModels

@testset "Covariance inputs" begin
    flat = NLMELayout(2, 1, [2])
    ragged = RaggedNLMELayout(2, 1, [2], [[1, 1], [1]])
    convert_flat(A) = omega_parameters(flat, A)
    convert_ragged(A) = omega_parameters(ragged, [A])

    # The covariance contract applies to every logical entry, even on the
    # side that Cholesky would otherwise ignore.
    for convert in (convert_flat, convert_ragged, FixedOmega, A -> FixedOmega(correlation = A))
        A = [1.0 0.0; 0.9 1.0]
        @test_throws ArgumentError convert(A)
        @test_throws ArgumentError convert(A')
        @test_throws ArgumentError convert([1.0 2.0; 2.0 1.0])
        for value in (NaN, Inf, -Inf), i in eachindex(A)
            B = [1.0 0.2; 0.2 1.0]
            B[i] = value
            @test_throws ArgumentError convert(B)
        end
        for side in (:L, :U)
            B = side == :L ? [1.0 NaN; 0.2 1.0] : [1.0 0.2; NaN 1.0]
            result = convert(Symmetric(B, side))
            matrix = result isa FixedOmega ? result.correlation : omega_matrix(flat, result)
            @test matrix ≈ [1.0 0.2; 0.2 1.0]
        end
    end
    for value in (NaN, Inf, -Inf)
        @test_throws ArgumentError omega_parameters(NLMELayout(0, 0, [1]), fill(value, 1, 1))
        @test_throws ArgumentError omega_parameters(
            RaggedNLMELayout(0, 0, [1], [[1]]), [fill(value, 1, 1)])
    end

    # The discrepancy is small on the scale of the whole matrix but large
    # relative to the standard deviations of the two margins.
    @test_throws ArgumentError convert_flat([1e-20 0.0; 1e-14 1.0])
    @test_throws ArgumentError omega_parameters(NLMELayout(0, 0, [1, 1]), [1.0 0; eps() 1])
    @test_throws "family 2[2, 1]" omega_parameters(
        RaggedNLMELayout(0, 0, [1, 2], [[1, 2]]), [ones(1, 1), [1.0 0; Inf 1]])
    @test_throws "block 2" omega_parameters(
        NLMELayout(0, 0, [1, 2]), [1.0 0 0; 0 1 0; 0 0.9 1])
    @test_throws DimensionMismatch convert_ragged(ones(1, 1))

    for T in (Float32, Float64, BigFloat)
        A = T[1 0.25; 0.25 1]
        A[2, 1] += 2eps(T)
        original = copy(A)
        expected = (A + A') / 2
        ω = convert_flat(A)
        @test eltype(ω) == T
        @test convert_ragged(A') == ω
        @test omega_matrix(flat, ω)[2, 1] == expected[2, 1]
        @test FixedOmega(A).correlation == Float64.(expected)
        @test A == original
    end
    @test convert_flat([1 0; 0 1]) == zeros(3)

    for side in (:U, :L)
        A = Symmetric([1.0 0.0; 0.9 1.0], side)
        η = [1.0, -1.0]
        lp = -(2log(2π) + logdet(A) + η' * (A \ η)) / 2
        @test re_logprior(NormalREPrior(flat, convert_flat(A)), η) ≈ lp
        @test re_logprior(RaggedNormalREPrior(ragged, convert_ragged(A)), 1, [η; η]) ≈ 2lp
    end

    # Even a zero-subject request must validate Ω before entering the draw loop.
    simulate(A) = simulate_one_compartment_oral(Xoshiro(1), zeros(4), zeros(2), A; nsubjects = 0)
    @test_throws DimensionMismatch simulate(ones(1, 1))
    for value in (0.9, Inf, NaN)
        A = Matrix(1.0I, 3, 3)
        A[3, 1] = value
        @test_throws ArgumentError simulate(A)
        @test_throws ArgumentError simulate(A')
        @test isempty(first(simulate(Symmetric(A, :U))))
    end
end
