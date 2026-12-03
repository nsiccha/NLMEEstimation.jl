using Test
using NLMEEstimation
import NLMEEstimation as NE

struct ProposalFailureModel{E}
    failure::E
end
NE.nlme_layout(::ProposalFailureModel) = NLMELayout(0, 0, [1])
NE.conditional_loglikelihoods(::ProposalFailureModel, subjects, θ, σ, H) =
    [H[1, k] < 0 ? -Inf : -H[1, k]^2 for k in eachindex(subjects)]
function NE.conditional_loglikelihoods_and_gradients(m::ProposalFailureModel, subjects, θ, σ, H)
    any(<(0), H) && throw(m.failure)
    return NE.conditional_loglikelihoods(m, subjects, θ, σ, H), -2 .* H
end

@testset "MALA propagates unexpected model failures" begin
    H = [0.5 0.5]
    proposal = [-0.5 0.7]
    prior = NormalREPrior(NLMELayout(0, 0, [1]), [0.0])
    evaluate(m, proposed) = NE._saem_mala_proposal_gradients(m, [1, 2], Float64[],
        Float64[], prior, proposed, H)
    sentinel = ErrorException("gradient implementation failed")
    result = try
        evaluate(ProposalFailureModel(sentinel), copy(proposal))
    catch err
        err
    end
    @test result === sentinel
    # A supported domain rejection still repairs only the excluded subject.
    for failure in (DomainError(-0.5), OverflowError("proposal overflow"))
        proposed = copy(proposal)
        f, G, rejected = evaluate(ProposalFailureModel(failure), proposed)
        @test rejected == [true, false]
        @test proposed == [0.5 0.7]
        @test all(isfinite, f)
        @test G == -3 .* proposed
    end
    @test H == [0.5 0.5]
    @test proposal == [-0.5 0.7]
end
