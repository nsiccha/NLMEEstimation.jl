using Test
using NLMEEstimation
import NLMEEstimation as NE

# Exercise task/channel ownership directly: no sampler, fit or AD compilation.
struct OrchestrationModel{L}
    layout::L
    extra_values::Int
    failure::Union{Nothing,Exception}
    batches::Vector{Vector{Int}}
end
NE.nlme_layout(m::OrchestrationModel) = m.layout
NE.evaluation_style(::OrchestrationModel) = BatchedEvaluation()
function NE.conditional_loglikelihoods(m::OrchestrationModel, subjects, θ, σ, H)
    push!(m.batches, collect(subjects))
    m.failure === nothing || throw(m.failure)
    values = [-sum(abs2, NE._eta_column(H, j)) for j in eachindex(subjects)]
    resize!(values, max(0, length(values) + m.extra_values))
    m.extra_values > 0 && fill!(values, 0.0)
    return values
end
function NE.conditional_loglikelihoods_and_gradients(m::OrchestrationModel, subjects, θ, σ, H)
    values = NE.conditional_loglikelihoods(m, subjects, θ, σ, H)
    return values, -2 .* H
end

@testset "SAEM lockstep orchestration" begin
    layout = NLMELayout(0, 0, [1])
    prior = NormalREPrior(layout, [0.0])
    model(; extra = 0, failure = nothing) =
        OrchestrationModel(layout, extra, failure, Vector{Int}[])
    ids = [3, 1, 2]
    θ, σ = Float64[], Float64[]

    @testset "successful mixed requests preserve order and batching" begin
        m = model()
        finished = Ref(0)
        tasks = Task[]
        result = NE._saem_chains(m, ids, θ, σ, prior, [3, 1];
                finished = () -> (finished[] += 1)) do k, target
            push!(tasks, current_task())
            η = [Float64(k)]
            value = NE._conditional_value(target.conditional, η)
            gradient = NE._conditional_value_and_gradient(target.conditional, η)
            if k == 1
                value += NE._conditional_value(target.conditional, η)
            end
            return (k, value, gradient)
        end
        @test result == [(3, -9.0, (-9.0, [-6.0])), (1, -2.0, (-1.0, [-2.0]))]
        @test m.batches == [[2, 3], [2, 3], [3]]
        @test finished[] == 2
        @test all(istaskdone, tasks)
        @test isempty(θ) && isempty(σ)
        @test NE._saem_chains((k, t) -> error("must not run"), m, ids, θ, σ,
            prior, Int[]) == []
    end

    @testset "stop and failures join every chain before returning" begin
        sentinel = ErrorException("orchestration sentinel")
        for cause in (:stop, :stop_error, :chain_error, :model_error, :finished_error)
            m = model(failure = cause == :model_error ? sentinel : nothing)
            tasks = Task[]
            cleaned = Ref(0)
            stop() = cause == :stop_error ? throw(sentinel) : cause == :stop
            finished() = cause == :finished_error ? throw(sentinel) : nothing
            result = try
                NE._saem_chains(m, ids, θ, σ, prior, 1:3; stop, finished) do k, target
                    push!(tasks, current_task())
                    try
                        cause == :chain_error && k == 1 && throw(sentinel)
                        cause == :finished_error && k == 1 && return k
                        NE._conditional_value(target.conditional, [0.0])
                    finally
                        # The scheduler must wait through yielding cleanup too.
                        yield()
                        cleaned[] += 1
                    end
                end
            catch err
                err
            end
            @test result === (cause == :stop ? nothing : sentinel)
            @test length(tasks) == 3
            @test cleaned[] == 3
            @test all(istaskdone, tasks)
            # Keep even a failing baseline probe from leaving child tasks alive.
            foreach(wait, tasks)
        end
    end

    @testset "malformed value batches fail instead of stranding a chain" begin
        for extra in (-1, 1)
            m = model(; extra)
            replies = Channel[]
            tasks = Task[]
            run = @async try
                NE._saem_chains(m, ids, θ, σ, prior, 1:3) do k, target
                    push!(tasks, current_task())
                    push!(replies, target.conditional.reply)
                    NE._conditional_value(target.conditional, [0.0])
                end
            catch err
                err
            end
            status = timedwait(() -> istaskdone(run), 5.0; pollint = 0.01)
            @test status == :ok
            # On the broken implementation a missing answer leaves a task waiting.
            # Release only this test's reply channels so its failure stays bounded.
            status == :ok || foreach(close, replies)
            result = fetch(run)
            @test result isa DimensionMismatch
            @test all(istaskdone, tasks)
            foreach(wait, tasks)
        end
    end
end
