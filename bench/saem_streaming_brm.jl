# Explicit online versus mixture updates on the BRM IV-bolus model.
include("brm_streaming.jl")
benchmark_streaming(:online)
