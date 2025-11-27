"""
    LOBCAST.jl - Elegant Financial Time Series Forecasting

A modern, high-performance framework for stock price trend prediction using
Limit Order Book data. Built with Julia's elegant mathematical syntax.
"""

module LOBCAST

using Flux
using Zygote
using MLUtils
using DataFrames
using CSV
using CUDA
using Optimisers
using ProgressMeter
using Statistics
using Random
using Dates
using TOML
using ArgParse
using Logging
using JSON
using Printf

# Core types and constants
const LOB_CHANNELS = 40  # Standard LOB levels (10 × 4 features)
const N_CLASSES = 3      # Upward, Stationary, Downward trends

# Include submodules
include("types.jl")
include("config.jl")
include("data.jl")
include("models.jl")
include("training.jl")
include("metrics.jl")
include("cli.jl")

# Main API
export LOBCASTConfig, create_model, train!, predict
export load_fi2010, create_dataloaders
export accuracy, f1_score, matthews_correlation
export @config, @train

"""
    LOBCAST.main() -> Int

Main entry point for the LOBCAST CLI.
"""
function main(args::Vector{String} = ARGS)
    try
        parsed_args = parse_cli_args(args)
        execute_command(parsed_args)
        return 0
    catch e
        @error "LOBCAST failed" exception=(e, catch_backtrace())
        return 1
    end
end

"""
    @config(config_dict)

Macro for elegant configuration definition.
"""
macro config(config_dict)
    quote
        LOBCASTConfig(; $(config_dict)...)
    end
end

"""
    @train(config, model, data)

Macro for elegant training syntax.
"""
macro train(config_expr, model_expr, data_expr)
    quote
        config = $(config_expr)
        model = $(model_expr)
        train_data, val_data = $(data_expr)

        @info "Starting LOBCAST training" config.model_type config.epochs
        train!(model, config, train_data, val_data)
    end
end

end # module
