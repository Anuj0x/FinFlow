"""
Type definitions for LOBCAST.jl - Elegant and type-safe.
"""

# Model types with elegant enum-like behavior
@enum ModelType begin
    mlp = 1
    cnn1d = 2
    transformer = 3
    tcn = 4
    lstm = 5
end

@enum DatasetType begin
    fi2010 = 1
    lobster = 2
    synthetic = 3
end

@enum NormalizationType begin
    zscore = 1
    minmax = 2
    robust = 3
    none = 4
end

@enum OptimizerType begin
    adam = 1
    adamw = 2
    rmsprop = 3
    sgd = 4
end

# Elegant struct definitions with defaults
Base.@kwdef mutable struct LOBCASTConfig
    # Core settings
    model_type::ModelType = mlp
    dataset::DatasetType = fi2010
    seed::Int = 42

    # Data configuration
    observation_period::Int = 100
    prediction_horizon::Int = 5
    batch_size::Int = 64

    # Training parameters
    epochs::Int = 100
    learning_rate::Float32 = 1e-3
    weight_decay::Float32 = 1e-4
    optimizer::OptimizerType = adamw

    # Data splits
    train_split::Float32 = 0.7
    val_split::Float32 = 0.15

    # Hardware
    device::String = CUDA.functional() ? "gpu" : "cpu"
    num_workers::Int = min(4, Threads.nthreads())

    # Advanced features
    use_mixed_precision::Bool = true
    gradient_clip::Float32 = 1.0
    early_stopping_patience::Union{Int, Nothing} = 10

    # Experiment tracking
    experiment_name::Union{String, Nothing} = nothing
    log_dir::String = "logs"
    save_checkpoints::Bool = true
end

# Elegant data structures
struct LOBData
    features::Array{Float32, 3}  # [samples, seq_len, channels]
    labels::Vector{Int}          # [samples]
    scaler::Union{Nothing, Any}  # For normalization
end

struct TrainingState
    epoch::Int
    best_loss::Float32
    best_accuracy::Float32
    model_params::Any
end

# Elegant display methods
function Base.show(io::IO, config::LOBCASTConfig)
    println(io, "LOBCASTConfig:")
    println(io, "  Model: $(config.model_type)")
    println(io, "  Dataset: $(config.dataset)")
    println(io, "  Observation period: $(config.observation_period)")
    println(io, "  Batch size: $(config.batch_size)")
    println(io, "  Epochs: $(config.epochs)")
    println(io, "  Device: $(config.device)")
end

# Type-safe conversion utilities
function to_enum(::Type{T}, value::Union{String, Int}) where T <: Enum
    if value isa String
        return getfield(@__MODULE__, Symbol(value))::T
    else
        return T(value)
    end
end

# Elegant validation
function validate_config(config::LOBCASTConfig)
    @assert config.observation_period > 0 "Observation period must be positive"
    @assert 0 < config.train_split + config.val_split < 1 "Invalid data splits"
    @assert config.learning_rate > 0 "Learning rate must be positive"
    config
end

# Export types
export ModelType, DatasetType, NormalizationType, OptimizerType
export LOBCASTConfig, LOBData, TrainingState
export validate_config, to_enum
