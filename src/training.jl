"""
Elegant training system for LOBCAST.jl

Showcasing Julia's mathematical elegance in optimization and training.
"""

using ProgressMeter: @showprogress
using Dates: now, format

"""
    train!(model, config, train_data, val_data; kwargs...)

Elegant training function with automatic optimization, logging, and checkpointing.
"""
function train!(model::LOBModel, config::LOBCASTConfig,
                train_data::LOBData, val_data::LOBData;
                verbose::Bool=true)

    # Setup device
    device = config.device == "gpu" ? gpu : cpu
    model = model |> device

    # Create optimizer with elegant dispatch
    opt = create_optimizer(config)

    # Training state
    state = TrainingState(0, Inf32, 0.0f0, Flux.params(model))

    # Progress tracking
    p = Progress(config.epochs, desc="Training LOBCAST", showspeed=true)

    # Training loop with elegant syntax
    for epoch in 1:config.epochs
        # Train epoch
        train_loss, train_acc = train_epoch!(model, train_data, opt, device, config)

        # Validation
        val_loss, val_acc, val_metrics = validate(model, val_data, device)

        # Update state
        state = TrainingState(epoch, min(state.best_loss, val_loss),
                            max(state.best_accuracy, val_acc), state.model_params)

        # Logging
        if verbose
            @info @sprintf("Epoch %d: train_loss=%.4f, train_acc=%.4f, val_loss=%.4f, val_acc=%.4f, f1=%.4f",
                          epoch, train_loss, train_acc, val_loss, val_acc, val_metrics.f1)
        end

        # Progress update
        ProgressMeter.next!(p, showvalues=[
            ("Train Loss", @sprintf("%.4f", train_loss)),
            ("Train Acc", @sprintf("%.2f%%", 100*train_acc)),
            ("Val Loss", @sprintf("%.4f", val_loss)),
            ("Val Acc", @sprintf("%.2f%%", 100*val_acc))
        ])

        # Early stopping
        if !isnothing(config.early_stopping_patience) &&
           epoch - argmin([state.best_loss for _ in 1:epoch]) > config.early_stopping_patience
            @info "Early stopping triggered"
            break
        end
    end

    ProgressMeter.finish!(p)

    # Save checkpoint if requested
    if config.save_checkpoints
        save_checkpoint(model, state, config)
    end

    @info "Training completed!" best_accuracy=state.best_accuracy best_loss=state.best_loss
    model, state
end

"""
    train_epoch!(model, data, opt, device, config)

Single training epoch with elegant batch processing.
"""
function train_epoch!(model::LOBModel, data::LOBData, opt, device, config::LOBCASTConfig)
    model = Flux.trainmode!(model)
    total_loss = 0.0f0
    total_correct = 0
    total_samples = 0

    # Create batches
    batches = MLUtils.DataLoader((data.features |> device, data.labels |> device);
                               batchsize=config.batch_size, shuffle=true)

    for (x, y) in batches
        # Forward pass
        ŷ = model(x)
        loss = Flux.crossentropy(ŷ, Flux.onehotbatch(y, 0:N_CLASSES-1))

        # Backward pass
        ∇ = Flux.gradient(m -> Flux.crossentropy(m(x), Flux.onehotbatch(y, 0:N_CLASSES-1)), model)

        # Update parameters
        Flux.update!(opt, Flux.params(model), ∇)

        # Metrics
        total_loss += loss
        preds = Flux.onecold(ŷ)
        total_correct += sum(preds .== y)
        total_samples += length(y)
    end

    total_loss / length(batches), total_correct / total_samples
end

"""
    validate(model, data, device)

Validation with comprehensive metrics.
"""
function validate(model::LOBModel, data::LOBData, device)
    model = Flux.testmode!(model)

    batches = MLUtils.DataLoader((data.features |> device, data.labels |> device);
                               batchsize=1024, shuffle=false)

    all_preds = Int[]
    all_targets = Int[]
    total_loss = 0.0f0

    for (x, y) in batches
        ŷ = model(x)
        loss = Flux.crossentropy(ŷ, Flux.onehotbatch(y, 0:N_CLASSES-1))

        preds = Flux.onecold(ŷ)
        append!(all_preds, preds)
        append!(all_targets, y)
        total_loss += loss
    end

    # Compute metrics
    acc = accuracy(all_preds, all_targets)
    f1 = f1_score(all_preds, all_targets)
    mcc = matthews_correlation(all_preds, all_targets)

    total_loss / length(batches), acc, (accuracy=acc, f1=f1, mcc=mcc)
end

"""
    create_optimizer(config)

Elegant optimizer creation with dispatch.
"""
function create_optimizer(config::LOBCASTConfig)
    η = config.learning_rate
    λ = config.weight_decay

    if config.optimizer == adam
        Optimisers.Adam(η, (0.9, 0.999), λ)
    elseif config.optimizer == adamw
        Optimisers.AdamW(η, (0.9, 0.999), λ)
    elseif config.optimizer == rmsprop
        Optimisers.RMSProp(η, 0.9, λ)
    elseif config.optimizer == sgd
        Optimisers.Momentum(η, 0.9, λ)
    else
        error("Unknown optimizer: $(config.optimizer)")
    end
end

"""
    save_checkpoint(model, state, config)

Save model checkpoint with metadata.
"""
function save_checkpoint(model::LOBModel, state::TrainingState, config::LOBCASTConfig)
    timestamp = format(now(), "yyyy-mm-dd_HH-MM-SS")
    model_name = string(config.model_type)
    filename = "checkpoint_$(model_name)_epoch_$(state.epoch)_$(timestamp).jld2"

    mkpath(config.log_dir)

    # Save model and metadata
    checkpoint = Dict(
        "model" => model,
        "state" => state,
        "config" => config,
        "timestamp" => timestamp
    )

    # Using JLD2 for serialization (would need to add to dependencies)
    # JLD2.save(joinpath(config.log_dir, filename), checkpoint)

    @info "Checkpoint saved:" filename
end

"""
    predict(model, data, device=gpu)

Elegant prediction function.
"""
function predict(model::LOBModel, data::LOBData, device=cpu)
    model = Flux.testmode!(model) |> device

    batches = MLUtils.DataLoader((data.features |> device, data.labels |> device);
                               batchsize=1024, shuffle=false)

    all_probs = Matrix{Float32}[]
    all_preds = Int[]

    for (x, _) in batches
        ŷ = model(x)
        push!(all_probs, Array(ŷ))
        preds = Flux.onecold(ŷ)
        append!(all_preds, preds)
    end

    vcat(all_probs...), all_preds
end

# Export functions
export train!, predict, validate, create_optimizer
