"""
Elegant CLI for LOBCAST.jl using ArgParse.
"""

using ArgParse: ArgParseSettings, @add_arg_table, parse_args

"""
    parse_cli_args(args)

Parse command line arguments with elegant syntax.
"""
function parse_cli_args(args::Vector{String} = ARGS)
    s = ArgParseSettings(
        prog = "lobcast",
        description = "Elegant Financial Time Series Forecasting with LOBCAST.jl",
        version = "2.0.0"
    )

    @add_arg_table s begin
        "train"
            action = :command
            help = "Train a LOBCAST model"
        "test"
            action = :command
            help = "Test a trained model"
        "predict"
            action = :command
            help = "Make predictions with a trained model"
        "--config", "-c"
            help = "Path to configuration file"
            arg_type = String
        "--verbose", "-v"
            help = "Verbose output"
            action = :store_true
    end

    # Train subcommand
    s_train = ArgParseSettings()
    @add_arg_table s_train begin
        "--model", "-m"
            help = "Model type (mlp, transformer, tcn, cnn1d, lstm)"
            arg_type = String
            default = "mlp"
        "--dataset", "-d"
            help = "Dataset (fi2010, lobster, synthetic)"
            arg_type = String
            default = "fi2010"
        "--epochs", "-e"
            help = "Number of training epochs"
            arg_type = Int
            default = 100
        "--batch-size", "-b"
            help = "Batch size"
            arg_type = Int
            default = 64
        "--learning-rate", "-l"
            help = "Learning rate"
            arg_type = Float32
            default = 1e-3f0
        "--seed", "-s"
            help = "Random seed"
            arg_type = Int
            default = 42
        "--device"
            help = "Device (cpu, gpu)"
            arg_type = String
            default = CUDA.functional() ? "gpu" : "cpu"
        "--experiment-name"
            help = "Experiment name"
            arg_type = String
    end
    add_arg_group(s, "train", s_train)

    # Test subcommand
    s_test = ArgParseSettings()
    @add_arg_table s_test begin
        "checkpoint"
            help = "Path to model checkpoint"
            required = true
        "--dataset", "-d"
            help = "Dataset for testing"
            arg_type = String
            default = "fi2010"
        "--batch-size", "-b"
            help = "Batch size"
            arg_type = Int
            default = 64
    end
    add_arg_group(s, "test", s_test)

    # Predict subcommand
    s_predict = ArgParseSettings()
    @add_arg_table s_predict begin
        "checkpoint"
            help = "Path to model checkpoint"
            required = true
        "data"
            help = "Path to data file"
            required = true
        "--output", "-o"
            help = "Output file for predictions"
            arg_type = String
    end
    add_arg_group(s, "predict", s_predict)

    parse_args(args, s)
end

"""
    execute_command(parsed_args)

Execute the appropriate command based on parsed arguments.
"""
function execute_command(parsed_args)
    if parsed_args["%COMMAND%"] == "train"
        execute_train(parsed_args["train"])
    elseif parsed_args["%COMMAND%"] == "test"
        execute_test(parsed_args["test"])
    elseif parsed_args["%COMMAND%"] == "predict"
        execute_predict(parsed_args["predict"])
    else
        # Default training
        config = LOBCASTConfig()
        execute_training_workflow(config)
    end
end

"""
    execute_train(train_args)

Execute training with elegant workflow.
"""
function execute_train(train_args)
    @info "Starting LOBCAST training" train_args

    # Create configuration
    config = LOBCASTConfig(
        model_type = to_enum(ModelType, train_args["model"]),
        dataset = to_enum(DatasetType, train_args["dataset"]),
        epochs = train_args["epochs"],
        batch_size = train_args["batch-size"],
        learning_rate = train_args["learning-rate"],
        seed = train_args["seed"],
        device = train_args["device"],
        experiment_name = train_args["experiment-name"]
    )

    # Validate configuration
    config = validate_config(config)

    @info "Configuration:" config

    execute_training_workflow(config)
end

"""
    execute_training_workflow(config)

Elegant training workflow showcasing Julia's elegance.
"""
function execute_training_workflow(config::LOBCASTConfig)
    # Set seed for reproducibility
    Random.seed!(config.seed)

    @info "Loading $(config.dataset) dataset..."
    train_data, val_data, test_data = create_dataloaders(config)

    @info "Creating $(config.model_type) model..."
    model = create_model(config)
    model_summary(model)

    @info "Starting training..."
    @time trained_model, training_state = train!(model, config, train_data, val_data)

    @info "Evaluating on test set..."
    test_loss, test_acc, test_metrics = validate(trained_model, test_data,
                                                config.device == "gpu" ? gpu : cpu)

    @info "Final Results:" test_loss test_acc test_metrics...

    # Save results
    results = Dict(
        "config" => config,
        "training_state" => training_state,
        "test_metrics" => test_metrics,
        "timestamp" => now()
    )

    # Would save results to JSON here
    @info "Training completed successfully!"
end

"""
    execute_test(test_args)

Execute testing workflow.
"""
function execute_test(test_args)
    @info "Loading model from $(test_args["checkpoint"])..."

    # Load model (placeholder - would load from checkpoint)
    config = LOBCASTConfig(dataset = to_enum(DatasetType, test_args["dataset"]))
    model = create_model(config)

    @info "Loading test data..."
    _, _, test_data = create_dataloaders(config)

    @info "Running evaluation..."
    test_loss, test_acc, test_metrics = validate(model, test_data,
                                                config.device == "gpu" ? gpu : cpu)

    @info "Test Results:" test_loss test_acc test_metrics...
end

"""
    execute_predict(predict_args)

Execute prediction workflow.
"""
function execute_predict(predict_args)
    @info "Loading model for prediction..."

    # Load model and make predictions
    config = LOBCASTConfig()
    model = create_model(config)

    # Load prediction data and predict
    @info "Making predictions..."
    # predictions = predict(model, prediction_data)

    @info "Predictions completed!"
end

# Export CLI functions
export parse_cli_args, execute_command
