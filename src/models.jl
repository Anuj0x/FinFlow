"""
Elegant model architectures for LOBCAST.jl

Showcasing Julia's mathematical elegance and performance.
"""

using Flux: Chain, Dense, Conv, BatchNorm, Dropout, LayerNorm
using Flux: relu, gelu, softmax, sigmoid, MultiHeadAttention
using Statistics: mean

# Base model structure
abstract type LOBModel end

# Elegant model implementations

struct MLPModel <: LOBModel
    chain::Chain
    config::LOBCASTConfig
end

function MLPModel(config::LOBCASTConfig)
    input_dim = LOB_CHANNELS * config.observation_period

    chain = Chain(
        # Input projection with residual connection
        Parallel(+, Dense(input_dim, 256, gelu), identity) |> BatchNorm(256),
        Dropout(0.1),

        # Hidden layers with elegant residual blocks
        Parallel(+, Chain(Dense(256, 256, gelu), Dropout(0.1)), identity) |> BatchNorm(256),
        Parallel(+, Chain(Dense(256, 128, gelu), Dropout(0.1)), identity) |> BatchNorm(128),
        Parallel(+, Chain(Dense(128, 64, gelu), Dropout(0.1)), identity) |> BatchNorm(64),

        # Output layer
        Dense(64, N_CLASSES),
        softmax
    )

    MLPModel(chain, config)
end

(m::MLPModel)(x) = m.chain(vec(x))

# Transformer with elegant attention mechanism
struct TransformerBlock
    attention::MultiHeadAttention
    ff::Chain
    norm1::LayerNorm
    norm2::LayerNorm
    dropout::Dropout
end

function TransformerBlock(embed_dim::Int, n_heads::Int, ff_dim::Int)
    attention = MultiHeadAttention(embed_dim, n_heads)
    ff = Chain(
        Dense(embed_dim, ff_dim, gelu),
        Dense(ff_dim, embed_dim)
    )
    norm1 = LayerNorm(embed_dim)
    norm2 = LayerNorm(embed_dim)
    dropout = Dropout(0.1)

    TransformerBlock(attention, ff, norm1, norm2, dropout)
end

function (tb::TransformerBlock)(x)
    # Multi-head attention with residual connection
    attn_out = tb.attention(x, x, x)
    x = tb.norm1(x + tb.dropout(attn_out))

    # Feed-forward with residual connection
    ff_out = tb.ff(x)
    x = tb.norm2(x + tb.dropout(ff_out))

    x
end

struct TransformerModel <: LOBModel
    embedding::Dense
    positional_encoding::Matrix{Float32}
    transformer_blocks::Vector{TransformerBlock}
    output_projection::Dense
    config::LOBCASTConfig
end

function TransformerModel(config::LOBCASTConfig)
    embed_dim = 128
    n_heads = 8
    n_layers = 4

    embedding = Dense(LOB_CHANNELS, embed_dim)
    positional_encoding = create_positional_encoding(config.observation_period, embed_dim)

    transformer_blocks = [TransformerBlock(embed_dim, n_heads, 4 * embed_dim) for _ in 1:n_layers]
    output_projection = Chain(
        Dense(embed_dim, 256, gelu),
        Dropout(0.1),
        Dense(256, N_CLASSES),
        softmax
    )

    TransformerModel(embedding, positional_encoding, transformer_blocks, output_projection, config)
end

function (m::TransformerModel)(x::AbstractArray{T, 3}) where T
    # x shape: [batch, seq_len, channels]
    batch_size, seq_len, _ = size(x)

    # Embedding and positional encoding
    x_embed = m.embedding(x)  # [batch, seq_len, embed_dim]
    x_embed .+= m.positional_encoding[1:seq_len, :]'

    # Transformer blocks
    for block in m.transformer_blocks
        x_embed = block(x_embed)
    end

    # Global average pooling and output
    pooled = mean(x_embed, dims=2)  # [batch, 1, embed_dim]
    vec(m.output_projection(vec(pooled)))
end

function create_positional_encoding(seq_len::Int, embed_dim::Int)
    pe = zeros(Float32, seq_len, embed_dim)

    for pos in 1:seq_len
        for i in 1:2:embed_dim
            angle = pos / (10000^(i / embed_dim))
            pe[pos, i] = sin(angle)
            if i + 1 ≤ embed_dim
                pe[pos, i + 1] = cos(angle)
            end
        end
    end

    pe
end

# TCN (Temporal Convolutional Network) - elegant dilated convolutions
struct TCNBlock
    conv1::Conv
    conv2::Conv
    norm1::BatchNorm
    norm2::BatchNorm
    dropout::Dropout
    residual::Union{Conv, Nothing}
end

function TCNBlock(in_channels::Int, out_channels::Int, kernel_size::Int, dilation::Int)
    conv1 = Conv((kernel_size,), in_channels => out_channels, dilation=dilation, pad=(kernel_size-1)*dilation÷2)
    conv2 = Conv((kernel_size,), out_channels => out_channels, dilation=dilation, pad=(kernel_size-1)*dilation÷2)

    norm1 = BatchNorm(out_channels)
    norm2 = BatchNorm(out_channels)
    dropout = Dropout(0.1)

    residual = in_channels != out_channels ? Conv((1,), in_channels => out_channels) : nothing

    TCNBlock(conv1, conv2, norm1, norm2, dropout, residual)
end

function (tcn::TCNBlock)(x)
    residual = isnothing(tcn.residual) ? x : tcn.residual(x)

    out = tcn.conv1(x) |> tcn.norm1 |> gelu |> tcn.dropout
    out = tcn.conv2(out) |> tcn.norm2 |> gelu |> tcn.dropout

    out + residual
end

struct TCNModel <: LOBModel
    tcn_blocks::Vector{TCNBlock}
    output_layer::Chain
    config::LOBCASTConfig
end

function TCNModel(config::LOBCASTConfig)
    channels = [LOB_CHANNELS, 64, 128, 256, 128]
    tcn_blocks = TCNBlock[]

    for i in 1:length(channels)-1
        dilation = 2^(i-1)
        push!(tcn_blocks, TCNBlock(channels[i], channels[i+1], 3, dilation))
    end

    output_layer = Chain(
        Dense(channels[end], 128, gelu),
        Dropout(0.2),
        Dense(128, N_CLASSES),
        softmax
    )

    TCNModel(tcn_blocks, output_layer, config)
end

function (m::TCNModel)(x::AbstractArray{T, 3}) where T
    # x shape: [batch, seq_len, channels] -> [batch, channels, seq_len]
    x = permutedims(x, (1, 3, 2))

    for block in m.tcn_blocks
        x = block(x)
    end

    # Global average pooling
    pooled = mean(x, dims=3)  # [batch, channels, 1]
    vec(m.output_layer(vec(pooled)))
end

# Factory function with elegant dispatch
function create_model(config::LOBCASTConfig)::LOBModel
    if config.model_type == mlp
        MLPModel(config)
    elseif config.model_type == transformer
        TransformerModel(config)
    elseif config.model_type == tcn
        TCNModel(config)
    elseif config.model_type ∈ [cnn1d, lstm]
        # Placeholder for other models - can be implemented similarly
        MLPModel(config)  # Fallback
    else
        error("Unknown model type: $(config.model_type)")
    end
end

# Utility functions
function model_summary(model::LOBModel)
    @info "Model Summary:" model_type=typeof(model).name.name
    @info "Parameters:" n_params=sum(length, Flux.params(model))
    @info "Config:" model.config
end

# Export models
export MLPModel, TransformerModel, TCNModel, create_model, model_summary
