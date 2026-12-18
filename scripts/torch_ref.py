#!/usr/bin/env python3
"""Reference fixtures generated from real PyTorch modules.

Regenerate with:   python3 scripts/torch_ref.py
Writes:            tests/fixtures/torch.json   (consumed by src/engine/torch-fixtures.test.ts)
Torch version used is stored in the JSON (`torch_version`); it was 2.15.0 at the last run.

Each case holds an `Architecture` (app JSON format, type ids / param keys from
docs/layer-catalog.md) AND the equivalent torch module built here. We run a forward pass on
zeros and record, per layer: output shape, trainable parameter count, non-trainable count (buffers such
as BatchNorm running_mean/running_var, `num_batches_tracked` ignored, plus frozen parameters).
Deterministic, offline. Modules that are not in torch.nn are hand-written in torch_generative.py. The
largest models are built on the `meta` device: real shapes and counts, no memory.
"""
import json
import pathlib

import torch
import torch.nn as nn

import torch_generative as gen

torch.manual_seed(0)
CASES = []


class Fn(nn.Module):
    """Wrap a callable so it can be one 'layer' (used for modules returning tuples)."""

    def __init__(self, inner, fn):
        super().__init__()
        self.inner = inner
        self.fn = fn

    def forward(self, x):
        return self.fn(self.inner, x)


class View(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.reshape(x.shape[0], *self.shape)


def rnn_layer(cls, inp, last=False, **kw):
    m = cls(batch_first=True, **kw)
    if last:
        return Fn(m, lambda mod, x: mod(x)[0][:, -1])
    return Fn(m, lambda mod, x: mod(x)[0])


def case(name, inp, layers, dtype=None, device="cpu"):
    """layers: list of (type, params, torch_module)."""
    CASES.append((name, inp, layers, dtype, device))


def L(type_, params, module):
    return (type_, params, module)


# ---------- convolutions ----------
case("Conv1d basic", [2, 3, 20], [L("Conv1d", dict(out_channels=8, kernel_size=3), nn.Conv1d(3, 8, 3))])
case("Conv1d stride+padding+dilation", [2, 4, 31],
     [L("Conv1d", dict(out_channels=6, kernel_size=5, stride=2, padding=3, dilation=2), nn.Conv1d(4, 6, 5, 2, 3, 2))])
case("Conv2d odd kernel, same padding", [1, 3, 32, 32],
     [L("Conv2d", dict(out_channels=16, kernel_size=3, padding=1), nn.Conv2d(3, 16, 3, padding=1))])
case("Conv2d even kernel", [1, 3, 17, 17],
     [L("Conv2d", dict(out_channels=5, kernel_size=4, padding=1), nn.Conv2d(3, 5, 4, padding=1))])
case("Conv2d stride 2 on odd size", [2, 3, 33, 33],
     [L("Conv2d", dict(out_channels=8, kernel_size=3, stride=2), nn.Conv2d(3, 8, 3, stride=2))])
case("Conv2d dilation 2", [1, 3, 28, 28],
     [L("Conv2d", dict(out_channels=4, kernel_size=3, dilation=2, padding=2), nn.Conv2d(3, 4, 3, padding=2, dilation=2))])
case("Conv2d groups=4", [1, 8, 16, 16],
     [L("Conv2d", dict(out_channels=16, kernel_size=3, groups=4), nn.Conv2d(8, 16, 3, groups=4))])
case("Conv2d depthwise", [1, 12, 16, 16],
     [L("Conv2d", dict(out_channels=12, kernel_size=3, padding=1, groups=12), nn.Conv2d(12, 12, 3, padding=1, groups=12))])
case("Conv2d bias=false", [1, 3, 16, 16],
     [L("Conv2d", dict(out_channels=8, kernel_size=3, bias=False), nn.Conv2d(3, 8, 3, bias=False))])
case("Conv2d tuple kernel/stride/padding", [1, 3, 40, 30],
     [L("Conv2d", dict(out_channels=7, kernel_size=[3, 5], stride=[2, 1], padding=[1, 2], dilation=[1, 2]),
        nn.Conv2d(3, 7, (3, 5), (2, 1), (1, 2), (1, 2)))])
case("Conv3d basic", [1, 2, 8, 10, 12],
     [L("Conv3d", dict(out_channels=4, kernel_size=3, padding=1), nn.Conv3d(2, 4, 3, padding=1))])
case("Conv3d tuple kernel, stride 2", [1, 2, 9, 10, 11],
     [L("Conv3d", dict(out_channels=3, kernel_size=[1, 3, 3], stride=2), nn.Conv3d(2, 3, (1, 3, 3), stride=2))])
case("ConvTranspose2d stride 2", [1, 8, 7, 7],
     [L("ConvTranspose2d", dict(out_channels=4, kernel_size=3, stride=2), nn.ConvTranspose2d(8, 4, 3, stride=2))])
case("ConvTranspose2d stride 2 padding 1 output_padding 1", [1, 8, 7, 7],
     [L("ConvTranspose2d", dict(out_channels=4, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.ConvTranspose2d(8, 4, 3, stride=2, padding=1, output_padding=1))])
case("ConvTranspose2d groups, dilation, no bias", [2, 6, 5, 6],
     [L("ConvTranspose2d", dict(out_channels=6, kernel_size=[3, 4], stride=2, padding=1, dilation=2, groups=2, bias=False),
        nn.ConvTranspose2d(6, 6, (3, 4), stride=2, padding=1, dilation=2, groups=2, bias=False))])

# ---------- pooling ----------
case("MaxPool1d basic", [1, 4, 21], [L("MaxPool1d", dict(kernel_size=3, stride=2), nn.MaxPool1d(3, 2))])
case("MaxPool2d default stride", [1, 3, 15, 15], [L("MaxPool2d", dict(kernel_size=2, stride=2), nn.MaxPool2d(2, 2))])
case("MaxPool2d padding", [1, 3, 14, 14], [L("MaxPool2d", dict(kernel_size=3, stride=2, padding=1), nn.MaxPool2d(3, 2, 1))])
case("MaxPool2d ceil_mode odd size", [1, 3, 15, 15],
     [L("MaxPool2d", dict(kernel_size=2, stride=2, ceil_mode=True), nn.MaxPool2d(2, 2, ceil_mode=True))])
case("MaxPool2d ceil_mode last window in padding", [1, 1, 5, 5],
     [L("MaxPool2d", dict(kernel_size=2, stride=2, padding=1, ceil_mode=True), nn.MaxPool2d(2, 2, 1, ceil_mode=True))])
case("MaxPool2d ceil_mode, k3 s2 p1, size 6", [1, 1, 6, 6],
     [L("MaxPool2d", dict(kernel_size=3, stride=2, padding=1, ceil_mode=True), nn.MaxPool2d(3, 2, 1, ceil_mode=True))])
case("MaxPool2d dilation 2", [1, 1, 12, 12],
     [L("MaxPool2d", dict(kernel_size=3, stride=1, dilation=2), nn.MaxPool2d(3, 1, dilation=2))])
case("MaxPool3d", [1, 2, 8, 9, 10], [L("MaxPool3d", dict(kernel_size=2, stride=2), nn.MaxPool3d(2, 2))])
case("AvgPool1d ceil_mode", [1, 2, 10],
     [L("AvgPool1d", dict(kernel_size=3, stride=2, ceil_mode=True), nn.AvgPool1d(3, 2, ceil_mode=True))])
case("AvgPool2d padding count_include_pad=false", [1, 3, 11, 11],
     [L("AvgPool2d", dict(kernel_size=3, stride=2, padding=1, count_include_pad=False),
        nn.AvgPool2d(3, 2, 1, count_include_pad=False))])
case("AvgPool2d ceil_mode padding", [1, 1, 7, 7],
     [L("AvgPool2d", dict(kernel_size=2, stride=2, padding=1, ceil_mode=True), nn.AvgPool2d(2, 2, 1, ceil_mode=True))])
case("AvgPool3d", [1, 2, 6, 6, 6], [L("AvgPool3d", dict(kernel_size=2, stride=2), nn.AvgPool3d(2, 2))])
case("AdaptiveAvgPool1d", [2, 4, 17], [L("AdaptiveAvgPool1d", dict(output_size=5), nn.AdaptiveAvgPool1d(5))])
case("AdaptiveAvgPool2d 1x1", [2, 8, 13, 9], [L("AdaptiveAvgPool2d", dict(output_size=1), nn.AdaptiveAvgPool2d(1))])
case("AdaptiveAvgPool2d tuple", [2, 8, 13, 9], [L("AdaptiveAvgPool2d", dict(output_size=[7, 3]), nn.AdaptiveAvgPool2d((7, 3)))])
case("AdaptiveAvgPool3d", [1, 2, 9, 8, 7], [L("AdaptiveAvgPool3d", dict(output_size=[2, 2, 2]), nn.AdaptiveAvgPool3d((2, 2, 2)))])

# ---------- classic ----------
case("Linear on 2D", [4, 100], [L("Linear", dict(out_features=30), nn.Linear(100, 30))])
case("Linear on 3D, bias=false", [4, 7, 64], [L("Linear", dict(out_features=10, bias=False), nn.Linear(64, 10, bias=False))])
case("Flatten default", [2, 3, 4, 5], [L("Flatten", {}, nn.Flatten())])
case("Flatten start_dim=2", [2, 3, 4, 5], [L("Flatten", dict(start_dim=2), nn.Flatten(2))])
case("Flatten start_dim=1 end_dim=2", [2, 3, 4, 5], [L("Flatten", dict(start_dim=1, end_dim=2), nn.Flatten(1, 2))])
case("Reshape", [2, 3, 8], [L("Reshape", dict(shape=[4, 6]), View(4, 6))])
case("BatchNorm1d on 2D", [8, 50], [L("BatchNorm1d", {}, nn.BatchNorm1d(50))])
case("BatchNorm1d on 3D", [8, 16, 30], [L("BatchNorm1d", {}, nn.BatchNorm1d(16))])
case("BatchNorm1d affine=false", [8, 20], [L("BatchNorm1d", dict(affine=False), nn.BatchNorm1d(20, affine=False))])
case("BatchNorm1d track_running_stats=false", [8, 20],
     [L("BatchNorm1d", dict(track_running_stats=False), nn.BatchNorm1d(20, track_running_stats=False))])
case("BatchNorm2d", [4, 16, 8, 8], [L("BatchNorm2d", {}, nn.BatchNorm2d(16))])
case("BatchNorm3d", [2, 4, 5, 5, 5], [L("BatchNorm3d", {}, nn.BatchNorm3d(4))])
case("LayerNorm 1 dim", [4, 10, 32], [L("LayerNorm", dict(normalized_dims=1), nn.LayerNorm(32))])
case("LayerNorm 2 dims", [4, 10, 32], [L("LayerNorm", dict(normalized_dims=2), nn.LayerNorm([10, 32]))])
case("LayerNorm no affine", [4, 10, 32],
     [L("LayerNorm", dict(normalized_dims=1, elementwise_affine=False), nn.LayerNorm(32, elementwise_affine=False))])
case("LayerNorm bias=false", [4, 10, 32],
     [L("LayerNorm", dict(normalized_dims=1, bias=False), nn.LayerNorm(32, bias=False))])
case("Activations and Dropout", [3, 20], [
    L("ReLU", {}, nn.ReLU()), L("Sigmoid", {}, nn.Sigmoid()), L("Tanh", {}, nn.Tanh()), L("GELU", {}, nn.GELU()),
    L("LeakyReLU", dict(negative_slope=0.2), nn.LeakyReLU(0.2)), L("Softmax", dict(dim=-1), nn.Softmax(-1)),
    L("Dropout", dict(p=0.3), nn.Dropout(0.3))])

# ---------- recurrent ----------
case("RNN basic", [3, 12, 10], [L("RNN", dict(hidden_size=20), rnn_layer(nn.RNN, 0, input_size=10, hidden_size=20))])
case("RNN relu, 2 layers, no bias", [3, 12, 10],
     [L("RNN", dict(hidden_size=16, num_layers=2, nonlinearity="relu", bias=False),
        rnn_layer(nn.RNN, 0, input_size=10, hidden_size=16, num_layers=2, nonlinearity="relu", bias=False))])
case("LSTM basic", [3, 12, 10], [L("LSTM", dict(hidden_size=20), rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=20))])
case("LSTM 3 layers", [3, 12, 10],
     [L("LSTM", dict(hidden_size=20, num_layers=3), rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=20, num_layers=3))])
case("LSTM bidirectional 2 layers", [3, 12, 10],
     [L("LSTM", dict(hidden_size=20, num_layers=2, bidirectional=True),
        rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=20, num_layers=2, bidirectional=True))])
case("LSTM bias=false", [3, 12, 10],
     [L("LSTM", dict(hidden_size=20, bias=False), rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=20, bias=False))])
case("LSTM proj_size", [3, 12, 10],
     [L("LSTM", dict(hidden_size=32, proj_size=8), rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=32, proj_size=8))])
case("LSTM proj_size, 2 layers, bidirectional", [3, 12, 10],
     [L("LSTM", dict(hidden_size=32, proj_size=8, num_layers=2, bidirectional=True),
        rnn_layer(nn.LSTM, 0, input_size=10, hidden_size=32, proj_size=8, num_layers=2, bidirectional=True))])
case("LSTM return_sequences=false", [3, 12, 10],
     [L("LSTM", dict(hidden_size=20, return_sequences=False),
        rnn_layer(nn.LSTM, 0, last=True, input_size=10, hidden_size=20))])
case("LSTM bidirectional return_sequences=false", [3, 12, 10],
     [L("LSTM", dict(hidden_size=20, bidirectional=True, return_sequences=False),
        rnn_layer(nn.LSTM, 0, last=True, input_size=10, hidden_size=20, bidirectional=True))])
case("GRU basic", [3, 12, 10], [L("GRU", dict(hidden_size=20), rnn_layer(nn.GRU, 0, input_size=10, hidden_size=20))])
case("GRU 2 layers bidirectional", [3, 12, 10],
     [L("GRU", dict(hidden_size=20, num_layers=2, bidirectional=True),
        rnn_layer(nn.GRU, 0, input_size=10, hidden_size=20, num_layers=2, bidirectional=True))])
case("GRU bias=false return_sequences=false", [3, 12, 10],
     [L("GRU", dict(hidden_size=20, bias=False, return_sequences=False),
        rnn_layer(nn.GRU, 0, last=True, input_size=10, hidden_size=20, bias=False))])

# ---------- transformer ----------
case("Embedding", [4, 9], [L("Embedding", dict(num_embeddings=1000, embedding_dim=64), nn.Embedding(1000, 64))], dtype="long")
case("MultiheadAttention", [2, 10, 64],
     [L("MultiheadAttention", dict(num_heads=8),
        Fn(nn.MultiheadAttention(64, 8, batch_first=True), lambda m, x: m(x, x, x, need_weights=False)[0]))])
case("MultiheadAttention bias=false", [2, 10, 32],
     [L("MultiheadAttention", dict(num_heads=4, bias=False),
        Fn(nn.MultiheadAttention(32, 4, bias=False, batch_first=True), lambda m, x: m(x, x, x, need_weights=False)[0]))])
case("FeedForward relu", [2, 10, 64],
     [L("FeedForward", dict(dim_feedforward=256), nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64)))])
case("FeedForward gelu bias=false", [2, 10, 64],
     [L("FeedForward", dict(dim_feedforward=128, activation="gelu", bias=False),
        nn.Sequential(nn.Linear(64, 128, bias=False), nn.GELU(), nn.Linear(128, 64, bias=False)))])


def encoder(E, h, F, n, act="relu", norm_first=False):
    layer = nn.TransformerEncoderLayer(E, h, F, dropout=0.1, activation=act, batch_first=True, norm_first=norm_first)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


def decoder(E, h, F, n, act="relu", norm_first=False):
    layer = nn.TransformerDecoderLayer(E, h, F, dropout=0.1, activation=act, batch_first=True, norm_first=norm_first)
    return Fn(nn.TransformerDecoder(layer, n), lambda m, x: m(x, x))


case("TransformerEncoder 1 layer", [2, 10, 64],
     [L("TransformerEncoder", dict(num_layers=1, nhead=8, dim_feedforward=256), encoder(64, 8, 256, 1))])
case("TransformerEncoder 3 layers gelu norm_first", [2, 10, 32],
     [L("TransformerEncoder", dict(num_layers=3, nhead=4, dim_feedforward=64, activation="gelu", norm_first=True),
        encoder(32, 4, 64, 3, "gelu", True))])
case("TransformerDecoder 1 layer", [2, 10, 64],
     [L("TransformerDecoder", dict(num_layers=1, nhead=8, dim_feedforward=256), decoder(64, 8, 256, 1))])
case("TransformerDecoder 2 layers", [2, 7, 32],
     [L("TransformerDecoder", dict(num_layers=2, nhead=2, dim_feedforward=48), decoder(32, 2, 48, 2))])
case("Embedding -> Encoder -> Linear", [2, 12], [
    L("Embedding", dict(num_embeddings=500, embedding_dim=32), nn.Embedding(500, 32)),
    L("TransformerEncoder", dict(num_layers=2, nhead=4, dim_feedforward=64), encoder(32, 4, 64, 2)),
    L("Linear", dict(out_features=500), nn.Linear(32, 500))], dtype="long")


class PositionalEncoding(nn.Module):
    """Sinusoidal (no state counted) or learned table of max_len x E."""

    def __init__(self, E, max_len=5000, learned=False):
        super().__init__()
        self.table = nn.Embedding(max_len, E) if learned else None
        if not learned:
            pos = torch.arange(max_len).unsqueeze(1)
            angle = pos / 10000 ** (torch.arange(0, E, 2) / E)
            pe = torch.zeros(max_len, E)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
            self.pe = pe  # plain attribute: not a parameter

    def forward(self, x):
        pe = self.table.weight if self.table is not None else self.pe
        return x + pe[: x.shape[1]]


def full_transformer(E, T, **kw):
    """nn.Transformer fed with src (N, S, E) and an already embedded target (N, T, E)."""
    return Fn(nn.Transformer(E, batch_first=True, **kw), lambda m, src: m(src, torch.zeros(src.shape[0], T, E)))


def transformer_case(name, inp, T, **kw):
    case(name, inp, [L("Transformer", dict(tgt_len=T, **kw), full_transformer(inp[2], T or inp[1], **kw))])


def transformer_model(name, inp, V, E, T, **kw):
    case(name, inp, [
        L("Embedding", dict(num_embeddings=V, embedding_dim=E), nn.Embedding(V, E)),
        L("PositionalEncoding", dict(max_len=5000, learned=False), PositionalEncoding(E)),
        L("Transformer", dict(tgt_len=T, **kw), full_transformer(E, T, **kw)),
        L("Linear", dict(out_features=V), nn.Linear(E, V))], dtype="long")


case("PositionalEncoding sinusoidal", [2, 10, 32],
     [L("PositionalEncoding", {}, PositionalEncoding(32))])
case("PositionalEncoding learned", [2, 10, 32],
     [L("PositionalEncoding", dict(max_len=64, learned=True), PositionalEncoding(32, 64, True))])
transformer_case("Transformer default config (44 140 544)", [2, 10, 512], 0)
transformer_case("Transformer small, T != S", [2, 10, 32], 7,
                 nhead=4, num_encoder_layers=2, num_decoder_layers=3, dim_feedforward=64)
transformer_case("Transformer norm_first gelu", [2, 6, 32], 9,
                 nhead=2, num_encoder_layers=1, num_decoder_layers=2, dim_feedforward=48, activation="gelu", norm_first=True)
transformer_case("Transformer bias=false", [2, 6, 32], 4,
                 nhead=4, num_encoder_layers=2, num_decoder_layers=1, dim_feedforward=64, bias=False)

# ---------- full models ----------
transformer_model("Transformer encoder-decoder (preset transformer-full)", [16, 64], 10000, 256, 48,
                  nhead=8, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=1024)
transformer_model("Transformer base (preset transformer-base-vaswani)", [16, 64], 37000, 512, 64,
                  nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048)
case("Reference CNN (preset)", [16, 3, 128, 128], [
    L("Conv2d", dict(out_channels=64, kernel_size=7, stride=1, padding=3), nn.Conv2d(3, 64, 7, 1, 3)),
    L("MaxPool2d", dict(kernel_size=2, stride=2), nn.MaxPool2d(2, 2)),
    L("Conv2d", dict(out_channels=32, kernel_size=5, stride=1, padding=0), nn.Conv2d(64, 32, 5)),
    L("MaxPool2d", dict(kernel_size=2, stride=2), nn.MaxPool2d(2, 2)),
    L("Conv2d", dict(out_channels=16, kernel_size=3, stride=1, padding=0), nn.Conv2d(32, 16, 3)),
    L("MaxPool2d", dict(kernel_size=2, stride=2), nn.MaxPool2d(2, 2)),
    L("Flatten", {}, nn.Flatten()),
    L("Linear", dict(out_features=512), nn.Linear(3136, 512)),
    L("Linear", dict(out_features=10), nn.Linear(512, 10))])
case("LeNet-5", [1, 1, 32, 32], [
    L("Conv2d", dict(out_channels=6, kernel_size=5), nn.Conv2d(1, 6, 5)), L("Tanh", {}, nn.Tanh()),
    L("AvgPool2d", dict(kernel_size=2, stride=2), nn.AvgPool2d(2, 2)),
    L("Conv2d", dict(out_channels=16, kernel_size=5), nn.Conv2d(6, 16, 5)), L("Tanh", {}, nn.Tanh()),
    L("AvgPool2d", dict(kernel_size=2, stride=2), nn.AvgPool2d(2, 2)),
    L("Flatten", {}, nn.Flatten()),
    L("Linear", dict(out_features=120), nn.Linear(400, 120)),
    L("Linear", dict(out_features=84), nn.Linear(120, 84)),
    L("Linear", dict(out_features=10), nn.Linear(84, 10))])
case("MLP 784-256-128-10", [32, 784], [
    L("Linear", dict(out_features=256), nn.Linear(784, 256)), L("ReLU", {}, nn.ReLU()),
    L("Linear", dict(out_features=128), nn.Linear(256, 128)), L("ReLU", {}, nn.ReLU()),
    L("Linear", dict(out_features=10), nn.Linear(128, 10))])
case("CNN with BatchNorm (ResNet-style stem)", [2, 3, 64, 64], [
    L("Conv2d", dict(out_channels=16, kernel_size=7, stride=2, padding=3, bias=False), nn.Conv2d(3, 16, 7, 2, 3, bias=False)),
    L("BatchNorm2d", {}, nn.BatchNorm2d(16)), L("ReLU", {}, nn.ReLU()),
    L("MaxPool2d", dict(kernel_size=3, stride=2, padding=1), nn.MaxPool2d(3, 2, 1)),
    L("AdaptiveAvgPool2d", dict(output_size=1), nn.AdaptiveAvgPool2d(1)),
    L("Flatten", {}, nn.Flatten()), L("Linear", dict(out_features=10), nn.Linear(16, 10))])
case("Stacked LSTM classifier", [8, 20, 16], [
    L("LSTM", dict(hidden_size=32, num_layers=2, return_sequences=False),
      rnn_layer(nn.LSTM, 0, last=True, input_size=16, hidden_size=32, num_layers=2)),
    L("Linear", dict(out_features=5), nn.Linear(32, 5))])
case("BiLSTM classifier", [8, 20, 16], [
    L("LSTM", dict(hidden_size=32, bidirectional=True, return_sequences=False),
      rnn_layer(nn.LSTM, 0, last=True, input_size=16, hidden_size=32, bidirectional=True)),
    L("Linear", dict(out_features=5), nn.Linear(64, 5))])
case("Autoencoder with ConvTranspose2d", [2, 1, 28, 28], [
    L("Conv2d", dict(out_channels=8, kernel_size=3, stride=2, padding=1), nn.Conv2d(1, 8, 3, 2, 1)), L("ReLU", {}, nn.ReLU()),
    L("Conv2d", dict(out_channels=16, kernel_size=3, stride=2, padding=1), nn.Conv2d(8, 16, 3, 2, 1)), L("ReLU", {}, nn.ReLU()),
    L("ConvTranspose2d", dict(out_channels=8, kernel_size=3, stride=2, padding=1, output_padding=1),
      nn.ConvTranspose2d(16, 8, 3, 2, 1, 1)), L("ReLU", {}, nn.ReLU()),
    L("ConvTranspose2d", dict(out_channels=1, kernel_size=3, stride=2, padding=1, output_padding=1),
      nn.ConvTranspose2d(8, 1, 3, 2, 1, 1)), L("Sigmoid", {}, nn.Sigmoid())])

# ---------- generative: single layers ----------
case("Upsample nearest", [2, 3, 5, 6], [L("Upsample", dict(scale_factor=2), nn.Upsample(scale_factor=2))])
case("Upsample bilinear, one factor per dimension", [2, 3, 5, 6],
     [L("Upsample", dict(scale_factor=[3, 2], mode="bilinear"), nn.Upsample(scale_factor=(3, 2), mode="bilinear"))])
case("GroupNorm", [2, 64, 8, 8], [L("GroupNorm", dict(num_groups=32), nn.GroupNorm(32, 64))])
case("GroupNorm affine=false on 3D", [2, 12, 8],
     [L("GroupNorm", dict(num_groups=3, affine=False), nn.GroupNorm(3, 12, affine=False))])
case("InstanceNorm2d default", [2, 16, 8, 8], [L("InstanceNorm2d", {}, nn.InstanceNorm2d(16))])
case("InstanceNorm2d affine + running stats", [2, 16, 8, 8],
     [L("InstanceNorm2d", dict(affine=True, track_running_stats=True), nn.InstanceNorm2d(16, affine=True, track_running_stats=True))])
case("SiLU and Identity", [3, 20], [L("SiLU", {}, nn.SiLU()), L("Identity", {}, nn.Identity())])
case("VAEBottleneck", [4, 100], [L("VAEBottleneck", dict(latent_dim=8), gen.VAEBottleneck(100, 8))])
case("VectorQuantizer", [2, 16, 7, 5],
     [L("VectorQuantizer", dict(num_embeddings=32, embedding_dim=16), gen.VectorQuantizer(32, 16))])
case("ModulatedConv2d (toRGB)", [2, 32, 8, 8],
     [L("ModulatedConv2d", dict(out_channels=3, kernel_size=1, w_dim=64), gen.ModulatedConv2d(32, 3, 1, 64, False))])
case("ModulatedConv2d demodulated, no bias", [2, 8, 9, 7],
     [L("ModulatedConv2d", dict(out_channels=12, kernel_size=5, w_dim=16, demodulate=True, bias=False),
        gen.ModulatedConv2d(8, 12, 5, 16, True, False))])
case("StyleBlock", [2, 32, 8, 8],
     [L("StyleBlock", dict(out_channels=16, kernel_size=3, w_dim=64), gen.StyleBlock(32, 16, 3, 64))])
case("StyleBlock without noise", [2, 32, 8, 8],
     [L("StyleBlock", dict(out_channels=16, w_dim=64, noise=False), gen.StyleBlock(32, 16, 3, 64, False))])
case("PatchEmbed, rectangular image", [2, 3, 32, 48],
     [L("PatchEmbed", dict(patch_size=8, embed_dim=64), gen.PatchEmbed(8, 3, 64))])
case("DiTConditioning", [2, 9, 32], [L("DiTConditioning", dict(num_classes=10), gen.DiTConditioning(32, 10))])
case("DiTConditioning unconditional", [2, 9, 32],
     [L("DiTConditioning", dict(num_classes=0, frequency_dim=64), gen.DiTConditioning(32, 0, freq=64))])
case("DiTBlock", [2, 9, 32], [L("DiTBlock", dict(num_heads=4), gen.DiTBlock(32, 4))])
case("DiTBlock x3, mlp_ratio 2.5", [2, 9, 48],
     [L("DiTBlock", dict(num_layers=3, num_heads=6, mlp_ratio=2.5), nn.Sequential(*(gen.DiTBlock(48, 6, 2.5) for _ in range(3))))])
case("DiTFinalLayer, rectangular grid", [2, 12, 32],
     [L("DiTFinalLayer", dict(patch_size=4, out_channels=3, grid_size=[3, 4]), gen.DiTFinalLayer(32, 4, 3, (3, 4)))])


# ---------- generative: full models (same architectures as the presets) ----------
def conv(i, o, k, s=1, p=0, bias=True):
    return L("Conv2d", dict(out_channels=o, kernel_size=k, stride=s, padding=p, bias=bias), nn.Conv2d(i, o, k, s, p, bias=bias))


def deconv(i, o, k, s=1, p=0, op=0, bias=True):
    return L("ConvTranspose2d", dict(out_channels=o, kernel_size=k, stride=s, padding=p, output_padding=op, bias=bias),
             nn.ConvTranspose2d(i, o, k, s, p, op, bias=bias))


def act(name, **kw):
    return L(name, kw, getattr(nn, name)(**kw))


def mnist_encoder():
    return [conv(1, 16, 3, 2, 1), act("ReLU"), conv(16, 32, 3, 2, 1), act("ReLU"), act("Flatten")]


def mnist_decoder(z):
    return [L("Linear", dict(out_features=1568), nn.Linear(z, 1568)), act("ReLU"), L("Reshape", dict(shape=[32, 7, 7]), View(32, 7, 7)),
            deconv(32, 16, 3, 2, 1, 1), act("ReLU"), deconv(16, 1, 3, 2, 1, 1), act("Sigmoid")]


case("Auto-encoder MNIST (preset ae-mnist)", [64, 1, 28, 28],
     [*mnist_encoder(), L("Linear", dict(out_features=32), nn.Linear(1568, 32)), *mnist_decoder(32)])
case("VAE MNIST (preset vae-mnist)", [64, 1, 28, 28],
     [*mnist_encoder(), L("VAEBottleneck", dict(latent_dim=20), gen.VAEBottleneck(1568, 20)), *mnist_decoder(20)])
case("VQ-VAE (preset vqvae)", [8, 3, 64, 64], [
    conv(3, 128, 4, 2, 1), act("ReLU"), conv(128, 256, 4, 2, 1), act("ReLU"), conv(256, 64, 1),
    L("VectorQuantizer", dict(num_embeddings=512, embedding_dim=64), gen.VectorQuantizer(512, 64)),
    conv(64, 256, 3, 1, 1), act("ReLU"), deconv(256, 128, 4, 2, 1), act("ReLU"), deconv(128, 3, 4, 2, 1)])

# https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html: G 3 576 704, D 2 765 568.
DCGAN_G = [deconv(100, 512, 4, 1, 0, bias=False), L("BatchNorm2d", {}, nn.BatchNorm2d(512)), act("ReLU")]
for a, b in ((512, 256), (256, 128), (128, 64)):
    DCGAN_G += [deconv(a, b, 4, 2, 1, bias=False), L("BatchNorm2d", {}, nn.BatchNorm2d(b)), act("ReLU")]
case("DCGAN generator (preset dcgan-generator)", [16, 100, 1, 1], [*DCGAN_G, deconv(64, 3, 4, 2, 1, bias=False), act("Tanh")])


def critic(norm, params=None):
    m = [conv(3, 64, 4, 2, 1, bias=False), act("LeakyReLU", negative_slope=0.2)]
    for a, b in ((64, 128), (128, 256), (256, 512)):
        m += [conv(a, b, 4, 2, 1, bias=False), L(norm, params or {}, getattr(nn, norm)(b, **(params or {}))),
              act("LeakyReLU", negative_slope=0.2)]
    return [*m, conv(512, 1, 4, bias=False)]


case("DCGAN discriminator (preset dcgan-discriminator)", [16, 3, 64, 64], [*critic("BatchNorm2d"), act("Sigmoid")])
case("WGAN critic (preset wgan-critic)", [16, 3, 64, 64], critic("BatchNorm2d"))
case("WGAN-GP critic (preset wgan-gp-critic)", [16, 3, 64, 64], critic("InstanceNorm2d", dict(affine=True)))
case("StyleGAN mapping network (preset stylegan-mapping)", [16, 512],
     [x for _ in range(8) for x in (L("Linear", dict(out_features=512), nn.Linear(512, 512)), act("LeakyReLU", negative_slope=0.2))])
case("StyleGAN2 synthesis block (preset stylegan-synthesis-block)", [4, 512, 64, 64], [
    L("Upsample", dict(scale_factor=2, mode="bilinear"), nn.Upsample(scale_factor=2, mode="bilinear")),
    L("StyleBlock", dict(out_channels=256), gen.StyleBlock(512, 256)),
    L("StyleBlock", dict(out_channels=256), gen.StyleBlock(256, 256)),
    L("ModulatedConv2d", dict(out_channels=3, kernel_size=1), gen.ModulatedConv2d(256, 3, 1, 512, False))])


def dit(name, E, h, depth):
    """Trainable part of DiT. Adding the fixed position table (256 x E) gives the total of the paper."""
    case(name, [2, 4, 32, 32], [
        L("PatchEmbed", dict(patch_size=2, embed_dim=E), gen.PatchEmbed(2, 4, E)),
        L("PositionalEncoding", dict(max_len=256, learned=False), PositionalEncoding(E, 256)),
        L("DiTConditioning", dict(num_classes=1000), gen.DiTConditioning(E, 1000)),
        L("DiTBlock", dict(num_layers=depth, num_heads=h, mlp_ratio=4), nn.Sequential(*(gen.DiTBlock(E, h) for _ in range(depth)))),
        L("DiTFinalLayer", dict(patch_size=2, out_channels=8), gen.DiTFinalLayer(E, 2, 8, (16, 16)))], device="meta")


with torch.device("meta"):
    dit("DiT-S/2 (preset dit-s2)", 384, 6, 12)
    dit("DiT-XL/2 (preset dit-xl2)", 1152, 16, 28)

# diffusers-style U-Net and ControlNet (tiny ones run for real, Stable Diffusion sizes on `meta`)
case("UNet2D small, text conditioning", [2, 4, 16, 24],
     [L("UNet2D", dict(block_out_channels=[16, 32, 32], layers_per_block=1, attention_levels=[0, 1, 1], cross_attention_dim=24,
                       num_heads=4, norm_num_groups=8), gen.UNet(4, (16, 32, 32), 1, (0, 1, 1), 24, 4, 8))])
case("UNet2D unconditional, 3 layers per block", [1, 3, 16, 16],
     [L("UNet2D", dict(block_out_channels=[16, 24], layers_per_block=3, attention_levels=[0, 0], cross_attention_dim=0,
                       num_heads=2, norm_num_groups=4), gen.UNet(3, (16, 24), 3, (0, 0), 0, 2, 4))])
case("ControlNet small, 2-level condition encoder", [1, 4, 8, 8],
     [L("ControlNet", dict(block_out_channels=[16, 32], layers_per_block=2, attention_levels=[1, 0], cross_attention_dim=24,
                           num_heads=4, norm_num_groups=8, conditioning_channels=1, hint_channels=[8, 12]),
        gen.ControlNet(4, (16, 32), 1, (8, 12), layers=2, attn=(1, 0), ctx=24, h=4, g=8))])
with torch.device("meta"):
    case("Stable Diffusion v1.5 U-Net (preset ldm-sd15-unet)", [1, 4, 64, 64],
         [L("UNet2D", {}, gen.UNet(4, (320, 640, 1280, 1280)))], device="meta")
    case("ControlNet for Stable Diffusion v1.5 (preset controlnet-sd15)", [1, 4, 64, 64],
         [L("ControlNet", {}, gen.ControlNet(4, (320, 640, 1280, 1280)))], device="meta")


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def n_fixed(m):
    """Non-trainable values: buffers and frozen parameters."""
    buffers = sum(b.numel() for name, b in m.named_buffers() if not name.endswith("num_batches_tracked"))
    return buffers + sum(p.numel() for p in m.parameters() if not p.requires_grad)


def build():
    out = []
    for name, inp, layers, dtype, device in CASES:
        x = torch.zeros(*inp, dtype=torch.long if dtype == "long" else None, device=device)
        arch = {"version": 1, "framework": "pytorch", "input": inp, "layers": []}
        expected = {"layers": [], "total_trainable": 0, "total_non_trainable": 0, "output": None}
        with torch.no_grad():
            for i, (type_, params, module) in enumerate(layers):
                module.eval()
                x = module(x)
                arch["layers"].append({"id": f"l{i}", "type": type_, "params": params})
                tr, buf = n_params(module), n_fixed(module)
                expected["layers"].append({"output": list(x.shape), "trainable": tr, "non_trainable": buf})
                expected["total_trainable"] += tr
                expected["total_non_trainable"] += buf
        expected["output"] = list(x.shape)
        out.append({"name": name, "architecture": arch, "expected": expected})
    return out


if __name__ == "__main__":
    cases = build()
    path = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "torch.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"torch_version": torch.__version__, "cases": cases}, indent=1) + "\n")
    print(f"{len(cases)} cases written to {path} (torch {torch.__version__})")
