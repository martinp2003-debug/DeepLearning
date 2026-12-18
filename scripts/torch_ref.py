#!/usr/bin/env python3
"""Reference fixtures generated from real PyTorch modules.

Regenerate with:   python3 scripts/torch_ref.py
Writes:            tests/fixtures/torch.json   (consumed by src/engine/torch-fixtures.test.ts)
Torch version used is stored in the JSON (`torch_version`); it was 2.15.0 at the last run.

Each case holds an `Architecture` (app JSON format, type ids / param keys from
docs/layer-catalog.md) AND the equivalent torch module built here. We run a forward pass on
zeros and record, per layer: output shape, trainable parameter count, buffer count
(BatchNorm running_mean/running_var; `num_batches_tracked` is ignored). Deterministic, offline.
"""
import json
import pathlib

import torch
import torch.nn as nn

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


def case(name, inp, layers, dtype=None):
    """layers: list of (type, params, torch_module)."""
    CASES.append((name, inp, layers, dtype))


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


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def n_buffers(m):
    return sum(b.numel() for name, b in m.named_buffers() if not name.endswith("num_batches_tracked"))


def build():
    out = []
    for name, inp, layers, dtype in CASES:
        x = torch.zeros(*inp, dtype=torch.long) if dtype == "long" else torch.zeros(*inp)
        arch = {"version": 1, "framework": "pytorch", "input": inp, "layers": []}
        expected = {"layers": [], "total_trainable": 0, "total_non_trainable": 0, "output": None}
        with torch.no_grad():
            for i, (type_, params, module) in enumerate(layers):
                module.eval()
                x = module(x)
                arch["layers"].append({"id": f"l{i}", "type": type_, "params": params})
                tr, buf = n_params(module), n_buffers(module)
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
