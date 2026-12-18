# Layer catalog

This is the contract between the engine, the presets, the JSON format and the PyTorch importer.
**`type` ids and param keys are frozen**: presets and saved JSON rely on them.
Param keys follow PyTorch names. Shapes include the batch `N`.

Legend: `int`, `float`, `bool`, `enum[...]`, `ints` (= `3` or `3,5`, broadcast to spatial dims).

## Convolution — `conv.ts`, `pooling.ts`

| type | params (default) | input → output | trainable params |
|---|---|---|---|
| `Conv1d` `Conv2d` `Conv3d` | out_channels int(64), kernel_size ints(3), stride ints(1), padding ints(0), dilation ints(1), groups int(1), bias bool(true) | (N,C,*S) → (N,C_out,*S_out), `S_out = ⌊(S+2p−d(k−1)−1)/s⌋+1` | W (C_out, C/g, *k) + b C_out |
| `ConvTranspose2d` | out_channels(64), kernel_size(3), stride(1), padding(0), output_padding(0), dilation(1), groups(1), bias(true) | (N,C,H,W) → `H_out=(H−1)s−2p+d(k−1)+output_padding+1`; check output_padding < max(s, d) | W (C, C_out/g, kH, kW) + b C_out |
| `MaxPool1d/2d/3d` | kernel_size ints(2), stride ints(2), padding ints(0), dilation ints(1), ceil_mode bool(false) | same formula as conv; with ceil_mode use ⌈⌉ and drop the last window if it starts in the right padding: `if (out−1)·s ≥ S+p then out−=1`; check p ≤ k/2 | 0 |
| `AvgPool1d/2d/3d` | kernel_size(2), stride(2), padding(0), ceil_mode(false), count_include_pad bool(true) | same as MaxPool with d=1 | 0 |
| `AdaptiveAvgPool1d/2d/3d` | output_size ints(1) | (N,C,*S) → (N,C,*output_size) | 0 |

## Classic — `classic.ts`

| type | params (default) | input → output | trainable params |
|---|---|---|---|
| `Linear` | out_features int(128), bias bool(true) | (N,…,F) → (N,…,out) — acts on last dim | W out×F + b out |
| `Flatten` | start_dim int(1), end_dim int(−1) | (N,C,H,W) → (N, C·H·W) | 0 |
| `Reshape` | shape ints(−1) — target shape **without batch**, one −1 allowed | element count must match | 0 |
| `Dropout` | p float(0.5) ∈ [0,1) | identity shape | 0 |
| `ReLU` `Sigmoid` `Tanh` `GELU` | — | identity | 0 |
| `LeakyReLU` | negative_slope float(0.01) | identity | 0 |
| `Softmax` | dim int(−1) | identity | 0 |
| `BatchNorm1d` `BatchNorm2d` `BatchNorm3d` | eps float(1e-5), momentum float(0.1), affine bool(true), track_running_stats bool(true) | identity; rank 2|3 / 4 / 5 | γ C + β C (if affine) + buffers running_mean C, running_var C (trainable:false, kind buffer). Keras reports 4C with 2C non-trainable; PyTorch `parameters()` gives 2C. |
| `LayerNorm` | normalized_dims int(1) — number of trailing dims normalized, elementwise_affine bool(true), bias bool(true) | identity | γ ∏(last dims) + β ∏(last dims) |

## Recurrent — `recurrent.ts`

Input `(N, L, F)` (batch_first). `D = 2` if bidirectional else 1. Gates `G`: RNN 1, LSTM 4, GRU 3.

| type | params (default) |
|---|---|
| `RNN` | hidden_size int(128), num_layers int(1), bidirectional bool(false), bias bool(true), nonlinearity enum[tanh, relu](tanh), return_sequences bool(true) |
| `LSTM` | hidden_size(128), num_layers(1), bidirectional(false), bias(true), proj_size int(0), return_sequences(true) |
| `GRU` | hidden_size(128), num_layers(1), bidirectional(false), bias(true), reset_after bool(true) — Keras only, return_sequences(true) |

Output: `return_sequences` ? `(N, L, D·H_out)` : `(N, D·H_out)` with `H_out = proj_size || hidden_size`.

Per layer `l`, per direction, input size `I_0 = F`, `I_l = D·H_out` for `l ≥ 1`.

- **PyTorch**: `W_ih (G·H, I_l)`, `W_hh (G·H, H_out)`, `b_ih (G·H)`, `b_hh (G·H)` → **two** bias vectors.
  LSTM with proj_size: plus `W_hr (proj_size, H)`.
  Names: `weight_ih_l{l}{_reverse}` etc.
- **Keras** (`SimpleRNN`, `LSTM`, `GRU`, stacked, wrapped by `Bidirectional`):
  kernel `(I_l, G·H)`, recurrent_kernel `(H, G·H)`, **one** bias `G·H`.
  Exception: GRU with `reset_after=True` (TF2 default) has bias `(2, 3H)` = same total as PyTorch.
  proj_size is PyTorch-only (error in Keras mode if > 0).

Example LSTM(F=10, H=20, 1 layer): PyTorch 4·20·(10+20) + 2·4·20 = 2 560; Keras 2 480.

## Transformer — `transformer.ts`

Input `(N, L, E)` (batch_first) except Embedding.

| type | params (default) | params count |
|---|---|---|
| `Embedding` | num_embeddings int(10000), embedding_dim int(512) | input (N, L) → (N, L, E); W V×E |
| `PositionalEncoding` | max_len int(5000), learned bool(false) | (N, L, E) → (N, L, E), error if L > max_len. Sinusoidal: 0; learned: max_len×E. Not a torch.nn class |
| `MultiheadAttention` | num_heads int(8), bias bool(true) | E from input, E % h = 0, d_k = E/h. in_proj 3E×E + 3E, out_proj E×E + E → 4E² + 4E |
| `FeedForward` | dim_feedforward int(2048), activation enum[relu, gelu](relu), bias(true) | 2 Linear: E·F + F + F·E + E |
| `TransformerEncoder` | num_layers int(1), nhead int(8), dim_feedforward int(2048), dropout float(0.1), activation enum[relu, gelu](relu), norm_first bool(false) | per layer: MHA + FFN + 2 LayerNorm (4E) |
| `TransformerDecoder` | same as Encoder | per layer: self-MHA + cross-MHA + FFN + 3 LayerNorm (6E). Memory assumed of dim E. |
| `Transformer` | nhead int(8), num_encoder_layers int(6), num_decoder_layers int(6), dim_feedforward int(2048), dropout float(0.1), activation enum[relu, gelu](relu), norm_first bool(false), tgt_len int(0 = same as S), bias bool(true) | `nn.Transformer`: source (N, S, E) → (N, T, E). N_enc·(MHA + FFN + 4E) + 2E, plus N_dec·(2 MHA + FFN + 6E) + 2E. Default: 44 140 544. bias=false also removes the LayerNorm β |

Except `Embedding` and `Transformer` (when T ≠ S), these layers keep shape `(N, L, E)`.

`Transformer` is one composite layer because the app is a sequential chain: the chain is the source
side, and the target (N, T, E) is an implicit, already embedded second input. The target embedding
is not part of `nn.Transformer`, so its V×E parameters are never counted.

## Presets — `src/presets/index.ts`

`reference-cnn` (spec values: 3 136 after Flatten, 1 676 602 params, 6.706408 MB FP32, output (16, 10)),
`cnn-classifier`, `lenet5` (1×32×32, classic tanh + avgpool, 61 706 params),
`mlp` (784 → 256 → 128 → 10), `lstm-stacked`, `bilstm`, `transformer-encoder`, `transformer-decoder`,
`transformer-full` (E=256, 3+3 layers, 10 660 624 params, output (16, 48, 10000)),
`transformer-base-vaswani` (E=512, 6+6 layers, V=37 000, 82 065 544 params, output (16, 64, 37000)).

The paper shares one V×E matrix between both embeddings and the output projection. With sharing the
base model has 44 140 544 + 37 000·512 = 63 084 544 params (paper: 65M, vocabulary "about 37000").
With three separate matrices and the output bias it would have 101 009 544; the preset omits the
target embedding (18 944 000), hence 82 065 544.
