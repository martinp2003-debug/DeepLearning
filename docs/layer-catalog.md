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
| `ReLU` `ReLU6` `Sigmoid` `Tanh` `GELU` | — | identity | 0 |
| `LeakyReLU` | negative_slope float(0.01) | identity | 0 |
| `Softmax` | dim int(−1) | identity | 0 |
| `BatchNorm1d` `BatchNorm2d` `BatchNorm3d` | eps float(1e-5), momentum float(0.1), affine bool(true), bias bool(true), track_running_stats bool(true) | identity; rank 2\|3 / 4 / 5 | γ C when affine, β C when affine and bias, and running_mean C plus running_var C when tracked. Buffer totals exclude num_batches_tracked. |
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
| `Embedding` | num_embeddings int(10000), embedding_dim int(512), freeze bool(false) | input (N, L) → (N, L, E); W V×E, non-trainable when frozen |
| `PositionalEncoding` | max_len int(5000), learned bool(false) | (N, L, E) → (N, L, E), error if L > max_len. Sinusoidal: 0; learned: max_len×E. Not a torch.nn class |
| `MultiheadAttention` | num_heads int(8), bias bool(true) | E from input, E % h = 0, d_k = E/h. in_proj 3E×E + 3E, out_proj E×E + E → 4E² + 4E |
| `FeedForward` | dim_feedforward int(2048), activation enum[relu, gelu](relu), bias(true) | 2 Linear: E·F + F + F·E + E |
| `TransformerEncoder` | num_layers int(1), nhead int(8), dim_feedforward int(2048), dropout float(0.1), activation enum[relu, gelu](relu), norm_first bool(false), bias bool(true) | per layer: MHA + FFN + 2 LayerNorm (4E with bias, 2E without) |
| `TransformerDecoder` | same as Encoder | per layer: self-MHA + cross-MHA + FFN + 3 LayerNorm (6E with bias, 3E without). Memory assumed of dim E. |
| `Transformer` | nhead int(8), num_encoder_layers int(6), num_decoder_layers int(6), dim_feedforward int(2048), dropout float(0.1), activation enum[relu, gelu](relu), norm_first bool(false), tgt_len int(0 = same as S), bias bool(true) | `nn.Transformer`: source (N, S, E) → (N, T, E). N_enc·(MHA + FFN + 4E) + 2E, plus N_dec·(2 MHA + FFN + 6E) + 2E. Default: 44 140 544. bias=false also removes the LayerNorm β |

Except `Embedding` and `Transformer` (when T ≠ S), these layers keep shape `(N, L, E)`.

`Transformer` is one composite layer because the app is a sequential chain: the chain is the source
side, and the target (N, T, E) is an implicit, already embedded second input. The target embedding
is not part of `nn.Transformer`, so its V×E parameters are never counted.

## Generative

Files: `classic.ts` (norms, SiLU, Identity, Upsample), `generative.ts` (VAE, VQ-VAE, StyleGAN2), `dit.ts`,
`unet.ts` (built from `unet-blocks.ts`). The chain is sequential, so second inputs (style w, condition c,
timestep t, text, condition image) are implicit: their size is a param, and the module producing them is
not counted unless stated.

| type | params (default) | output and params count |
|---|---|---|
| `SiLU` `Identity` | | identity, 0 |
| `GroupNorm` | num_groups int(32), eps float(1e-5), affine bool(true) | identity, C % G = 0; 2C if affine |
| `InstanceNorm2d` | eps, momentum float(0.1), affine bool(false), track_running_stats bool(false) | identity; 2C if affine, plus buffers if tracked |
| `Upsample` | scale_factor ints(2), mode enum[nearest, bilinear](nearest) | (N, C, ⌊sH⌋, ⌊sW⌋), 0 |
| `VAEBottleneck` | latent_dim int(20) | (N, F) → (N, z). Two heads: 2(F·z + z) |
| `VectorQuantizer` | num_embeddings int(512), embedding_dim int(64), commitment_cost float(0.25) | identity, C = D; K·D |
| `ModulatedConv2d` | out_channels int, kernel_size int, w_dim int(512), demodulate bool(false), bias bool(true) | (N, C_out, H, W), same padding; affine (w+1)·C_in, kernels C_out·C_in·k², bias C_out |
| `StyleBlock` | out_channels int(512), kernel_size int(3), w_dim int(512), noise bool(true) | demodulated conv + noise strength (1) + bias + LeakyReLU |
| `PatchEmbed` | patch_size int(2), embed_dim int(384) | (N, C, H, W) → (N, HW/p², E); C·p²·E + E |
| `DiTConditioning` | num_classes int(1000), null_class bool(true), frequency_dim int(256) | tokens pass through; MLP of t: (f+1)E + (E+1)E, class table (classes + 1)·E |
| `DiTBlock` | num_layers int(1), num_heads int(6), mlp_ratio float(4) | identity; per block: attention 4E² + 4E, MLP, adaLN 6E² + 6E. The LayerNorms have no weights |
| `DiTFinalLayer` | patch_size int(2), out_channels int(8), grid_size ints(0 = √T) | (N, T, E) → (N, C, H, W); adaLN 2E² + 2E, linear (E+1)·p²C |
| `UNet2D` | block_out_channels ints(320,640,1280,1280), layers_per_block int(2), attention_levels ints(1,1,1,0), cross_attention_dim int(768), context_length int(77), num_heads int(8), norm_num_groups int(32), time_embedding_dim int(0 = 4·C₁) | identity; every weight of the Stable Diffusion v1 U-Net |
| `ControlNet` | as `UNet2D`, plus conditioning_channels int(3), hint_channels ints(16,32,96,256) | identity; the locked U-Net (trainable: false) + a trainable copy of its down path and mid block + condition encoder + zero convolutions |

Choices:

- **`VAEBottleneck`, not a `Reparameterize` layer.** Reparameterization alone has no parameters and two
  inputs. One layer with the μ and log σ² heads keeps the chain valid and shows the whole mechanism.
- **No `Unflatten` layer.** `nn.Unflatten(1, …)` is imported as `Reshape`, with a warning. Other dims are refused.
- **`ControlNet` contains its U-Net**, because the copy is useless alone. Frozen weights count as
  non-trainable: they use memory, not optimizer state.

Simplified, on purpose:

- DiT position table: the formula shown is the 1D sinusoid; DiT uses a 2D version. Same shape, also fixed.
- The VQ-VAE preset has no residual blocks. The StyleGAN2 preset leaves out the RGB skip sum (no
  parameters) and the constant noise buffers of the official code.
- `UNet2D` outputs as many channels as it receives, and its mid block always has attention.
  `cross_attention_dim = 0` removes the cross-attention; it is not the unconditional `UNet2DModel` of diffusers.
- The VAE and the text encoder of Stable Diffusion are outside the preset.

## Vision

The vision composites build an Inside graph from the same primitives used for shape and parameter
calculation. A nested graph owns each weight once, even when the head runs on multiple feature
maps or proposals.

| type | main parameters and output |
|---|---|
| `BasicBlock` | `planes` (64), `stride` (1), `se` (0), `shortcut` (auto). Two 3×3 convs, output channels = planes. |
| `Bottleneck` | As BasicBlock, plus `groups` (1) and `width_per_group` (64). Internal width = floor(planes × width_per_group / 64) × groups. Output channels = 4 × planes. Stride is on the 3×3 conv, as in torchvision's ResNet v1.5. |
| `InvertedResidual` | `out_channels` (24), `expansion` (6), odd `kernel_size` (3), `stride` (1), `se` (0), `activation` (relu6 or silu). Expansion to C × expansion, depthwise conv, then linear 1×1 projection. The identity skip requires stride 1 and matching channels. |
| `Inception` | Direct 1×1, reduced 3×3, reduced 5×5, and pooled projection. Each branch has configurable width. Concatenation adds the four channel counts. `torchvision_3x3` (false) replaces the 5×5 kernel with 3×3 to reproduce torchvision GoogLeNet. |
| `FPN` | `out_channels` (256), `resnet50_tail` (false), `first_level` (p2), `extra_levels` (pool). The chain returns the finest map. The graph exposes all P levels. |
| `RPN` | `first_level` (2), `levels` (5), `anchors_per_location` (3), `proposals` (1,000). The chain carries the finest map. Per level, the shared head gives objectness (N,A,H,W) and box deltas (N,4A,H,W). Retained proposals have shape (N,R,4). |
| `RoIHeads` | `classes` (91, including background), `proposals` (1,000), `box_hidden` (1,024), `mask` (false), `mask_channels` (256). The chain returns (N,R,C) class logits alongside (N,R,C,4) box deltas and optional (N,R,C,28,28) mask logits. |
| `RetinaNetHead` | `first_level` (3), `levels` (5), `anchors_per_location` (9), `classes` (91), `depth` (4). The chain returns the finest level's (N,AC,H,W) logits. Every level has matching (N,4A,H,W) deltas. The graph shows the concatenated logits and deltas. |
| `YOLOv1Head` | `grid_size` (7), `boxes_per_cell` (2), `classes` (20), `hidden` (4,096). A flattened S×S map goes through two affine layers and reshapes to (N,S,S,5B+C). The graph shows (N,S,S,B,5) box values and (N,S,S,C) shared class scores. |
| `UNetClassic` | `depth` (4), `base_channels` (64), `classes` (2). Valid double 3×3 convs shrink the maps. Each decoder stage upsamples, crops the matching encoder map, and joins the channels. A 572×572 tile produces 388×388 pixel logits. |

### Shared blocks and reference conventions

- ResNet, ResNeXt and SE-ResNet use the same residual implementation. ResNeXt uses 32 groups at
  base width 4. For SE-ResNet the block globally averages each channel, compresses to
  floor(C/16), expands back to C, and uses sigmoid to scale the residual branch before addition.
  The SE-ResNet-50 twin uses the torchvision ResNet-50 v1.5 stride convention.
- MobileNetV2 and EfficientNet-B0 share InvertedResidual. EfficientNet squeezes the expanded
  signal to floor(C_in/4) channels and uses SiLU inside the block. EfficientNet stochastic depth
  has no parameters and preserves the shape. The preset models the evaluation path.
- GoogLeNet follows torchvision with auxiliary logits off and a 3×3 kernel in the large-kernel
  branch. The separate Inception default uses the original 5×5 kernel.
  [Torchvision implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/googlenet.py)
- Faster R-CNN, Mask R-CNN and RetinaNet share FPN and the ResNet-50 tail it can own. The
  detector presets build the actual C2–C5 taps. The standalone FPN accepts C2 and assumes
  earlier backbone computation has produced C3–C5 with double channels and ceil-halved resolution
  per stage. The top-down path resizes to the exact lateral size before addition. P6 is
  max-pooled from P5 for Faster/Mask R-CNN. RetinaNet drops P2 and uses learned P6/P7
  downsampling convolutions starting from P5.
- The segmentation U-Net has its own composite. Disabling cross-attention in diffusion
  `UNet2D` still leaves its timestep conditioning, residual blocks, mid attention and
  shape-preserving convolutions. `UNetClassic` follows the original valid-convolution,
  center-crop architecture. An odd crop discards the extra pixel at the bottom or right.
  [Ronneberger et al.](https://arxiv.org/abs/1505.04597)

### Detection boundaries

An anchor is a reference box centered at one location, with a chosen scale and aspect ratio.
With A templates per location, the total per image is A × Σ_l H_l W_l. The Faster/Mask R-CNN
reference uses one scale per level (32, 64, 128, 256, 512) and three aspect ratios. RetinaNet
uses three scales and three aspect ratios per level. At 800×800 there are 159,882 Faster/Mask
R-CNN anchors and 120,087 RetinaNet anchors.

1. Faster/Mask R-CNN stage 1 uses the RPN (593,935 parameters). It predicts foreground
   objectness and four coordinate deltas per anchor. Decoding, ranking, clipping and
   non-maximum suppression select proposals.
2. Stage 2 assigns a proposal to a pyramid level by size. RoIAlign bilinearly samples the
   feature map to a fixed 7×7 box crop. Two fully connected layers feed class scores and
   class-specific box regression (14,362,055 parameters). Mask R-CNN turns on the shared
   RoIHeads implementation's optional 14×14 crop and 28×28 mask branch (2,646,107 extra
   parameters). [Faster R-CNN](https://arxiv.org/abs/1506.01497),
   [Mask R-CNN](https://arxiv.org/abs/1703.06870)

The chain starts with an already sized image and describes raw tensors before final detection
postprocessing. Set `mask=false` in Mask R-CNN’s RoIHeads for the box-only Faster R-CNN
configuration. It produces `(1, 1000, 91)` with 41,808,406 trainable parameters. For an isolated
pyramid exercise, add `FPN` on input `(1, 256, 200, 200)` with `resnet50_tail=false`.
Its default fusion has 3,344,384 trainable parameters and assumes C3–C5.

The detector’s RPN and RoI heads model a fixed R (default 1,000). Changing R changes
activation shapes only because the same weights process every RoI. Mask outputs are shown for
every modeled proposal. Actual inference can retain different numbers and runs the mask head
on the final detections. The memory estimate counts chain outputs, so it omits side outputs and
intermediate activations. Head maps assume each coarser level halves spatial dimensions with
rounding up, matching these presets.

RetinaNet uses dense classification and box subnets (6,691,415 parameters combined), each
shared across all levels. Focal loss multiplies cross-entropy by (1 − p_t)^γ to reduce the
contribution of examples the classifier already predicts confidently.
[Lin et al.](https://arxiv.org/abs/1708.02002)

YOLOv1 is the 24-convolution, two-affine-layer model in the original paper for PASCAL VOC.
The 7×7 trial uses 2 predictions per cell without anchor templates and 20 shared class scores.
Each prediction has four coordinates and a confidence. The model uses bias in the convolutions
and affine layers. The preset shows the grid before confidence thresholding and suppression.
[Redmon et al., Figure 3](https://pjreddie.com/static/papers/yolo_1.pdf)

### Vision preset reference totals

Fixtures generated by `python3 scripts/torch_vision.py` compare per-row activation shapes and
parameter counts, including side outputs where mapped. Totals compare with parameters() in
torchvision 0.29.2 / torch 2.15.0 or a PyTorch twin. Torchvision detectors are instantiated with
both weight arguments set to None, which uses ordinary trainable BatchNorm2d. Its running mean
and variance are reported separately as buffers. FrozenBatchNorm from pretrained detector
variants stores affine coefficients in buffers and would change what parameters() counts.
The reference excludes each BatchNorm's scalar num_batches_tracked.

| preset | chain output | parameters | reference |
|---|---|---:|---|
| `googlenet` | (1, 1000) | 6 624 904 | torchvision googlenet, aux_logits=False |
| `resnet18` | (1, 1000) | 11 689 512 | torchvision resnet18 |
| `resnet50` | (1, 1000) | 25 557 032 | torchvision resnet50 |
| `efficientnet-b0` | (1, 1000) | 5 288 548 | torchvision efficientnet_b0 |
| `retinanet` | (1, 819, 100, 100) | 34 068 119 | torchvision retinanet_resnet50_fpn |
| `yolov1` | (1, 7, 7, 30) | 271 703 550 | PyTorch paper twin |
| `unet-2015` | (1, 2, 388, 388) | 31 030 658 | PyTorch paper twin |
| `mask-rcnn` | (1, 1000, 91) | 44 454 513 | torchvision maskrcnn_resnet50_fpn |

## Presets — `src/presets/index.ts`

Each preset has a `group` (heading in the menu) and an optional `objective` (its loss, in KaTeX).

Generative presets are in `src/presets/generative.ts`. Each has a twin in `scripts/torch_ref.py`.

| preset | output | trainable | not trainable |
|---|---|---|---|
| `vae-mnist` | (64, 1, 28, 28) | 105 257 | |
| `vqvae` | (8, 3, 64, 64) | 1 258 307 | |
| `dcgan-generator` | (16, 3, 64, 64) | 3 576 704 | 1 920 (batch-norm buffers) |
| `wgan-gp-critic` | (16, 1, 1, 1) | 2 765 568 | |
| `stylegan-synthesis-block` | (4, 3, 128, 128) | 2 296 069 | |
| `dit-s2` | (2, 8, 32, 32) | 32 865 056 | |
| `ldm-sd15-unet` | (1, 4, 64, 64) | 859 520 964 | |
| `controlnet-sd15` | (1, 4, 64, 64) | 361 279 120 | 859 520 964 (locked U-Net) |

The official DiT code also stores its fixed position table as a frozen parameter, T·E values that
`PositionalEncoding` does not count: 32 865 056 + 98 304 = 32 963 360 for S/2, and
674 834 720 + 294 912 = 675 129 632 for XL/2.

### Classification, sequences, and Transformers

`reference-cnn` (spec values: 3 136 after Flatten, 1 676 602 params, 6.706408 MB FP32, output (16, 10)),
`lenet5` (1×32×32, classic tanh + avgpool, 61 706 params),
`mlp` (784 → 256 → 128 → 10), `bilstm` (set `num_layers=2` to explore a stacked LSTM),
and `transformer-full` (E=256, 3+3 layers, 10 660 624 params, output (16, 48, 10000)).
For encoder-only context, add `TransformerEncoder` and a per-token Linear head.
For causal next-token prediction, add `TransformerDecoder` with `cross_attention=false`
and a vocabulary-sized Linear head.

### Transformer base paper configuration

Load the full Transformer and set the source embedding width to 512 and vocabulary to
37,000. Set 6 encoder layers, 6 decoder layers, 8 heads, feed-forward width 2048 and
target length 64. Set the output Linear width to 37,000. The output is `(16, 64, 37000)`.

The paper shares one V×E matrix between both embeddings and the output projection. With sharing the
base model has 44 140 544 + 37 000·512 = 63 084 544 params (paper: 65M, vocabulary "about 37000").
With three separate matrices and the output bias it would have 101 009 544; the app configuration models an external
target embedding (18 944 000 parameters), so it counts 82 065 544.
