# NN Dims

A local-first calculator for **tensor shapes, parameter counts and memory footprint** of neural
networks, built for academic Deep Learning exercises. Every layer comes with its full
mathematical derivation (general formula → numerical application → result), rendered with KaTeX.

No backend, no external API, no account: everything runs in your browser.

## Features

- Build an architecture layer by layer from an input tensor (batch included); shapes are
  propagated automatically and incompatibilities are reported per layer.
- Layers: Conv1d/2d/3d, ConvTranspose2d, Max/Avg/AdaptiveAvg pooling, Linear, Flatten, Reshape,
  Dropout, activations, BatchNorm, LayerNorm, RNN/LSTM/GRU (multi-layer, bidirectional),
  Embedding, Positional Encoding, Multi-Head Attention, Feed-Forward, Transformer encoder/decoder
  layers and the complete encoder–decoder Transformer (`nn.Transformer`).
- Generative models: VAE and VQ-VAE bottlenecks, StyleGAN2 blocks, DiT, the Stable Diffusion v1 U-Net
  and ControlNet, with presets from a MNIST auto-encoder to DiT-XL/2.
- Vision presets cover classic CNNs, Faster R-CNN, RetinaNet, YOLOv1, Mask R-CNN, FPN, and the 2015
  U-Net. Open Inside to trace residual and depthwise blocks, pyramid levels, proposals, and masks.
- "Inside" view: open a composite layer and see its internals in 3D or 2D, sub-block by sub-block.
- Weights vs biases, per-layer and cumulative trainable parameters, non-trainable buffers.
- Parameter memory in FP64 / FP32 / FP16 / BF16 / INT8, in MB (10⁶) and MiB (2²⁰), plus
  activation tensor sizes.
- PyTorch vs Keras conventions (e.g. RNN bias counting).
- JSON import/export, static import of simple PyTorch code (never executed), presets.
- Optional 3D view of the network (Three.js), light and dark themes.
- Computation only on **Calculate** or <kbd>⌘/Ctrl</kbd>+<kbd>Enter</kbd>: typing is never interrupted.

## Getting started

```bash
pnpm install
pnpm dev              # http://localhost:5173
```

## Scripts

| Command | Description |
|---|---|
| `pnpm dev` | Dev server |
| `pnpm build` | Type-check and production build |
| `pnpm vitest run` | Engine unit tests |
| `pnpm playwright test` | End-to-end tests |
| `python3 scripts/torch_ref.py` | Regenerate reference fixtures from real PyTorch modules |
| `python3 scripts/torch_vision.py` | Regenerate vision fixtures with torch and torchvision |

## Project structure

The calculation engine (`src/engine`) is pure TypeScript, independent of React and fully unit
tested; the UI (`src/ui`) only consumes its public API. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/layer-catalog.md`](docs/layer-catalog.md)
and [`docs/ui.md`](docs/ui.md).

## Tech stack

React · TypeScript · Vite · Tailwind CSS · shadcn/ui · KaTeX · Three.js · Vitest · Playwright
