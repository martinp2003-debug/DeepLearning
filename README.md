# NN Dims

A local-first calculator for **tensor shapes, parameter counts and memory footprint** of neural
networks, built for academic Deep Learning exercises. Every layer comes with its full
mathematical derivation (general formula → numerical application → result), rendered with KaTeX.

No backend, no external API, no account: everything runs in your browser.

**[▶ Try it live](https://martinp2003-debug.github.io/nn-dims/)**

![NN Dims demo: building a model from nothing, a cat photo travelling through the 3D network, the loss of YOLO, the math for one layer, and the inside of a ResNet bottleneck](docs/media/demo.gif)

<sub>Full-quality video: [docs/media/demo.mp4](docs/media/demo.mp4)</sub>

## Features

- Build an architecture layer by layer from an input tensor (batch included); shapes are
  propagated automatically and incompatibilities are reported per layer.
- Layers: Conv1d/2d/3d, ConvTranspose2d, Max/Avg/AdaptiveAvg pooling, Linear, Flatten, Reshape,
  Dropout, activations, BatchNorm, LayerNorm, RNN/LSTM/GRU (multi-layer, bidirectional),
  Embedding, Positional Encoding, Multi-Head Attention, Feed-Forward, Transformer encoder/decoder
  layers and the complete encoder–decoder Transformer (`nn.Transformer`).
- A home page to create your own model from nothing, continue the last one, or pick a known one.
- A gallery of 21 models with worked demos, from Reference CNN and bidirectional LSTM to the full
  Transformer, each with its layer silhouette and parameter count.
- Generative presets include VAE, VQ-VAE, DCGAN, WGAN-GP, StyleGAN2, DiT-S/2, and Stable
  Diffusion v1.5 U-Net and ControlNet.
- Vision presets cover classic CNNs, YOLOv1, RetinaNet, the 2015 U-Net, and Mask R-CNN.
  Open Inside to trace residual and depthwise blocks, pyramid levels, proposals, and masks.
  Turn off the RoI mask branch in Mask R-CNN to explore Faster R-CNN.
- "Inside" view: open a composite layer and see its internals in 3D or 2D, sub-block by sub-block.
- Key idea of each model in one line, and its loss: the 3D view shows what the output is compared with
  and how the error goes back, and one click explains the formula term by term.
- One colour code in every view: the type of operation, the boxes you can open, and the block that makes
  a model special.
- Weights vs biases, per-layer and cumulative trainable parameters, non-trainable buffers.
- Parameter memory in FP64 / FP32 / FP16 / BF16 / INT8, in MB (10⁶) and MiB (2²⁰), plus
  activation tensor sizes.
- PyTorch vs Keras conventions (e.g. RNN bias counting).
- JSON import/export, static import of simple PyTorch code (never executed), presets.
- 3D view of the network (Three.js), shown first, next to the table; light and dark themes.
- Edits compute on **Calculate** or <kbd>⌘/Ctrl</kbd>+<kbd>Enter</kbd>, so typing is never interrupted.
  Adding a layer updates the network at once.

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
| `node scripts/record-demo.mjs` | Record the walkthrough above again (needs ffmpeg and a running preview, see the file) |
| `python3 scripts/torch_ref.py` | Regenerate reference fixtures from real PyTorch modules |
| `python3 scripts/torch_vision.py` | Regenerate vision fixtures with torch and torchvision |

## Project structure

The calculation engine (`src/engine`) is pure TypeScript, independent of React and fully unit
tested; the UI (`src/ui`) only consumes its public API. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/layer-catalog.md`](docs/layer-catalog.md)
and [`docs/ui.md`](docs/ui.md).

## Tech stack

React · TypeScript · Vite · Tailwind CSS · shadcn/ui · KaTeX · Three.js · Vitest · Playwright
