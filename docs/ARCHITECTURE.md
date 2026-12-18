# Architecture

NN Dims is a fully local web app (no backend, no external API) that computes tensor
shapes, parameter counts and memory of neural networks, with a full mathematical
explanation per layer. It targets academic Deep Learning exercises.

Stack: React 19 · TypeScript · Vite · Tailwind v4 · shadcn/ui (Base UI flavour) ·
KaTeX · Three.js · Vitest · Playwright. Package manager: **pnpm**.

## Repository layout

```
src/
  engine/                 PURE TypeScript. No React, no DOM, no side effects.
    types.ts              Shape, LayerDef, Architecture, RunResult…  (the contract)
    registry.ts           type → LayerDef map
    params.ts             draft strings ⇄ committed values, validation
    run.ts                runArchitecture(): shape propagation + param totals
    memory.ts             dtype sizes, inference and training estimates, MB and MiB conversion
    tex.ts                KaTeX string helpers (n(), shapeTex(), prodTex(), expand())
    internals.ts          helpers for the "inside view" model (whole(), slice(), param totals)
    layers/
      index.ts            registerBuiltinLayers()
      conv.ts             Conv1d/2d/3d (REFERENCE IMPLEMENTATION), ConvTranspose2d
      pooling.ts          Max/Avg pool 1d/2d/3d, AdaptiveAvgPool 1d/2d/3d
      classic.ts          Linear, Flatten, Reshape, Dropout, activations, BatchNorm, LayerNorm
      recurrent.ts        RNN, LSTM, GRU
      recurrent-internals.ts   inside view of RNN/LSTM/GRU (cell graph per layer + unrolled metadata)
      transformer.ts      Embedding, PositionalEncoding, MultiheadAttention, FeedForward, TransformerEncoder/Decoder, Transformer
      generative.ts, dit.ts, unet.ts   VAE / VQ-VAE / StyleGAN2, DiT, diffusion U-Net and ControlNet
      *-internals.ts, unet-blocks.ts   their inside views and building blocks
      transformer-internals.ts inside view of attention, FFN, encoder/decoder layers, full Transformer, Embedding
      *.test.ts           Vitest, colocated
    io/
      json.ts             import/export Architecture as JSON
      pytorch.ts          static reader for PyTorch constructors and single-tensor forward chains
    index.ts              PUBLIC API — the UI imports only from '@/engine'
  presets/                built-in architectures (Architecture objects)
    key-ideas.ts          per preset: key idea, the block that carries it, its loss term by term
  components/ui/          shadcn components (generated, edit sparingly)
  ui/                     React application
    palette.ts            the colour code shared by every view (pure)
    viz3d/                Three.js network view (lazy-loaded)
      stage.ts            shared stage: renderer, camera, label overlay, picking, highlights, disposal
      sketch.ts, labels.ts, layout.ts   pure: hand-drawn strokes, label placement, shape → box
    inside/               "Inside" dialog: a layer's internals in 3D (default) or as a 2D SVG diagram
      Inside3D.tsx        Three.js renderer (lazy-loaded); layout3d.ts computes every position (pure),
                          layout3d-generative.ts has the drawings of the generative layers
      GraphDiagram.tsx, UnrolledDiagram.tsx   2D SVG; layout.ts computes the positions (pure)
    Editor.tsx            workspace of one network; route.ts: Home or editor, in the URL hash
    gallery/Home.tsx      first screen: create, continue, or pick a preset
  App.tsx, main.tsx, index.css   App owns the state and switches between Home and Editor
scripts/torch_ref.py      generates tests/fixtures/torch.json from real PyTorch models
scripts/torch_generative.py   reference modules written by hand (VAE, StyleGAN2, DiT, U-Net, ControlNet)
tests/
  fixtures/               reference data
  e2e/                    Playwright specs
docs/                     this folder
```

## Data flow

```
 ┌──────────── UI (React) ─────────────┐        ┌────────── engine (pure) ──────────┐
 │ draft: input + layers, params as    │ Calc.  │ parseParams()  → committed values │
 │ RAW STRINGS (empty allowed)         │──────▶ │ runArchitecture(arch) → RunResult │
 │ autosaved to localStorage           │ ⌘/Ctrl │   for each layer: def.compute()   │
 │                                     │ +Enter │   throws DimensionError → reported│
 │ committed: last calculated arch     │ ◀───── │   cumulative params, activations  │
 │ result: RunResult (shown in table)  │        └───────────────────────────────────┘
 │ dirty = draft ≠ committed → badge   │
 └─────────────────────────────────────┘
```

Rules:
- The engine never sees drafts. Typing never triggers a computation; adding a layer does.
- `runArchitecture` never throws; the first failing layer gets `error`, later layers get `input = null`.
- Shapes always include the batch dimension at index 0. Layout is channels-first (PyTorch).
  The **framework** switch (`pytorch` | `keras`) only changes formulas/counting where the
  two frameworks differ (RNN biases, BatchNorm non-trainable params…).

## Adding a layer type

1. Write a `LayerDef` (see `src/engine/layers/conv.ts`): `type` (stable JSON id), `label`,
   `category`, `params: ParamDef[]` with sensible defaults, and a pure `compute(input, params, ctx)`.
2. `compute` validates the input rank/shape and throws `DimensionError` with an
   actionable English message. It returns `output`, `params: ParamGroup[]` (weight/bias/buffer with
   shape), and `explain: ExplainSection[]`.
3. `explain` must contain at least a **Dimensions** section and a **Parameters** section.
   Each `ExplainStep` = `formula` (general, symbolic) + `substitution` (numbers plugged in)
   + `result`. All strings are KaTeX. Use helpers from `tex.ts` (`n()` adds thin-space
   thousands separators).
4. Add it to the array exported by its file; `layers/index.ts` registers everything.
5. Add colocated Vitest tests, citing the PyTorch/Keras doc formula in a comment.

The UI builds forms from `ParamDef`s. Only a layer with `internals` needs a UI change: add its type to
`OPENABLE` in `src/ui/palette.ts` (a unit test fails if it is missing).

## Internals: the inside view of a composite layer

`compute()` may return `internals?: Internals` (types in `types.ts`); `runArchitecture` copies it to
`LayerResult.internals`. The UI shows it in the "Inside" dialog. Simple layers return nothing.

```
Internals
├─ graphs: InternalGraph[]        several = alternatives the UI lets you pick (one per stacked RNN layer)
│   ├─ nodes: InternalNode[]      id, label, kind, shapes (batch included), formula (KaTeX), note,
│   │                             params: InternalParam[] (tensor name, optional slice, shape, count),
│   │                             heads? (drawn as stacked slices), gates? (equal parts of the last
│   │                             dimension in weight order: i, f, g, o), detail? (a sub-graph: kind 'block')
│   ├─ edges: {from, to, kind?: 'data' | 'residual' | 'state'}
│   ├─ repeat, repeatLabel        identical copies with their own weights (× D directions, × N layers)
│   ├─ facts?                     numeric call-outs, e.g. d_k = E / h = 32
│   └─ attention?                 score matrix (N, h, L, S) and its element count (bytes = UI concern)
└─ unrolled?: UnrolledRecurrent   RNNs: per layer I_l, per direction tensors and totals, output formula
```

**Invariant (tested in `internals.test.ts`):** every parameter of the layer is owned by exactly one
node of one graph copy. `internalsParamTotal(i)` = Σ graphs `repeat` × Σ nodes (own params + the
detail graph) = the layer's `trainable + nonTrainable`, and the slices of each tensor add up to its
`ParamGroup`. Param names are those of the first copy (`weight_ih_l0`, `layers.0.self_attn.…`).

To add internals to a layer:
1. Build the `ParamGroup`s as usual, then describe the computation as nodes in data-flow order:
   inputs (`input`/`state`), operations, outputs. Give each node its output shape(s) and a one-line
   KaTeX formula; attach params with `whole(group)` or `slice(group, '[0:E, :]', [E, E])`.
2. Wrap a self-contained part (attention, FFN) in a `block` node whose `detail` is its own graph.
3. Use `repeat` instead of duplicating identical copies; use one graph per copy only when shapes
   differ (stacked RNN layers: `I_0 = F`, `I_l = D·H_out`).
4. Set `heads` on tensors split into attention heads and `gates` on (N, G·H) tensors: the 3D view cuts
   the blocks accordingly.
5. Add the layer to the cases in `internals.test.ts` and `layout3d.test.ts`, and the type to `OPENABLE` in `palette.ts`.

### From internals to 3D

```
InternalGraph ──layoutGraph3D──▶ Layout3D (plain numbers) ──Inside3D──▶ Stage ──▶ WebGL canvas + HTML labels
UnrolledRecurrent ─layoutUnrolled3D─▶    nodes, edges, ghosts, texts
```

`layout3d.ts` decides what a tensor looks like (`nodeParts`) and reuses the layered layout of the 2D
diagram (`layoutGraph`, given the projected block sizes) for positions. `Stage` knows nothing about
layers: it gets boxes with a key and a label, and reports the hovered, selected or opened key.
It draws a frame only when something changed, and frees all GPU memory on close.

## PyTorch import

The PyTorch importer in `src/engine/io/pytorch/` tokenizes paste text without executing Python.
It reads `nn.Sequential` and final module attribute bindings. It resolves static constructor
arguments and traces one tensor through supported nested calls, local assignments, fixed
`ModuleList` loops and indexing, and batch-preserving shape operations. A batch-first GRU or
LSTM can return a single final time step. Imported constructor dimensions are stored as input
constraints and checked against the shape entering each layer. Applying a paste selects PyTorch formulas.

Unsupported forward statements produce line-numbered diagnostics and an unverified preview in
constructor order. Each traced call occupies a row. Import warnings identify repeated calls whose
shared parameters are counted per row and registered modules whose unused parameters are excluded. The accuracy notes remain with saved and exported models.
BatchNorm buffer totals use the academic `2C` convention for running mean and variance. PyTorch's
scalar `num_batches_tracked` is excluded and called out in the import notes.

## Memory model

`estimateMemory` takes the counts from a committed run and returns bytes for each term. Weight
storage includes trainable weights and biases, frozen parameters, and buffers. Gradients and
optimizer states cover trainable parameters only. SGD has no state tensors, SGD with momentum
has one, and Adam and AdamW have two. State tensors use FP32 by default. In mixed FP16 or BF16,
working weights and activations use 2 bytes per element. Master weights, gradients and optimizer
states use FP32, or 4 bytes per element.

Inference totals add model storage and all activations, including the input. Training totals add
model storage, gradients, optimizer states, any master copy, and a saved-activation estimate.
Saved activations approximate autograd using the sum of layer outputs. The estimates omit allocator
overhead, temporary workspaces and changes in tensor lifetime, reuse or recomputation. Display sizes
use decimal MB (10⁶ bytes) and binary MiB (2²⁰ bytes).

## Validation against PyTorch

`scripts/torch_ref.py` builds 121 cases (single layers, edge cases such as `ceil_mode` with
padding, dilation, groups, `proj_size`, bidirectional RNNs, Transformer stacks, and full models).
Each case pairs an `Architecture` JSON with the equivalent real `torch` module, runs a forward pass
on zeros, and records per-layer output shapes, trainable parameter counts and buffer counts
(BatchNorm running stats) into `tests/fixtures/torch.json`. `src/engine/torch-fixtures.test.ts`
replays every case through `runArchitecture` and compares everything.

Giant models (Stable Diffusion, DiT-XL) are built on the `meta` device: shapes and counts are real, no
memory is allocated. Frozen weights are compared with the non-trainable count, like buffers.

Regenerate (needs `torch`, no network): `python3 scripts/torch_ref.py`. The torch version used is
stored in the JSON. If a case fails, check the official PyTorch docs to decide whether the engine or
the fixture is wrong; never loosen the test. Keras formulas are not covered by these fixtures.

## Chrome extension (`extension/`)

A Manifest V3 side-panel extension built from the same repository via `extension/vite.config.ts` (`pnpm build:extension` → `extension/dist/`, gitignored). It imports the calculation engine through `@/engine`, built-in models through `@/presets`, and pure UI metadata (`categories.ts`, `glossary.ts`, `layerSearch.ts`) without duplicating engine logic or bundling KaTeX or Three.js.

- **Permissions:** `sidePanel` and `storage` only (no host permissions, no network access, no content scripts, strict MV3 CSP with no `eval`).
- **Entry points:** `extension/src/background.ts` (service worker enabling `openPanelOnActionClick`) and `extension/sidepanel.html` → `extension/src/main.tsx` (compact React + Tailwind side panel UI matching the Excalidraw-like light/dark theme).
- **State & storage:** `extension/src/state.ts` (pure reducer, draft validation, saved named models, `chrome.storage.local` serialization) with unit tests in `extension/src/*.test.ts` and Chromium E2E tests in `tests/e2e-extension/` (`pnpm test:extension`).

## Conventions

- **Everything is in English**: code, comments, docs, UI text, error messages.
- Conventional commits: `feat(engine): …`, `feat(ui): …`, `test: …`, `docs: …`, `chore: …`.
- Checks before committing: `pnpm tsc -b`, `pnpm vitest run`, `pnpm vite build`.
- No new dependency without the coordinator's approval.

See also: [`layer-catalog.md`](./layer-catalog.md) (layer ids, params, formulas) and
[`ui.md`](./ui.md) (UX contract and visual direction).
