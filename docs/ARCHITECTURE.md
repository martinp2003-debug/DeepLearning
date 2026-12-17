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
    memory.ts             dtypes, bytes, MB (10^6) vs MiB (2^20)
    tex.ts                KaTeX string helpers (n(), shapeTex(), prodTex(), expand())
    layers/
      index.ts            registerBuiltinLayers()
      conv.ts             Conv1d/2d/3d (REFERENCE IMPLEMENTATION), ConvTranspose2d
      pooling.ts          Max/Avg pool 1d/2d/3d, AdaptiveAvgPool 1d/2d/3d
      classic.ts          Linear, Flatten, Reshape, Dropout, activations, BatchNorm, LayerNorm
      recurrent.ts        RNN, LSTM, GRU
      transformer.ts      Embedding, MultiheadAttention, TransformerEncoder/Decoder, FeedForward
      *.test.ts           Vitest, colocated
    io/
      json.ts             import/export Architecture as JSON
      pytorch.ts          static parser of simple PyTorch code (never evaluates)
    index.ts              PUBLIC API — the UI imports only from '@/engine'
  presets/                built-in architectures (Architecture objects)
  components/ui/          shadcn components (generated, edit sparingly)
  ui/                     React application
    viz3d/                Three.js view (lazy-loaded)
  App.tsx, main.tsx, index.css
scripts/torch_ref.py      generates tests/fixtures/torch.json from real PyTorch models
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
- The engine never sees drafts. Typing never triggers a computation.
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

The UI builds forms from `ParamDef`s, so no UI change is needed.

## Validation against PyTorch

`scripts/torch_ref.py` builds ~78 cases (single layers, edge cases such as `ceil_mode` with
padding, dilation, groups, `proj_size`, bidirectional RNNs, Transformer stacks, and full models).
Each case pairs an `Architecture` JSON with the equivalent real `torch` module, runs a forward pass
on zeros, and records per-layer output shapes, trainable parameter counts and buffer counts
(BatchNorm running stats) into `tests/fixtures/torch.json`. `src/engine/torch-fixtures.test.ts`
replays every case through `runArchitecture` and compares everything.

Regenerate (needs `torch`, no network): `python3 scripts/torch_ref.py`. The torch version used is
stored in the JSON. If a case fails, check the official PyTorch docs to decide whether the engine or
the fixture is wrong; never loosen the test. Keras formulas are not covered by these fixtures.

## Conventions

- **Everything is in English**: code, comments, docs, UI text, error messages.
- Conventional commits: `feat(engine): …`, `feat(ui): …`, `test: …`, `docs: …`, `chore: …`.
- Checks before committing: `pnpm tsc -b`, `pnpm vitest run`, `pnpm vite build`.
- No new dependency without the coordinator's approval.

See also: [`layer-catalog.md`](./layer-catalog.md) (layer ids, params, formulas) and
[`ui.md`](./ui.md) (UX contract and visual direction).
