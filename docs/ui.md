# UI contract

## Layout

```
┌─ Topbar: app name · Presets · File (import/export) ··· PyTorch|Keras · shortcuts · theme · [Calculate ⌘↵] ─┐
├─ Summary strip: final shape · total params · model memory (MB + MiB) · activations · #layers · Precision ▾ ─┤
├──────── Left panel (≈ 420px, scroll) ────────┬──────────── Right panel ─────────────────────────┤
│ Input tensor: N, C, H, W… (add/remove dims)  │ Tabs: [Table] [3D view]            ● out of date │
│ Layer list:                                  │ Table: # · type · input · output · weights ·      │
│   [#] [type ▾] [params inline…] [⧉ ↑ ↓ ✕]     │   biases · total · cumulative · activations       │
│ + Add layer (searchable, grouped by category)│   row click → expandable KaTeX explanation        │
└──────────────────────────────────────────────┴──────────────────────────────────────────────────┘
```

## Hard UX rules (tested by Playwright)

1. Typing never computes. Computation runs only on **Calculate** or **⌘/Ctrl+Enter**.
2. Inputs are **uncontrolled-by-engine**: their value is the raw draft string. Never reformat
   while typing; empty fields are allowed while editing. Never steal focus, never move caret.
   Use stable React keys (layer `id`), never index keys.
3. Last computed results stay visible until the next Calculate. A "Results are out of date" badge
   shows in the results toolbar (fixed height: it never moves the page) when draft ≠ committed.
4. Keyboard: Tab order follows visual order; Enter in a field does nothing destructive.
   `?` (outside a text field) opens the keyboard-shortcuts popover (`src/ui/Shortcuts.tsx`).
5. Draft autosaved to `localStorage` (debounced, key `nn-dims:v1`).
6. Light and dark mode (class `dark` on `<html>`, persisted).
7. After a failed Calculate, faulty fields get a red outline and their message on the layer card. A sticky
   list links to each field and updates as fields are fixed (`listErrors()` in `draft.ts` derives it).
   The first problem is scrolled into view; focus and caret never move.
8. Adding or duplicating a layer focuses the first field of the new row, content selected. Deleting
   focuses the neighbour. **Shift+Enter** in a layer field opens "Add a layer".
9. Undo covers Clear, Reset and Delete, one level. Undoing after new edits keeps those edits behind
   "Back to my edits". Undo of a deletion does not calculate.

## Visual direction — "Excalidraw-like, dev-tool dense"

- Off-white paper background (`#fdfcf8`) in light; deep slate (`#121212`-ish) in dark.
- Hand-drawn accent: headings/logo in a handwritten font (Excalifont / Virgil style, self-hosted;
  fallback `"Comic Shanns", "Segoe Print", cursive`), body in Geist, **numbers in a monospace font
  with tabular-nums**.
- Thin 1.5px strokes, slightly irregular radius (`border-radius: 6px 8px 7px 9px`), subtle offset
  shadow (`2px 2px 0 rgb(0 0 0 / .08)`), no gradients, no glow, no big decorative cards.
- Pastel layer-category colors (Excalidraw palette): conv `#a5d8ff`, pooling `#b2f2bb`,
  classic `#ffec99`, recurrent `#ffc9c9`, transformer `#d0bfff`.
- Dense: 28–32px rows, 13px base text, minimal padding. No gratuitous animation.
- Layer cards are tinted with their category colour (`--tint`); the table shows the type as a pastel chip (`--chip`).
- Input dimension letters follow the rank and the first layer: (N, L) for an Embedding, (N, L, F) for
  recurrent/transformer inputs, (N, C, …) otherwise (`inputLabels()` in `src/ui/draft.ts`).

## Helping a first-time student

- **First visit:** `Intro.tsx` shows three steps until dismissed (`nn-dims:intro`), and only without a saved network.
- **Add a layer** (`layerSearch.ts`, pure): matches are ordered by the rank of the current tensor (an image
  gets Conv2d before Conv1d), an exact name always wins, Keras and lecture names work (`dense`, `fc`). ↑ ↓ choose, Enter adds.
- **Help** (`glossary.ts`): one sentence per hyperparameter, on hovering its label. A unit test fails if one is missing.
- **Explanation** (`explain.ts`): symbol legend, effect of the last change ("Since the previous Calculate"),
  and why the other framework counts differently. The comparison figures are computed with the main run, on Calculate.
- **Warnings** (`warnings.ts`): engine notes shown on the card and in the table. Linear on a (N, L, F) sequence is
  not flagged; Linear on a feature map is.
- **Import:** the dialog asks for the input shape; skipped lines stay listed next to the layers until dismissed.

## 3D view (`src/ui/viz3d/`, lazy-loaded)

```ts
export interface Network3DProps {
  result: RunResult
  theme: 'light' | 'dark'
  selectedId: string | null
  onSelect: (layerId: string) => void
}
export default function Network3D(props: Network3DProps): JSX.Element
```

Each layer output = a box sized by log-scaled (C, H, W) (or (L, F) for sequences), colored by
category, sketchy edges (rough outlines on paper), labels with the shape. Orbit controls,
click selects the layer (syncs the table). Labels are never hidden: colliding ones are
staggered below the network with a dashed leader line (`viz3d/labels.ts`, pure and unit-tested). Imported with `React.lazy` so Three.js is only
loaded when the tab opens.

## Inside view (`src/ui/inside/`)

A large dialog that shows what happens inside a composite layer (`LayerResult.internals`: RNN, LSTM,
GRU, attention, FFN, Transformer encoder/decoder, full Transformer, Embedding). It reads the last committed
`RunResult`: opening it never computes.

- **Open:** the dashed "Inside ↗" chip in the table row, "Look inside this layer" in the expanded
  explanation, or in the 3D view the "Open inside view" button for the selected block (or double-click
  the block). **Esc** or ✕ closes it. Focus starts on the dialog, not on a node.
- **Diagram** (`GraphDiagram.tsx`): hand-drawn SVG, boxes filled by node kind (`kinds.ts`, mixed into
  the card colour with `--inside-fill`, so light and dark both work), label in the handwritten font
  with subscripts (`h_{t-1}`, `W_ih`; `text.ts`), output shape in monospace, `θ` = parameters owned.
  Attention-head tensors are drawn as stacked slices. Dashed grey = value from/to another time step,
  dashed orange = residual. Hover/click/focus a box → right panel: formula (KaTeX), note, owned
  tensors (with slices such as `in_proj_weight[0:256, :]`). `block` boxes ("open ↗") open their own
  diagram with double-click or Enter; a breadcrumb and "← Back" return.
- **Layout** (`layout.ts`, pure, unit-tested): layered DAG layout; sources sit next to their first
  consumer; long chains wrap into bands cut where only one edge crosses; `bestLayout` keeps one left→right row
  while it fits at ≥ 75 %, else whichever of top→bottom or wrapped (2–3 bands) shows the graph largest
  (zoom 50–150 %, scroll beyond).
- **RNN family:** "One cell | Unrolled" toggle; stacked layers have a "Layer l" picker (`I_l` differs).
  Unrolled (`UnrolledDiagram.tsx`): time steps as columns (1, 2, 3, …, L), layers × directions as rows,
  forward/backward rows staggered so vertical arrows never cross a cell, `⊕ concat (N, 2·H)` between
  bidirectional layers, and the output (every step, or `[→h_L ; ←h_1]`).
- **Attention:** facts row with `d_k = E / h` and the score matrix `(N, h, L, S)`: elements and bytes in
  the selected precision.
