# UI contract

## Layout

Two screens, in the URL hash (`src/ui/route.ts`): **Home** (`#/`) and the **editor** (`#/model`).

```
┌─ ⌂ Home / Model name (· edited) · File (import/export) ··· PyTorch|Keras · shortcuts · theme · [Calculate ⌘↵] ─┐
├─ Summary strip: final shape · trainable params ··· [Memory] ──────────────────────────────────────┤
├─ Left panel (18rem, can be hidden) ──┬──────────── Results: most of the width ─────────────────────┤
│ Input (16, 3, 128, 128)            ›  │ [Layers] [3D view] [Table] [colour key] ··· ● out of date        │
│ [1] Conv2d        (64×128×128)     ›  │ Key idea · one line, opens on the loss                      │
│ [2] MaxPool2d     (64×64×64)       ›  │ 3D network, its output compared with the target              │
│ + Add a layer                         │ or the table: row click → KaTeX explanation                 │
└───────────────────────────────────────┴─────────────────────────────────────────────────────────────┘
```

The panel is secondary to the 3D view: one line per layer, and one card unfolded at a time (`openId` in
`Editor.tsx`) to edit its parameters. Selecting a block elsewhere highlights its row without unfolding it.
The panel starts collapsed for presets unless the user has chosen to show it. The Layers button
reveals it. While it is open, the 3D view shows the selected or hovered layer’s number and the panel shows its full name and dimensions. A new empty model and a failed Calculate open it automatically.

## Hard UX rules (tested by Playwright)

1. Draft edits compute on **Calculate** or **⌘/Ctrl+Enter**. Initial load, loading a preset or
   import, Create, Clear, Reset and undo of a reset also commit results. So does adding or duplicating a
   layer, if every field is valid, so a network built from nothing grows in 3D.
2. Inputs are **uncontrolled-by-engine**: their value is the raw draft string. Never reformat
   while typing; empty fields are allowed while editing. Never steal focus, never move caret.
   Use stable React keys (layer `id`), never index keys.
3. Last computed results stay visible until the next Calculate. A "Results are out of date" badge
   shows in the results toolbar (fixed height: it never moves the page) when draft ≠ committed.
4. Keyboard: Tab order follows visual order; Enter in a field does nothing destructive.
   `?` (outside a text field) opens the keyboard-shortcuts popover (`src/ui/Shortcuts.tsx`).
5. Draft autosaved to `localStorage` (debounced, key `nn-dims:v1`).
6. Light and dark mode (class `dark` on `<html>`, persisted).
7. After a failed Calculate, the first faulty card unfolds (unless another one is being edited), faulty fields get a red outline and their message on the layer card. A sticky
   list links to each field and updates as fields are fixed (`listErrors()` in `draft.ts` derives it).
   The first problem is scrolled into view; focus and caret never move.
8. Adding or duplicating a layer focuses the first field of the new row, content selected. Deleting
   focuses the neighbour. **Shift+Enter** in a layer field opens "Add a layer".
9. Undo covers Clear, Reset, Delete and replacing a network that was edited, one level. Undoing after new edits keeps those edits behind
   "Back to my edits". Undo of a deletion does not calculate.

## Visual direction — "Excalidraw-like, dev-tool dense"

- Off-white paper background (`#fdfcf8`) in light; deep slate (`#121212`-ish) in dark.
- Hand-drawn accent: headings/logo in a handwritten font (Excalifont / Virgil style, self-hosted;
  fallback `"Comic Shanns", "Segoe Print", cursive`), body in Geist, **numbers in a monospace font
  with tabular-nums**.
- Thin 1.5px strokes, slightly irregular radius (`border-radius: 6px 8px 7px 9px`), subtle offset
  shadow (`2px 2px 0 rgb(0 0 0 / .08)`), no gradients, no glow, no big decorative cards.
- **One colour code for every view** (`src/ui/palette.ts`, pure): colour = role, never the model family.
  conv `#a5d8ff`, linear `#ffec99`, pooling `#b2f2bb`, activation `#ffc9c9`, norm `#99e9f2`, loss `#f783ac`, fixed
  operation `#e3d5bd`, carried state `#d8f5a2`, input/output `#e9ecef`. Two roles come first: **open**
  `#d0bfff` (the box holds a diagram, also marked ↗) and **key** `#ffa94d` (the block that makes the
  loaded model special, from `src/presets/key-ideas.ts`). Never write a layer colour anywhere else.
- Dense: 28–32px rows, 13px base text, minimal padding. No gratuitous animation.
- Layer cards are tinted with their role colour (`--tint`); the table shows the type as a pastel chip (`--chip`).
- Input dimension letters follow the rank and the first layer: (N, L) for an Embedding, (N, L, F) for
  recurrent/transformer inputs, (N, C, …) otherwise (`inputLabels()` in `src/ui/draft.ts`).

## Helping a first-time student

- **First visit:** `Intro.tsx` shows a one-line hint until dismissed (`nn-dims:intro`), and only without a saved network.
- **Home** (`src/ui/gallery/Home.tsx`): every visit starts here. **Create your own model** asks only what
  the network reads, then opens an empty editor. **Continue** reopens the autosaved network. Below, every
  preset is a card in four families, with a layer silhouette, the parameter count and a demo badge. Hover
  or focus a card for its full description and objective.
- **Loss** (`loss` in `src/presets/key-ideas.ts`): not a layer, so never drawn as a solid box. After the
  output, a pink link compares it with a dashed ghost: the target, or the other network for a GAN. A click
  opens the key idea; hovering, or keeping it open, shows the error going back over the network. Networks
  made by hand have none.
- **Key idea** (`KeyIdeaBar.tsx`): one line above the results says why the loaded preset matters. It
  opens on the loss (or the mechanism), explained term by term. Closed by default.
- **Colour key** (`ColorKey.tsx`): the palette button beside the tabs lists the colour code.
- **Results tab:** the 3D view comes first and is the default; the last tab chosen is remembered
  (`nn-dims:tab`). Playwright specs start as a returning visitor on the Table tab (`playwright.config.ts`
  `storageState`); `tests/e2e/first-visit.spec.ts` covers a newcomer.
- **Figures:** **Memory** opens the inference estimate in MB and MiB with a dtype picker. Switch to
  Training to select an optimizer and precision, including mixed FP16 and BF16. Each term shows its
  byte formula inside the panel.
  **More columns** reveals weights, biases, cumulative parameters and per-output activation counts.
  At widths of 1024 px and above the results panel scrolls vertically, with long shapes and numbers
  wrapping inside their columns.
- **Add a layer** (`layerSearch.ts`, pure): matches are ordered by the rank of the current tensor (an image
  gets Conv2d before Conv1d), an exact name always wins, Keras and lecture names work (`dense`, `fc`). ↑ ↓ choose, Enter adds.
- **Help** (`glossary.ts`): one sentence per hyperparameter, on hovering its label. A unit test fails if one is missing.
- **Explanation** (`explain.ts`): shape and parameter math, symbols and the effect of the last change.
  Framework comparison, parameter tensors and model-specific sections open on request.
- **Warnings** (`warnings.ts`): advisory notes open from the expanded row. A Linear layer on a sequence is
  routine. A Linear layer on a feature map gets a note.
- **Import:** the PyTorch dialog asks for the input shape. Straight-line `forward()` calls determine
  layer order. If the chain is unsupported, the preview reports the offending lines and gives the
  constructor-order fallback in its notes. The skipped-line count next to the layers opens the list and can be dismissed.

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
role, sketchy edges (rough outlines on paper), labels with the shape. Orbit controls,
click selects the layer (syncs the table). Labels use free space around the network with a dashed leader line. In a crowded view, labels that cannot fit are deferred and can be found through the layer panel or by selecting the block (`viz3d/labels.ts`, pure and unit-tested). Imported with `React.lazy` so Three.js is only
loaded when the tab opens. Without WebGL, the tab directs students to the table.

## Inside view (`src/ui/inside/`)

A large dialog that shows what happens inside a composite layer (`LayerResult.internals`: RNN, LSTM,
GRU, attention, FFN, Transformer encoder/decoder, full Transformer, Embedding). It reads the last committed
`RunResult`: opening it never computes.

- **Open:** the dashed "Inside ↗" chip in the table row, "Look inside this layer" in the expanded
  explanation, or in the 3D view the "Open inside view" button for the selected block (or double-click
  the block). **Esc** or ✕ closes it. Focus starts on the dialog, not on a node.
- **3D | 2D** switch in the header. 3D always opens first; without WebGL the dialog falls back to 2D.
  Panel, breadcrumb, selection, "One cell | Unrolled" and drill-down are shared by both.
- **3D view** (`Inside3D.tsx`, lazy-loaded; positions in `layout3d.ts`, pure, unit-tested). Same pastel
  sketchy blocks as the network view. Axes always mean the same: X = data flow or time, Y = parallel
  branches or stacked layers, Z = copies of one tensor (heads, directions, repeated layers).
  - *Sizes:* log scale of the network view, batch excluded. Parts of a concatenation are additive: a head
    is E / h wide, a G·H column is G bars of H.
  - *Attention:* Q, K, V slabs (L high, E wide, dashed rules where the heads are cut), h strips of d_k in depth, h score slabs
    L × S with a cell grid (the causal mask is shaded), then one L × E slab again. At most 32 slices are
    drawn; the label keeps the real number. The grid has at most 8 × 8 cells and shows no real values.
  - *LSTM / GRU:* the G·H column is cut into lettered slices in weight order; each feeds its gate.
  - *Encoder / decoder:* sub-blocks are glass boxes with a miniature of their content; repeated layers or
    directions are faint outlines behind (two at most). nn.Transformer draws the source stream above the
    target stream, joined by the memory → cross-attention arrow. Long chains wrap into two rows.
  - *Unrolled:* time × layers × directions grid, forward cells in front, backward cells behind, dashed
    h/c arrows between steps, and D·H outputs made of both halves.
  - *Generative layers* (`layout3d-generative.ts`): the U-Net has one drillable block per stage, with
    one arc counting all skips consumed at each resolution. The up blocks show each skip's original
    source when opened. ControlNet shows the frozen encoder and decoder as collapsed grey blocks.
    **Show conditioning** reveals timestep and text-token wiring in both modes. ControlNet's condition
    image stays visible because it is the trainable branch's input.
    Glass boxes show feature maps (purple = attention).
    Noise is speckled. The VAE has two level heads. Patches keep their colour as tokens; coloured
    codebook vectors are those chosen in the index map; modulated kernels are one slab per image.
    Colours and patterns are illustrations, never real values. An unknown graph uses the general layout.
  - *Interaction:* drag to turn, scroll to zoom, right-drag to move, "Reset view". Hover, click and
    double-click work on blocks and on labels. Labels are focusable (Tab; Enter opens a block) and use the
    same test ids as the 2D boxes (`inside-node-…`). The view re-fits on resize until the camera is moved.
- **2D diagram** (`GraphDiagram.tsx`): hand-drawn SVG, boxes filled by role (`roleOfNode()` in `palette.ts`, mixed into
  the card colour with `--inside-fill`, so light and dark both work), label in the handwritten font
  with subscripts (`h_{t-1}`, `W_ih`; `text.ts`), output shape in monospace, `θ` = parameters owned.
  Attention-head tensors are drawn as stacked slices. Dashed grey = value from/to another time step,
  dashed orange = residual. Hover/click/focus a box → right panel: formula (KaTeX), note, owned
  tensors (with slices such as `in_proj_weight[0:256, :]`). `block` boxes ("open ↗") open their own
  diagram with double-click or Enter; a breadcrumb and "← Back" return.
- **2D layout** (`layout.ts`, pure, unit-tested): the U-Net matches encoder and decoder blocks by
  resolution. ControlNet gives the frozen and trainable branches their own lanes. The general
  layered DAG layout puts sources next to their first
  consumer; long chains wrap into bands cut where only one edge crosses; `bestLayout` keeps one left→right row
  while it fits at ≥ 75 %, else whichever of top→bottom or wrapped (2–3 bands) shows the graph largest
  (zoom 50–150 %, scroll beyond).
- **RNN family:** "One cell | Unrolled" toggle; stacked layers have a "Layer l" picker (`I_l` differs).
  2D unrolled (`UnrolledDiagram.tsx`): time steps as columns (1, 2, 3, …, L), layers × directions as rows,
  forward/backward rows staggered so vertical arrows never cross a cell, `⊕ concat (N, 2·H)` between
  bidirectional layers, and the output (every step, or `[→h_L ; ←h_1]`).
- **Diagram details:** legend, graph notes, repeat totals and attention facts. For attention, this includes
  `d_k = E / h`, the score matrix `(N, h, L, S)`, its element count and bytes in the selected precision.

## Worked demos (▶ Demo)
- **Data:** `src/presets/examples/<family>.example.ts`, each exporting `examples: WorkedExample[]` (types in `types.ts`), collected by `import.meta.glob`. One demo per preset id; steps reference layer ids in order. Steps build their visuals lazily and deterministically. Activations are **approximated** (hand-made filters, seeded noise, plausible attention), built with the pure helpers in `synth.ts`. Model to copy: `classification.example.ts`.
- **Stops** (`src/ui/demo/frames.ts`, pure): input → layers → output, then **Loss** and **Backprop** when the preset has a loss or the example a `training` note. Every step reads **before → operation → after**: `before` defaults to the visual of the previous stop, `op` to the layer type.
- **Visuals** (`VisualView.tsx`, `visuals/`): `image`, `maps`, `vector`, `vectors`, `probs`, `tokens`, `attention`; `overlay` (boxes, lattice, masks, edge sketches on a picture); `compare` (before → after, or real vs fake); `strip` (2 to 5 stages); `latent` (Gaussian cloud, or codebook); `flow` (residual, branches, skips, bidirectional, generation). They are data only: annotation colours are names (`Tone`), mapped by `MARKS` in `palette.ts`. `Thumb.tsx` draws each one small, for the "before".
- **Player** (`DemoPlayer.tsx`): a strip under the results with the phase, one dot per stop and two lines of text. ← → step, Esc closes. Keep step texts within about 230 characters, so that they fit.
- **3D view:** the picture is in a card docked in the top right corner (`DemoCard.tsx`), tied to its block by a dashed line. `frameAround()` in `useDemoOverlay.ts` frames the network in the space left, with a view offset, so no block is under the card. Its header folds it. On the **Table**, the same picture is in the player.
- **Backprop:** a pink wave goes from the loss to the input at constant speed; each block it reaches swells and springs back (`src/ui/demo/backprop.ts`, pure; `setPulses()` in `stage.ts`), clearly when it has weights to update, barely otherwise. Clicking Backprop again replays it. With `prefers-reduced-motion`, nothing moves: the blocks that learn are pink.
- **Tests:** `examples.test.ts` (ids, order, lengths; every visual is deterministic, finite, and its references exist), `frames.test.ts`, `backprop.test.ts`, `tests/e2e/example.spec.ts`.
