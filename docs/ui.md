# UI contract

## Layout

```
┌─ Topbar: app name · Presets · File (import/export) ··· PyTorch|Keras · shortcuts · theme · [Calculate ⌘↵] ─┐
├─ Summary strip: final shape · total params · model memory (MB + MiB) · activations · #layers · Precision ▾ · ● dirty ─┤
├──────── Left panel (≈ 420px, scroll) ────────┬──────────── Right panel ─────────────────────────┤
│ Input tensor: N, C, H, W… (add/remove dims)  │ Tabs: [Table] [3D view]                          │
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
3. Last computed results stay visible until the next Calculate. An "Uncalculated changes"
   indicator shows when draft ≠ committed.
4. Keyboard: Tab order follows visual order; Enter in a field does nothing destructive.
   `?` (outside a text field) opens the keyboard-shortcuts popover (`src/ui/Shortcuts.tsx`).
5. Draft autosaved to `localStorage` (debounced, key `nn-dims:v1`).
6. Light and dark mode (class `dark` on `<html>`, persisted).
7. Fields with parse errors get a red outline after Calculate; the error lists them.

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
