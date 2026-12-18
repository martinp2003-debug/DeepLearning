/**
 * Worked demos: a concrete input (an image, a sentence, a noise vector…) played through a preset,
 * layer by layer, with an *approximated* picture of what each layer outputs. Pure data + pure TS
 * generators, no React/DOM. One file per model family: `<family>.example.ts`.
 *
 * Activations are illustrative, not computed with trained weights: they must be plausible
 * (right number of maps/tokens, sensible patterns) and deterministic (seeded), nothing more.
 */

/** A 2-D grid of numbers, row-major. Values are normalised for display (any range is fine). */
export interface Grid {
  w: number
  h: number
  data: Float32Array
}

export type Visual =
  /** An RGB (3 grids) or grayscale (1 grid) picture. */
  | { kind: 'image'; channels: Grid[]; caption?: string }
  /** Several feature maps; `total` is the real channel count when only some are shown. */
  | { kind: 'maps'; maps: Grid[]; total: number; caption?: string }
  /** A long vector (flattened features, embeddings, latent z…) shown as a heat strip. */
  | { kind: 'vector'; values: Float32Array; caption?: string }
  /** Several vectors side by side (one per token / time step / head). */
  | { kind: 'vectors'; rows: { label: string; values: Float32Array }[]; caption?: string }
  /** Class scores or next-token probabilities. */
  | { kind: 'probs'; items: { label: string; p: number }[]; caption?: string }
  /** Tokens as chips, optionally highlighted (0..1). */
  | { kind: 'tokens'; tokens: string[]; weights?: number[]; caption?: string }
  /** An attention matrix: rows attend to columns. */
  | { kind: 'attention'; rows: string[]; cols: string[]; weights: Grid; caption?: string }

export type ExampleInputKind = 'image' | 'text' | 'sequence' | 'noise' | 'latent' | 'tabular'

export interface ExampleInput {
  kind: ExampleInputKind
  /** One short sentence: what goes in, in everyday words. */
  description: string
  /** What the input looks like (built lazily). */
  visual?: () => Visual
}

export interface ExampleStep {
  /** Layer id in the preset architecture. */
  layerId: string
  /**
   * Optional sub-step inside one layer (e.g. "layer 0" / "layer 1" of a stacked LSTM, "encoder" / "decoder").
   * Several steps may share a layerId if their parts differ; the 3D packet moves through the block part by part.
   */
  part?: string
  /** Output shape of this sub-step (with batch), when it differs from the layer's output (only with `part`). */
  shape?: number[]
  /** 1–2 short sentences: what happened to *this* input here. The live output shape is shown next to it. */
  text: string
  /** Approximated output of this layer for this input (built lazily, deterministic). */
  visual?: () => Visual
}

export interface WorkedExample {
  /** Preset id this example belongs to. */
  presetId: string
  /** Short title ("Is it a cat?"). */
  title: string
  input: ExampleInput
  /** Not every layer needs a step: skip trivial ones (activations, dropout) unless they teach something. */
  steps: ExampleStep[]
  /** What comes out, in everyday words, and how it is used. */
  output: string
}
