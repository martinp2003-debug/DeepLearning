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

/** Colour of an annotation. The UI maps it to a colour readable in both themes. */
export type Tone = 'violet' | 'orange' | 'blue' | 'green' | 'pink' | 'grey'

/** A position in a picture, in fractions (0..1) of its width and height. */
export interface Box {
  x: number
  y: number
  w: number
  h: number
  label?: string
  /** Confidence, 0..1. Shown as a percentage after the label. */
  score?: number
  tone?: Tone
  /** A candidate or a reference box, not a final answer. */
  dashed?: boolean
}

/** Pixels marked on a picture. Any resolution: the mask is stretched over the whole picture. */
export interface Region {
  /** 0..1 per pixel. */
  mask: Grid
  /**
   * `fill` = translucent colour and outline where the mask is above 0.5; `contour` = outline only;
   * `ink` = the mask value is the opacity (edge sketches, saliency).
   */
  style?: 'fill' | 'contour' | 'ink'
  tone?: Tone
  label?: string
}

/** A lattice over a picture: YOLO cells, ViT / DiT patches, one position of a feature map. */
export interface Lattice {
  cols: number
  rows: number
  /** Cells to outline, [column, row] from the top left. */
  active?: [number, number][]
  /** One value per cell (`w` = cols, `h` = rows), 0..1: the cell is tinted in proportion. */
  heat?: Grid
}

/** A point of a 2-D plane. */
export type Point2 = [number, number]

/** A captioned picture of a comparison or a progression. */
export interface Panel {
  label: string
  visual: BasicVisual
}

/** Visuals that stand on their own, and can be a panel of `compare` and `strip`. */
export type BasicVisual =
  /**
   * An RGB (3 grids, 0..1) or single-channel (1 grid, any range) picture. One channel is drawn in greys
   * (`gray`, default: digits, masks, microscopy) or with the heat ramp of the feature maps (`heat`).
   */
  | { kind: 'image'; channels: Grid[]; scale?: 'gray' | 'heat'; caption?: string }
  /** Several feature maps; `total` is the real channel count when only some are shown. */
  | { kind: 'maps'; maps: Grid[]; total: number; caption?: string }
  /** A long vector (flattened features, embeddings, latent z…) shown as a heat strip. */
  | { kind: 'vector'; values: Float32Array; caption?: string }
  /** Several vectors side by side (one per token / time step / head). */
  | { kind: 'vectors'; rows: { label: string; values: Float32Array }[]; caption?: string }
  /** Class scores or next-token probabilities. `target`: label of the right answer, marked in pink. */
  | { kind: 'probs'; items: { label: string; p: number }[]; target?: string; caption?: string }
  /** Tokens as chips, optionally highlighted (0..1). */
  | { kind: 'tokens'; tokens: string[]; weights?: number[]; caption?: string }
  /** An attention matrix: rows attend to columns. */
  | { kind: 'attention'; rows: string[]; cols: string[]; weights: Grid; caption?: string }
  /** A picture with things drawn over it: regions, then the lattice, then boxes. */
  | { kind: 'overlay'; base: Grid[]; scale?: 'gray' | 'heat'; regions?: Region[]; lattice?: Lattice; boxes?: Box[]; caption?: string }
  | LatentVisual

/** A 2-D slice of a latent space. Coordinates are free: the view frames what it is given. */
export type LatentVisual =
  /** VAE: the input becomes a Gaussian cloud (μ, σ), and z is one draw from it. The unit Gaussian prior is drawn behind. */
  | { kind: 'latent'; space: 'gaussian'; mu: Point2; sigma: Point2; z: Point2; samples?: Point2[]; others?: { mu: Point2; sigma: Point2; label: string }[]; label?: string; caption?: string }
  /** VQ-VAE: each encoder vector `at` snaps to the codebook entry `code` (an index of `codes`). */
  | { kind: 'latent'; space: 'codebook'; codes: Point2[]; vectors: { at: Point2; code: number }[]; caption?: string }

/** A small diagram of how the data moves inside a block. */
export type FlowVisual =
  /** ResNet: x + F(x). `shortcut`: what the shortcut does when it is not the identity ("1×1 conv, stride 2"). `names`: what x, F(x) and the sum are, for another sum than a residual block. */
  | { kind: 'flow'; diagram: 'residual'; x: Grid; fx: Grid; sum: Grid; shortcut?: string; names?: [string, string, string]; caption?: string }
  /** Inception: the same input goes through parallel branches (2 to 5), whose channels are put side by side. */
  | { kind: 'flow'; diagram: 'branches'; input: Grid; branches: { label: string; map: Grid; channels: number }[]; caption?: string }
  /** U-Net: each encoder level (finest first) hands its map to the decoder level of the same size. */
  | { kind: 'flow'; diagram: 'skips'; levels: { label: string; down: Grid; up: Grid }[]; bottom: { label: string; map: Grid }; caption?: string }
  /**
   * Bidirectional RNN on a sentence. `forward[i]` and `backward[i]` (-1 = negative, 1 = positive): what each
   * direction believes once it has read token i. `link`: a token that changes the meaning of another one.
   */
  | { kind: 'flow'; diagram: 'bidirectional'; tokens: string[]; forward: number[]; backward: number[]; link?: { from: number; to: number; label: string }; verdict?: { label: string; p: number }; caption?: string }
  /**
   * Encoder–decoder: `predicted[i]` is the token the model writes after reading the source and
   * `shifted[0..i]` (the target shifted right, starting with "<s>"). `current`: the position being written.
   */
  | { kind: 'flow'; diagram: 'generation'; source: string[]; shifted: string[]; predicted: { token: string; p: number }[]; current?: number; caption?: string }

export type Visual =
  | BasicVisual
  | FlowVisual
  /**
   * Two states side by side. `becomes` (default) draws an arrow with `op` on it; `versus` compares two
   * things that do not follow from each other (real vs fake, prediction vs target).
   */
  | { kind: 'compare'; left: Panel; right: Panel; relation?: 'becomes' | 'versus'; op?: string; caption?: string }
  /** A progression in 2 to 5 stages, left to right (denoising, progressive sharpening…). */
  | { kind: 'strip'; frames: Panel[]; caption?: string }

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
  /** Named point in a composite diagram. Kept independent of the visible title. */
  anchor?: 'encoder' | 'shifted-target' | 'decoder' | 'memory'
  /** Context shown for teaching, outside the displayed network computation. */
  context?: 'side input' | 'downstream'
  /** Output shape of this sub-step (with batch), when it differs from the layer's output (only with `part`). */
  shape?: number[]
  /** 1–2 short sentences: what happened to *this* input here. The live output shape is shown next to it. */
  text: string
  /** The operation in a few characters, for the arrow between before and after: "7×7 conv", "2×2 max pool". Default: the layer type. */
  op?: string
  /** What comes in. Default: the visual of the previous stop, so most steps leave it out. */
  before?: () => Visual
  /** Approximated output of this layer for this input (built lazily, deterministic). */
  visual?: () => Visual
}

/** What training does with this example, once the forward pass is over. */
export interface TrainingNote {
  /** Loss stop: the prediction against the target, and how far apart they are. */
  text: string
  /** Name of the loss in a few characters: "cross-entropy". Default: the loss of the key idea. */
  op?: string
  /** Prediction against target: usually `compare` with `relation: 'versus'`, or `probs` with a `target`. */
  visual?: () => Visual
  /** Backprop stop: what the error, travelling back, changes in this network. */
  backprop: string
}

export interface WorkedExample {
  /** Preset id this example belongs to. */
  presetId: string
  /** Short title ("Is it a cat?"). */
  title: string
  input: ExampleInput
  /** Not every layer needs a step: skip trivial ones (activations, dropout) unless they teach something. */
  steps: ExampleStep[]
  /** Loss and Backprop stops. Default: generic texts, when the preset has a loss. */
  training?: TrainingNote
  /** What comes out, in everyday words, and how it is used. */
  output: string
  /** The result put to use, when the last step does not show it (a mask pasted on the photo). Default: the last visual. */
  outputVisual?: () => Visual
}
