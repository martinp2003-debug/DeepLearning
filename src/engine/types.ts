/**
 * Core types of the calculation engine.
 *
 * The engine is pure TypeScript: no React, no DOM, no side effects.
 * Every shape includes the batch dimension at index 0.
 */

/** Tensor shape, batch included: e.g. [16, 3, 128, 128]. */
export type Shape = number[]

/** Bias-counting / formula convention. Tensor layout is always channels-first (PyTorch). */
export type Framework = 'pytorch' | 'keras'

export type DType = 'fp64' | 'fp32' | 'fp16' | 'bf16' | 'int8'

/** A committed (validated) hyperparameter value. */
export type ParamValue = number | number[] | boolean | string

export type ParamKind =
  /** Single integer. */
  | 'int'
  /** Single float (e.g. dropout p, eps). */
  | 'float'
  | 'bool'
  /** One value among `options`. */
  | 'enum'
  /** Integer or per-dimension integers: "3" or "3,5". Stored as number | number[]. */
  | 'ints'

export interface ParamDef {
  key: string
  label: string
  kind: ParamKind
  default: ParamValue
  /** Minimum accepted value for int/ints/float. */
  min?: number
  max?: number
  options?: string[]
  /** Short help shown as tooltip. */
  help?: string
  /** Only show this param when the predicate holds (e.g. hide `proj_size` for GRU). */
  visible?: (params: Record<string, ParamValue>, ctx: ComputeContext) => boolean
}

export type LayerCategory = 'conv' | 'classic' | 'recurrent' | 'transformer'

/** `buffer` = non-trainable state (BatchNorm running stats). Keras counts these as non-trainable params. */
export type ParamGroupKind = 'weight' | 'bias' | 'buffer'

/** One named tensor of learnable (or buffer) parameters, e.g. `weight_ih_l0`. */
export interface ParamGroup {
  name: string
  kind: ParamGroupKind
  shape: number[]
  count: number
  trainable: boolean
}

/**
 * One line of a mathematical explanation. All strings are KaTeX (LaTeX) source.
 * Render as: formula = substitution = result.
 */
export interface ExplainStep {
  label: string
  /** General formula, symbolic. */
  formula?: string
  /** Numerical application with the user's values. */
  substitution?: string
  /** Final value. */
  result?: string
}

export interface ExplainSection {
  title: string
  steps: ExplainStep[]
}

export interface ComputeContext {
  framework: Framework
}

export interface ComputeResult {
  output: Shape
  params: ParamGroup[]
  explain: ExplainSection[]
  warnings?: string[]
  /** What happens inside a composite layer (RNN cell, attention…). See `internals.ts`. */
  internals?: Internals
}

/* ---------- Internals: the "inside view" of a composite layer ---------- */

/** What a node of an internals graph does. Drives its colour in the UI. */
export type InternalKind =
  | 'input'
  | 'linear'
  | 'lookup'
  | 'gate'
  | 'activation'
  | 'elementwise'
  | 'matmul'
  | 'softmax'
  | 'split'
  | 'concat'
  | 'norm'
  | 'residual'
  | 'state'
  | 'output'
  /** A sub-block with its own graph in `detail` (e.g. self-attention inside an encoder layer). */
  | 'block'

/**
 * A parameter tensor (or a slice of one) owned by a node. `name` is the name of a `ParamGroup`
 * of the layer (first copy when the graph repeats); `slice` marks a part of that tensor, e.g. the
 * Q rows of `in_proj_weight`. Counts of all slices of one tensor add up to the ParamGroup count.
 */
export interface InternalParam {
  name: string
  slice?: string
  shape: number[]
  count: number
}

export interface InternalNode {
  id: string
  /** Short plain-text label, e.g. "forget gate f". */
  label: string
  kind: InternalKind
  /** Output shape(s) of this step, batch included. */
  shapes: Shape[]
  /** One-line KaTeX formula. */
  formula?: string
  /** One plain-English sentence for students. */
  note?: string
  params: InternalParam[]
  /** > 1: the tensor is split into this many attention heads (drawn as stacked slices). */
  heads?: number
  /** Number of independent groups in a grouped convolution. */
  channelGroups?: number
  /** Spatial annotation for vision feature maps and prediction grids. */
  spatial?: { kind: 'anchors' | 'crop' } | { kind: 'grid'; size: number }
  /** The last dimension is these equal parts of size H side by side, in weight order (RNN gates: i, f, g, o; adaLN: γ₁, β₁, α₁…). */
  gates?: string[]
  /** For `block` nodes: the graph inside. Its params count towards this node. */
  detail?: InternalGraph
}

export interface InternalEdge {
  from: string
  to: string
  /** `residual` = skip connection; `state` = value carried to/from another time step. */
  kind?: 'data' | 'residual' | 'state'
  label?: string
  /** Number of tensors carried by a bundled spatial skip edge. */
  skipCount?: number
}

/** A numerical fact worth calling out next to a diagram, e.g. d_k = E / h = 32. */
export interface InternalFact {
  label: string
  tex: string
  /** One plain sentence that explains the formula, shown under it. */
  note?: string
}

/** Size of the attention score matrix of one attention block (bytes depend on the dtype: UI concern). */
export interface AttentionInfo {
  heads: number
  dk: number
  embed: number
  /** Query length L and key/value length S. */
  queryLength: number
  keyLength: number
  /** (N, h, L, S) */
  scoreShape: Shape
  scoreElements: number
  masked: boolean
  cross: boolean
}

export interface InternalGraph {
  id: string
  title: string
  subtitle?: string
  nodes: InternalNode[]
  edges: InternalEdge[]
  /** Identical copies with their own weights (directions, stacked layers). Param totals are × repeat. */
  repeat: number
  repeatLabel?: string
  facts?: InternalFact[]
  attention?: AttentionInfo
}

export type RecurrentCell = 'RNN' | 'LSTM' | 'GRU'

/** One direction of one layer of an unrolled RNN. */
export interface UnrolledDirection {
  dir: 'forward' | 'backward'
  params: InternalParam[]
  total: number
}

export interface UnrolledLayer {
  index: number
  /** I_l: F for layer 0, D·H_out above. */
  inputSize: number
  directions: UnrolledDirection[]
}

/** Metadata for the "unrolled" view of an RNN / LSTM / GRU: layers × directions × time steps. */
export interface UnrolledRecurrent {
  cell: RecurrentCell
  batch: number
  seqLen: number
  inputSize: number
  hidden: number
  /** proj_size if > 0, else hidden. */
  hiddenOut: number
  directions: 1 | 2
  numLayers: number
  /** LSTM only: a cell state c flows along time next to h. */
  cellState: boolean
  returnSequences: boolean
  output: Shape
  layers: UnrolledLayer[]
  /** KaTeX: how the output is formed (D·H concatenation, last step…). */
  outputFormula: string
  outputNote: string
}

export interface Internals {
  /** Main diagrams. Several = alternatives the UI lets the user pick (e.g. one per stacked RNN layer). */
  graphs: InternalGraph[]
  unrolled?: UnrolledRecurrent
}

/** Thrown by a layer when its input is incompatible with its hyperparameters. */
export class DimensionError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'DimensionError'
  }
}

export interface LayerDef {
  /** Stable identifier used in JSON, e.g. "Conv2d". Never rename. */
  type: string
  label: string
  category: LayerCategory
  description: string
  params: ParamDef[]
  /** Pure function. Throws DimensionError on incompatible input. */
  compute(input: Shape, params: Record<string, ParamValue>, ctx: ComputeContext): ComputeResult
}

/* ---------- Architecture (serializable) ---------- */

export interface LayerInstance {
  id: string
  type: string
  params: Record<string, ParamValue>
  /** Input sizes declared by the source model, with negative axes relative to the end. */
  inputConstraints?: InputConstraint[]
}

export interface InputConstraint {
  argument: string
  axis: number
  sizes: number[]
}

export interface Architecture {
  version: 1
  name?: string
  framework: Framework
  /** Input shape, batch included. */
  input: Shape
  /** Accuracy notes retained with imported models. */
  importNotes?: string[]
  layers: LayerInstance[]
}

/* ---------- Run result ---------- */

export interface LayerResult {
  id: string
  type: string
  index: number
  input: Shape | null
  output: Shape | null
  params: ParamGroup[]
  weights: number
  biases: number
  /** weights + biases (trainable + buffers are excluded, see `nonTrainable`). */
  trainable: number
  nonTrainable: number
  /** Cumulative trainable params up to and including this layer. */
  cumulative: number
  /** Number of elements of the output activation tensor (batch included). */
  activationElements: number
  explain: ExplainSection[]
  warnings: string[]
  error: string | null
  internals?: Internals
}

export interface RunResult {
  ok: boolean
  framework: Framework
  input: Shape
  output: Shape | null
  layers: LayerResult[]
  totalTrainable: number
  totalNonTrainable: number
  totalWeights: number
  totalBiases: number
  /** Sum of output activation elements of all layers (input excluded). */
  totalActivationElements: number
  inputElements: number
  errors: { index: number; id: string; message: string }[]
}
