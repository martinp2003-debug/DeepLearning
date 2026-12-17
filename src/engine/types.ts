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
}

export interface Architecture {
  version: 1
  name?: string
  framework: Framework
  /** Input shape, batch included. */
  input: Shape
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
