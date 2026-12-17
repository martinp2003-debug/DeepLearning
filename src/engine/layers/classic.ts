/**
 * Classic layers: Linear, Flatten, Reshape, Dropout, activations, Softmax, BatchNorm, LayerNorm.
 *
 * PyTorch docs: torch.nn.Linear / Flatten / BatchNorm2d / LayerNorm …
 * Shapes always include the batch dimension at index 0.
 */
import { group, n, prodTex, product, rankMismatch, shapeStr, shapeTex } from '../tex'
import {
  DimensionError,
  type ComputeContext,
  type ComputeResult,
  type ExplainSection,
  type ExplainStep,
  type LayerDef,
  type ParamDef,
  type ParamGroup,
  type ParamValue,
  type Shape,
} from '../types'

const noParams: ExplainSection = {
  title: 'Parameters',
  steps: [{ label: 'Trainable parameters', formula: '\\text{none}', result: '0' }],
}

function identityDims(input: Shape, note?: ExplainStep): ExplainSection {
  const steps: ExplainStep[] = []
  if (note) steps.push(note)
  steps.push({ label: 'Output', formula: 'S_{out} = S_{in}', result: shapeTex(input) })
  return { title: 'Dimensions', steps }
}

/* ---------------------------------- Linear ---------------------------------- */

const linear: LayerDef = {
  type: 'Linear',
  label: 'Linear',
  category: 'classic',
  description: 'Fully connected layer, applied on the last dimension: (N, …, F) → (N, …, out).',
  params: [
    { key: 'out_features', label: 'out_features', kind: 'int', default: 128, min: 1 },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    if (input.length < 2) {
      throw new DimensionError(`Linear expects at least (N, F), but receives ${shapeStr(input)}. Add a features dimension to the input tensor.`)
    }
    const F = input[input.length - 1]
    const out = p.out_features as number
    const bias = p.bias as boolean
    const output = [...input.slice(0, -1), out]
    const params = [group('weight', 'weight', [out, F])]
    if (bias) params.push(group('bias', 'bias', [out]))
    const w = out * F
    const warnings: string[] = []
    if (input.length > 2) {
      warnings.push(
        `Linear only transforms the last dimension (${n(F)} → ${n(out)}) and repeats over the others. For a classifier after convolutions, add a Flatten layer before it.`,
      )
    }
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          {
            label: 'Output',
            formula: '(N, \\dots, F) \\to (N, \\dots, \\text{out})',
            substitution: `${shapeTex(input)} \\to ${shapeTex(output)}`,
            result: shapeTex(output),
          },
        ],
      },
      {
        title: 'Parameters',
        steps: [
          { label: 'Weights', formula: '\\text{out} \\times F', substitution: `${n(out)} \\times ${n(F)}`, result: n(w) },
          bias
            ? { label: 'Bias', formula: '\\text{out}', result: n(out) }
            : { label: 'Bias', formula: '\\text{bias=False}', result: '0' },
          {
            label: 'Total',
            formula: '\\text{weights} + \\text{bias}',
            substitution: `${n(w)} + ${bias ? n(out) : 0}`,
            result: n(w + (bias ? out : 0)),
          },
        ],
      },
    ]
    return { output, params, explain, warnings }
  },
}

/* ---------------------------------- Flatten --------------------------------- */

function normDim(d: number, rank: number): number {
  return d < 0 ? d + rank : d
}

const flatten: LayerDef = {
  type: 'Flatten',
  label: 'Flatten',
  category: 'classic',
  description: 'Flattens dimensions from start_dim to end_dim: (N, C, H, W) → (N, C·H·W).',
  params: [
    { key: 'start_dim', label: 'start_dim', kind: 'int', default: 1 },
    { key: 'end_dim', label: 'end_dim', kind: 'int', default: -1 },
  ],
  compute(input, p): ComputeResult {
    const r = input.length
    const sd = p.start_dim as number
    const ed = p.end_dim as number
    if (sd < -r || sd >= r) throw new DimensionError(`start_dim (${sd}) out of range for a rank-${r} tensor: expected in [${-r}, ${r - 1}]`)
    if (ed < -r || ed >= r) throw new DimensionError(`end_dim (${ed}) out of range for a rank-${r} tensor: expected in [${-r}, ${r - 1}]`)
    const s = normDim(sd, r)
    const e = normDim(ed, r)
    if (s > e) throw new DimensionError(`start_dim (${s}) must be ≤ end_dim (${e})`)
    const merged = input.slice(s, e + 1)
    const output = [...input.slice(0, s), product(merged), ...input.slice(e + 1)]
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          {
            label: 'Flattened product',
            formula: `\\prod_{i=${s}}^{${e}} S_i`,
            substitution: prodTex(merged),
            result: n(product(merged)),
          },
          { label: 'Output', formula: 'S_{out}', substitution: `${shapeTex(input)} \\to ${shapeTex(output)}`, result: shapeTex(output) },
        ],
      },
      noParams,
    ]
    const warnings = s === 0 && e > 0 ? ['start_dim = 0 also merges the batch dimension.'] : []
    return { output, params: [], explain, warnings }
  },
}

/* ---------------------------------- Reshape --------------------------------- */

const reshape: LayerDef = {
  type: 'Reshape',
  label: 'Reshape',
  category: 'classic',
  description: 'Reshapes (batch excluded). A single −1 is allowed, inferred from the element count.',
  params: [{ key: 'shape', label: 'shape', kind: 'ints', default: -1, min: -1, help: 'Target shape without batch, e.g. 64,7,7 or -1' }],
  compute(input, p): ComputeResult {
    if (input.length < 1) throw new DimensionError('Reshape expects at least the batch dimension')
    const raw = Array.isArray(p.shape) ? (p.shape as number[]) : [p.shape as number]
    const bad = raw.find((v) => v === 0 || v < -1)
    if (bad !== undefined) throw new DimensionError(`shape contains ${bad}: only integers ≥ 1 and a single −1 are allowed`)
    const nInfer = raw.filter((v) => v === -1).length
    if (nInfer > 1) throw new DimensionError('shape contains several −1: only one is allowed')
    const [N, ...rest] = input
    const total = product(rest)
    const known = product(raw.filter((v) => v !== -1))
    let target = raw
    if (nInfer === 1) {
      if (total % known !== 0) {
        throw new DimensionError(`Cannot infer −1: ${n(total)} elements are not divisible by ${n(known)}`)
      }
      target = raw.map((v) => (v === -1 ? total / known : v))
    } else if (known !== total) {
      throw new DimensionError(`Element count mismatch: input ${n(total)} (${rest.join('×') || '1'}) ≠ target ${n(known)} (${raw.join('×')})`)
    }
    const output = [N, ...target]
    const steps: ExplainStep[] = [
      { label: 'Elements per sample', formula: '\\prod_{i \\ge 1} S_i', substitution: prodTex(rest), result: n(total) },
    ]
    if (nInfer === 1) {
      steps.push({
        label: 'Inferred dimension (−1)',
        formula: '\\frac{\\text{elements}}{\\prod \\text{other dims}}',
        substitution: `\\frac{${n(total)}}{${n(known)}}`,
        result: n(total / known),
      })
    } else {
      steps.push({ label: 'Check', formula: '\\prod \\text{target} = \\prod \\text{input}', substitution: `${prodTex(raw)} = ${n(total)}`, result: n(total) })
    }
    steps.push({ label: 'Output', formula: '(N, \\text{shape})', result: shapeTex(output) })
    return { output, params: [], explain: [{ title: 'Dimensions', steps }, noParams] }
  },
}

/* ------------------------- Dropout / activations / Softmax ------------------- */

function identityLayer(
  type: string,
  description: string,
  params: ParamDef[],
  fn: string,
  check?: (input: Shape, p: Record<string, ParamValue>) => string[] | void,
): LayerDef {
  return {
    type,
    label: type,
    category: 'classic',
    description,
    params,
    compute(input, p): ComputeResult {
      const warnings = check?.(input, p) ?? []
      return {
        output: [...input],
        params: [],
        explain: [identityDims(input, { label: 'Function', formula: fn }), noParams],
        warnings: warnings || undefined,
      }
    },
  }
}

const dropout = identityLayer(
  'Dropout',
  'Zeroes each activation with probability p (training). Shape unchanged.',
  [{ key: 'p', label: 'p', kind: 'float', default: 0.5, min: 0, max: 1 }],
  'y = \\frac{m \\odot x}{1 - p}, \\quad m_i \\sim \\mathrm{Bernoulli}(1 - p)',
  (_i, p) => {
    const v = p.p as number
    if (v >= 1) throw new DimensionError(`p (${v}) must be in [0, 1)`)
  },
)

const relu = identityLayer('ReLU', 'max(0, x). Shape unchanged.', [], '\\mathrm{ReLU}(x) = \\max(0, x)')
const sigmoid = identityLayer('Sigmoid', 'Sigmoid. Shape unchanged.', [], '\\sigma(x) = \\frac{1}{1 + e^{-x}}')
const tanh = identityLayer('Tanh', 'Hyperbolic tangent. Shape unchanged.', [], '\\tanh(x) = \\frac{e^{x} - e^{-x}}{e^{x} + e^{-x}}')
const gelu = identityLayer('GELU', 'Gaussian Error Linear Unit. Shape unchanged.', [], '\\mathrm{GELU}(x) = x\\,\\Phi(x)')
const leaky = identityLayer(
  'LeakyReLU',
  'ReLU with a negative slope. Shape unchanged.',
  [{ key: 'negative_slope', label: 'negative_slope', kind: 'float', default: 0.01, min: 0 }],
  '\\mathrm{LeakyReLU}(x) = \\max(0, x) + \\alpha \\min(0, x)',
)
const softmax = identityLayer(
  'Softmax',
  'Normalizes along dimension dim (sums to 1). Shape unchanged.',
  [{ key: 'dim', label: 'dim', kind: 'int', default: -1, help: 'Dimension (batch included), negative allowed' }],
  '\\mathrm{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}',
  (input, p) => {
    const d = p.dim as number
    const r = input.length
    if (d < -r || d >= r) throw new DimensionError(`dim (${d}) out of range for a rank-${r} tensor: expected in [${-r}, ${r - 1}]`)
    if (normDim(d, r) === 0) return ['Softmax over the batch dimension: probably unintended.']
  },
)

/* --------------------------------- BatchNorm -------------------------------- */

/**
 * BatchNorm: gamma/beta are trainable (if affine); running_mean/var are buffers (not trained).
 * PyTorch `parameters()` -> 2C ; buffers -> 2C (plus a scalar num_batches_tracked, ignored).
 * Keras BatchNormalization reports 4C params, of which 2C non-trainable.
 */
function makeBatchNorm(dims: 1 | 2 | 3): LayerDef {
  const type = `BatchNorm${dims}d`
  const ranks = dims === 1 ? [2, 3] : [dims + 2]
  const expected = dims === 1 ? '(N, C) or (N, C, L)' : `(N, C, ${dims === 2 ? 'H, W' : 'D, H, W'})`
  return {
    type,
    label: `BatchNorm${dims}D`,
    category: 'classic',
    description: `Batch normalization over the channel axis. Input ${expected}.`,
    params: [
      { key: 'eps', label: 'eps', kind: 'float', default: 1e-5, min: 0 },
      { key: 'momentum', label: 'momentum', kind: 'float', default: 0.1, min: 0, max: 1 },
      { key: 'affine', label: 'affine', kind: 'bool', default: true },
      { key: 'track_running_stats', label: 'track_running_stats', kind: 'bool', default: true },
    ],
    compute(input, p, ctx: ComputeContext): ComputeResult {
      if (!ranks.includes(input.length)) {
        throw new DimensionError(rankMismatch(type, ranks.join(' or '), expected, input) + (dims === 1 || input.length < 3 || input.length > 5 ? '' : ` Use BatchNorm${input.length - 2}d for this shape.`))
      }
      const C = input[1]
      const affine = p.affine as boolean
      const track = p.track_running_stats as boolean
      const params: ParamGroup[] = []
      if (affine) {
        params.push(group('weight', 'weight', [C])) // gamma
        params.push(group('bias', 'bias', [C])) // beta
      }
      if (track) {
        params.push(group('running_mean', 'buffer', [C], false))
        params.push(group('running_var', 'buffer', [C], false))
      }
      const nTrain = affine ? 2 * C : 0
      const nBuf = track ? 2 * C : 0
      const keras = ctx.framework === 'keras'
      const steps: ExplainStep[] = [
        { label: 'γ (scale)', formula: 'C', substitution: affine ? n(C) : '\\text{affine=False}', result: affine ? n(C) : '0' },
        { label: 'β (shift)', formula: 'C', substitution: affine ? n(C) : '\\text{affine=False}', result: affine ? n(C) : '0' },
        {
          label: 'Running mean and variance',
          formula: '2C \\ \\text{(non-trainable)}',
          substitution: track ? `2 \\times ${n(C)}` : '\\text{track\\_running\\_stats=False}',
          result: n(nBuf),
        },
      ]
      if (keras) {
        steps.push({
          label: 'Total Keras',
          formula: '4C = 2C \\ (\\text{trainable}) + 2C \\ (\\text{non-trainable})',
          substitution: `${n(nTrain)} + ${n(nBuf)}`,
          result: n(nTrain + nBuf),
        })
      } else {
        steps.push({
          label: 'Total PyTorch',
          formula: '\\text{parameters()} = 2C \\;;\\; \\text{buffers} = 2C',
          substitution: `${n(nTrain)} \\text{ trainable} \\;;\\; ${n(nBuf)} \\text{ buffers}`,
          result: n(nTrain),
        })
      }
      return {
        output: [...input],
        params,
        explain: [
          identityDims(input, {
            label: 'Normalization',
            formula: '\\hat{x} = \\frac{x - \\mu_B}{\\sqrt{\\sigma_B^2 + \\varepsilon}}, \\quad y = \\gamma\\,\\hat{x} + \\beta',
          }),
          { title: 'Parameters', steps },
        ],
      }
    },
  }
}

/* --------------------------------- LayerNorm -------------------------------- */

const layerNorm: LayerDef = {
  type: 'LayerNorm',
  label: 'LayerNorm',
  category: 'classic',
  description: 'Normalizes over the last normalized_dims dimensions.',
  params: [
    { key: 'normalized_dims', label: 'normalized_dims', kind: 'int', default: 1, min: 1, help: 'Number of trailing dimensions normalized' },
    { key: 'elementwise_affine', label: 'elementwise_affine', kind: 'bool', default: true },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    const nd = p.normalized_dims as number
    if (nd > input.length - 1) {
      throw new DimensionError(`normalized_dims (${nd}) must be ≤ ${input.length - 1} (rank ${input.length} without the batch dimension)`)
    }
    const shape = input.slice(input.length - nd)
    const affine = p.elementwise_affine as boolean
    const bias = affine && (p.bias as boolean)
    const params: ParamGroup[] = []
    if (affine) params.push(group('weight', 'weight', shape))
    if (bias) params.push(group('bias', 'bias', shape))
    const m = product(shape)
    const total = (affine ? m : 0) + (bias ? m : 0)
    return {
      output: [...input],
      params,
      explain: [
        identityDims(input, {
          label: 'Normalization',
          formula: 'y = \\frac{x - \\mathrm{E}[x]}{\\sqrt{\\mathrm{Var}[x] + \\varepsilon}}\\,\\gamma + \\beta',
        }),
        {
          title: 'Parameters',
          steps: [
            { label: 'Normalized shape', formula: '\\text{normalized\\_shape}', result: shapeTex(shape) },
            { label: 'γ', formula: '\\prod \\text{normalized\\_shape}', substitution: prodTex(shape), result: affine ? n(m) : '0' },
            { label: 'β', formula: '\\prod \\text{normalized\\_shape}', substitution: prodTex(shape), result: bias ? n(m) : '0' },
            { label: 'Total', formula: '\\gamma + \\beta', result: n(total) },
          ],
        },
      ],
    }
  },
}

export const classicLayers: LayerDef[] = [
  linear,
  flatten,
  reshape,
  dropout,
  relu,
  sigmoid,
  tanh,
  gelu,
  leaky,
  softmax,
  makeBatchNorm(1),
  makeBatchNorm(2),
  makeBatchNorm(3),
  layerNorm,
]
