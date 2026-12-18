/**
 * Classic layers: Linear, Flatten, Reshape, Dropout, activations, Softmax, BatchNorm, LayerNorm.
 *
 * PyTorch docs: torch.nn.Linear / Flatten / BatchNorm2d / LayerNorm …
 * Shapes always include the batch dimension at index 0.
 */
import { expand, group, n, prodTex, product, rankMismatch, shapeStr, shapeTex } from '../tex'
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
  description: 'Fully connected layer: every output is a weighted sum of all the input features. It acts on the last dimension only, (N, …, F) → (N, …, out_features).',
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
            substitution: `${shapeTex(input)} \\to`,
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
  description: 'Lines up all the values of each sample in one vector, so that a Linear layer can read a feature map: (N, C, H, W) → (N, C·H·W). Nothing is computed or lost.',
  params: [
    { key: 'start_dim', label: 'start_dim', kind: 'int', default: 1 },
    { key: 'end_dim', label: 'end_dim', kind: 'int', default: -1 },
  ],
  compute(input, p): ComputeResult {
    const r = input.length
    const sd = p.start_dim as number
    const ed = p.end_dim as number
    if (sd < -r || sd >= r) throw new DimensionError(`start_dim = ${sd} does not exist: this tensor has ${r} dimensions, so use a value from ${-r} to ${r - 1}. The usual choice is 1, which keeps the batch apart.`)
    if (ed < -r || ed >= r) throw new DimensionError(`end_dim = ${ed} does not exist: this tensor has ${r} dimensions, so use a value from ${-r} to ${r - 1}. The usual choice is −1, the last dimension.`)
    const s = normDim(sd, r)
    const e = normDim(ed, r)
    if (s > e) throw new DimensionError(`start_dim (${s}) comes after end_dim (${e}), so there is nothing to flatten. Choose a start_dim that is not larger than end_dim.`)
    const merged = input.slice(s, e + 1)
    const output = [...input.slice(0, s), product(merged), ...input.slice(e + 1)]
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          {
            label: 'Size of the merged dimension: the product of the sizes it replaces',
            formula: `\\prod_{i=${s}}^{${e}} S_i`,
            substitution: prodTex(merged),
            result: n(product(merged)),
          },
          { label: 'Output', formula: 'S_{out}', substitution: `${shapeTex(input)} \\to`, result: shapeTex(output) },
        ],
      },
      noParams,
    ]
    const warnings = s === 0 && e > 0 ? ['start_dim = 0 also merges the batch dimension, so the samples are mixed into one vector. Use start_dim = 1 to keep them apart.'] : []
    return { output, params: [], explain, warnings }
  },
}

/* ---------------------------------- Reshape --------------------------------- */

const reshape: LayerDef = {
  type: 'Reshape',
  label: 'Reshape',
  category: 'classic',
  description: 'Rearranges the values of each sample into another shape, without changing them. Write −1 for one dimension to have it computed for you. The batch dimension is kept.',
  params: [{ key: 'shape', label: 'shape', kind: 'ints', default: -1, min: -1, help: 'Target shape without batch, e.g. 64,7,7 or -1' }],
  compute(input, p): ComputeResult {
    if (input.length < 1) throw new DimensionError('Reshape expects at least the batch dimension')
    const raw = Array.isArray(p.shape) ? (p.shape as number[]) : [p.shape as number]
    const bad = raw.find((v) => v === 0 || v < -1)
    if (bad !== undefined) throw new DimensionError(`shape contains ${bad}, which is not a valid size. Use whole numbers from 1 up, and at most one −1 for the dimension to compute.`)
    const nInfer = raw.filter((v) => v === -1).length
    if (nInfer > 1) throw new DimensionError('shape contains several −1, so their sizes cannot be worked out. Keep one −1 and give the other sizes.')
    const [N, ...rest] = input
    const total = product(rest)
    const known = product(raw.filter((v) => v !== -1))
    let target = raw
    if (nInfer === 1) {
      if (total % known !== 0) {
        throw new DimensionError(`The −1 cannot be computed: each sample has ${total} values, which is not a multiple of ${known}, the product of the other sizes. Change one of them.`)
      }
      target = raw.map((v) => (v === -1 ? total / known : v))
    } else if (known !== total) {
      throw new DimensionError(`A reshape cannot add or remove values: each sample has ${total} (${rest.join('×') || '1'}), but the target shape needs ${known} (${raw.join('×')}). Change shape, or use −1 for one dimension.`)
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
  'Randomly sets a fraction p of the values to 0 during training, so the network cannot rely on any single one. This reduces overfitting. It does nothing at inference.',
  [{ key: 'p', label: 'p', kind: 'float', default: 0.5, min: 0, max: 1 }],
  'y = \\frac{m \\odot x}{1 - p}, \\quad m_i \\sim \\mathrm{Bernoulli}(1 - p)',
  (_i, p) => {
    const v = p.p as number
    if (v >= 1) throw new DimensionError(`p = ${v} would remove every value. Choose a probability from 0 up to, but not including, 1; common values are 0.1 to 0.5.`)
  },
)

const relu = identityLayer('ReLU', 'Keeps positive values and replaces negative ones by 0. This simple non-linearity lets stacked layers learn more than a single linear one could.', [], '\\mathrm{ReLU}(x) = \\max(0, x)')
const relu6 = identityLayer('ReLU6', 'A ReLU that also cuts values above 6. The bounded range survives low-precision arithmetic, which is why mobile networks use it.', [], '\\mathrm{ReLU6}(x)=\\min(6,\\max(0,x))')
const sigmoid = identityLayer('Sigmoid', 'Squeezes each value between 0 and 1, so it can be read as a probability or used as a gate. Typical for the output of a yes/no classifier.', [], '\\sigma(x) = \\frac{1}{1 + e^{-x}}')
const tanh = identityLayer('Tanh', 'Squeezes each value between −1 and 1, centred on 0. Used in recurrent cells and at the output of image generators.', [], '\\tanh(x) = \\frac{e^{x} - e^{-x}}{e^{x} + e^{-x}}')
const gelu = identityLayer('GELU', 'A smooth version of ReLU used in most Transformers. It multiplies x by Φ(x), the probability that a standard Gaussian variable is below x, so small negative values are reduced rather than cut.', [], '\\mathrm{GELU}(x) = x\\,\\Phi(x)')
const silu = identityLayer('SiLU', 'A smooth version of ReLU, also called Swish: it multiplies x by its own sigmoid. Common in diffusion models and EfficientNet.', [], '\\mathrm{SiLU}(x) = x\\,\\sigma(x) = \\frac{x}{1 + e^{-x}}')
const identity = identityLayer('Identity', 'Returns its input unchanged. It is useful to switch a layer off without renumbering the others.', [], 'y = x')
const leaky = identityLayer(
  'LeakyReLU',
  'A ReLU that multiplies negative values by a small slope instead of cutting them to 0. Gradients keep flowing, which helps GAN discriminators.',
  [{ key: 'negative_slope', label: 'negative_slope', kind: 'float', default: 0.01, min: 0 }],
  '\\mathrm{LeakyReLU}(x) = \\max(0, x) + \\alpha \\min(0, x)',
)
const softmax = identityLayer(
  'Softmax',
  'Turns scores into probabilities: all values become positive and sum to 1 along the chosen dimension. The largest score gets the largest share.',
  [{ key: 'dim', label: 'dim', kind: 'int', default: -1, help: 'Dimension (batch included), negative allowed' }],
  '\\mathrm{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}',
  (input, p) => {
    const d = p.dim as number
    const r = input.length
    if (d < -r || d >= r) throw new DimensionError(`dim = ${d} does not exist: this tensor has ${r} dimensions, so use a value from ${-r} to ${r - 1}. For class scores, use −1.`)
    if (normDim(d, r) === 0) return ['dim = 0 is the batch dimension, so the probabilities would be shared between different samples. Use −1 to normalize the scores of each sample.']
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
    description: `Rescales each channel to mean 0 and variance 1, measured over the whole batch, then applies a learned scale and shift. It makes training faster and more stable. Input ${expected}.`,
    params: [
      { key: 'eps', label: 'eps', kind: 'float', default: 1e-5, min: 0 },
      { key: 'momentum', label: 'momentum', kind: 'float', default: 0.1, min: 0, max: 1 },
      { key: 'affine', label: 'affine', kind: 'bool', default: true },
      { key: 'bias', label: 'bias', kind: 'bool', default: true },
      { key: 'track_running_stats', label: 'track_running_stats', kind: 'bool', default: true },
    ],
    compute(input, p, ctx: ComputeContext): ComputeResult {
      if (!ranks.includes(input.length)) {
        throw new DimensionError(rankMismatch(type, ranks.join(' or '), expected, input) + (dims === 1 || input.length < 3 || input.length > 5 ? '' : ` Use BatchNorm${input.length - 2}d for this shape.`))
      }
      const C = input[1]
      const affine = p.affine as boolean
      const bias = affine && p.bias !== false
      const track = p.track_running_stats as boolean
      const params: ParamGroup[] = []
      if (affine) params.push(group('weight', 'weight', [C])) // gamma
      if (bias) params.push(group('bias', 'bias', [C])) // beta
      if (track) {
        params.push(group('running_mean', 'buffer', [C], false))
        params.push(group('running_var', 'buffer', [C], false))
      }
      const nTrain = (affine ? C : 0) + (bias ? C : 0)
      const nBuf = track ? 2 * C : 0
      const keras = ctx.framework === 'keras'
      const off = '\\text{affine=False}'
      const noTrack = '\\text{track\\_running\\_stats=False}'
      const steps: ExplainStep[] = [
        affine
          ? { label: 'γ (scale)', formula: 'C', substitution: n(C), result: n(C) }
          : { label: 'γ (scale)', formula: off, result: '0' },
        bias
          ? { label: 'β (shift)', formula: 'C', substitution: n(C), result: n(C) }
          : { label: 'β (shift)', formula: affine ? '\\text{bias=False}' : off, result: '0' },
        track
          ? {
              label: 'Running mean and variance (non-trainable)',
              formula: '2C',
              substitution: `2 \\times ${n(C)}`,
              result: n(nBuf),
            }
          : { label: 'Running mean and variance', formula: noTrack, result: '0' },
      ]
      const trainTex = bias ? '2C' : affine ? 'C' : '0'
      const trainSubstitution = bias ? `2 \\times ${n(C)}` : affine ? n(C) : undefined
      const bufTex = track ? '2C' : '0'
      if (keras) {
        steps.push(
          { label: 'Trainable params (Keras table column)', formula: trainTex, substitution: trainSubstitution, result: n(nTrain) },
          { label: 'Non-trainable params (moving mean and variance)', formula: bufTex, substitution: track ? `2 \\times ${n(C)}` : undefined, result: n(nBuf) },
          {
            label: 'Total Keras (Param #)',
            formula: `P_{\\text{train}} + P_{\\text{non-train}} = ${trainTex} + ${bufTex}`,
            substitution: `${n(nTrain)} + ${n(nBuf)}`,
            result: n(nTrain + nBuf),
          },
        )
      } else {
        steps.push(
          { label: 'Trainable (parameters())', formula: trainTex, substitution: trainSubstitution, result: n(nTrain) },
          { label: 'Buffers (not trained)', formula: bufTex, substitution: track ? `2 \\times ${n(C)}` : undefined, result: n(nBuf) },
        )
      }
      return {
        output: [...input],
        params,
        explain: [
          identityDims(input, {
            label: 'Normalization',
            formula: `\\hat{x} = \\frac{x - \\mu_B}{\\sqrt{\\sigma_B^2 + \\varepsilon}}, \\quad y = ${affine ? '\\gamma\\,' : ''}\\hat{x}${bias ? ' + \\beta' : ''}`,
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
  description: 'Rescales the features of each sample to mean 0 and variance 1, without looking at the rest of the batch. It is the standard normalization of Transformers.',
  params: [
    { key: 'normalized_dims', label: 'normalized_dims', kind: 'int', default: 1, min: 1, help: 'Number of trailing dimensions normalized' },
    { key: 'elementwise_affine', label: 'elementwise_affine', kind: 'bool', default: true },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    const nd = p.normalized_dims as number
    if (nd > input.length - 1) {
      throw new DimensionError(`normalized_dims = ${nd} is too large: this tensor has ${input.length - 1} dimension(s) after the batch. Use 1 to normalize the features only.`)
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
          formula: `y = \\frac{x - \\mathrm{E}[x]}{\\sqrt{\\mathrm{Var}[x] + \\varepsilon}}${affine ? '\\,\\gamma' : ''}${bias ? ' + \\beta' : ''}`,
        }),
        {
          title: 'Parameters',
          steps: [
            { label: 'Normalized shape', formula: '\\text{normalized\\_shape}', result: shapeTex(shape) },
            affine
              ? { label: 'γ', formula: '\\prod \\text{normalized\\_shape}', substitution: prodTex(shape), result: n(m) }
              : { label: 'γ', formula: '\\text{elementwise\\_affine = False}', result: '0' },
            bias
              ? { label: 'β', formula: '\\prod \\text{normalized\\_shape}', substitution: prodTex(shape), result: n(m) }
              : { label: 'β', formula: affine ? '\\text{bias = False}' : '\\text{elementwise\\_affine = False}', result: '0' },
            { label: 'Total', formula: '\\gamma + \\beta', substitution: `${affine ? n(m) : 0} + ${bias ? n(m) : 0}`, result: n(total) },
          ],
        },
      ],
    }
  },
}

/* ------------------------- GroupNorm / InstanceNorm2d ------------------------ */

/** "weight (γ) / bias (β)" of a per-channel affine, shared by GroupNorm and InstanceNorm. */
function channelAffine(C: number, affine: boolean): { params: ParamGroup[]; steps: ExplainStep[] } {
  const off = '\\text{affine=False}'
  return {
    params: affine ? [group('weight', 'weight', [C]), group('bias', 'bias', [C])] : [],
    steps: [
      { label: 'γ (scale), one per channel', formula: 'C', substitution: affine ? undefined : off, result: affine ? n(C) : '0' },
      { label: 'β (shift), one per channel', formula: 'C', substitution: affine ? undefined : off, result: affine ? n(C) : '0' },
      { label: 'Total', formula: '2C', substitution: affine ? `2 \\times ${n(C)}` : off, result: affine ? n(2 * C) : '0' },
    ],
  }
}

/** torch.nn.GroupNorm: γ, β of size C (if affine), no running statistics: same result in training and evaluation. */
const groupNorm: LayerDef = {
  type: 'GroupNorm',
  label: 'GroupNorm',
  category: 'classic',
  description: 'Splits the channels into groups and rescales each group to mean 0 and variance 1, one sample at a time. It replaces batch normalization when batches are small, as in diffusion models.',
  params: [
    { key: 'num_groups', label: 'num_groups', kind: 'int', default: 32, min: 1, help: 'Number of groups G the channels are split into; it must divide C. G = 1 normalizes all channels together, and G = C treats each channel alone.' },
    { key: 'eps', label: 'eps', kind: 'float', default: 1e-5, min: 0 },
    { key: 'affine', label: 'affine', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    if (input.length < 2) throw new DimensionError(`GroupNorm expects at least (N, C), but receives ${shapeStr(input)}.`)
    const C = input[1]
    const G = p.num_groups as number
    if (C % G !== 0) {
      const ok = Array.from({ length: C }, (_, i) => i + 1).filter((d) => C % d === 0)
      const shown = ok.length > 8 ? `${ok.slice(-8).join(', ')} (and smaller divisors)` : ok.join(', ')
      throw new DimensionError(`num_groups = ${G} must divide the number of channels C = ${C}. Values that work here: ${shown}.`)
    }
    const { params, steps } = channelAffine(C, p.affine as boolean)
    const dims = identityDims(input, {
      label: 'Normalization, μ and σ² over one group of one sample',
      formula: 'y = \\gamma_c\\,\\frac{x - \\mu_{n,g}}{\\sqrt{\\sigma_{n,g}^2 + \\varepsilon}} + \\beta_c',
    })
    dims.steps.unshift({ label: 'Channels per group', formula: 'C / G', substitution: `${n(C)} / ${n(G)}`, result: n(C / G) })
    return { output: [...input], params, explain: [dims, { title: 'Parameters', steps }] }
  },
}

/** torch.nn.InstanceNorm2d: affine and track_running_stats default to False, unlike BatchNorm2d. */
const instanceNorm2d: LayerDef = {
  type: 'InstanceNorm2d',
  label: 'InstanceNorm2D',
  category: 'classic',
  description: 'Rescales every channel of every image on its own to mean 0 and variance 1. It removes contrast differences between images, which helps style transfer and some GAN critics.',
  params: [
    { key: 'eps', label: 'eps', kind: 'float', default: 1e-5, min: 0 },
    { key: 'momentum', label: 'momentum', kind: 'float', default: 0.1, min: 0, max: 1 },
    { key: 'affine', label: 'affine', kind: 'bool', default: false },
    { key: 'track_running_stats', label: 'track_running_stats', kind: 'bool', default: false },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 4) throw new DimensionError(rankMismatch('InstanceNorm2d', '4', '(N, C, H, W)', input))
    const C = input[1]
    const { params, steps } = channelAffine(C, p.affine as boolean)
    if (p.track_running_stats) {
      params.push(group('running_mean', 'buffer', [C], false), group('running_var', 'buffer', [C], false))
      steps.push({ label: 'Running mean and variance', formula: '2C \\ \\text{(non-trainable)}', substitution: `2 \\times ${n(C)}`, result: n(2 * C) })
    }
    return {
      output: [...input],
      params,
      explain: [
        identityDims(input, {
          label: 'Normalization, μ and σ² over the H × W positions of one channel of one sample',
          formula: 'y = \\gamma_c\\,\\frac{x - \\mu_{n,c}}{\\sqrt{\\sigma_{n,c}^2 + \\varepsilon}} + \\beta_c',
        }),
        { title: 'Parameters', steps },
      ],
      warnings: input[2] * input[3] === 1 ? ['Each channel has a single position, so its variance is 0 and there is nothing to normalize. PyTorch raises an error for this in training mode.'] : undefined,
    }
  },
}

/* ---------------------------------- Upsample --------------------------------- */

/** torch.nn.Upsample(scale_factor, mode): H_out = H_in × scale, nothing is learned. */
const upsample: LayerDef = {
  type: 'Upsample',
  label: 'Upsample',
  category: 'conv',
  description: 'Enlarges a feature map by copying or blending neighbouring values, with nothing to learn. A convolution often follows to add detail. The number of channels does not change.',
  params: [
    { key: 'scale_factor', label: 'scale_factor', kind: 'ints', default: 2, min: 1, help: 'How many times larger the output is. One number for both H and W, or one per dimension: 2,1 doubles the height only.' },
    { key: 'mode', label: 'mode', kind: 'enum', default: 'nearest', options: ['nearest', 'bilinear'], help: 'nearest copies the closest value and gives visible squares; bilinear blends the 4 closest and gives a smooth result. Both have the same output shape.' },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 4) throw new DimensionError(rankMismatch('Upsample', '4', '(N, C, H, W)', input))
    const [N, C, H, W] = input
    const [sh, sw] = expand(p.scale_factor, 2, 'scale_factor')
    const output = [N, C, H * sh, W * sw]
    return {
      output,
      params: [],
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'H_{out}', formula: 'H_{in} \\times s_H', substitution: `${n(H)} \\times ${n(sh)}`, result: n(output[2]) },
            { label: 'W_{out}', formula: 'W_{in} \\times s_W', substitution: `${n(W)} \\times ${n(sw)}`, result: n(output[3]) },
            p.mode === 'bilinear'
              ? { label: 'Value: weighted mean of the 4 nearest inputs', formula: 'y = (1-a)(1-b)\\,x_{00} + (1-a)b\\,x_{01} + a(1-b)\\,x_{10} + ab\\,x_{11}' }
              : { label: 'Value: copy of the nearest input', formula: 'y_{i,j} = x_{\\lfloor i / s_H \\rfloor,\\ \\lfloor j / s_W \\rfloor}' },
            { label: 'Output', formula: '(N, C, H_{out}, W_{out})', result: shapeTex(output) },
          ],
        },
        noParams,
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
  relu6,
  sigmoid,
  tanh,
  gelu,
  silu,
  leaky,
  softmax,
  makeBatchNorm(1),
  makeBatchNorm(2),
  makeBatchNorm(3),
  layerNorm,
  groupNorm,
  instanceNorm2d,
  upsample,
  identity,
]
