/**
 * Embedding, MultiheadAttention, FeedForward, TransformerEncoder, TransformerDecoder.
 *
 * PyTorch: nn.Embedding (V×E), nn.MultiheadAttention (in_proj_weight 3E×E, in_proj_bias 3E,
 * out_proj E×E + E → 4E² + 4E), nn.TransformerEncoderLayer / DecoderLayer
 * (linear1 F×E + F, linear2 E×F + E, 2 resp. 3 LayerNorm of 2E params each).
 * Keras MultiHeadAttention has the same total (per-head q/k/v kernels + output kernel).
 * Cross-checked against real torch modules (see transformer.test.ts).
 * Torch's nn.TransformerEncoder/Decoder without final `norm` adds no params beyond the layers.
 */
import { group, n, rankMismatch, sequenceHint, shapeTex } from '../tex'
import { embeddingInternals, ffnInternals, mhaInternals, stackInternals } from './transformer-internals'
import {
  DimensionError,
  type ComputeResult,
  type ExplainSection,
  type ExplainStep,
  type LayerDef,
  type ParamDef,
  type ParamGroup,
  type Shape,
} from '../types'

function requireRank3(type: string, input: Shape): void {
  if (input.length !== 3) {
    throw new DimensionError(rankMismatch(type, '3', '(N, L, E)', input) + sequenceHint(input))
  }
}

function checkHeads(E: number, h: number): void {
  if (E % h !== 0) {
    throw new DimensionError(`The embedding size E = ${E} must be divisible by the number of heads h = ${h}, because each head gets d_k = E / h features. Change the number of heads, or the embedding size of the previous layer.`)
  }
}

/** Params of one nn.MultiheadAttention under `prefix` (e.g. "layers.0.self_attn."). */
function mhaGroups(prefix: string, E: number, bias: boolean): ParamGroup[] {
  const g = [group(`${prefix}in_proj_weight`, 'weight', [3 * E, E])]
  if (bias) g.push(group(`${prefix}in_proj_bias`, 'bias', [3 * E]))
  g.push(group(`${prefix}out_proj.weight`, 'weight', [E, E]))
  if (bias) g.push(group(`${prefix}out_proj.bias`, 'bias', [E]))
  return g
}

function linearGroups(prefix: string, out: number, inp: number, bias: boolean): ParamGroup[] {
  const g = [group(`${prefix}.weight`, 'weight', [out, inp])]
  if (bias) g.push(group(`${prefix}.bias`, 'bias', [out]))
  return g
}

function normGroups(prefix: string, E: number): ParamGroup[] {
  return [group(`${prefix}.weight`, 'weight', [E]), group(`${prefix}.bias`, 'bias', [E])]
}

const mhaCount = (E: number, bias: boolean) => 4 * E * E + (bias ? 4 * E : 0)
/** Name → ParamGroup lookup for the internals builders. */
const lookup = (gs: ParamGroup[]) => {
  const m = new Map(gs.map((g) => [g.name, g]))
  return (name: string) => m.get(name)
}

const ffnCount = (E: number, F: number, bias: boolean) => 2 * E * F + (bias ? F + E : 0)

/* ---------------- Embedding ---------------- */

const embedding: LayerDef = {
  type: 'Embedding',
  label: 'Embedding',
  category: 'transformer',
  description: 'Embedding table: indices (N, L) → vectors (N, L, E).',
  params: [
    { key: 'num_embeddings', label: 'num_embeddings', kind: 'int', default: 10000, min: 1, help: 'Vocabulary size V' },
    { key: 'embedding_dim', label: 'embedding_dim', kind: 'int', default: 512, min: 1, help: 'Dimension E' },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 2) {
      throw new DimensionError(
        rankMismatch('Embedding', '2', 'of token ids (N, L)', input) + ' It is usually the first layer.',
      )
    }
    const [N, L] = input
    const V = p.num_embeddings as number
    const E = p.embedding_dim as number
    const output = [N, L, E]
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [{ label: 'Output', formula: '(N, L) \\to (N, L, E)', substitution: `${shapeTex(input)} \\to`, result: shapeTex(output) }],
      },
      {
        title: 'Parameters',
        steps: [{ label: 'Embedding table', formula: 'V \\times E', substitution: `${n(V)} \\times ${n(E)}`, result: n(V * E) }],
      },
    ]
    const table = group('weight', 'weight', [V, E])
    return { output, params: [table], explain, internals: embeddingInternals(N, L, V, E, table) }
  },
}

/* ---------------- MultiheadAttention ---------------- */

function mhaSteps(E: number, h: number, bias: boolean, label = ''): ExplainStep[] {
  const dk = E / h
  return [
    { label: `${label}Dimension per head`, formula: 'd_k = E / h', substitution: `${n(E)} / ${h}`, result: n(dk) },
    {
      label: `${label}Projections Q, K, V (in_proj)`,
      formula: '3E \\times E + 3E',
      substitution: `3\\cdot${n(E)}\\cdot${n(E)}${bias ? ` + 3\\cdot${n(E)}` : ''}`,
      result: n(3 * E * E + (bias ? 3 * E : 0)),
    },
    {
      label: `${label}Output projection (out_proj)`,
      formula: 'E \\times E + E',
      substitution: `${n(E)}\\cdot${n(E)}${bias ? ` + ${n(E)}` : ''}`,
      result: n(E * E + (bias ? E : 0)),
    },
    {
      label: `${label}Attention total`,
      formula: '4E^2 + 4E',
      substitution: `4\\cdot${n(E)}^2${bias ? ` + 4\\cdot${n(E)}` : ''}`,
      result: n(mhaCount(E, bias)),
    },
  ]
}

const mha: LayerDef = {
  type: 'MultiheadAttention',
  label: 'MultiheadAttention',
  category: 'transformer',
  description: 'Multi-head self-attention. Input (N, L, E).',
  params: [
    { key: 'num_heads', label: 'num_heads', kind: 'int', default: 8, min: 1, help: 'Number of heads h' },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    requireRank3('MultiheadAttention', input)
    const E = input[2]
    const h = p.num_heads as number
    const bias = Boolean(p.bias)
    checkHeads(E, h)
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          { label: 'Constraint', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
          { label: 'Output', formula: '(N, L, E)', result: shapeTex(input) },
        ],
      },
      { title: 'Parameters', steps: mhaSteps(E, h, bias) },
    ]
    const params = mhaGroups('', E, bias)
    const [N, L] = input
    return { output: [...input], params, explain, internals: mhaInternals(N, L, E, h, lookup(params)) }
  },
}

/* ---------------- FeedForward ---------------- */

const feedForward: LayerDef = {
  type: 'FeedForward',
  label: 'FeedForward',
  category: 'transformer',
  description: 'Position-wise MLP: E → F → E. Input (N, L, E).',
  params: [
    { key: 'dim_feedforward', label: 'dim_feedforward', kind: 'int', default: 2048, min: 1, help: 'Hidden dimension F' },
    { key: 'activation', label: 'activation', kind: 'enum', default: 'relu', options: ['relu', 'gelu'] },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    requireRank3('FeedForward', input)
    const E = input[2]
    const F = p.dim_feedforward as number
    const bias = Boolean(p.bias)
    const params = [...linearGroups('linear1', F, E, bias), ...linearGroups('linear2', E, F, bias)]
    const explain: ExplainSection[] = [
      { title: 'Dimensions', steps: [{ label: 'Output', formula: '(N, L, E) \\to (N, L, F) \\to (N, L, E)', result: shapeTex(input) }] },
      { title: 'Parameters', steps: ffnSteps(E, F, bias) },
    ]
    const internals = ffnInternals(input[0], input[1], E, F, String(p.activation ?? 'relu'), lookup(params))
    return { output: [...input], params, explain, internals }
  },
}

function ffnSteps(E: number, F: number, bias: boolean, label = ''): ExplainStep[] {
  return [
    {
      label: `${label}linear1 (E → F) + linear2 (F → E)`,
      formula: 'E F + F + F E + E',
      substitution: `${n(E)}\\cdot${n(F)}${bias ? ` + ${n(F)}` : ''} + ${n(F)}\\cdot${n(E)}${bias ? ` + ${n(E)}` : ''}`,
      result: n(ffnCount(E, F, bias)),
    },
  ]
}

/* ---------------- TransformerEncoder / Decoder ---------------- */

function stackParams(): ParamDef[] {
  return [
    { key: 'num_layers', label: 'num_layers', kind: 'int', default: 1, min: 1, help: 'Number of stacked layers' },
    { key: 'nhead', label: 'nhead', kind: 'int', default: 8, min: 1, help: 'Number of heads h' },
    { key: 'dim_feedforward', label: 'dim_feedforward', kind: 'int', default: 2048, min: 1 },
    { key: 'dropout', label: 'dropout', kind: 'float', default: 0.1, min: 0, max: 0.999999 },
    { key: 'activation', label: 'activation', kind: 'enum', default: 'relu', options: ['relu', 'gelu'] },
    { key: 'norm_first', label: 'norm_first', kind: 'bool', default: false },
  ]
}

function makeStack(kind: 'Encoder' | 'Decoder'): LayerDef {
  const type = `Transformer${kind}`
  const dec = kind === 'Decoder'
  const nNorm = dec ? 3 : 2
  return {
    type,
    label: type,
    category: 'transformer',
    description: dec
      ? 'Stack of TransformerDecoderLayer (self-attention + cross-attention + FFN). Memory assumed to have dimension E.'
      : 'Stack of TransformerEncoderLayer (self-attention + FFN). Input (N, L, E).',
    params: stackParams(),
    compute(input, p): ComputeResult {
      requireRank3(type, input)
      const E = input[2]
      const layers = p.num_layers as number
      const h = p.nhead as number
      const F = p.dim_feedforward as number
      checkHeads(E, h)

      const params: ParamGroup[] = []
      for (let l = 0; l < layers; l++) {
        const pre = `layers.${l}.`
        params.push(...mhaGroups(`${pre}self_attn.`, E, true))
        if (dec) params.push(...mhaGroups(`${pre}multihead_attn.`, E, true))
        params.push(...linearGroups(`${pre}linear1`, F, E, true), ...linearGroups(`${pre}linear2`, E, F, true))
        for (let i = 1; i <= nNorm; i++) params.push(...normGroups(`${pre}norm${i}`, E))
      }

      const attnTotal = mhaCount(E, true)
      const ffnTotal = ffnCount(E, F, true)
      const normTotal = nNorm * 2 * E
      const perLayer = attnTotal * (dec ? 2 : 1) + ffnTotal + normTotal
      const total = perLayer * layers

      const attnSteps = mhaSteps(E, h, true, dec ? 'Self-attention: ' : '')
      const steps: ExplainStep[] = [...attnSteps]
      if (dec) {
        steps.push({
          label: 'Cross-attention (Q from target, K/V from memory, dim E): same cost',
          formula: '4E^2 + 4E',
          substitution: `4\\cdot${n(E)}^2 + 4\\cdot${n(E)}`,
          result: n(attnTotal),
        })
      }
      steps.push(
        ...ffnSteps(E, F, true, 'FFN : '),
        {
          label: `${nNorm} LayerNorm (γ and β of size E)`,
          formula: `${nNorm}\\cdot 2E`,
          substitution: `${nNorm}\\cdot 2\\cdot${n(E)}`,
          result: n(normTotal),
        },
        {
          label: 'Total per layer',
          formula: dec ? '2(4E^2+4E) + (2EF+F+E) + 6E' : '(4E^2+4E) + (2EF+F+E) + 4E',
          substitution: `${dec ? `2\\cdot ${n(attnTotal)}` : n(attnTotal)} + ${n(ffnTotal)} + ${n(normTotal)}`,
          result: n(perLayer),
        },
        {
          label: 'Total (sum over layers)',
          formula: '\\text{num\\_layers} \\times \\text{params per layer}',
          substitution: `${layers} \\times ${n(perLayer)}`,
          result: n(total),
        },
      )
      const explain: ExplainSection[] = [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Constraint', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
            { label: 'Output (shape preserved)', formula: '(N, L, E)', result: shapeTex(input) },
          ],
        },
        { title: 'Parameters', steps },
      ]
      const internals = stackInternals(
        { decoder: dec, N: input[0], L: input[1], E, h, F, activation: String(p.activation ?? 'relu'), normFirst: Boolean(p.norm_first), numLayers: layers },
        lookup(params),
      )
      return { output: [...input], params, explain, internals }
    },
  }
}

export const transformerLayers: LayerDef[] = [embedding, mha, feedForward, makeStack('Encoder'), makeStack('Decoder')]
