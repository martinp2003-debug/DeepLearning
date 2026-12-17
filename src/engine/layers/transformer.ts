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
import { group, n, shapeTex } from '../tex'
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
    throw new DimensionError(`${type} attend un tenseur de rang 3 (N, L, E), reçu rang ${input.length} ${JSON.stringify(input)}`)
  }
}

function checkHeads(E: number, h: number): void {
  if (E % h !== 0) {
    throw new DimensionError(`embed_dim E (${E}) doit être divisible par num_heads (${h}) : E mod h = ${E % h}`)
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
const ffnCount = (E: number, F: number, bias: boolean) => 2 * E * F + (bias ? F + E : 0)

/* ---------------- Embedding ---------------- */

const embedding: LayerDef = {
  type: 'Embedding',
  label: 'Embedding',
  category: 'transformer',
  description: 'Table de plongement : indices (N, L) → vecteurs (N, L, E).',
  params: [
    { key: 'num_embeddings', label: 'num_embeddings', kind: 'int', default: 10000, min: 1, help: 'Taille du vocabulaire V' },
    { key: 'embedding_dim', label: 'embedding_dim', kind: 'int', default: 512, min: 1, help: 'Dimension E' },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 2) {
      throw new DimensionError(
        `Embedding attend des indices de rang 2 (N, L), reçu rang ${input.length} ${JSON.stringify(input)}`,
      )
    }
    const [N, L] = input
    const V = p.num_embeddings as number
    const E = p.embedding_dim as number
    const output = [N, L, E]
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [{ label: 'Sortie', formula: '(N, L) \\to (N, L, E)', substitution: `${shapeTex(input)} \\to`, result: shapeTex(output) }],
      },
      {
        title: 'Paramètres',
        steps: [{ label: 'Table de plongement', formula: 'V \\times E', substitution: `${n(V)} \\times ${n(E)}`, result: n(V * E) }],
      },
    ]
    return { output, params: [group('weight', 'weight', [V, E])], explain }
  },
}

/* ---------------- MultiheadAttention ---------------- */

function mhaSteps(E: number, h: number, bias: boolean, label = ''): ExplainStep[] {
  const dk = E / h
  return [
    { label: `${label}Dimension par tête`, formula: 'd_k = E / h', substitution: `${n(E)} / ${h}`, result: n(dk) },
    {
      label: `${label}Projections Q, K, V (in_proj)`,
      formula: '3E \\times E + 3E',
      substitution: `3\\cdot${n(E)}\\cdot${n(E)}${bias ? ` + 3\\cdot${n(E)}` : ''}`,
      result: n(3 * E * E + (bias ? 3 * E : 0)),
    },
    {
      label: `${label}Projection de sortie (out_proj)`,
      formula: 'E \\times E + E',
      substitution: `${n(E)}\\cdot${n(E)}${bias ? ` + ${n(E)}` : ''}`,
      result: n(E * E + (bias ? E : 0)),
    },
    {
      label: `${label}Total attention`,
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
  description: 'Attention multi-têtes (auto-attention). Entrée (N, L, E).',
  params: [
    { key: 'num_heads', label: 'num_heads', kind: 'int', default: 8, min: 1, help: 'Nombre de têtes h' },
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
          { label: 'Contrainte', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
          { label: 'Sortie', formula: '(N, L, E)', result: shapeTex(input) },
        ],
      },
      { title: 'Paramètres', steps: mhaSteps(E, h, bias) },
    ]
    return { output: [...input], params: mhaGroups('', E, bias), explain }
  },
}

/* ---------------- FeedForward ---------------- */

const feedForward: LayerDef = {
  type: 'FeedForward',
  label: 'FeedForward',
  category: 'transformer',
  description: 'MLP position-wise : E → F → E. Entrée (N, L, E).',
  params: [
    { key: 'dim_feedforward', label: 'dim_feedforward', kind: 'int', default: 2048, min: 1, help: 'Dimension cachée F' },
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
      { title: 'Dimensions', steps: [{ label: 'Sortie', formula: '(N, L, E) \\to (N, L, F) \\to (N, L, E)', result: shapeTex(input) }] },
      { title: 'Paramètres', steps: ffnSteps(E, F, bias) },
    ]
    return { output: [...input], params, explain }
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
    { key: 'num_layers', label: 'num_layers', kind: 'int', default: 1, min: 1, help: 'Nombre de couches empilées' },
    { key: 'nhead', label: 'nhead', kind: 'int', default: 8, min: 1, help: 'Nombre de têtes h' },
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
      ? 'Pile de TransformerDecoderLayer (auto-attention + attention croisée + FFN). Mémoire supposée de dimension E.'
      : 'Pile de TransformerEncoderLayer (auto-attention + FFN). Entrée (N, L, E).',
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

      const attnSteps = mhaSteps(E, h, true, dec ? 'Auto-attention : ' : '')
      const steps: ExplainStep[] = [...attnSteps]
      if (dec) {
        steps.push({
          label: 'Attention croisée (Q depuis la cible, K/V depuis la mémoire, dim E) : même coût',
          formula: '4E^2 + 4E',
          substitution: `4\\cdot${n(E)}^2 + 4\\cdot${n(E)}`,
          result: n(attnTotal),
        })
      }
      steps.push(
        ...ffnSteps(E, F, true, 'FFN : '),
        {
          label: `${nNorm} LayerNorm (γ et β de taille E)`,
          formula: `${nNorm}\\cdot 2E`,
          substitution: `${nNorm}\\cdot 2\\cdot${n(E)}`,
          result: n(normTotal),
        },
        {
          label: 'Total par couche',
          formula: dec ? '2(4E^2+4E) + (2EF+F+E) + 6E' : '(4E^2+4E) + (2EF+F+E) + 4E',
          substitution: `${dec ? `2\\cdot ${n(attnTotal)}` : n(attnTotal)} + ${n(ffnTotal)} + ${n(normTotal)}`,
          result: n(perLayer),
        },
        {
          label: 'Total (somme sur les couches)',
          formula: '\\text{num\\_layers} \\times \\text{params par couche}',
          substitution: `${layers} \\times ${n(perLayer)}`,
          result: n(total),
        },
      )
      const explain: ExplainSection[] = [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Contrainte', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
            { label: 'Sortie (forme conservée)', formula: '(N, L, E)', result: shapeTex(input) },
          ],
        },
        { title: 'Paramètres', steps },
      ]
      return { output: [...input], params, explain }
    },
  }
}

export const transformerLayers: LayerDef[] = [embedding, mha, feedForward, makeStack('Encoder'), makeStack('Decoder')]
