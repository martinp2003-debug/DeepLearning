/**
 * Embedding, PositionalEncoding, MultiheadAttention, FeedForward, TransformerEncoder,
 * TransformerDecoder, Transformer (encoder + decoder).
 *
 * PyTorch: nn.Embedding (V×E), nn.MultiheadAttention (in_proj_weight 3E×E, in_proj_bias 3E,
 * out_proj E×E + E → 4E² + 4E), nn.TransformerEncoderLayer / DecoderLayer
 * (linear1 F×E + F, linear2 E×F + E, 2 resp. 3 LayerNorm of 2E params each).
 * Keras MultiHeadAttention has the same total (per-head q/k/v kernels + output kernel).
 * Cross-checked against real torch modules (see transformer.test.ts).
 * Torch's nn.TransformerEncoder/Decoder without final `norm` adds no params beyond the layers.
 * nn.Transformer builds both stacks WITH a final LayerNorm each (also when norm_first = False);
 * its bias=False removes the bias of the LayerNorms too. Default config: 44 140 544 params.
 */
import { group, n, rankMismatch, sequenceHint, shapeTex } from '../tex'
import { lookup } from '../internals'
import { embeddingInternals, ffnInternals, mhaInternals, stackInternals, transformerInternals } from './transformer-internals'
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

function normGroups(prefix: string, E: number, bias: boolean): ParamGroup[] {
  const g = [group(`${prefix}.weight`, 'weight', [E])]
  if (bias) g.push(group(`${prefix}.bias`, 'bias', [E]))
  return g
}

/** Params of `layers` encoder (2 norms) or decoder (cross-attention, 3 norms) layers. */
function stackGroups(prefix: string, dec: boolean, layers: number, E: number, F: number, bias: boolean, cross = true): ParamGroup[] {
  const g: ParamGroup[] = []
  for (let l = 0; l < layers; l++) {
    const pre = `${prefix}layers.${l}.`
    g.push(...mhaGroups(`${pre}self_attn.`, E, bias))
    if (dec && cross) g.push(...mhaGroups(`${pre}multihead_attn.`, E, bias))
    g.push(...linearGroups(`${pre}linear1`, F, E, bias), ...linearGroups(`${pre}linear2`, E, F, bias))
    for (let i = 1; i <= (dec && cross ? 3 : 2); i++) g.push(...normGroups(`${pre}norm${i}`, E, bias))
  }
  return g
}

const mhaCount = (E: number, bias: boolean) => 4 * E * E + (bias ? 4 * E : 0)
const ffnCount = (E: number, F: number, bias: boolean) => 2 * E * F + (bias ? F + E : 0)

/* ---------------- Embedding ---------------- */

const embedding: LayerDef = {
  type: 'Embedding',
  label: 'Embedding',
  category: 'transformer',
  description: 'Replaces each token id by a learned vector, so that text can enter a network. Shapes: (N, L) integers → (N, L, E).',
  params: [
    { key: 'num_embeddings', label: 'num_embeddings', kind: 'int', default: 10000, min: 1, help: 'Vocabulary size V' },
    { key: 'embedding_dim', label: 'embedding_dim', kind: 'int', default: 512, min: 1, help: 'Dimension E' },
    { key: 'freeze', label: 'Freeze weights', kind: 'bool', default: false, help: 'Keep the embedding table fixed during training. It still uses model storage.' },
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
        steps: [{ label: p.freeze === true ? 'Embedding table (frozen)' : 'Embedding table', formula: 'V \\times E', substitution: `${n(V)} \\times ${n(E)}`, result: n(V * E) }],
      },
    ]
    const table = group('weight', 'weight', [V, E], p.freeze !== true)
    return { output, params: [table], explain, internals: embeddingInternals(N, L, V, E, table) }
  },
}

/* ---------------- PositionalEncoding ---------------- */

const positionalEncoding: LayerDef = {
  type: 'PositionalEncoding',
  label: 'PositionalEncoding',
  category: 'transformer',
  description: 'Tells a Transformer where each token is, by adding a vector that depends on its position. Attention alone cannot see word order. The shape (N, L, E) does not change.',
  params: [
    { key: 'max_len', label: 'max_len', kind: 'int', default: 5000, min: 1, help: 'Longest sequence the layer accepts. With learned vectors, this is also the number of rows of the table, so it changes the parameter count.' },
    { key: 'learned', label: 'learned', kind: 'bool', default: false, help: 'On: learns one vector per position, max_len × E parameters, as in BERT and GPT-2. Off: uses fixed sine and cosine waves, with nothing to learn.' },
  ],
  compute(input, p): ComputeResult {
    requireRank3('PositionalEncoding', input)
    const [, L, E] = input
    const maxLen = p.max_len as number
    const learned = Boolean(p.learned)
    if (L > maxLen) {
      throw new DimensionError(`The sequence length L = ${L} is larger than max_len = ${maxLen}: there is no position vector past index ${maxLen - 1}. Increase max_len or shorten the sequence.`)
    }
    const values: ExplainStep[] = learned
      ? [{ label: 'Learned position table', formula: 'y_{n,pos} = x_{n,pos} + P[pos],\\ P \\in \\mathbb{R}^{L_{max} \\times E}' }]
      : [
          { label: 'Even features', formula: 'PE(pos, 2i) = \\sin\\left(\\frac{pos}{10000^{2i/E}}\\right)' },
          { label: 'Odd features', formula: 'PE(pos, 2i+1) = \\cos\\left(\\frac{pos}{10000^{2i/E}}\\right)' },
          { label: 'Example: position 1, feature 0', formula: 'PE(1, 0) = \\sin\\left(\\frac{1}{10000^{0}}\\right)', substitution: '\\sin(1)', result: '0.8415' },
        ]
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          { label: 'Constraint', formula: 'L \\le L_{max}', substitution: `${n(L)} \\le ${n(maxLen)}`, result: '\\checkmark' },
          { label: 'Output (added element-wise, shape preserved)', formula: '(N, L, E) + (L, E) \\to (N, L, E)', result: shapeTex(input) },
        ],
      },
      { title: 'Position vectors', steps: values },
      {
        title: 'Parameters',
        steps: [
          learned
            ? { label: 'Position table', formula: 'L_{max} \\times E', substitution: `${n(maxLen)} \\times ${n(E)}`, result: n(maxLen * E) }
            : { label: 'Fixed formula, nothing to learn', result: '0' },
        ],
      },
    ]
    return { output: [...input], params: learned ? [group('weight', 'weight', [maxLen, E])] : [], explain }
  },
}

/* ---------------- MultiheadAttention ---------------- */

function mhaSteps(E: number, h: number, bias: boolean, label = ''): ExplainStep[] {
  const dk = E / h
  return [
    { label: `${label}Dimension per head`, formula: 'd_k = E / h', substitution: `${n(E)} / ${h}`, result: n(dk) },
    {
      label: `${label}Projections Q, K, V (in_proj)`,
      formula: bias ? '3E \\times E + 3E' : '3E \\times E',
      substitution: `3\\cdot${n(E)}\\cdot${n(E)}${bias ? ` + 3\\cdot${n(E)}` : ''}`,
      result: n(3 * E * E + (bias ? 3 * E : 0)),
    },
    {
      label: `${label}Output projection (out_proj)`,
      formula: bias ? 'E \\times E + E' : 'E \\times E',
      substitution: `${n(E)}\\cdot${n(E)}${bias ? ` + ${n(E)}` : ''}`,
      result: n(E * E + (bias ? E : 0)),
    },
    {
      label: `${label}Attention total`,
      formula: bias ? '4E^2 + 4E' : '4E^2',
      substitution: `4\\cdot${n(E)}^2${bias ? ` + 4\\cdot${n(E)}` : ''}`,
      result: n(mhaCount(E, bias)),
    },
  ]
}

const mha: LayerDef = {
  type: 'MultiheadAttention',
  label: 'MultiheadAttention',
  category: 'transformer',
  description: 'Lets every position of a sequence gather information from all the others, however far apart they are. Several heads do it in parallel. The shape (N, L, E) does not change.',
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
  description: 'Two linear layers applied to each position separately: they widen the vector from E to F features, then return to E. This is the block that follows attention in a Transformer.',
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
      label: `${label}first linear layer (E → F) and second one (F → E), weights and biases`,
      formula: bias ? 'E F + F + F E + E' : 'E F + F E',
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
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
    { key: 'norm_first', label: 'norm_first', kind: 'bool', default: false },
  ]
}

function makeStack(kind: 'Encoder' | 'Decoder'): LayerDef {
  const type = `Transformer${kind}`
  const dec = kind === 'Decoder'
  return {
    type,
    label: type,
    category: 'transformer',
    description: dec
      ? 'Writes a sequence one token at a time: each position reads the previous ones, then the output of an encoder. Switch cross_attention off for a GPT-style model without encoder.'
      : 'Reads a whole sequence at once: in each layer, every position gathers information from all the others, then is processed on its own. The shape (N, L, E) does not change.',
    params: dec
      ? [...stackParams(), { key: 'cross_attention', label: 'cross_attention', kind: 'bool', default: true, help: 'On: each layer also reads the output of an encoder, as in translation. Off: a GPT-style model with no encoder, which saves one attention block and one LayerNorm per layer.' } as ParamDef]
      : stackParams(),
    compute(input, p): ComputeResult {
      requireRank3(type, input)
      const cross = dec ? p.cross_attention !== false : false
      const crossAttn = dec && cross
      const nNorm = crossAttn ? 3 : 2
      const E = input[2]
      const layers = p.num_layers as number
      const h = p.nhead as number
      const F = p.dim_feedforward as number
      checkHeads(E, h)

      const bias = p.bias !== false
      const params = stackGroups('', dec, layers, E, F, bias, cross)

      const attnTotal = mhaCount(E, bias)
      const ffnTotal = ffnCount(E, F, bias)
      const normTotal = nNorm * (bias ? 2 * E : E)
      const perLayer = attnTotal * (crossAttn ? 2 : 1) + ffnTotal + normTotal
      const total = perLayer * layers

      const attnSteps = mhaSteps(E, h, bias, crossAttn ? 'Self-attention: ' : dec ? 'Masked self-attention: ' : '')
      const steps: ExplainStep[] = [...attnSteps]
      if (crossAttn) {
        steps.push({
          label: 'Cross-attention: the queries come from the target, the keys and values from the encoder output. Same size, so same cost',
          formula: bias ? '4E^2 + 4E' : '4E^2',
          substitution: `4\\cdot${n(E)}^2${bias ? ` + 4\\cdot${n(E)}` : ''}`,
          result: n(attnTotal),
        })
      }
      steps.push(
        ...ffnSteps(E, F, bias, 'Feed-forward: '),
        {
          label: `${nNorm} LayerNorm (${bias ? 'γ and β' : 'γ'} of size E)`,
          formula: `${nNorm}\\cdot ${bias ? '2E' : 'E'}`,
          substitution: `${nNorm}\\cdot ${bias ? '2\\cdot' : ''}${n(E)}`,
          result: n(normTotal),
        },
        {
          label: 'Total per layer',
          formula: `${crossAttn ? '2' : ''}(${bias ? '4E^2+4E' : '4E^2'}) + (${bias ? '2EF+F+E' : '2EF'}) + ${nNorm * (bias ? 2 : 1)}E`,
          substitution: `${crossAttn ? `2\\cdot ${n(attnTotal)}` : n(attnTotal)} + ${n(ffnTotal)} + ${n(normTotal)}`,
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
        { decoder: dec, cross, N: input[0], L: input[1], E, h, F, activation: String(p.activation ?? 'relu'), normFirst: Boolean(p.norm_first), numLayers: layers },
        lookup(params),
      )
      return { output: [...input], params, explain, internals }
    },
  }
}

/* ---------------- Transformer (encoder + decoder) ---------------- */

const transformer: LayerDef = {
  type: 'Transformer',
  label: 'Transformer',
  category: 'transformer',
  description: 'The complete Transformer for sequence-to-sequence tasks such as translation: an encoder reads the source, a decoder writes the target. Shapes: source (N, S, E) → output (N, T, E).',
  params: [
    { key: 'nhead', label: 'nhead', kind: 'int', default: 8, min: 1, help: 'Number of heads h' },
    { key: 'num_encoder_layers', label: 'num_encoder_layers', kind: 'int', default: 6, min: 1, help: 'Number of layers that read the source, one after the other. Each has its own weights.' },
    { key: 'num_decoder_layers', label: 'num_decoder_layers', kind: 'int', default: 6, min: 1, help: 'Number of layers that write the target. Each costs more than an encoder layer, because it has a second attention block.' },
    { key: 'dim_feedforward', label: 'dim_feedforward', kind: 'int', default: 2048, min: 1, help: 'Hidden dimension F' },
    { key: 'dropout', label: 'dropout', kind: 'float', default: 0.1, min: 0, max: 0.999999 },
    { key: 'activation', label: 'activation', kind: 'enum', default: 'relu', options: ['relu', 'gelu'] },
    { key: 'norm_first', label: 'norm_first', kind: 'bool', default: false },
    { key: 'tgt_len', label: 'tgt_len', kind: 'int', default: 0, min: 0, help: 'Length T of the target sequence, which sets the length of the output. 0 uses the same length as the source.' },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute(input, p): ComputeResult {
    requireRank3('Transformer', input)
    const [N, S, E] = input
    const T = (p.tgt_len as number) || S
    const h = p.nhead as number
    const encoderLayers = p.num_encoder_layers as number
    const decoderLayers = p.num_decoder_layers as number
    const F = p.dim_feedforward as number
    const bias = Boolean(p.bias)
    checkHeads(E, h)

    const params: ParamGroup[] = [
      ...stackGroups('encoder.', false, encoderLayers, E, F, bias),
      ...normGroups('encoder.norm', E, bias),
      ...stackGroups('decoder.', true, decoderLayers, E, F, bias),
      ...normGroups('decoder.norm', E, bias),
    ]

    const attn = mhaCount(E, bias)
    const ffn = ffnCount(E, F, bias)
    const norm = bias ? 2 * E : E
    const perEncoder = attn + ffn + 2 * norm
    const perDecoder = 2 * attn + ffn + 3 * norm
    const encoder = encoderLayers * perEncoder + norm
    const decoder = decoderLayers * perDecoder + norm
    const output = [N, T, E]

    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          { label: 'Constraint', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
          { label: 'Dimension per head', formula: 'd_k = E / h', substitution: `${n(E)} / ${h}`, result: n(E / h) },
          { label: 'Source (input of this layer)', formula: '(N, S, E)', result: shapeTex(input) },
          { label: `Target, already embedded (T = ${p.tgt_len ? 'tgt_len' : 'S because tgt_len = 0'})`, formula: '(N, T, E)', result: shapeTex(output) },
          { label: 'Memory: encoder output, read by every decoder layer', formula: '(N, S, E)', result: shapeTex(input) },
          { label: 'Cross-attention scores: T queries × S keys', formula: '(N, h, T, S)', result: shapeTex([N, h, T, S]) },
          { label: 'Output: one vector per target position', formula: '(N, T, E)', result: shapeTex(output) },
        ],
      },
      {
        title: 'Parameters',
        steps: [
          { label: 'One attention block (Q, K, V and output projections)', formula: bias ? '4E^2 + 4E' : '4E^2', substitution: `4\\cdot${n(E)}^2${bias ? ` + 4\\cdot${n(E)}` : ''}`, result: n(attn) },
          { label: 'One feed-forward block', formula: bias ? '2EF + F + E' : '2EF', substitution: `2\\cdot${n(E)}\\cdot${n(F)}${bias ? ` + ${n(F)} + ${n(E)}` : ''}`, result: n(ffn) },
          { label: bias ? 'One LayerNorm (γ and β)' : 'One LayerNorm (γ only)', formula: bias ? '2E' : 'E', substitution: bias ? `2\\cdot${n(E)}` : undefined, result: n(norm) },
          { label: 'Per encoder layer: self-attention, FFN, 2 LayerNorm', formula: 'P_{enc} = \\text{attn} + \\text{ffn} + 2\\,\\text{norm}', substitution: `${n(attn)} + ${n(ffn)} + 2\\cdot${n(norm)}`, result: n(perEncoder) },
          { label: 'Per decoder layer: self-attention, cross-attention, FFN, 3 LayerNorm', formula: 'P_{dec} = 2\\,\\text{attn} + \\text{ffn} + 3\\,\\text{norm}', substitution: `2\\cdot${n(attn)} + ${n(ffn)} + 3\\cdot${n(norm)}`, result: n(perDecoder) },
          { label: 'Encoder: all layers + final LayerNorm', formula: 'N_{enc} \\cdot P_{enc} + \\text{norm}', substitution: `${encoderLayers}\\cdot${n(perEncoder)} + ${n(norm)}`, result: n(encoder) },
          { label: 'Decoder: all layers + final LayerNorm', formula: 'N_{dec} \\cdot P_{dec} + \\text{norm}', substitution: `${decoderLayers}\\cdot${n(perDecoder)} + ${n(norm)}`, result: n(decoder) },
          { label: 'Total (embeddings and output Linear are separate layers)', formula: '\\text{encoder} + \\text{decoder}', substitution: `${n(encoder)} + ${n(decoder)}`, result: n(encoder + decoder) },
        ],
      },
    ]
    const internals = transformerInternals(
      { N, S, T, E, h, F, activation: String(p.activation ?? 'relu'), normFirst: Boolean(p.norm_first), encoderLayers, decoderLayers },
      lookup(params),
    )
    return { output, params, explain, internals }
  },
}

export const transformerLayers: LayerDef[] = [embedding, positionalEncoding, mha, feedForward, makeStack('Encoder'), makeStack('Decoder'), transformer]
