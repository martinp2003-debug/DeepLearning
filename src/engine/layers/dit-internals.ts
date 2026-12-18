/**
 * Inside view of the Diffusion Transformer layers (Peebles & Xie 2023, adaLN-Zero).
 *
 * Block: x = x + α₁ ⊙ Attn(γ₁ ⊙ LN(x) + β₁);  x = x + α₂ ⊙ MLP(γ₂ ⊙ LN(x) + β₂)
 * with (γ₁, β₁, α₁, γ₂, β₂, α₂) = Linear(SiLU(c)). The code multiplies by (1 + γ): γ = 0 is neutral.
 */
import { n } from '../tex'
import { chain, node, owned, req, whole, type Lookup } from '../internals'
import { attentionGraph, ffnGraph } from './transformer-internals'
import type { InternalNode, InternalParam, Internals } from '../types'

/** Slices of the 6E modulation vector, in the order of the labels on the edges. */
const SIX = ['γ₁', 'β₁', 'α₁', 'γ₂', 'β₂', 'α₂']

const linear = (get: Lookup, name: string): InternalParam[] => owned(whole(req(get, `${name}.weight`)), whole(req(get, `${name}.bias`)))

export function patchEmbedInternals(N: number, C: number, H: number, W: number, p: number, E: number, get: Lookup): Internals {
  const [gh, gw] = [H / p, W / p]
  const T = gh * gw
  return {
    graphs: [
      {
        id: 'patch_embed',
        title: 'Patch embedding',
        subtitle: 'an image becomes a sequence: one token per patch',
        nodes: [
          node('img', 'image or latent', 'input', [[N, C, H, W]], [], 'x \\in \\mathbb{R}^{N \\times C \\times H \\times W}'),
          node('patches', `cut into ${p}×${p} patches`, 'split', [[N, C * p * p, gh, gw]], [], `\\frac{H}{p} \\times \\frac{W}{p} = ${n(gh)} \\times ${n(gw)}`, `A grid of ${gh} × ${gw} patches that do not overlap; each holds C·p² = ${C * p * p} numbers.`),
          node('proj', 'project each patch', 'linear', [[N, E, gh, gw]], linear(get, 'proj'), `e = W_p\\, \\text{patch} + b,\\ W_p \\in \\mathbb{R}^{${n(E)} \\times ${n(C * p * p)}}`, 'The same linear map for every patch. A Conv2d with kernel = stride = p does both steps at once.'),
          node('seq', 'flatten the grid', 'concat', [[N, T, E]], [], '(N, E, H/p, W/p) \\to (N, T, E)', 'Rows of patches are put end to end. The position inside the image is lost, hence the positional encoding that follows.'),
          node('tokens', 'tokens', 'output', [[N, T, E]], [], `T = \\frac{H W}{p^2} = ${n(T)}`, 'Ready for a Transformer.'),
        ],
        edges: chain('img', 'patches', 'proj', 'seq', 'tokens'),
        repeat: 1,
        facts: [
          { label: 'Tokens', tex: `T = \\frac{${n(H)} \\cdot ${n(W)}}{${p}^2} = ${n(T)}` },
          { label: 'Attention cost', tex: `T^2 = ${n(T * T)}\\ \\text{(p / 2 makes it 16 times larger)}` },
        ],
      },
    ],
  }
}

export function conditioningInternals(N: number, T: number, E: number, freq: number, classes: number, get: Lookup): Internals {
  const c = [N, E]
  const nodes: InternalNode[] = [
    node('t', 't (timestep)', 'input', [[N]], [], 't \\in \\{0, \\dots, T_{max}-1\\}^N', 'How much noise the image contains: the network must know it to remove the right amount.'),
    node('freq', 'sinusoids', 'elementwise', [[N, freq]], [], '[\\cos(t\\,\\omega_i),\\ \\sin(t\\,\\omega_i)],\\ \\omega_i = 10000^{-2i/d}', 'Same idea as positional encoding: a number becomes a vector of sines and cosines.'),
    node('fc1', 'Linear', 'linear', [c], linear(get, 't_embedder.mlp.0'), 'W_1\\, \\mathrm{PE}(t) + b_1'),
    node('act', 'SiLU', 'activation', [c], [], 'x\\,\\sigma(x)'),
    node('fc2', 'Linear', 'linear', [c], linear(get, 't_embedder.mlp.2'), 'W_2\\, h + b_2'),
  ]
  const edges = chain('t', 'freq', 'fc1', 'act', 'fc2')
  if (classes > 0) {
    const table = req(get, 'y_embedder.embedding_table.weight')
    nodes.push(
      node('y', 'y (class label)', 'input', [[N]], [], `y \\in \\{0, \\dots, ${n(classes - 1)}\\}^N`, 'What to draw.'),
      node('table', 'class table[y]', 'lookup', [c], [whole(table)], `W[y],\\ W \\in \\mathbb{R}^{${n(table.shape[0])} \\times ${n(E)}}`, table.shape[0] > classes ? 'The extra row means "no class". It is used for classifier-free guidance.' : 'One learned vector per class.'),
      node('sum', 't + y', 'elementwise', [c], [], 'c = \\mathrm{MLP}(t) + W[y]'),
    )
    edges.push(...chain('y', 'table', 'sum'), { from: 'fc2', to: 'sum' })
  }
  nodes.push(
    node('c', 'c (conditioning)', 'output', [c], [], 'c \\in \\mathbb{R}^{N \\times E}', 'Read by adaLN in every DiTBlock and in the final layer.'),
    node('x', 'x (tokens)', 'input', [[N, T, E]], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}'),
    node('out', 'x unchanged', 'output', [[N, T, E]], [], 'x', 'The tokens only pass by: the chain of layers goes on with them.'),
  )
  edges.push({ from: classes > 0 ? 'sum' : 'fc2', to: 'c' }, { from: 'x', to: 'out' })
  return { graphs: [{ id: 'conditioning', title: 'Timestep and class conditioning', subtitle: 'a side branch that produces c', nodes, edges, repeat: 1 }] }
}

export interface DiTSpec {
  N: number
  T: number
  E: number
  h: number
  F: number
  layers: number
}

export function ditBlockInternals({ N, T, E, h, F, layers }: DiTSpec, get: Lookup): Internals {
  const x = [N, T, E]
  const c = [N, E]
  const pre = 'blocks.0.'
  // attentionGraph asks for nn.MultiheadAttention names; DiT (timm) calls the same tensors qkv and proj.
  const attnGet: Lookup = (name) => get(name.replace('in_proj_', 'qkv.').replace('out_proj.', 'proj.'))
  const attn = attentionGraph({ id: 'attn', title: 'Self-attention over the patches', prefix: `${pre}attn.`, N, L: T, S: T, E, h, masked: false, cross: false }, attnGet)
  const mlp = ffnGraph({ id: 'mlp', title: 'MLP', prefix: `${pre}mlp.fc`, N, L: T, E, F, activation: 'gelu' }, get)
  const ln = (id: string) => node(id, 'LayerNorm (no γ, β)', 'norm', [x], [], '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}', 'No learned scale or shift here: adaLN provides them from c.')
  const mod = (id: string, i: number) => node(id, `scale γ${i}, shift β${i}`, 'elementwise', [x], [], `(1 + \\gamma_${i}) \\odot x + \\beta_${i}`, 'One scale and one shift per feature, the same for all patches of an image.')
  const gate = (id: string, i: number) => node(id, `gate α${i}`, 'elementwise', [x], [], `\\alpha_${i} \\odot x`, 'α starts at 0, so at the start of training every block is the identity. This is the "Zero" of adaLN-Zero.')
  const add = (id: string) => node(id, '+ residual', 'residual', [x], [], 'x + \\alpha \\odot f(\\cdot)', 'Skip connection.')
  return {
    graphs: [
      {
        id: 'dit_block',
        title: 'DiT block (adaLN-Zero)',
        subtitle: 'the condition c (timestep + class) controls the scale, shift and gate of both branches',
        nodes: [
          node('x', 'x (tokens)', 'input', [x], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}', 'One token per patch.'),
          node('c', 'c (timestep + class)', 'input', [c], [], 'c \\in \\mathbb{R}^{N \\times E}', 'Second input, computed by DiTConditioning. The same c goes to every block.'),
          node('silu', 'SiLU', 'activation', [c], [], 'x\\,\\sigma(x)'),
          node('ada', 'adaLN Linear (E → 6E)', 'linear', [[N, 6 * E]], linear(get, `${pre}adaLN_modulation.1`), `W c + b,\\ W \\in \\mathbb{R}^{${n(6 * E)} \\times ${n(E)}}`, 'Initialized to zero. One third of the parameters of the block.', { gates: SIX }),
          node('split', 'γ₁ β₁ α₁ γ₂ β₂ α₂', 'split', Array.from({ length: 6 }, () => c), [], '\\operatorname{chunk}_6', 'Six vectors of size E: scale, shift and gate for attention, then for the MLP.', { gates: SIX }),
          ln('norm1'),
          mod('mod1', 1),
          node('attn', 'self-attention', 'block', [x], [], undefined, `${h} heads: every patch looks at the ${T} patches.`, { detail: attn }),
          gate('gate1', 1),
          add('add1'),
          ln('norm2'),
          mod('mod2', 2),
          node('mlp', 'MLP', 'block', [x], [], undefined, `E → F → E for each patch (F = ${F}).`, { detail: mlp }),
          gate('gate2', 2),
          add('add2'),
          node('y', 'output', 'output', [x], [], 'y \\in \\mathbb{R}^{N \\times T \\times E}', 'Same shape as the input.'),
        ],
        edges: [
          ...chain('c', 'silu', 'ada', 'split'),
          ...chain('x', 'norm1', 'mod1', 'attn', 'gate1', 'add1', 'norm2', 'mod2', 'mlp', 'gate2', 'add2', 'y'),
          { from: 'x', to: 'add1', kind: 'residual' },
          { from: 'add1', to: 'add2', kind: 'residual' },
          { from: 'split', to: 'mod1', label: 'γ₁, β₁' },
          { from: 'split', to: 'gate1', label: 'α₁' },
          { from: 'split', to: 'mod2', label: 'γ₂, β₂' },
          { from: 'split', to: 'gate2', label: 'α₂' },
        ],
        repeat: layers,
        repeatLabel: layers > 1 ? `× ${layers} blocks (same structure, own weights)` : undefined,
        facts: [
          { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${h} = ${n(E / h)}` },
          { label: 'Start of training', tex: '\\alpha = 0 \\Rightarrow \\text{block}(x) = x' },
        ],
      },
    ],
  }
}

export function finalLayerInternals(N: number, gh: number, gw: number, E: number, p: number, Cout: number, get: Lookup): Internals {
  const T = gh * gw
  const x = [N, T, E]
  return {
    graphs: [
      {
        id: 'final',
        title: 'DiT final layer',
        subtitle: 'tokens become an image again: the inverse of the patch embedding',
        nodes: [
          node('x', 'x (tokens)', 'input', [x], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}'),
          node('c', 'c (timestep + class)', 'input', [[N, E]], [], 'c \\in \\mathbb{R}^{N \\times E}', 'The same conditioning vector as in the blocks.'),
          node('ada', 'SiLU, Linear (E → 2E)', 'linear', [[N, 2 * E]], linear(get, 'adaLN_modulation.1'), 'W\\,\\mathrm{SiLU}(c) + b', 'Only a scale and a shift here: there is no residual to gate.'),
          node('split', 'γ, β', 'split', [[N, E], [N, E]], [], '\\operatorname{chunk}_2'),
          node('norm', 'LayerNorm (no γ, β)', 'norm', [x], [], '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}'),
          node('mod', 'scale γ, shift β', 'elementwise', [x], [], '(1 + \\gamma) \\odot x + \\beta'),
          node('linear', 'Linear (E → p²·C_out)', 'linear', [[N, T, p * p * Cout]], linear(get, 'linear'), `W \\in \\mathbb{R}^{${n(p * p * Cout)} \\times ${n(E)}}`, `Each token predicts the ${p} × ${p} pixels of its own patch, for ${Cout} channels.`),
          node('unpatch', 'unpatchify', 'concat', [[N, Cout, gh * p, gw * p]], [], '(N, T, p^2 C_{out}) \\to (N, C_{out}, H, W)', 'Put the patches back in their place. Only a reshape.'),
          node('y', 'prediction', 'output', [[N, Cout, gh * p, gw * p]], [], '\\hat{\\varepsilon}_\\theta(x_t, t, y)', 'The predicted noise (and its variance when C_out is twice the input channels).'),
        ],
        edges: [...chain('x', 'norm', 'mod', 'linear', 'unpatch', 'y'), ...chain('c', 'ada', 'split', 'mod')],
        repeat: 1,
        facts: [{ label: 'Grid', tex: `T = ${n(T)} = ${n(gh)} \\times ${n(gw)}` }],
      },
    ],
  }
}
