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
        subtitle: `A Transformer reads a list of vectors, not a grid of pixels. The image is therefore cut into ${p} × ${p} squares called patches, and each patch is turned into one vector of size E, called a token.`,
        nodes: [
          node('img', 'image or latent', 'input', [[N, C, H, W]], [], 'x \\in \\mathbb{R}^{N \\times C \\times H \\times W}', 'An image, or a latent: an image already compressed by a separate network.'),
          node('patches', `cut into ${p}×${p} patches`, 'split', [[N, C * p * p, gh, gw]], [], `\\frac{H}{p} \\times \\frac{W}{p} = ${n(gh)} \\times ${n(gw)}`, `The image is cut into a grid of ${gh} × ${gw} patches that do not overlap. Each one contains C·p² = ${C * p * p} numbers.`),
          node('proj', 'project each patch', 'linear', [[N, E, gh, gw]], linear(get, 'proj'), `e = W_p\\, \\text{patch} + b,\\ W_p \\in \\mathbb{R}^{${n(E)} \\times ${n(C * p * p)}}`, 'The same learned matrix turns every patch into a token of size E. In practice one Conv2d with kernel_size = stride = p cuts and projects in a single operation.'),
          node('seq', 'flatten the grid', 'concat', [[N, T, E]], [], '(N, E, H/p, W/p) \\to (N, T, E)', 'The rows of patches are placed end to end in one list. A Transformer does not know where each token came from, so a positional encoding must be added after this layer.'),
          node('tokens', 'tokens', 'output', [[N, T, E]], [], `T = \\frac{H W}{p^2} = ${n(T)}`, `A sequence of ${T} tokens with E features each, the format that a Transformer reads.`),
        ],
        edges: chain('img', 'patches', 'proj', 'seq', 'tokens'),
        repeat: 1,
        facts: [
          { label: 'Number of tokens', tex: `T = \\frac{${n(H)} \\cdot ${n(W)}}{${p}^2} = ${n(T)}`, note: 'Halving the patch size p gives 4 times more tokens, so finer detail.' },
          { label: 'Attention scores per head', tex: `T^2 = ${n(T * T)}`, note: 'Every token is compared with every other one. Halving p gives 4 times more tokens and 16 times more scores.' },
        ],
      },
    ],
  }
}

export function conditioningInternals(N: number, T: number, E: number, freq: number, classes: number, get: Lookup): Internals {
  const c = [N, E]
  const nodes: InternalNode[] = [
    node('t', 't (timestep)', 'input', [[N]], [], 't \\in \\{0, \\dots, T_{max}-1\\}^N', 'The step of the diffusion process, which says how much noise the image contains. The network needs it to remove the right amount.'),
    node('freq', 'sinusoids', 'elementwise', [[N, freq]], [], '[\\cos(t\\,\\omega_i),\\ \\sin(t\\,\\omega_i)],\\ \\omega_i = 10000^{-2i/d}', 'Evaluates sines and cosines of many frequencies at t, as positional encoding does. Close steps get similar vectors.'),
    node('fc1', 'Linear', 'linear', [c], linear(get, 't_embedder.mlp.0'), 'W_1\\, \\mathrm{PE}(t) + b_1', 'Mixes the sines and cosines into E learned features.'),
    node('act', 'SiLU', 'activation', [c], [], 'x\\,\\sigma(x)', 'A smooth version of ReLU. It lets the two linear layers learn more than a single one could.'),
    node('fc2', 'Linear', 'linear', [c], linear(get, 't_embedder.mlp.2'), 'W_2\\, h + b_2', 'Produces the vector that describes the noise level.'),
  ]
  const edges = chain('t', 'freq', 'fc1', 'act', 'fc2')
  if (classes > 0) {
    const table = req(get, 'y_embedder.embedding_table.weight')
    nodes.push(
      node('y', 'y (class label)', 'input', [[N]], [], `y \\in \\{0, \\dots, ${n(classes - 1)}\\}^N`, 'The class of the image to generate, as an integer, such as 281 for "tabby cat" in ImageNet.'),
      node('table', 'class table[y]', 'lookup', [c], [whole(table)], `W[y],\\ W \\in \\mathbb{R}^{${n(table.shape[0])} \\times ${n(E)}}`, table.shape[0] > classes ? 'Each class has one learned vector. The extra row means "no class": comparing the predictions with and without the class lets the sampler push the image towards it (classifier-free guidance).' : 'Each class has one learned vector, and the label selects its row.'),
      node('sum', 't + y', 'elementwise', [c], [], 'c = \\mathrm{MLP}(t) + W[y]', 'The two vectors have the same size, so a sum combines "how noisy" and "what to draw" into one vector c.'),
    )
    edges.push(...chain('y', 'table', 'sum'), { from: 'fc2', to: 'sum' })
  }
  nodes.push(
    node('c', 'c (conditioning)', 'output', [c], [], 'c \\in \\mathbb{R}^{N \\times E}', 'The conditioning vector. Every DiTBlock and the final layer read it to adjust how they normalize the tokens.'),
    node('x', 'x (tokens)', 'input', [[N, T, E]], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}', 'The image patches, one vector of size E each.'),
    node('out', 'x unchanged', 'output', [[N, T, E]], [], 'x', 'This layer does not change the tokens. They only pass through so that the next layer of the list receives them.'),
  )
  edges.push({ from: classes > 0 ? 'sum' : 'fc2', to: 'c' }, { from: 'x', to: 'out' })
  return { graphs: [{ id: 'conditioning', title: 'Timestep and class conditioning', subtitle: 'The blocks must know how noisy the image is and what it should show. This layer turns the step t and the class y into one vector c that all of them read. The tokens themselves pass through unchanged.', nodes, edges, repeat: 1 }] }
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
  const ln = (id: string) => node(id, 'LayerNorm (no γ, β)', 'norm', [x], [], '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}', 'Rescales each token to mean 0 and variance 1. An ordinary LayerNorm then applies a learned scale and shift; here they are computed from the condition c instead (adaptive LayerNorm, or adaLN).')
  const mod = (id: string, i: number) => node(id, `scale γ${i}, shift β${i}`, 'elementwise', [x], [], `(1 + \\gamma_${i}) \\odot x + \\beta_${i}`, 'Multiplies and shifts each feature with values computed from c. They are the same for all patches of an image, because the noise level and the class concern the whole image.')
  const gate = (id: string, i: number) => node(id, `gate α${i}`, 'elementwise', [x], [], `\\alpha_${i} \\odot x`, 'Multiplies the result of the branch by α, also computed from c. α starts at 0, so each block first returns its input unchanged and learns its effect gradually. This is the "Zero" in the name adaLN-Zero.')
  const add = (id: string) => node(id, '+ residual', 'residual', [x], [], 'x + \\alpha \\odot f(\\cdot)', 'Adds the input of the branch to its gated result. The branch only learns a correction to the tokens.')
  return {
    graphs: [
      {
        id: 'dit_block',
        title: 'DiT block (adaLN-Zero)',
        subtitle: 'A Transformer block for images: attention lets the patches exchange information, then an MLP processes each one. The condition c (noise level and class) does not enter as an extra token. It controls the scale γ, the shift β and the gate α of both branches, a method called adaLN-Zero.',
        nodes: [
          node('x', 'x (tokens)', 'input', [x], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}', 'The image as a list of T tokens, one per patch.'),
          node('c', 'c (timestep + class)', 'input', [c], [], 'c \\in \\mathbb{R}^{N \\times E}', 'The conditioning vector computed by the DiTConditioning layer. It is a second input, and every block receives the same one.'),
          node('silu', 'SiLU', 'activation', [c], [], 'x\\,\\sigma(x)', 'A non-linearity applied to c before the projection.'),
          node('ada', 'adaLN Linear (E → 6E)', 'linear', [[N, 6 * E]], linear(get, `${pre}adaLN_modulation.1`), `W c + b,\\ W \\in \\mathbb{R}^{${n(6 * E)} \\times ${n(E)}}`, `Computes the six control vectors from c. Its weights and biases start at 0, so the block starts as the identity. With 6E² weights it holds about ${Math.round((100 * (6 * E * E + 6 * E)) / (6 * E * E + 6 * E + 4 * E * E + 4 * E + 2 * E * F + F + E))} % of the parameters of the block.`, { gates: SIX }),
          node('split', 'γ₁ β₁ α₁ γ₂ β₂ α₂', 'split', Array.from({ length: 6 }, () => c), [], '\\operatorname{chunk}_6', 'Cuts the result into six vectors of size E: a scale γ, a shift β and a gate α for attention, then the same three for the MLP.', { gates: SIX }),
          ln('norm1'),
          mod('mod1', 1),
          node('attn', 'self-attention', 'block', [x], [], undefined, `Each of the ${T} patches compares itself with all the others, so distant parts of the image can agree. The ${h} heads do it in parallel, each with its own projections.`, { detail: attn }),
          gate('gate1', 1),
          add('add1'),
          ln('norm2'),
          mod('mod2', 2),
          node('mlp', 'MLP', 'block', [x], [], undefined, `A two-layer network that processes each patch separately. It expands the token from E to F = ${F} features, applies GELU, then returns to E.`, { detail: mlp }),
          gate('gate2', 2),
          add('add2'),
          node('y', 'output', 'output', [x], [], 'y \\in \\mathbb{R}^{N \\times T \\times E}', 'The same number of tokens and the same size, so blocks can be stacked.'),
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
          { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${h} = ${n(E / h)}`, note: 'The E features are shared between the heads, so each head works on d_k of them.' },
          { label: 'At training step 0', tex: '\\alpha = 0 \\Rightarrow \\text{block}(x) = x', note: 'Both gates are closed, so the block returns its input. A deep stack is easier to train from this neutral start.' },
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
        subtitle: 'This layer undoes the patch embedding. Each token predicts the values of its own patch, and the patches are then put back at their place in the image.',
        nodes: [
          node('x', 'x (tokens)', 'input', [x], [], 'x \\in \\mathbb{R}^{N \\times T \\times E}', 'The tokens produced by the last DiT block, one per patch.'),
          node('c', 'c (timestep + class)', 'input', [[N, E]], [], 'c \\in \\mathbb{R}^{N \\times E}', 'The same conditioning vector (noise level and class) that the blocks received.'),
          node('ada', 'SiLU, Linear (E → 2E)', 'linear', [[N, 2 * E]], linear(get, 'adaLN_modulation.1'), 'W\\,\\mathrm{SiLU}(c) + b', 'Computes a scale γ and a shift β from c. There is no gate α here, because this layer has no residual sum.'),
          node('split', 'γ, β', 'split', [[N, E], [N, E]], [], '\\operatorname{chunk}_2', 'Cuts the result into the scale γ and the shift β, of size E each.'),
          node('norm', 'LayerNorm (no γ, β)', 'norm', [x], [], '\\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}', 'Rescales each token to mean 0 and variance 1. The scale and shift come from c in the next step.'),
          node('mod', 'scale γ, shift β', 'elementwise', [x], [], '(1 + \\gamma) \\odot x + \\beta', 'Multiplies and shifts each feature according to the noise level and the class.'),
          node('linear', 'Linear (E → p²·C_out)', 'linear', [[N, T, p * p * Cout]], linear(get, 'linear'), `W \\in \\mathbb{R}^{${n(p * p * Cout)} \\times ${n(E)}}`, `Each token predicts all the values of its own patch: ${p} × ${p} positions for ${Cout} channels, so ${p * p * Cout} numbers.`),
          node('unpatch', 'unpatchify', 'concat', [[N, Cout, gh * p, gw * p]], [], '(N, T, p^2 C_{out}) \\to (N, C_{out}, H, W)', 'Puts every patch back at its place in the image. This only reorders the numbers, so there is nothing to learn.'),
          node('y', 'prediction', 'output', [[N, Cout, gh * p, gw * p]], [], '\\hat{\\varepsilon}_\\theta(x_t, t, y)', 'The predicted noise. When C_out is twice the number of input channels, the second half is the predicted variance, which tells the sampler how uncertain this step is.'),
        ],
        edges: [...chain('x', 'norm', 'mod', 'linear', 'unpatch', 'y'), ...chain('c', 'ada', 'split', 'mod')],
        repeat: 1,
        facts: [{ label: 'Grid of patches', tex: `T = ${n(T)} = ${n(gh)} \\times ${n(gw)}`, note: 'The list of T tokens is arranged again in rows and columns.' }],
      },
    ],
  }
}
