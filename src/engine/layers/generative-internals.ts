/**
 * Inside view of the VAE bottleneck, the VQ-VAE quantizer and the StyleGAN2 modulated convolution.
 *
 * Random noise (ε) and the style vector w are `input` nodes: they enter the layer from outside the
 * sequential chain and own no parameters.
 */
import { n } from '../tex'
import { chain, node, owned, req, whole, type Lookup } from '../internals'
import type { InternalEdge, InternalNode, Internals } from '../types'

export function vaeInternals(N: number, F: number, Z: number, get: Lookup): Internals {
  const head = (id: string, label: string, name: string, formula: string, note: string) =>
    node(id, label, 'linear', [[N, Z]], owned(whole(req(get, `${name}.weight`)), whole(req(get, `${name}.bias`))), formula, note)
  return {
    graphs: [
      {
        id: 'vae',
        title: 'VAE bottleneck',
        subtitle: 'the encoder predicts a distribution, then one point z is drawn from it',
        nodes: [
          node('h', 'h (encoder features)', 'input', [[N, F]], [], 'h \\in \\mathbb{R}^{N \\times F}', 'Output of the encoder, one vector per image.'),
          head('mu', 'μ head', 'fc_mu', '\\mu = h W_\\mu^\\top + b_\\mu', 'Centre of the Gaussian predicted for this image.'),
          head('logvar', 'log σ² head', 'fc_logvar', '\\log \\sigma^2 = h W_\\sigma^\\top + b_\\sigma', 'The log of the variance: the network may output any real number, and σ² stays positive.'),
          node('sigma', 'σ = exp(½ log σ²)', 'activation', [[N, Z]], [], '\\sigma = e^{\\frac{1}{2} \\log \\sigma^2}', 'Back from log-variance to standard deviation.'),
          node('eps', 'ε ~ N(0, I)', 'input', [[N, Z]], [], '\\varepsilon \\sim \\mathcal{N}(0, I)', 'Random noise, drawn again at each pass. It is an input, so no gradient has to go through the sampling.'),
          node('scale', 'σ ⊙ ε', 'elementwise', [[N, Z]], [], '\\sigma \\odot \\varepsilon', 'Noise stretched to the predicted width, one factor per latent dimension.'),
          node('add', 'μ + σ ⊙ ε', 'elementwise', [[N, Z]], [], 'z = \\mu + \\sigma \\odot \\varepsilon', 'Shift by the mean. Gradients reach μ and σ through this sum and product.'),
          node('z', 'z', 'output', [[N, Z]], [], 'z \\sim \\mathcal{N}(\\mu, \\operatorname{diag}(\\sigma^2))', 'The latent code read by the decoder.'),
        ],
        edges: [...chain('h', 'mu', 'add'), ...chain('h', 'logvar', 'sigma', 'scale', 'add', 'z'), { from: 'eps', to: 'scale' }],
        repeat: 1,
        facts: [
          { label: 'Compression', tex: `F \\to z:\\ ${n(F)} \\to ${n(Z)}` },
          { label: 'KL term of the loss', tex: 'D_{KL} = -\\tfrac{1}{2} \\sum_j (1 + \\log\\sigma_j^2 - \\mu_j^2 - \\sigma_j^2)' },
          { label: 'Generation', tex: 'z \\sim \\mathcal{N}(0, I) \\to \\text{decoder (encoder not used)}' },
        ],
      },
    ],
  }
}

export function vqInternals(N: number, D: number, H: number, W: number, K: number, get: Lookup): Internals {
  const M = N * H * W
  return {
    graphs: [
      {
        id: 'vq',
        title: 'Vector quantizer',
        subtitle: 'each position of the grid is replaced by the closest vector of a learned codebook',
        nodes: [
          node('ze', 'z_e (encoder grid)', 'input', [[N, D, H, W]], [], 'z_e \\in \\mathbb{R}^{N \\times D \\times H \\times W}', `${H} × ${W} positions, one ${D}-dimensional vector each.`),
          node('flat', 'one row per position', 'split', [[M, D]], [], '(N, D, H, W) \\to (N H W, D)', 'Channels last, then batch and positions are merged: every row is one vector to quantize.'),
          node('codebook', 'codebook', 'lookup', [[K, D]], [whole(req(get, 'embedding.weight'))], `e \\in \\mathbb{R}^{${n(K)} \\times ${n(D)}}`, `${K} learned vectors: the whole vocabulary of the latent space.`),
          node('dist', '‖z_e − e_k‖²', 'matmul', [[M, K]], [], 'd_{ik} = \\lVert z_i \\rVert^2 + \\lVert e_k \\rVert^2 - 2\\, z_i^\\top e_k', 'Squared distance from every position to every code.'),
          node('argmin', 'argmin: code indices', 'elementwise', [[N, H, W]], [], 'k^*_i = \\arg\\min_k d_{ik}', 'One integer per position: this discrete map is the compressed image. The choice has no gradient.'),
          node('pick', 'codebook[k*]', 'lookup', [[M, D]], [], 'z_{q,i} = e_{k^*_i}', 'Read the chosen rows of the codebook (no new parameters, same table).'),
          node('grid', 'z_q (quantized grid)', 'concat', [[N, D, H, W]], [], '(N H W, D) \\to (N, D, H, W)', 'Put the vectors back on the grid.'),
          node('ste', 'straight-through', 'residual', [[N, D, H, W]], [], 'z_e + \\operatorname{sg}[z_q - z_e]', 'Forward: equals z_q. Backward: the gradient is copied to z_e as if nothing had been rounded.'),
          node('out', 'output', 'output', [[N, D, H, W]], [], 'z_q \\in \\mathbb{R}^{N \\times D \\times H \\times W}', 'Same shape as the input, but only K different vectors are possible per position.'),
        ],
        edges: [
          ...chain('ze', 'flat', 'dist', 'argmin', 'pick', 'grid', 'ste', 'out'),
          { from: 'codebook', to: 'dist' },
          { from: 'codebook', to: 'pick' },
          { from: 'ze', to: 'ste', kind: 'residual', label: 'gradient copy' },
        ],
        repeat: 1,
        facts: [
          { label: 'Codebook', tex: `K \\times D = ${n(K)} \\times ${n(D)} = ${n(K * D)}` },
          { label: 'Indices per image', tex: `H \\cdot W = ${n(H)} \\cdot ${n(W)} = ${n(H * W)}` },
          { label: 'Bits per index', tex: `\\lceil \\log_2 K \\rceil = ${Math.ceil(Math.log2(K))}` },
        ],
      },
    ],
  }
}

export interface StyleSpec {
  N: number
  Cin: number
  Cout: number
  H: number
  W: number
  k: number
  wDim: number
  demodulate: boolean
  noise: boolean
  bias: boolean
  activation: boolean
}

export function styleInternals(s: StyleSpec, get: Lookup): Internals {
  const { N, Cin, Cout, H, W, k, wDim } = s
  const kernels = [N, Cout, Cin, k, k]
  const y = [N, Cout, H, W]
  const bias = get('bias')
  const nodes: InternalNode[] = [
    node('w', 'w (style)', 'input', [[N, wDim]], [], 'w \\in \\mathbb{R}^{N \\times d_w}', 'Style vector from the mapping network. It is a second input: the mapping network is not counted here.'),
    node('affine', 'affine A', 'linear', [[N, Cin]], owned(whole(req(get, 'affine.weight')), whole(req(get, 'affine.bias'))), 's = w A^\\top + b_A', 'Turns the style into one scale per input channel.'),
    node('weight', 'shared kernels', 'lookup', [[Cout, Cin, k, k]], [whole(req(get, 'weight'))], `\\theta \\in \\mathbb{R}^{${n(Cout)} \\times ${n(Cin)} \\times ${k} \\times ${k}}`, 'The learned convolution weights, common to all images.'),
    node('mod', 'modulate', 'elementwise', [kernels], [], "\\theta'_{ijk} = s_i \\, \\theta_{ijk}", 'Scale the weights of input channel i by s_i: each image of the batch gets its own kernels.'),
  ]
  const edges: InternalEdge[] = [...chain('w', 'affine', 'mod'), { from: 'weight', to: 'mod' }]
  let last = 'mod'
  const push = (x: InternalNode, from = last) => {
    nodes.push(x)
    edges.push({ from, to: x.id })
    last = x.id
  }
  if (s.demodulate)
    push(node('demod', 'demodulate', 'norm', [kernels], [], "\\theta''_{ijk} = \\frac{\\theta'_{ijk}}{\\sqrt{\\sum_{i,k} {\\theta'_{ijk}}^2 + \\varepsilon}}", 'Divide each output filter by its norm, so the output keeps unit variance. Replaces the AdaIN normalization of StyleGAN1.'))
  nodes.push(node('x', 'x (features)', 'input', [[N, Cin, H, W]], [], 'x \\in \\mathbb{R}^{N \\times C_{in} \\times H \\times W}', 'Output of the previous layer.'))
  push(node('conv', `conv ${k}×${k}, one kernel per image`, 'matmul', [y], [], "y_n = x_n * \\theta''_n", 'Implemented as one grouped convolution with groups = N.'))
  edges.push({ from: 'x', to: 'conv' })
  if (s.noise) {
    nodes.push(
      node('noise', 'noise ~ N(0, 1)', 'input', [[N, 1, H, W]], [], '\\eta \\sim \\mathcal{N}(0, 1)^{N \\times 1 \\times H \\times W}', 'One random value per pixel, shared by the channels: random details such as hair or pores.'),
      node('strength', 'B ⊙ noise', 'elementwise', [[N, 1, H, W]], [whole(req(get, 'noise_strength'))], 'B\\,\\eta,\\ B \\in \\mathbb{R}', 'A single learned number sets how much noise this layer uses.'),
    )
    edges.push(...chain('noise', 'strength'))
  }
  if (s.noise || bias) {
    push(node('add', [s.noise && '+ noise', bias && '+ bias'].filter(Boolean).join(' '), 'elementwise', [y], owned(bias && whole(bias)), `y${s.noise ? ' + B\\eta' : ''}${bias ? ' + b' : ''}`, bias ? 'The bias has one value per output channel.' : undefined))
    if (s.noise) edges.push({ from: 'strength', to: 'add' })
  }
  if (s.activation) push(node('act', 'LeakyReLU(0.2)', 'activation', [y], [], '\\max(0.2\\,x, x)', 'Non-linearity, element-wise.'))
  push(node('out', 'output', 'output', [y], [], 'y \\in \\mathbb{R}^{N \\times C_{out} \\times H \\times W}'))
  return {
    graphs: [
      {
        id: 'style',
        title: s.activation ? 'StyleGAN2 style block' : 'Modulated convolution',
        subtitle: 'the style w rescales the convolution weights, not the image',
        nodes,
        edges,
        repeat: 1,
        facts: [
          { label: 'Scales per image', tex: `C_{in} = ${n(Cin)}` },
          { label: 'Kernels after modulation', tex: `N \\cdot C_{out} \\cdot C_{in} \\cdot k^2 = ${n(N * Cout * Cin * k * k)}` },
        ],
      },
    ],
  }
}
