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
        subtitle: 'A plain auto-encoder maps each image to one exact code. A VAE maps it to a small cloud of codes: it predicts the centre μ and the spread σ, then draws one point z at random inside. Neighbouring codes therefore decode to similar images, which makes it possible to generate new ones.',
        nodes: [
          node('h', 'h (encoder features)', 'input', [[N, F]], [], 'h \\in \\mathbb{R}^{N \\times F}', 'The features computed by the encoder, one vector of size F per image. Two separate linear layers read it.'),
          head('mu', 'μ head', 'fc_mu', '\\mu = h W_\\mu^\\top + b_\\mu', 'The centre of the cloud of codes for this image, one value per latent dimension.'),
          head('logvar', 'log σ² head', 'fc_logvar', '\\log \\sigma^2 = h W_\\sigma^\\top + b_\\sigma', 'The logarithm of the variance. A variance must be positive, but a linear layer can output any number; predicting the logarithm solves this.'),
          node('sigma', 'σ = exp(½ log σ²)', 'activation', [[N, Z]], [], '\\sigma = e^{\\frac{1}{2} \\log \\sigma^2}', 'Converts the log-variance into the standard deviation σ, the width of the cloud in each dimension.'),
          node('eps', 'ε ~ N(0, I)', 'input', [[N, Z]], [], '\\varepsilon \\sim \\mathcal{N}(0, I)', 'Random numbers drawn from a standard Gaussian (mean 0, variance 1), new at each pass. Because the randomness comes from outside, the network stays differentiable.'),
          node('scale', 'σ ⊙ ε', 'elementwise', [[N, Z]], [], '\\sigma \\odot \\varepsilon', 'Multiplies the noise by σ, so that it spreads exactly as much as the encoder predicted.'),
          node('add', 'μ + σ ⊙ ε', 'elementwise', [[N, Z]], [], 'z = \\mu + \\sigma \\odot \\varepsilon', 'Moves the scaled noise to the centre μ. Drawing z directly would block the gradients; with a sum and a product they reach both heads. This is the reparameterization trick.'),
          node('z', 'z', 'output', [[N, Z]], [], 'z \\sim \\mathcal{N}(\\mu, \\operatorname{diag}(\\sigma^2))', 'The latent code: one random point near μ. It is all that the decoder receives.'),
        ],
        edges: [...chain('h', 'mu', 'add'), ...chain('h', 'logvar', 'sigma', 'scale', 'add', 'z'), { from: 'eps', to: 'scale' }],
        repeat: 1,
        facts: [
          { label: 'Compression', tex: `${n(F)} \\to ${n(Z)}`, note: 'The F encoder features are reduced to the size z of the code.' },
          { label: 'KL term of the loss', tex: 'D_{KL} = -\\tfrac{1}{2} \\sum_j (1 + \\log\\sigma_j^2 - \\mu_j^2 - \\sigma_j^2)', note: 'Measures how far the cloud is from a standard Gaussian. It is 0 when μ = 0 and σ = 1, so it pulls all codes into the same region.' },
          { label: 'Generating new images', tex: 'z \\sim \\mathcal{N}(0, I) \\to \\text{decoder}', note: 'Draw z from a standard Gaussian and decode it. The encoder is not needed.' },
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
        subtitle: 'This layer gives images a vocabulary. A codebook holds a fixed list of learned vectors, and each position of the feature map is replaced by the closest one. The image is then described by a small grid of integers, as a sentence is by its words.',
        nodes: [
          node('ze', 'z_e (encoder grid)', 'input', [[N, D, H, W]], [], 'z_e \\in \\mathbb{R}^{N \\times D \\times H \\times W}', `The output of the encoder: ${H} × ${W} positions, each described by a vector of ${D} numbers.`),
          node('flat', 'one row per position', 'split', [[M, D]], [], '(N, D, H, W) \\to (N H W, D)', 'Rearranges the feature map into a table with one row per position, because each position is compared with the codebook separately.'),
          node('codebook', 'codebook', 'lookup', [[K, D]], [whole(req(get, 'embedding.weight'))], `e \\in \\mathbb{R}^{${n(K)} \\times ${n(D)}}`, `The vocabulary: ${K} learned vectors of size ${D}. These are the only parameters of the layer.`),
          node('dist', '‖z_e − e_k‖²', 'matmul', [[M, K]], [], 'd_{ik} = \\lVert z_i \\rVert^2 + \\lVert e_k \\rVert^2 - 2\\, z_i^\\top e_k', 'Computes the squared distance between each position and each of the K codebook vectors.'),
          node('argmin', 'argmin: code indices', 'elementwise', [[N, H, W]], [], 'k^*_i = \\arg\\min_k d_{ik}', 'Keeps the index of the closest codebook vector, one integer per position. This grid of integers is the compressed image. Choosing an index is not differentiable.'),
          node('pick', 'codebook[k*]', 'lookup', [[M, D]], [], 'z_{q,i} = e_{k^*_i}', 'Reads the chosen vectors from the same codebook, so there are no extra parameters.'),
          node('grid', 'z_q (quantized grid)', 'concat', [[N, D, H, W]], [], '(N H W, D) \\to (N, D, H, W)', 'Puts the chosen vectors back at their positions, to recover a feature map.'),
          node('ste', 'straight-through', 'residual', [[N, D, H, W]], [], 'z_e + \\operatorname{sg}[z_q - z_e]', 'The choice of the closest vector has no gradient, so the encoder could not learn. The straight-through trick solves this: the forward pass uses z_q, but the backward pass copies its gradient to z_e as if nothing had been replaced. Here sg means "stop gradient".'),
          node('out', 'output', 'output', [[N, D, H, W]], [], 'z_q \\in \\mathbb{R}^{N \\times D \\times H \\times W}', 'The same shape as the input, but each position can now take only K different values.'),
        ],
        edges: [
          ...chain('ze', 'flat', 'dist', 'argmin', 'pick', 'grid', 'ste', 'out'),
          { from: 'codebook', to: 'dist' },
          { from: 'codebook', to: 'pick' },
          { from: 'ze', to: 'ste', kind: 'residual', label: 'gradient copy' },
        ],
        repeat: 1,
        facts: [
          { label: 'Codebook parameters', tex: `K \\times D = ${n(K)} \\times ${n(D)} = ${n(K * D)}`, note: 'K vectors of D numbers each.' },
          { label: 'Integers per image', tex: `H \\cdot W = ${n(H)} \\cdot ${n(W)} = ${n(H * W)}`, note: 'One codebook index per position.' },
          { label: 'Bits per integer', tex: `\\lceil \\log_2 K \\rceil = ${Math.ceil(Math.log2(K))}`, note: 'Enough bits to tell K vectors apart.' },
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
    node('w', 'w (style)', 'input', [[N, wDim]], [], 'w \\in \\mathbb{R}^{N \\times d_w}', 'The style vector, which describes the look of the image to generate. The mapping network computes it, so its parameters are not counted here.'),
    node('affine', 'affine A', 'linear', [[N, Cin]], owned(whole(req(get, 'affine.weight')), whole(req(get, 'affine.bias'))), 's = w A^\\top + b_A', 'A linear layer that turns the style into one scale per input channel. A large scale makes the feature of that channel more visible.'),
    node('weight', 'shared kernels', 'lookup', [[Cout, Cin, k, k]], [whole(req(get, 'weight'))], `\\theta \\in \\mathbb{R}^{${n(Cout)} \\times ${n(Cin)} \\times ${k} \\times ${k}}`, 'The learned convolution weights. All images start from the same kernels, which the style then adjusts.'),
    node('mod', 'modulate', 'elementwise', [kernels], [], "\\theta'_{ijk} = s_i \\, \\theta_{ijk}", 'Multiplies the weights that read input channel i by its scale s_i. Each image has its own style, so it gets its own version of the kernels.'),
  ]
  const edges: InternalEdge[] = [...chain('w', 'affine', 'mod'), { from: 'weight', to: 'mod' }]
  let last = 'mod'
  const push = (x: InternalNode, from = last) => {
    nodes.push(x)
    edges.push({ from, to: x.id })
    last = x.id
  }
  if (s.demodulate)
    push(node('demod', 'demodulate', 'norm', [kernels], [], "\\theta''_{ijk} = \\frac{\\theta'_{ijk}}{\\sqrt{\\sum_{i,k} {\\theta'_{ijk}}^2 + \\varepsilon}}", 'Scaling the weights also changes the size of the output. Dividing each filter by its norm brings the variance back to about 1, without the artifacts that normalizing the image caused in the first StyleGAN.'))
  nodes.push(node('x', 'x (features)', 'input', [[N, Cin, H, W]], [], 'x \\in \\mathbb{R}^{N \\times C_{in} \\times H \\times W}', 'The feature maps produced by the previous layer.'))
  push(node('conv', `conv ${k}×${k}, one kernel per image`, 'matmul', [y], [], "y_n = x_n * \\theta''_n", 'An ordinary convolution, except that each image uses its own kernels. In code, the batch is handled as a single grouped convolution with one group per image.'))
  edges.push({ from: 'x', to: 'conv' })
  if (s.noise) {
    nodes.push(
      node('noise', 'noise ~ N(0, 1)', 'input', [[N, 1, H, W]], [], '\\eta \\sim \\mathcal{N}(0, 1)^{N \\times 1 \\times H \\times W}', 'One random value per pixel, the same for all channels. It gives the network a source of small random details, such as the position of hairs or pores.'),
      node('strength', 'B ⊙ noise', 'elementwise', [[N, 1, H, W]], [whole(req(get, 'noise_strength'))], 'B\\,\\eta,\\ B \\in \\mathbb{R}', 'One learned number B decides how visible the noise is in this layer. The network can set it to 0 and ignore the noise.'),
    )
    edges.push(...chain('noise', 'strength'))
  }
  if (s.noise || bias) {
    push(node('add', [s.noise && '+ noise', bias && '+ bias'].filter(Boolean).join(' '), 'elementwise', [y], owned(bias && whole(bias)), `y${s.noise ? ' + B\\eta' : ''}${bias ? ' + b' : ''}`, s.noise && bias ? 'Adds the scaled noise at each pixel, then one learned constant per output channel (the bias).' : bias ? 'Adds one learned constant per output channel.' : 'Adds the scaled noise at each pixel.'))
    if (s.noise) edges.push({ from: 'strength', to: 'add' })
  }
  if (s.activation) push(node('act', 'LeakyReLU(0.2)', 'activation', [y], [], '\\max(0.2\\,x, x)', 'Keeps positive values and multiplies negative ones by 0.2. Unlike ReLU, it still passes a gradient for negative values.'))
  push(node('out', 'output', 'output', [y], [], 'y \\in \\mathbb{R}^{N \\times C_{out} \\times H \\times W}', 'The styled feature maps, at the same height and width as the input.'))
  return {
    graphs: [
      {
        id: 'style',
        title: s.activation ? 'StyleGAN2 style block' : 'Modulated convolution',
        subtitle: 'The style vector w decides how strongly each feature appears in the generated image. Instead of rescaling the feature maps, this layer rescales the weights of the convolution, so each image is processed with kernels adapted to its own style.',
        nodes,
        edges,
        repeat: 1,
        facts: [
          { label: 'Scales per image', tex: `C_{in} = ${n(Cin)}`, note: 'One per input channel, computed from w.' },
          { label: 'Weights in memory after scaling', tex: `N \\cdot C_{out} \\cdot C_{in} \\cdot k^2 = ${n(N * Cout * Cin * k * k)}`, note: 'Each of the N images has its own kernels. They are computed values, not extra parameters.' },
        ],
      },
    ],
  }
}
