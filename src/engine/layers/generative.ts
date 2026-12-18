/**
 * Generative building blocks: VAEBottleneck, VectorQuantizer, ModulatedConv2d, StyleBlock.
 *
 * VAE      Kingma & Welling 2014: two Linear heads (μ, log σ²), then z = μ + σ ⊙ ε.
 * VQ-VAE   van den Oord et al. 2017: codebook K × D, nearest neighbour, straight-through gradient.
 * StyleGAN2 Karras et al. 2020, parameter names of stylegan2-ada-pytorch: SynthesisLayer =
 *   affine (w → C_in, with bias) + weight (C_out, C_in, k, k) + noise_strength (1) + bias (C_out).
 *   The official code also stores one fixed noise image per layer (buffer `noise_const`); noise is
 *   considered random here and is not counted.
 * Checked against hand-written torch modules: scripts/torch_generative.py.
 */
import { group, n, rankMismatch, shapeTex } from '../tex'
import { lookup } from '../internals'
import { styleInternals, vaeInternals, vqInternals } from './generative-internals'
import { DimensionError, type ComputeResult, type ExplainStep, type LayerDef, type ParamDef, type ParamValue, type Shape } from '../types'

/* ------------------------------- VAEBottleneck ------------------------------- */

const vaeBottleneck: LayerDef = {
  type: 'VAEBottleneck',
  label: 'VAEBottleneck',
  category: 'classic',
  description: 'Encodes each image as a small cloud of codes (centre μ, spread σ) and draws one code z from it, which lets the decoder generate new images. Shapes: (N, F) → (N, z).',
  params: [{ key: 'latent_dim', label: 'latent_dim', kind: 'int', default: 20, min: 1, help: 'Size z of the code that summarizes an image. Two linear layers output z values each, one for the centre μ and one for the spread σ.' }],
  compute(input, p): ComputeResult {
    if (input.length !== 2) throw new DimensionError(rankMismatch('VAEBottleneck', '2', '(N, F)', input) + (input.length > 2 ? ' Add a Flatten layer before it.' : ''))
    const [N, F] = input
    const Z = p.latent_dim as number
    const params = ['fc_mu', 'fc_logvar'].flatMap((h) => [group(`${h}.weight`, 'weight', [Z, F]), group(`${h}.bias`, 'bias', [Z])])
    const head = Z * F + Z
    return {
      output: [N, Z],
      params,
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Two linear layers (heads) read the same features: one gives μ, the other log σ²', formula: '(N, F) \\to (N, z),\\ (N, z)', substitution: `${shapeTex(input)} \\to`, result: `${shapeTex([N, Z])},\\ ${shapeTex([N, Z])}` },
            { label: 'Output: one sample z per image', formula: '(N, z)', result: shapeTex([N, Z]) },
          ],
        },
        {
          title: 'Reparameterization trick',
          steps: [
            { label: 'Goal: draw a random code z around the centre μ, with spread σ', formula: 'z \\sim q(z \\mid x) = \\mathcal{N}(\\mu, \\operatorname{diag}(\\sigma^2))' },
            { label: 'Equivalent form: draw a standard noise ε first, then scale and shift it', formula: 'z = \\mu + \\sigma \\odot \\varepsilon,\\quad \\varepsilon \\sim \\mathcal{N}(0, I),\\quad \\sigma = e^{\\frac{1}{2}\\log\\sigma^2}' },
            { label: 'Why it matters: z now has a gradient with respect to μ and σ, so both heads can learn', formula: '\\frac{\\partial z}{\\partial \\mu} = 1,\\quad \\frac{\\partial z}{\\partial \\sigma} = \\varepsilon' },
          ],
        },
        {
          title: 'Training loss (negative ELBO)',
          steps: [
            { label: 'Two goals: rebuild the image x from its code z, and keep the codes close to a standard Gaussian', formula: '\\mathcal{L} = -\\mathbb{E}_{q(z \\mid x)}[\\log p(x \\mid z)] + D_{KL}(q(z \\mid x) \\,\\Vert\\, \\mathcal{N}(0, I))' },
            { label: 'The second goal (KL divergence), computed exactly from μ and σ', formula: 'D_{KL} = -\\frac{1}{2} \\sum_{j=1}^{z} \\left(1 + \\log \\sigma_j^2 - \\mu_j^2 - \\sigma_j^2\\right)' },
            { label: 'Why it matters: the codes fill the region around 0, so a random z from that region decodes to a plausible image', formula: 'z \\sim \\mathcal{N}(0, I) \\to \\text{decoder}' },
          ],
        },
        {
          title: 'Parameters',
          steps: [
            { label: 'One head', formula: 'F \\times z + z', substitution: `${n(F)} \\times ${n(Z)} + ${n(Z)}`, result: n(head) },
            { label: 'Sampling', formula: '\\text{none}', result: '0' },
            { label: 'Total: heads μ and log σ²', formula: '2\\,(F z + z)', substitution: `2 \\times ${n(head)}`, result: n(2 * head) },
          ],
        },
      ],
      internals: vaeInternals(N, F, Z, lookup(params)),
    }
  },
}

/* ------------------------------ VectorQuantizer ------------------------------ */

const vectorQuantizer: LayerDef = {
  type: 'VectorQuantizer',
  label: 'VectorQuantizer',
  category: 'classic',
  description: 'Replaces the vector at each position by the closest of K learned vectors, so an image becomes a small grid of integers. The shape (N, D, H, W) does not change.',
  params: [
    { key: 'num_embeddings', label: 'num_embeddings', kind: 'int', default: 512, min: 1, help: 'Number K of vectors in the codebook, the vocabulary used to describe an image. More vectors keep more detail but cost more parameters.' },
    { key: 'embedding_dim', label: 'embedding_dim', kind: 'int', default: 64, min: 1, help: 'Size D of a codebook vector. It must equal the number of input channels, because the two are compared.' },
    { key: 'commitment_cost', label: 'commitment_cost', kind: 'float', default: 0.25, min: 0, help: 'Weight β of the loss term that keeps the encoder output close to the vector it chose. It has no effect on shapes or parameters.' },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 4) throw new DimensionError(rankMismatch('VectorQuantizer', '4', '(N, D, H, W)', input))
    const [N, C, H, W] = input
    const K = p.num_embeddings as number
    const D = p.embedding_dim as number
    if (C !== D) {
      throw new DimensionError(`The input has ${C} channels but the codebook vectors have embedding_dim = ${D}: distances need equal sizes. Set embedding_dim to ${C}, or add a Conv2d with out_channels = ${D} and kernel_size = 1 before this layer.`)
    }
    const params = [group('embedding.weight', 'weight', [K, D])]
    const bits = Math.ceil(Math.log2(K))
    return {
      output: [...input],
      params,
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Vectors to quantize', formula: 'N \\cdot H \\cdot W \\text{ vectors of size } D', substitution: `${n(N)} \\cdot ${n(H)} \\cdot ${n(W)}`, result: n(N * H * W) },
            { label: 'The compressed image: one integer from 0 to K − 1 per position', formula: '(N, H, W)', result: shapeTex([N, H, W]) },
            { label: 'Output (shape preserved)', formula: '(N, D, H, W)', result: shapeTex(input) },
          ],
        },
        {
          title: 'Quantization',
          steps: [
            { label: 'Each encoder vector z_e is replaced by the codebook vector e_k at the smallest distance', formula: 'z_q = e_{k^*},\\quad k^* = \\arg\\min_k \\lVert z_e - e_k \\rVert_2' },
            { label: 'Choosing the closest vector has no gradient, so the gradient of z_q is copied to z_e (straight-through estimator)', formula: 'z_q \\leftarrow z_e + \\operatorname{sg}[z_q - z_e] \\ \\Rightarrow\\ \\nabla_{z_e} \\mathcal{L} = \\nabla_{z_q} \\mathcal{L}' },
            { label: 'Information per image', formula: 'H \\cdot W \\cdot \\lceil \\log_2 K \\rceil', substitution: `${n(H)} \\cdot ${n(W)} \\cdot ${bits}`, result: `${n(H * W * bits)}\\ \\text{bits}` },
          ],
        },
        {
          title: 'Training loss',
          steps: [
            { label: 'Three goals: rebuild the image, move the codebook towards the encoder, and keep the encoder near its choice', formula: '\\mathcal{L} = \\lVert x - \\hat{x} \\rVert^2 + \\lVert \\operatorname{sg}[z_e] - e \\rVert^2 + \\beta \\lVert z_e - \\operatorname{sg}[e] \\rVert^2' },
            { label: 'Weight β of the third goal. The sign sg means "treat as a constant": no gradient passes through it', formula: '\\beta', result: String(p.commitment_cost) },
            { label: 'To generate new images, a second model must learn which grids of integers are plausible', formula: 'p(k^*_1, \\dots, k^*_{HW}) \\text{, e.g. PixelCNN or a Transformer}' },
          ],
        },
        {
          title: 'Parameters',
          steps: [{ label: 'Codebook', formula: 'K \\times D', substitution: `${n(K)} \\times ${n(D)}`, result: n(K * D) }],
        },
      ],
      internals: vqInternals(N, D, H, W, K, lookup(params)),
    }
  },
}

/* ------------------------- ModulatedConv2d / StyleBlock ------------------------ */

const styleParams = (out: number, k: number): ParamDef[] => [
  { key: 'out_channels', label: 'out_channels', kind: 'int', default: out, min: 1, help: 'Number of filters, so also the number of channels of the output (C_out).' },
  { key: 'kernel_size', label: 'kernel_size', kind: 'int', default: k, min: 1, help: 'Side k of the filters. It must be odd, so that the padding (k − 1) / 2 keeps H and W.' },
  { key: 'w_dim', label: 'w_dim', kind: 'int', default: 512, min: 1, help: 'Size of the style vector w, a second input computed by the mapping network. One linear layer turns it into a scale per input channel.' },
]

interface StyleOptions {
  demodulate: boolean
  noise: boolean
  bias: boolean
  activation: boolean
}

function computeStyle(type: string, input: Shape, p: Record<string, ParamValue>, o: StyleOptions): ComputeResult {
  if (input.length !== 4) throw new DimensionError(rankMismatch(type, '4', '(N, C, H, W)', input))
  const [N, Cin, H, W] = input
  const Cout = p.out_channels as number
  const k = p.kernel_size as number
  const wDim = p.w_dim as number
  if (k % 2 === 0) throw new DimensionError(`kernel_size = ${k} must be odd: the padding (k − 1) / 2 keeps H and W. Use ${k + 1}.`)
  const params = [
    group('affine.weight', 'weight', [Cin, wDim]),
    group('affine.bias', 'bias', [Cin]),
    group('weight', 'weight', [Cout, Cin, k, k]),
    ...(o.noise ? [group('noise_strength', 'weight', [])] : []),
    ...(o.bias ? [group('bias', 'bias', [Cout])] : []),
  ]
  const output = [N, Cout, H, W]
  const affine = wDim * Cin + Cin
  const conv = Cout * Cin * k * k
  const total = params.reduce((a, g) => a + g.count, 0)
  const mechanism: ExplainStep[] = [
    { label: 'A linear layer A turns the style w into one scale s per input channel', formula: 's = A\\,w + b_A,\\quad s \\in \\mathbb{R}^{C_{in}}' },
    { label: 'Modulation: multiply the weights that read input channel i by s_i (j is the filter, k the position in the kernel)', formula: "\\theta'_{ijk} = s_i \\cdot \\theta_{ijk}" },
    o.demodulate
      ? { label: 'Demodulation: divide each filter by its norm, so the scales do not make the output grow or shrink', formula: "\\theta''_{ijk} = \\theta'_{ijk} \\Big/ \\sqrt{\\textstyle\\sum_{i,k} {\\theta'_{ijk}}^2 + \\varepsilon}" }
      : { label: 'Demodulation: switched off here, as in the layer that converts features to RGB', formula: '\\text{none (as in toRGB)}' },
  ]
  const filtered = `x * \\theta${o.demodulate ? "''" : "'"}${o.noise ? ' + B\\,\\eta' : ''}${o.bias ? ' + b' : ''}`
  const transformed = o.activation ? `\\mathrm{LeakyReLU}_{0.2}(${filtered})` : filtered
  mechanism.push({
    label: 'Output computation',
    formula: `y = ${transformed}${o.noise ? ',\\quad \\eta \\sim \\mathcal{N}(0, 1)' : ''}`,
  })
  return {
    output,
    params,
    explain: [
      {
        title: 'Dimensions',
        steps: [
          { label: 'Padding that keeps H and W', formula: 'p = (k - 1) / 2', substitution: `(${k} - 1) / 2`, result: n((k - 1) / 2) },
          { label: 'Second input: style vector', formula: '(N, d_w)', result: shapeTex([N, wDim]) },
          { label: 'Output', formula: '(N, C_{out}, H, W)', result: shapeTex(output) },
        ],
      },
      { title: 'Style modulation', steps: mechanism },
      {
        title: 'Parameters',
        steps: [
          { label: 'Affine map A (w → scales)', formula: 'd_w \\times C_{in} + C_{in}', substitution: `${n(wDim)} \\times ${n(Cin)} + ${n(Cin)}`, result: n(affine) },
          { label: 'Convolution weights', formula: 'C_{out} \\times C_{in} \\times k^2', substitution: `${n(Cout)} \\times ${n(Cin)} \\times ${k}^2`, result: n(conv) },
          ...(o.noise ? [{ label: 'Noise strength B', formula: '1', result: '1' }] : []),
          { label: 'Bias', formula: o.bias ? 'C_{out}' : '\\text{none}', result: o.bias ? n(Cout) : '0' },
          { label: 'Total', formula: '\\text{sum}', substitution: `${n(affine)} + ${n(conv)}${o.noise ? ' + 1' : ''}${o.bias ? ` + ${n(Cout)}` : ''}`, result: n(total) },
        ],
      },
    ],
    internals: styleInternals({ N, Cin, Cout, H, W, k, wDim, ...o }, lookup(params)),
  }
}

const modulatedConv2d: LayerDef = {
  type: 'ModulatedConv2d',
  label: 'ModulatedConv2D',
  category: 'conv',
  description: 'A convolution whose weights are rescaled for each image by a style vector w (StyleGAN2). With kernel_size 1 and demodulate off, it is the layer that converts features to RGB.',
  params: [
    ...styleParams(3, 1),
    { key: 'demodulate', label: 'demodulate', kind: 'bool', default: false, help: 'Divides each filter by its norm after the style has rescaled it, so the output keeps a steady size. StyleGAN2 switches it off in the layer that outputs RGB.' },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ],
  compute: (input, p) => computeStyle('ModulatedConv2d', input, p, { demodulate: Boolean(p.demodulate), noise: false, bias: Boolean(p.bias), activation: false }),
}

const styleBlock: LayerDef = {
  type: 'StyleBlock',
  label: 'StyleBlock',
  category: 'conv',
  description: 'The building block of a StyleGAN2 generator: a convolution adjusted by the style vector w, then random noise for fine details, a bias and LeakyReLU. H and W do not change.',
  params: [...styleParams(512, 3), { key: 'noise', label: 'noise', kind: 'bool', default: true, help: 'Adds a random value to every pixel, multiplied by one learned number. It lets the generator create small random details such as hair or pores.' }],
  compute: (input, p) => computeStyle('StyleBlock', input, p, { demodulate: true, noise: Boolean(p.noise), bias: true, activation: true }),
}

export const generativeLayers: LayerDef[] = [vaeBottleneck, vectorQuantizer, modulatedConv2d, styleBlock]
