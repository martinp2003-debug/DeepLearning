/**
 * Generative architectures: they learn the data distribution to create new samples.
 * Three families: auto-encoders (reconstruct), GANs (compete), diffusion / flow matching (denoise).
 * Totals are checked against torch: same models in tests/fixtures/torch.json.
 */
import type { Architecture } from '@/engine'
import type { Preset } from './types'

type Layer = Architecture['layers'][number]

const layer = (id: string, type: string, params: Layer['params'] = {}): Layer => ({ id, type, params })
const conv = (id: string, out_channels: number, kernel_size: number, stride = 1, padding = 0, bias = true) =>
  layer(id, 'Conv2d', { out_channels, kernel_size, stride, padding, bias })
const deconv = (id: string, out_channels: number, kernel_size: number, stride = 1, padding = 0, extra: Layer['params'] = {}) =>
  layer(id, 'ConvTranspose2d', { out_channels, kernel_size, stride, padding, ...extra })
const relu = (id: string) => layer(id, 'ReLU')
const leaky = (id: string) => layer(id, 'LeakyReLU', { negative_slope: 0.2 })
const linear = (id: string, out_features: number) => layer(id, 'Linear', { out_features })

const arch = (name: string, input: number[], layers: Layer[]): Architecture => ({ version: 1, name, framework: 'pytorch', input, layers })

/* ---------- auto-encoders ---------- */

const mnistEncoder = () => [conv('enc_conv1', 16, 3, 2, 1), relu('enc_relu1'), conv('enc_conv2', 32, 3, 2, 1), relu('enc_relu2'), layer('flatten', 'Flatten')]
const mnistDecoder = () => [
  linear('dec_fc', 1568),
  relu('dec_relu1'),
  layer('reshape', 'Reshape', { shape: [32, 7, 7] }),
  deconv('dec_conv1', 16, 3, 2, 1, { output_padding: 1 }),
  relu('dec_relu2'),
  deconv('dec_conv2', 1, 3, 2, 1, { output_padding: 1 }),
  layer('sigmoid', 'Sigmoid'),
]

export const aeMnist = arch('Auto-encoder (MNIST)', [64, 1, 28, 28], [...mnistEncoder(), linear('bottleneck', 32), ...mnistDecoder()])
export const vaeMnist = arch('VAE (MNIST)', [64, 1, 28, 28], [...mnistEncoder(), layer('vae', 'VAEBottleneck', { latent_dim: 20 }), ...mnistDecoder()])
export const vqvae = arch('VQ-VAE', [8, 3, 64, 64], [
  conv('enc_conv1', 128, 4, 2, 1), relu('enc_relu1'),
  conv('enc_conv2', 256, 4, 2, 1), relu('enc_relu2'),
  conv('to_codes', 64, 1),
  layer('vq', 'VectorQuantizer', { num_embeddings: 512, embedding_dim: 64, commitment_cost: 0.25 }),
  conv('dec_conv1', 256, 3, 1, 1), relu('dec_relu1'),
  deconv('dec_conv2', 128, 4, 2, 1), relu('dec_relu2'),
  deconv('dec_conv3', 3, 4, 2, 1),
])

/* ---------- GANs ---------- */

/** PyTorch DCGAN tutorial, nz = 100, ngf = 64. */
export const dcganGenerator = arch('DCGAN generator', [16, 100, 1, 1], [
  ...[512, 256, 128, 64].flatMap((c, i) => [
    deconv(`deconv${i + 1}`, c, 4, i === 0 ? 1 : 2, i === 0 ? 0 : 1, { bias: false }),
    layer(`bn${i + 1}`, 'BatchNorm2d'),
    relu(`relu${i + 1}`),
  ]),
  deconv('deconv5', 3, 4, 2, 1, { bias: false }),
  layer('tanh', 'Tanh'),
])

const critic = (norm: (id: string) => Layer) => [
  conv('conv1', 64, 4, 2, 1, false), leaky('lrelu1'),
  ...[128, 256, 512].flatMap((c, i) => [conv(`conv${i + 2}`, c, 4, 2, 1, false), norm(`norm${i + 2}`), leaky(`lrelu${i + 2}`)]),
  conv('score', 1, 4, 1, 0, false),
]
const batchNorm = (id: string) => layer(id, 'BatchNorm2d')

export const dcganDiscriminator = arch('DCGAN discriminator', [16, 3, 64, 64], [...critic(batchNorm), layer('sigmoid', 'Sigmoid')])
export const wganCritic = arch('WGAN critic', [16, 3, 64, 64], critic(batchNorm))
export const wganGpCritic = arch('WGAN-GP critic', [16, 3, 64, 64], critic((id) => layer(id, 'InstanceNorm2d', { affine: true })))

export const styleganMapping = arch('StyleGAN mapping network', [16, 512],
  Array.from({ length: 8 }, (_, i) => [linear(`fc${i + 1}`, 512), leaky(`lrelu${i + 1}`)]).flat())

/** Resolution 64 → 128 of StyleGAN2 config F (512 → 256 channels). */
export const styleganSynthesisBlock = arch('StyleGAN2 synthesis block', [4, 512, 64, 64], [
  layer('upsample', 'Upsample', { scale_factor: 2, mode: 'bilinear' }),
  layer('style1', 'StyleBlock', { out_channels: 256, kernel_size: 3, w_dim: 512 }),
  layer('style2', 'StyleBlock', { out_channels: 256, kernel_size: 3, w_dim: 512 }),
  layer('to_rgb', 'ModulatedConv2d', { out_channels: 3, kernel_size: 1, w_dim: 512, demodulate: false }),
])

/* ---------- diffusion ---------- */

const dit = (name: string, E: number, depth: number, heads: number) =>
  arch(name, [2, 4, 32, 32], [
    layer('patch_embed', 'PatchEmbed', { patch_size: 2, embed_dim: E }),
    layer('pos_embed', 'PositionalEncoding', { max_len: 256, learned: false }),
    layer('conditioning', 'DiTConditioning', { num_classes: 1000 }),
    layer('blocks', 'DiTBlock', { num_layers: depth, num_heads: heads, mlp_ratio: 4 }),
    layer('final', 'DiTFinalLayer', { patch_size: 2, out_channels: 8 }),
  ])

export const ditS2 = dit('DiT-S/2', 384, 12, 6)
export const ditXl2 = dit('DiT-XL/2', 1152, 28, 16)

/** Stable Diffusion v1.5: the defaults of UNet2D and ControlNet, written out so that students can edit them. */
const sd15 = {
  block_out_channels: [320, 640, 1280, 1280], layers_per_block: 2, attention_levels: [1, 1, 1, 0],
  cross_attention_dim: 768, context_length: 77, num_heads: 8, norm_num_groups: 32,
}
export const ldmUnet = arch('Stable Diffusion v1.5 U-Net', [1, 4, 64, 64], [layer('unet', 'UNet2D', sd15)])
export const controlnetSd15 = arch('ControlNet (Stable Diffusion v1.5)', [1, 4, 64, 64], [
  layer('controlnet', 'ControlNet', { ...sd15, conditioning_channels: 3, hint_channels: [16, 32, 96, 256] }),
])

const GAN_LOSS = '\\min_G \\max_D\\ \\mathbb{E}[\\log D(x)] + \\mathbb{E}[\\log(1 - D(G(z)))]'
const NOISE_LOSS = '\\min_\\theta\\ \\mathbb{E}\\,\\lVert \\varepsilon - \\varepsilon_\\theta(x_t, t, c) \\rVert^2'
const AE = 'Generative · auto-encoders'
const GAN = 'Generative · GANs'
const DIFFUSION = 'Generative · diffusion'

export const generativePresets: Preset[] = [
  {
    id: 'ae-mnist', name: 'Auto-encoder (MNIST)', group: AE, architecture: aeMnist,
    description: 'Compresses a digit to 32 numbers (Enc), then rebuilds it (Dec); training minimizes the difference with the original. It learns to reconstruct, not to generate, because nothing says which codes correspond to a real digit.',
    objective: '\\min\\ \\lVert x - \\mathrm{Dec}(\\mathrm{Enc}(x)) \\rVert^2',
  },
  {
    id: 'vae-mnist', name: 'VAE (MNIST)', group: AE, architecture: vaeMnist,
    description: 'The encoder describes each digit as a small cloud of codes, with centre μ and spread σ, and draws one at random. The second term of the loss (D_KL) pulls all clouds towards the same standard Gaussian, so decoding random noise gives new digits.',
    objective: '\\min\\ \\lVert x - \\hat{x} \\rVert^2 + D_{KL}(\\mathcal{N}(\\mu, \\sigma^2) \\Vert \\mathcal{N}(0, I))',
  },
  {
    id: 'vqvae', name: 'VQ-VAE (simplified)', group: AE, architecture: vqvae,
    description: 'Describes a 64×64 image with a 16×16 grid of integers, each one pointing to one of 512 learned vectors, as a sentence is made of words. In the loss, sg means "treat as a constant" and β is the weight of the last term. The residual blocks of the paper are left out.',
    objective: '\\lVert x - \\hat{x} \\rVert^2 + \\lVert \\mathrm{sg}[z_e] - e \\rVert^2 + \\beta \\lVert z_e - \\mathrm{sg}[e] \\rVert^2',
  },
  {
    id: 'dcgan-generator', name: 'DCGAN generator', group: GAN, architecture: dcganGenerator,
    description: 'Turns 100 random numbers z into a 64×64 colour image, doubling its size with transposed convolutions. In the objective, the generator G tries to fool the discriminator D, which tries not to be fooled. It has 3 576 704 parameters.',
    objective: GAN_LOSS,
  },
  {
    id: 'dcgan-discriminator', name: 'DCGAN discriminator', group: GAN, architecture: dcganDiscriminator,
    description: 'The opponent of the generator: it reads an image and gives the probability that it is real. It is only needed during training, to show the generator what still looks fake. It has 2 765 568 parameters.',
    objective: GAN_LOSS,
  },
  {
    id: 'wgan-critic', name: 'WGAN critic', group: GAN, architecture: wganCritic,
    description: 'Gives a free score instead of a probability. The gap between the scores of real and fake images measures how far apart they are (Wasserstein distance), which gives useful gradients even when the fakes are bad. The score must not change too fast with the image (1-Lipschitz), so the weights are kept small.',
    objective: '\\max_{\\lVert D \\rVert_L \\le 1}\\ \\mathbb{E}[D(x)] - \\mathbb{E}[D(G(z))]',
  },
  {
    id: 'wgan-gp-critic', name: 'WGAN-GP critic', group: GAN, architecture: wganGpCritic,
    description: 'Improves WGAN: instead of limiting the weights, the loss adds a penalty, of weight λ, when the gradient of the score is not close to 1. It is measured on x̂, a blend of a real and a fake image. BatchNorm would mix the images of a batch, so InstanceNorm replaces it.',
    objective: '\\mathbb{E}[D(G(z))] - \\mathbb{E}[D(x)] + \\lambda\\,\\mathbb{E}(\\lVert \\nabla_{\\hat{x}} D(\\hat{x}) \\rVert_2 - 1)^2',
  },
  {
    id: 'stylegan-mapping', name: 'StyleGAN mapping network', group: GAN, architecture: styleganMapping,
    description: 'Eight linear layers turn the random vector z into a style vector w. In w, attributes such as age or hair colour are better separated, so one can be changed without altering the others.',
    objective: 'w = f(z),\\quad z \\sim \\mathcal{N}(0, I)',
  },
  {
    id: 'stylegan-synthesis-block', name: 'StyleGAN2 block (simplified)', group: GAN, architecture: styleganSynthesisBlock,
    description: 'One step of the StyleGAN2 generator, which enlarges the image from 64×64 to 128×128. The style w, a second input, is turned into scales s that adjust the convolution weights θ for each image. The sum of the RGB images of all blocks is left out.',
    objective: "\\theta'' = \\mathrm{demod}(s \\cdot \\theta),\\quad s = A\\,w",
  },
  {
    id: 'dit-s2', name: 'DiT-S/2', group: DIFFUSION, architecture: ditS2,
    description: 'Removes noise with a Transformer instead of a U-Net. The compressed image (a 4×32×32 latent) is cut into 256 patches that exchange information through attention. The network learns to predict the noise ε that was added. It has 32 865 056 learned parameters.',
    objective: NOISE_LOSS,
  },
  {
    id: 'dit-xl2', name: 'DiT-XL/2', group: DIFFUSION, architecture: ditXl2,
    description: 'The large version of DiT: 28 blocks and vectors of size 1152, for the same 256 patches as DiT-S/2. It has 674 834 720 learned parameters, 20 times more than DiT-S/2, with exactly the same input and output.',
    objective: NOISE_LOSS,
  },
  {
    id: 'ldm-sd15-unet', name: 'SD v1.5 U-Net', group: DIFFUSION, architecture: ldmUnet,
    description: 'The core of Stable Diffusion: it predicts the noise ε in a compressed image, guided by a text. Working on a 4×64×64 latent instead of 3×512×512 pixels makes it affordable. The network that compresses the image and the one that encodes the text are separate. This part has 859 520 964 parameters.',
    objective: NOISE_LOSS,
  },
  {
    id: 'controlnet-sd15', name: 'SD v1.5 ControlNet', group: DIFFUSION, architecture: controlnetSd15,
    description: 'Makes Stable Diffusion follow a drawing, a pose or a depth map. The original U-Net (weights Θ) is frozen; a copy of its encoder (Θ_c) learns to read the condition c_f. They are joined by convolutions 𝒵 that start at 0, so training begins without any change to the images. 361 279 120 parameters are trained.',
    objective: 'y = F(x; \\Theta) + \\mathcal{Z}(F(x + \\mathcal{Z}(c_f); \\Theta_c))',
  },
]
