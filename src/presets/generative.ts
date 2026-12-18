/**
 * Generative architectures: they learn the data distribution to create new samples.
 * Three families: auto-encoders (reconstruct), GANs (compete), diffusion / flow matching (denoise).
 * Totals are checked against torch: same models in tests/fixtures/torch.json.
 */
import type { Architecture } from '@/engine'
import type { Preset } from './index'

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
    description: 'Compresses a digit to 32 numbers, then rebuilds it. It learns to reconstruct, not to generate: nothing says which codes are valid.',
    objective: '\\min\\ \\lVert x - \\mathrm{Dec}(\\mathrm{Enc}(x)) \\rVert^2',
  },
  {
    id: 'vae-mnist', name: 'VAE (MNIST)', group: AE, architecture: vaeMnist,
    description: 'The encoder predicts a Gaussian (μ, σ) and a code is sampled from it. The KL term keeps codes near N(0, I), so decoding random noise gives new digits.',
    objective: '\\min\\ \\lVert x - \\hat{x} \\rVert^2 + D_{KL}(\\mathcal{N}(\\mu, \\sigma^2) \\Vert \\mathcal{N}(0, I))',
  },
  {
    id: 'vqvae', name: 'VQ-VAE', group: AE, architecture: vqvae,
    description: 'A 64×64 image becomes a 16×16 grid of indices into 512 learned vectors. Simplified: the residual blocks of the paper are left out.',
    objective: '\\lVert x - \\hat{x} \\rVert^2 + \\lVert \\mathrm{sg}[z_e] - e \\rVert^2 + \\beta \\lVert z_e - \\mathrm{sg}[e] \\rVert^2',
  },
  {
    id: 'dcgan-generator', name: 'DCGAN generator', group: GAN, architecture: dcganGenerator,
    description: 'Noise z (100 values) → 3×64×64 image, upsampled by transposed convolutions. It learns to fool the discriminator: 3 576 704 parameters.',
    objective: GAN_LOSS,
  },
  {
    id: 'dcgan-discriminator', name: 'DCGAN discriminator', group: GAN, architecture: dcganDiscriminator,
    description: 'Mirror of the generator: image → probability that it is real (Sigmoid). Only used during training: 2 765 568 parameters.',
    objective: GAN_LOSS,
  },
  {
    id: 'wgan-critic', name: 'WGAN critic', group: GAN, architecture: wganCritic,
    description: 'No Sigmoid: the output is an unbounded score whose real/fake gap estimates the Wasserstein distance. The critic must be 1-Lipschitz; WGAN enforces it by clipping the weights.',
    objective: '\\max_{\\lVert D \\rVert_L \\le 1}\\ \\mathbb{E}[D(x)] - \\mathbb{E}[D(G(z))]',
  },
  {
    id: 'wgan-gp-critic', name: 'WGAN-GP critic', group: GAN, architecture: wganGpCritic,
    description: 'Replaces clipping with a penalty on the gradient of each image. BatchNorm mixes the images of a batch, which would break a per-image penalty, so it becomes InstanceNorm (or LayerNorm).',
    objective: '\\mathbb{E}[D(G(z))] - \\mathbb{E}[D(x)] + \\lambda\\,\\mathbb{E}(\\lVert \\nabla_{\\hat{x}} D(\\hat{x}) \\rVert_2 - 1)^2',
  },
  {
    id: 'stylegan-mapping', name: 'StyleGAN mapping network', group: GAN, architecture: styleganMapping,
    description: 'Eight linear layers turn the noise z into a style vector w, whose directions control separate attributes better than z does.',
    objective: 'w = f(z),\\quad z \\sim \\mathcal{N}(0, I)',
  },
  {
    id: 'stylegan-synthesis-block', name: 'StyleGAN2 synthesis block', group: GAN, architecture: styleganSynthesisBlock,
    description: 'Resolution 64 → 128: w rescales the convolution weights of each layer, noise adds fine detail, toRGB gives the image. The sum with the RGB of the previous block has no parameters and is not shown.',
    objective: "\\theta'' = \\mathrm{demod}(s \\cdot \\theta),\\quad s = A\\,w",
  },
  {
    id: 'dit-s2', name: 'DiT-S/2', group: DIFFUSION, architecture: ditS2,
    description: 'Diffusion Transformer on a 4×32×32 latent, cut into 256 patches: 32 865 056 trained parameters, 33M in the paper.',
    objective: NOISE_LOSS,
  },
  {
    id: 'dit-xl2', name: 'DiT-XL/2', group: DIFFUSION, architecture: ditXl2,
    description: '28 blocks, E = 1152: 674 834 720 trained parameters. The paper counts 675M (675 129 632) with the fixed position table, 256 × 1152. Flow matching (SiT) trains the same network to predict a velocity.',
    objective: NOISE_LOSS,
  },
  {
    id: 'ldm-sd15-unet', name: 'Latent diffusion U-Net (Stable Diffusion v1.5)', group: DIFFUSION, architecture: ldmUnet,
    description: 'Removes noise from a latent, not from pixels: a separate VAE compresses 3×512×512 to 4×64×64 (8 times smaller per side), and a CLIP text encoder turns the prompt into 77 tokens of size 768. U-Net alone: 859 520 964 parameters.',
    objective: NOISE_LOSS,
  },
  {
    id: 'controlnet-sd15', name: 'ControlNet (Stable Diffusion v1.5)', group: DIFFUSION, architecture: controlnetSd15,
    description: 'Adds an image condition (edges, pose, depth) to a locked U-Net. Only a copy of its encoder is trained, connected by convolutions that start at zero: 361 279 120 trained and 859 520 964 frozen parameters.',
    objective: 'y = F(x; \\Theta) + \\mathcal{Z}(F(x + \\mathcal{Z}(c_f); \\Theta_c))',
  },
]
