/** Extra lines of the explanation that compare or define, rather than derive. Pure. */
import { fmt, shapeStr, type Framework, type LayerResult } from '@/engine'
import type { LayerFigures } from './draft'

/** Meaning of the symbols used in the formulas, as [TeX symbol, field or tensor dimension]. */
export function symbolsFor(type: string): [string, string][] {
  const window: [string, string][] = [
    ['k', 'kernel_size'],
    ['s', 'stride'],
    ['p', 'padding'],
  ]
  const batch: [string, string] = ['N', 'batch size']
  const norm: [string, string][] = [['\\varepsilon', 'eps, a small constant for numerical stability'], ['\\gamma, \\beta', 'learned scale and shift']]
  const image: [string, string][] = [batch, ['C', 'channels'], ['H, W', 'height and width']]
  const denoising: [string, string][] = [
    ['x_0, x_t', 'clean image, and the same image after t steps of noise'],
    ['\\varepsilon', 'the noise that was added'],
    ['\\bar\\alpha_t', 'share of the clean image left at step t, from 1 to 0'],
    ['v_\\theta', 'direction predicted by the network (flow matching)'],
  ]
  if (type === 'ConvTranspose2d')
    return [batch, ['k_1, k_2', 'kernel height and width'], ...window, ['d', 'dilation'], ['g', 'groups'], ['p_{out}', 'output_padding: extra rows and columns added to one side of the output'], ['C_{out}', 'out_channels'], ['C_{in}', 'input channels']]
  if (/^Conv/.test(type))
    return [batch, ['k_1, k_2', 'kernel size along each spatial axis'], ...window, ['d', 'dilation'], ['g', 'groups'], ['C_{out}', 'out_channels'], ['C_{in}', 'input channels']]
  if (/^MaxPool/.test(type)) return [...window, ['d', 'dilation']]
  if (/^AvgPool/.test(type)) return [...window, ['d', '1 (no dilation)']]
  if (/^AdaptiveAvgPool/.test(type)) return [batch, ['C', 'channels'], ['H_{out}', 'output_size along that axis']]
  if (type === 'Linear') return [['F', 'last input dimension'], ['\\text{out}', 'out_features']]
  if (/^BatchNorm/.test(type))
    return [batch, ['C', 'channels'], ['\\mu_B, \\sigma_B^2', 'mean and variance of the channel over the batch and positions'], ...norm]
  if (type === 'LayerNorm') return [['\\mathrm{E}[x], \\mathrm{Var}[x]', 'mean and variance over the normalized dimensions of one sample'], ...norm]
  if (type === 'GroupNorm')
    return [['C', 'channels'], ['G', 'num_groups'], ['\\mu_{n,g}, \\sigma_{n,g}^2', 'mean and variance of group g of sample n'], ['\\varepsilon', 'eps'], ['\\gamma_c, \\beta_c', 'learned scale and shift of channel c']]
  if (type === 'InstanceNorm2d')
    return [['C', 'channels'], ['\\mu_{n,c}, \\sigma_{n,c}^2', 'mean and variance of channel c of sample n over H and W'], ['\\varepsilon', 'eps'], ['\\gamma_c, \\beta_c', 'learned scale and shift of channel c']]
  if (type === 'Upsample') return [...image, ['H_{out}, W_{out}', 'output height and width'], ['s_H, s_W', 'scale_factor along each axis']]
  if (/^(RNN|LSTM|GRU)$/.test(type))
    return [['F', 'input features'], ['H', 'hidden_size'], ['H_{out}', 'size of the output state: proj_size if set, else H'], ['D', 'reading directions: 2 if bidirectional, else 1'], ['I', 'input size of one layer: F for the first, D · H_out above'], ['G', 'vectors computed per step: 1 for RNN, 3 for GRU, 4 for LSTM'], ['L', 'sequence length'], ['l', 'index of a layer']]
  if (type === 'Embedding') return [['V', 'num_embeddings'], ['E', 'embedding_dim'], ['L', 'sequence length']]
  if (type === 'MultiheadAttention') return [['N', 'batch size'], ['L', 'sequence length'], ['E', 'features per position'], ['h', 'num_heads'], ['d_k', 'features per head, E / h']]
  if (type === 'PositionalEncoding') return [['L', 'sequence length'], ['L_{max}', 'max_len'], ['E', 'last input dimension'], ['pos', 'position in the sequence'], ['i', 'index of the sin/cos pair']]
  if (type === 'Transformer')
    return [['S', 'source length'], ['T', 'target length (tgt_len)'], ['E', 'last input dimension'], ['h', 'nhead'], ['d_k', 'features per head'], ['F', 'dim_feedforward']]
  if (/^Transformer/.test(type)) return [['E', 'last input dimension'], ['h', 'nhead'], ['d_k', 'features per head'], ['F', 'dim_feedforward']]
  if (type === 'FeedForward') return [['E', 'last input dimension'], ['F', 'dim_feedforward']]
  // Generative and diffusion layers
  if (type === 'VAEBottleneck')
    return [['F', 'input features'], ['z', 'latent_dim'], ['\\mu, \\sigma', 'centre and spread of the codes predicted for an image'], ['\\varepsilon', 'random noise from a standard Gaussian (mean 0, variance 1)'], ['D_{KL}', 'distance between the predicted distribution and a standard Gaussian']]
  if (type === 'VectorQuantizer')
    return [['K', 'num_embeddings, the codebook size'], ['D', 'embedding_dim'], ['e_k', 'codebook vector k'], ['z_e, z_q', 'encoder output and its quantized version'], ['\\operatorname{sg}', 'stop-gradient: the value is used, but no gradient passes through it'], ['\\beta', 'commitment_cost, the weight that keeps the encoder near its chosen vector']]
  if (type === 'ModulatedConv2d' || type === 'StyleBlock')
    return [['w', 'style vector from the mapping network'], ['d_w', 'its size'], ['s_i', 'style scale of input channel i'], ['\\theta', 'convolution weights'], ['C_{in}', 'input channels'], ['C_{out}', 'output channels'], ['k', 'kernel size']]
  if (type === 'PatchEmbed') return [['C', 'input channels'], ['H, W', 'image height and width'], ['p', 'patch_size'], ['E', 'embed_dim'], ['T', 'number of tokens, H W / p²']]
  if (type === 'DiTConditioning') return [['t', 'diffusion timestep'], ['y', 'class label'], ['K', 'num_classes'], ['E', 'token size'], ['d', 'frequency_dim'], ['c', 'conditioning vector']]
  if (type === 'DiTBlock')
    return [['E', 'token size'], ['h', 'num_heads'], ['F', 'MLP hidden size'], ['c', 'conditioning vector'], ['\\gamma_i, \\beta_i', 'scale and shift computed from c (1: attention, 2: MLP)'], ['\\alpha_i', 'gate computed from c: how much of the branch is added, 0 at first']]
  if (type === 'DiTFinalLayer') return [['T', 'number of tokens'], ['E', 'token size'], ['p', 'patch_size'], ['C_{out}', 'out_channels'], ['G_H, G_W', 'number of patches along H and W'], ...denoising]
  if (type === 'UNet2D')
    return [['C', 'input channels'], ['C_i', 'channels at level i'], ['T', 'time-embedding size'], ['d_c', 'cross_attention_dim'], ['h', 'num_heads'], ['H, W', 'height and width'], ['L', 'number of levels'], ['n', 'layers_per_block'], ['S', 'number of text tokens'], ['t', 'step of the diffusion process'], ...denoising]
  if (type === 'ControlNet')
    return [['\\Theta', 'frozen U-Net weights'], ['\\Theta_c', 'trainable copy of the encoder'], ['\\mathcal{Z}_1, \\mathcal{Z}_2', 'zero convolutions: 1×1 convolutions that start at 0'], ['c_f', 'condition image (edges, pose, depth)'], ['C_f', 'its channels'], ['C_1', 'channels of the first level'], ['H, W', 'height and width of the latent']]
  // Vision composites
  if (type === 'BasicBlock' || type === 'Bottleneck')
    return [['C_{in}, C_{out}', 'input and output channels'], ['s', 'stride'], ['H, W', 'height and width'], ['G', 'groups (cardinality)'], ['F(x)', 'correction computed by the convolutions'], ['S(x)', 'shortcut: the input, unchanged or adapted by a 1×1 convolution']]
  if (type === 'InvertedResidual')
    return [['C_{in}, C_{out}', 'input and output channels'], ['C_{mid}', 'channels inside the block, after the expansion'], ['t', 'expansion, the factor between C_in and C_mid'], ['s', 'stride'], ['k', 'kernel_size']]
  if (type === 'Inception') return [['C_i', 'output channels of branch i'], ['C_{out}', 'channels after concatenation'], ['H, W', 'height and width, unchanged']]
  if (type === 'FPN')
    return [['C_l', 'channels of backbone level l'], ['M_l', 'merged top-down map at level l'], ['P_l', 'pyramid output at level l'], ['C_{out}', 'out_channels'], ['H_l, W_l', 'size of level l']]
  if (type === 'RPN')
    return [['A', 'reference boxes (anchors) per position'], ['R', 'candidate boxes kept per image'], ['H_l, W_l', 'size of pyramid level l'], ['C', 'feature channels']]
  if (type === 'RoIHeads')
    return [['R', 'candidate boxes (regions of interest) per image'], ['K', 'classes, background included'], ['C', 'feature channels'], ['F', 'features of a flattened crop']]
  if (type === 'RetinaNetHead')
    return [['A', 'anchors per location'], ['K', 'classes'], ['H_l, W_l', 'size of pyramid level l'], ['C', 'feature channels'], ['p_t', 'probability of the true class'], ['\\alpha_t', 'focal loss: balance between objects and background'], ['\\gamma', 'focal loss: how strongly easy cases are ignored']]
  if (type === 'YOLOv1Head') return [['S', 'grid_size'], ['B', 'boxes_per_cell'], ['C', 'classes'], ['C_{in}', 'channels of the input'], ['F', 'features of the previous layer']]
  if (type === 'UNetClassic') return [['D', 'depth, the number of pools'], ['c_0', 'base_channels'], ['C_l', 'channels at level l'], ['K', 'classes'], ['H, W', 'height and width']]
  return []
}

/** "Before your last change: (…) · … params", or null when nothing visible changed. */
export function changeNote(now: LayerFigures, before: LayerFigures | undefined): string | null {
  if (!before || !now.output) return null
  const shape = shapeStr(before.output) !== shapeStr(now.output)
  const params = before.trainable !== now.trainable
  if (!shape && !params) return null
  const parts = [
    shape ? `output ${shapeStr(before.output)} → ${shapeStr(now.output)}` : null,
    params ? `parameters ${fmt(before.trainable)} → ${fmt(now.trainable)}` : null,
  ]
  return parts.filter(Boolean).join(' · ')
}

/** Why the other framework counts differently, or null when both agree. */
export function frameworkNote(l: LayerResult, other: LayerFigures | undefined, framework: Framework): string | null {
  if (!other || !l.output || other.trainable === l.trainable) return null
  const name = framework === 'pytorch' ? 'Keras' : 'PyTorch'
  const diff = other.trainable - l.trainable
  const count = `${name} counts ${fmt(other.trainable)} parameters here, ${fmt(Math.abs(diff))} ${diff > 0 ? 'more' : 'fewer'}.`
  const isRnn = /^(RNN|LSTM|GRU)$/.test(l.type)
  return isRnn ? `${count} PyTorch keeps two bias vectors per cell (b_ih for the input, b_hh for the hidden state); Keras adds a single one. The weights are the same.` : count
}
