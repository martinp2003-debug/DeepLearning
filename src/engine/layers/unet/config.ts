import { type ParamDef, type Shape, type ParamValue, DimensionError } from '../../types'
import { rankMismatch, expand } from '../../tex'

export const unetParams: ParamDef[] = [
  { key: 'block_out_channels', label: 'block_out_channels', kind: 'ints', default: [320, 640, 1280, 1280], min: 1, help: 'Number of channels at each resolution level, from finest to coarsest. Each level after the first halves H and W, so the network trades pixels for richer features.' },
  { key: 'layers_per_block', label: 'layers_per_block', kind: 'int', default: 2, min: 1, help: 'Number of ResNet blocks per level on the way down. The way up uses one more per level, because it must also read the skip saved by the downsampling or input convolution.' },
  { key: 'attention_levels', label: 'attention_levels', kind: 'ints', default: [1, 1, 1, 0], min: 0, max: 1, help: 'One value per level: 1 adds a transformer (attention) after each ResNet block, 0 leaves it out. The middle block always has one.' },
  { key: 'cross_attention_dim', label: 'cross_attention_dim', kind: 'int', default: 768, min: 0, help: 'Size of the vector that represents one token of the prompt: 768 for the CLIP text encoder of Stable Diffusion v1. 0 removes cross-attention, so the network ignores text.' },
  { key: 'context_length', label: 'context_length', kind: 'int', default: 77, min: 1, help: 'Number of text tokens. Changes the attention matrices, not the parameters.' },
  { key: 'num_heads', label: 'num_heads', kind: 'int', default: 8, min: 1, help: 'Number of attention heads. Each level splits its own channels between them, so this must divide the channels of every level with attention.' },
  { key: 'norm_num_groups', label: 'norm_num_groups', kind: 'int', default: 32, min: 1, help: 'Number of channel groups in every GroupNorm; each group is normalized on its own. It must divide every value of block_out_channels.' },
  { key: 'time_embedding_dim', label: 'time_embedding_dim', kind: 'int', default: 0, min: 0, help: 'Size T of the vector that tells every block how noisy the image is. 0 uses the standard choice, 4 × the channels of the first level.' },
]

export function readConfig(type: string, input: Shape, p: Record<string, ParamValue>): UNetConfig {
  if (input.length !== 4) throw new DimensionError(rankMismatch(type, '4', '(N, C, H, W)', input))
  const [N, C, H, W] = input
  const channels = Array.isArray(p.block_out_channels) ? p.block_out_channels : [p.block_out_channels as number]
  const heads = p.num_heads as number
  const groups = p.norm_num_groups as number
  const attention = expand(p.attention_levels, channels.length, 'attention_levels (one value per level of block_out_channels)').map(Boolean)
  const f = 2 ** (channels.length - 1)
  if (H % f || W % f) {
    throw new DimensionError(`H = ${H} and W = ${W} must be divisible by ${f}: ${channels.length} levels halve the resolution ${channels.length - 1} times, and each skip must meet a tensor of its own size on the way up.`)
  }
  if (channels[0] % 2) throw new DimensionError(`The first value of block_out_channels (${channels[0]}) must be even: it is also the number of sines and cosines that encode the timestep.`)
  channels.forEach((c, i) => {
    if (c % groups) throw new DimensionError(`norm_num_groups = ${groups} must divide every value of block_out_channels, but not ${c}. Change one of them.`)
    const attends = attention[i] || i === channels.length - 1
    if (attends && c % heads) throw new DimensionError(`num_heads = ${heads} must divide the channels of every level with attention, but not ${c}. Change one of them.`)
  })
  return { N, C, H, W, channels, layers: p.layers_per_block as number, attention, context: p.cross_attention_dim as number, contextLength: p.context_length as number, heads, groups, time: (p.time_embedding_dim as number) || 4 * channels[0] }
}

export const latent = (cfg: UNetConfig): Shape => [cfg.N, cfg.C, cfg.H, cfg.W]

export interface UNetConfig {
  N: number
  C: number
  H: number
  W: number
  /** Channels of each resolution level. */
  channels: number[]
  layers: number
  /** Level i has transformer blocks. */
  attention: boolean[]
  /** Size of a text token; 0 = no text conditioning, hence no cross-attention. */
  context: number
  contextLength: number
  heads: number
  groups: number
  /** Size T of the time embedding. */
  time: number
}
