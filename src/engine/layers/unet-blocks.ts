/**
 * Building blocks of the diffusion U-Net. Each builder creates the parameters of a block and, at the
 * same time, the graph node that owns them, so the inside view and the counts cannot disagree.
 *
 * Structure and parameter names follow diffusers (ResnetBlock2D, Transformer2DModel, CrossAttnDownBlock2D,
 * CrossAttnUpBlock2D, UNetMidBlock2DCrossAttn), configured as in Stable Diffusion v1.5:
 *   resnet       GN(C_in) conv3×3 | time Linear(T → C) | GN(C) conv3×3 | 1×1 shortcut if C_in ≠ C
 *   transformer  GN, 1×1 in | LN self-attn | LN cross-attn | LN GEGLU feed-forward (×4) | 1×1 out
 *                attention projections q, k, v have no bias, the output projection has one
 */

export type { UNetConfig } from './unet/config'
export { type Skip, type Encoder, timeEmbedding, downPath, midBlock, upPath } from './unet/paths'
export { type Part, Builder } from './unet/builder'
