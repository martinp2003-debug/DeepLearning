/**
 * UNet2D and ControlNet: composite layers, because skip connections cannot be written as a chain.
 *
 * UNet2D follows diffusers UNet2DConditionModel. The defaults are Stable Diffusion v1.5:
 * 859 520 964 parameters, the published total. ControlNet adds the trainable copy of
 * diffusers ControlNetModel: 361 279 120 trainable parameters next to the locked U-Net.
 * Checked against hand-written torch modules: scripts/torch_generative.py.
 * Simplification: cross_attention_dim = 0 removes the cross-attention sub-layer; the older attention
 * block of the unconditional diffusers UNet2DModel (no feed-forward) is not modelled.
 */

import type { LayerDef } from '../types'
import { unet2d } from './unet/unet2d'
import { controlNet } from './unet/controlnet'

export const unetLayers: LayerDef[] = [unet2d, controlNet]
