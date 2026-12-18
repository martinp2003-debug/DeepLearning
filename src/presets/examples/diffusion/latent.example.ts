import { lazy } from './lazy'
import { alphaBar, catLatent, gaussGrids, noisy, levelMaps, crossAttention, predictedNoise, trajectory, showRgb, edgeHint, blur, shrink } from '../diffusion.synth'
import { randomVector, mapsVisual, rng, gauss, grid, at } from '../synth'
import type { WorkedExample } from '../types'

// ---------------------------------------------------------------- Stable Diffusion U-Net
const TOKENS = ['<s>', 'a', 'cartoon', 'cat', 'with', 'green', 'eyes', '</s>']

const REGIONS = ['left eye', 'right eye', 'ear', 'cat body', 'background']

const STEPS_T = [999, 800, 600, 400, 250, 120, 40, 0]

const sd = lazy(() => {
  const t = 300
  const ab = alphaBar(t)
  const x0 = catLatent(64)
  const eps = gaussGrids(64, 64, 41, 4)
  const xt = noisy(x0, eps, ab)
  const lv = (size: number, count: number, clean: number, soft: number, seed: number) => levelMaps(xt, x0, size, count, seed, clean, soft)
  return {
    xt,
    ctx: Array.from({ length: 8 }, (_, i) => ({ label: TOKENS[i], values: randomVector(48, 300 + i) })),
    down0: lv(64, 8, 0.1, 0, 1),
    down1: lv(32, 8, 0.25, 1, 2),
    down2: lv(16, 8, 0.45, 2, 3),
    down3: lv(8, 8, 0.65, 2, 4),
    mid: lv(8, 8, 0.85, 3, 5),
    up16: lv(16, 8, 0.8, 2, 6),
    up32: lv(32, 8, 0.85, 1, 7),
    up64: lv(64, 8, 0.9, 0, 8),
    attn: crossAttention(REGIONS, TOKENS, { 'left eye': ['green', 'eyes'], 'right eye': ['green', 'eyes'], ear: ['cat'], 'cat body': ['cat', 'cartoon'], background: ['a'] }, 9),
    out: predictedNoise(x0, eps, ab),
    path: trajectory(x0, eps, STEPS_T),
  }
})

const U = 'unet'

export const sdExample: WorkedExample = {
  presetId: 'ldm-sd15-unet',
  title: 'Prompt: “a cartoon cat with green eyes”',
  input: {
    kind: 'latent',
    description:
      'The 512×512 picture lives as a 4×64×64 latent, noised to t = 300. The U-Net gets it with t and the prompt, already turned by CLIP into 77 tokens × 768 numbers.',
    visual: () => ({ kind: 'image', channels: showRgb(sd().xt, 0.7), caption: 'noisy latent x_300, 4 × 64 × 64' }),
  },
  steps: [
    {
      layerId: U, part: 'prompt context', shape: [1, 77, 768],
      text: 'CLIP turned the prompt into 77 tokens of 768 numbers (the rest is padding). Every cross-attention layer of the U-Net will read these as keys and values.',
      visual: () => ({ kind: 'vectors', rows: sd().ctx, caption: '8 of the 77 tokens, first 48 of 768 values' }),
    },
    {
      layerId: U, part: 'down 64×64', shape: [1, 320, 64, 64],
      text: 'conv_in lifts 4 channels to 320 and two ResNet blocks (plus self- and cross-attention) refine them at full resolution. The features still look like the noisy input.',
      visual: () => mapsVisual(sd().down0, 320, '8 of 320 maps, 64 × 64'),
    },
    {
      layerId: U, part: 'down 32×32', shape: [1, 640, 32, 32],
      text: 'Downsampling halves the side, the channels double to 640. Each position now covers a bigger part of the picture: noise averages out, shapes start to show.',
      visual: () => mapsVisual(sd().down1, 640, '8 of 640 maps, 32 × 32'),
    },
    {
      layerId: U, part: 'down 16×16', shape: [1, 1280, 16, 16],
      text: '1280 channels on a 16×16 grid. Cross-attention runs at 64×64, 32×32 and 16×16, and is easiest to read here: the position of an eye reads “green” and “eyes” from the prompt, while the background mostly ignores the words.',
      visual: () => ({ kind: 'attention', rows: REGIONS, cols: TOKENS, weights: sd().attn, caption: 'cross-attention: 5 latent regions look at 8 of the 77 tokens' }),
    },
    {
      layerId: U, part: 'down 8×8', shape: [1, 1280, 8, 8],
      text: 'The last down level (no attention here): 8×8 positions, each one sees almost the whole cat. This is the most abstract view of the image.',
      visual: () => mapsVisual(sd().down3, 1280, '8 of 1280 maps, 8 × 8'),
    },
    {
      layerId: U, part: 'mid', shape: [1, 1280, 8, 8],
      text: 'The middle block (ResNet, attention, ResNet) works at the bottom of the “U”: global decisions such as “a cat, facing us, with green eyes”.',
      visual: () => mapsVisual(sd().mid, 1280, '8 of 1280 maps, 8 × 8'),
    },
    {
      layerId: U, part: 'up 16×16', shape: [1, 1280, 16, 16],
      text: 'Going up, each level upsamples ×2 and concatenates the skip connection of the same size from the down path, so coarse decisions meet the fine details they must respect.',
      visual: () => mapsVisual(sd().up16, 1280, '8 of 1280 maps, 16 × 16'),
    },
    {
      layerId: U, part: 'up 32×32', shape: [1, 1280, 32, 32],
      text: 'Back to 32×32 (the 1280 → 640 reduction happens in the next level). Outlines of ears and face are consistent with the prompt.',
      visual: () => mapsVisual(sd().up32, 1280, '8 of 1280 maps, 32 × 32'),
    },
    {
      layerId: U, part: 'up 64×64', shape: [1, 320, 64, 64],
      text: 'Full resolution again, channels shrunk to 320 through 640. The features now describe precisely which pixels of the latent are noise and which are cat.',
      visual: () => mapsVisual(sd().up64, 320, '8 of 320 maps, 64 × 64'),
    },
    {
      layerId: U, part: 'predicted noise', shape: [1, 4, 64, 64],
      text: 'GroupNorm, SiLU and a last 3×3 conv squeeze 320 channels back into 4: the predicted noise ε̂. Subtracting it is what cleans the latent.',
      visual: () => mapsVisual(sd().out, 4, 'predicted noise ε̂, 4 × 64 × 64'),
    },
    {
      layerId: U, part: 'sampling loop', shape: [1, 4, 64, 64],
      text: 'The sampler repeats this whole pass about 20–50 times, each time removing a bit of noise. The same latent from pure static (t = 999) to the cat (t = 0).',
      visual: () => mapsVisual(sd().path, STEPS_T.length, 'x_t at t = 999 · 800 · 600 · 400 · 250 · 120 · 40 · 0 (left to right, grey)'),
    },
  ],
  output:
    'A clean 4×64×64 latent. The VAE decoder paints it as the 512×512 picture. Each step runs the U-Net twice (with and without the prompt) for guidance.',
}

// ---------------------------------------------------------------- ControlNet
const cn = lazy(() => {
  const x0 = catLatent(64)
  const eps = gaussGrids(64, 64, 63, 4)
  const xt = noisy(x0, eps, alphaBar(300))
  const hint = edgeHint(128)
  const soft = blur(shrink(hint[0], 2)) // 64×64: where the drawn lines are
  const withEdges = (size: number, count: number, k: number, seed: number) => {
    const f = 64 / size
    let e = shrink(soft, f)
    if (size === 8) e = blur(e)
    const rr = rng(seed)
    return Array.from({ length: count }, () => {
      const a = gauss(rr), b = gauss(rr)
      return grid(size, size, (x, y) => Math.abs(a * at(e, x, y) * k + b * 0.15 * gauss(rr)))
    })
  }
  const added = levelMaps(xt, x0, 64, 8, 12, 0.2, 0).map((g, i) => grid(64, 64, (x, y) => at(g, x, y) * 0.5 + 1.5 * at(soft, x, y) * (i % 2 ? 1 : 0.6)))
  return {
    hint,
    enc: withEdges(64, 8, 1, 31),
    copy: withEdges(8, 8, 1, 32),
    zero: withEdges(8, 8, 0.6, 33),
    added,
    out: predictedNoise(x0, eps, alphaBar(300)),
    path: trajectory(x0, eps, STEPS_T),
  }
})

const C = 'controlnet'

export const controlnetExample: WorkedExample = {
  presetId: 'controlnet-sd15',
  title: 'Redraw my sketch: ControlNet with edges',
  input: {
    kind: 'image',
    description:
      'A line drawing of a cat (3×512×512, shown at 128) is the hint. The ControlNet also gets the noisy 4×64×64 latent of the U-Net, the timestep and the 77×768 prompt.',
    visual: () => ({ kind: 'image', channels: cn().hint, caption: 'hint, 3 × 512 × 512 (shown at 128 × 128)' }),
  },
  steps: [
    {
      layerId: C, part: 'hint encoder', shape: [1, 320, 64, 64],
      text: 'The sketch has 512×512 pixels but the latent only 64×64. A small stack of convolutions halves it three times and describes it with 320 channels, the same shape as the first features of the copy. The two can then be added position by position.',
      visual: () => mapsVisual(cn().enc, 320, '8 of 320 maps, 64 × 64: the lines of the sketch'),
    },
    {
      layerId: C, part: 'trainable copy', shape: [1, 1280, 8, 8],
      text: 'A copy of the U-Net encoder and middle block (trainable, 361 M parameters) reads latent + sketch. It starts from the U-Net’s weights, so it already understands images and learns to read lines.',
      visual: () => mapsVisual(cn().copy, 1280, '8 of 1280 maps, 8 × 8 (middle block)'),
    },
    {
      layerId: C, part: 'zero convs', shape: [1, 1280, 8, 8],
      text: '13 1×1 convs, one per skip connection and one for the middle, turn these features into control signals. They start at exactly 0, so training begins with the original model untouched.',
      visual: () => mapsVisual(cn().zero, 1280, 'middle residual, 8 of 1280 maps (a trained signal; at init all 0)'),
    },
    {
      layerId: C, part: 'added to the frozen U-Net', shape: [1, 320, 64, 64],
      text: 'Each control signal is added to the matching skip connection of the frozen U-Net (here the 64×64 one). The U-Net itself is not modified: it just receives hints.',
      visual: () => mapsVisual(cn().added, 320, '8 of 320 maps, 64 × 64: U-Net skip + sketch'),
    },
    {
      layerId: C, part: 'predicted noise', shape: [1, 4, 64, 64],
      text: 'The frozen U-Net finishes its pass with the hints in its skips: the predicted noise ε̂ now removes noise in a way that keeps the sketch’s lines.',
      visual: () => mapsVisual(cn().out, 4, 'predicted noise ε̂, 4 × 64 × 64'),
    },
    {
      layerId: C, part: 'sampling loop', shape: [1, 4, 64, 64],
      text: 'Repeated about 20–50 times with the same sketch: static (t = 999) becomes a cat whose outline follows the drawing, while the prompt chooses colours and style.',
      visual: () => mapsVisual(cn().path, STEPS_T.length, 'x_t at t = 999 · 800 · 600 · 400 · 250 · 120 · 40 · 0 (left to right, grey)'),
    },
  ],
  output:
    'A clean 4×64×64 latent that respects the sketch, decoded by the VAE into a 512×512 picture. Only the 361 279 120 ControlNet parameters were trained; the 859 520 964 of the U-Net stayed frozen.',
}
