import { lazy } from './lazy'
import {
  alphaBar, blur, catLatent, cleanGuess, edgeMask, eyesHeat, gaussGrids, latentRgb, levelMap, levelMaps, meanOf, noisy, noisyRgb,
  predictedNoise, rgbPath, shrink, squaredGap, edgeHint,
} from '../diffusion.synth'
import { at, catImage, gauss, grid, mapsVisual, randomVector, rng } from '../synth'
import type { BasicVisual, Grid, WorkedExample } from '../types'

const TOKENS = ['<s>', 'a', 'cartoon', 'cat', 'with', 'green', 'eyes', '</s>']
const STEPS_T = [999, 700, 400, 150, 0]
const heatImage = (g: Grid): BasicVisual => ({ kind: 'image', channels: [g], scale: 'heat' })

// ---------------------------------------------------------------- Stable Diffusion U-Net
const T = 400
const sd = lazy(() => {
  const ab = alphaBar(T)
  const x0 = catLatent(64)
  const eps = gaussGrids(64, 64, 41, 4)
  const xt = noisy(x0, eps, ab)
  const epsHat = predictedNoise(x0, eps, ab)
  const lv = (size: number, clean: number, soft: number, seed: number) => levelMap(xt, x0, size, seed, clean, soft)
  return {
    xt, xtRgb: noisyRgb(x0, eps, T), cleanRgb: latentRgb(x0),
    ctx: TOKENS.map((label, i) => ({ label, values: randomVector(48, 300 + i) })),
    down: [lv(64, 0.1, 0, 1), lv(32, 0.25, 1, 2), lv(16, 0.45, 2, 3), lv(8, 0.65, 2, 4)],
    mid: lv(8, 0.85, 3, 5),
    up: [lv(64, 0.9, 0, 8), lv(32, 0.85, 1, 7), lv(16, 0.8, 2, 6), lv(8, 0.75, 2, 9)],
    heat: eyesHeat(9),
    epsRgb: latentRgb(eps, 0.25, 0.2), hatRgb: latentRgb(epsHat, 0.25, 0.2),
    guess: latentRgb(cleanGuess(xt, epsHat, ab)),
    path: rgbPath(x0, eps, STEPS_T),
    err: squaredGap(eps, epsHat),
    mse: meanOf(squaredGap(eps, epsHat)),
  }
})

const U = 'unet'
const LEVELS = ['64×64 · 320', '32×32 · 640', '16×16 · 1280', '8×8 · 1280']

export const sdExample: WorkedExample = {
  presetId: 'ldm-sd15-unet',
  title: 'Prompt: “a cartoon cat with green eyes”',
  input: {
    kind: 'latent',
    description:
      'The 512×512 picture lives as a 4×64×64 latent, noised to t = 400 of 1000. The U-Net gets it with t and the prompt, already turned by CLIP into 77 tokens × 768 numbers.',
    visual: () => ({ kind: 'image', channels: sd().xtRgb, caption: 'noisy latent x_400, 4 × 64 × 64' }),
  },
  steps: [
    {
      layerId: U, part: 'CLIP prompt context', context: 'side input', shape: [1, 77, 768], op: 'CLIP text encoder',
      text: 'CLIP turned the prompt into 77 tokens of 768 numbers (the rest is padding). Cross-attention layers of the U-Net will read these as keys and values.',
      visual: () => ({ kind: 'vectors', rows: sd().ctx, caption: '8 of the 77 tokens, first 48 of 768 values' }),
    },
    {
      layerId: U, part: 'down path', shape: [1, 1280, 8, 8], op: '3 × (ResNets, ↓2)',
      text: 'The encoder halves the side at each level and widens the channels: 64×64 with 320, then 640, then 1280. Each position sees more of the picture, so noise averages out and shapes show.',
      visual: () => ({ kind: 'strip', frames: LEVELS.map((l, i) => ({ label: l, visual: heatImage(sd().down[i]) })), caption: 'one averaged map per level' }),
    },
    {
      layerId: U, part: 'cross-attention', shape: [1, 1280, 16, 16], op: 'queries: image, keys: words',
      text: 'At 64, 32 and 16 pixels, each position asks the prompt which words matter to it. At 16×16, the positions of the eyes read “eyes” strongly, while the rest of the picture barely does.',
      visual: () => ({ kind: 'overlay', base: sd().cleanRgb, lattice: { cols: 16, rows: 16, heat: sd().heat }, caption: 'attention to the token “eyes”' }),
    },
    {
      layerId: U, part: 'skip connections', shape: [1, 320, 64, 64], op: 'up path + skips',
      text: 'The decoder goes back up, and at each size it receives the encoder map of the same size (arrows), so coarse decisions meet the details they must respect. The up maps are cleaner.',
      visual: () => ({
        kind: 'flow', diagram: 'skips',
        levels: LEVELS.map((label, i) => ({ label, down: sd().down[i], up: sd().up[i] })),
        bottom: { label: 'mid · 8×8 · 1280', map: sd().mid },
        caption: 'down maps are handed to the up path',
      }),
    },
    {
      layerId: U, part: 'predicted noise', shape: [1, 4, 64, 64], op: 'conv_out, 320 → 4',
      text: 'GroupNorm, SiLU and a last 3×3 conv squeeze the 320 channels into 4: the predicted noise ε̂. This is all one pass of the network produces.',
      visual: () => ({ kind: 'image', channels: sd().hatRgb, caption: 'ε̂, channels 1–3 of 4, 64 × 64' }),
    },
    {
      layerId: U, part: 'clean guess', context: 'downstream', shape: [1, 4, 64, 64], op: '(x_t − √(1−ᾱ)·ε̂) / √ᾱ',
      text: 'Removing all of ε̂ at once gives this blurry guess of the clean latent. The sampler goes only a fraction of the way (t = 400 → 350 in 20 steps), then calls the network again.',
      visual: () => ({
        kind: 'compare', relation: 'becomes', op: 'remove ε̂',
        left: { label: 'x_t', visual: { kind: 'image', channels: sd().xtRgb } },
        right: { label: 'guess of x₀', visual: { kind: 'image', channels: sd().guess } },
      }),
    },
    {
      layerId: U, part: 'sampling loop', context: 'downstream', shape: [1, 4, 64, 64], op: 'repeat 20–50 times',
      text: 'The strip is the same network used again and again, each time on the last result: static (t = 999) becomes the cat (t = 0). Every frame is one call, with the prompt.',
      visual: () => ({ kind: 'strip', frames: STEPS_T.map((t, i) => ({ label: `t = ${t}`, visual: { kind: 'image', channels: sd().path[i] } })), caption: 'x_t at five steps of the sampler' }),
    },
  ],
  training: {
    op: 'mean squared error',
    text: 'Training picks a random t, adds noise ε, and asks the U-Net for ε̂. The loss is their mean squared gap: 0.008 here, where always answering 0 would score 1. The prompt is only used as a hint.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'true noise ε', visual: { kind: 'image', channels: sd().epsRgb } },
        { label: 'predicted ε̂', visual: { kind: 'image', channels: sd().hatRgb } },
        { label: '(ε − ε̂)²', visual: heatImage(sd().err) },
      ],
      caption: 'illustrative prediction',
    }),
    backprop: 'The error enters at conv_out and reaches every layer of the U-Net (859 520 964 weights), and the skip connections give the encoder a short path. The CLIP and VAE networks are separate and not updated.',
  },
  outputVisual: () => ({ kind: 'image', channels: sd().hatRgb, caption: 'one U-Net prediction · 4 × 64 × 64' }),
  output:
    'A predicted noise ε̂ of 4×64×64: one call. After the loop, the clean 4×64×64 latent is decoded by the VAE into the 512×512 picture. Each step runs the U-Net twice (with and without the prompt) for guidance.',
}

// ---------------------------------------------------------------- ControlNet
const cn = lazy(() => {
  const x0 = catLatent(64)
  const eps = gaussGrids(64, 64, 63, 4)
  const ab = alphaBar(T)
  const xt = noisy(x0, eps, ab)
  const epsHat = predictedNoise(x0, eps, ab)
  const cat = catImage(128)
  const mask = edgeMask(128)
  const soft = blur(shrink(edgeHint(128)[0], 2)) // 64×64: where the drawn lines are
  const rr = rng(32)
  // The copy keeps the lines at every size: an edge map, shrunk and softened, plus a little noise.
  const level = (size: number, soft2: number): Grid => {
    let e = shrink(soft, 64 / size)
    for (let i = 0; i < soft2; i++) e = blur(e)
    return grid(size, size, (x, y) => Math.abs(at(e, x, y) + 0.05 * gauss(rr)))
  }
  const skip = levelMap(xt, x0, 64, 12, 0.2, 0)
  const control = grid(64, 64, (x, y) => 1.4 * at(soft, x, y))
  const sum = grid(64, 64, (x, y) => at(skip, x, y) + at(control, x, y))
  return {
    xtRgb: noisyRgb(x0, eps, T),
    cat, mask, soft,
    enc: levelMaps(xt, x0, 64, 8, 31, 0.1, 0).map((g, i) => grid(64, 64, (x, y) => at(g, x, y) * 0.15 + (i % 2 ? 1 : 0.7) * 2 * at(soft, x, y))),
    copy: [level(64, 0), level(32, 0), level(16, 0), level(8, 1)],
    skip, control, sum,
    zero: grid(64, 64, () => 0),
    hatRgb: latentRgb(epsHat, 0.25, 0.2), epsRgb: latentRgb(eps, 0.25, 0.2),
    path: rgbPath(x0, eps, STEPS_T),
    final: latentRgb(x0),
    err: squaredGap(eps, epsHat),
    mse: meanOf(squaredGap(eps, epsHat)),
  }
})

const C = 'controlnet'
const inkOf = (label?: string) => ({ mask: cn().mask, style: 'ink' as const, tone: 'violet' as const, label })

export const controlnetExample: WorkedExample = {
  presetId: 'controlnet-sd15',
  title: 'Redraw my sketch: ControlNet with edges',
  input: {
    kind: 'latent',
    description:
      'The main input is a noisy 4×64×64 latent. The sketch (3×512×512), timestep and prompt (77×768) are separate conditions.',
    visual: () => ({ kind: 'image', channels: cn().xtRgb, caption: 'noisy latent · 4 × 64 × 64' }),
  },
  steps: [
    {
      layerId: C, part: 'hint encoder', shape: [1, 320, 64, 64], op: 'convs, 3 × stride 2',
      before: () => ({ kind: 'overlay', base: cn().cat, regions: [inkOf('edge sketch')], caption: 'separate hint input · 3 × 512 × 512' }),
      text: 'The sketch has 512×512 pixels, the latent only 64×64. A small stack of convolutions halves it three times and gives 320 channels, the shape of the first U-Net features, so the two can be added.',
      visual: () => mapsVisual(cn().enc, 320, '8 of 320 maps, 64 × 64: the lines'),
    },
    {
      layerId: C, part: 'trainable copy', shape: [1, 1280, 8, 8], op: 'copy of the U-Net encoder',
      before: () => ({ kind: 'compare', relation: 'versus',
        left: { label: 'noisy latent', visual: { kind: 'image', channels: cn().xtRgb } },
        right: { label: 'encoded sketch', visual: heatImage(cn().enc[0]) },
      }),
      text: 'A trainable copy of the U-Net encoder and middle block reads the latent plus the sketch. It starts from the U-Net’s weights, so it already understands images and learns to read lines.',
      visual: () => ({ kind: 'strip', frames: ['64×64 · 320', '32×32 · 640', '16×16 · 1280', '8×8 · 1280'].map((l, i) => ({ label: l, visual: heatImage(cn().copy[i]) })), caption: 'the lines stay visible at every size' }),
    },
    {
      layerId: C, part: 'zero convs', shape: [1, 320, 64, 64], op: '1×1 conv, weights = 0',
      text: '13 convolutions of size 1×1 (12 skips, 1 middle) turn the copy’s features into control signals. They start at exactly 0, so on day one the original model gets no change at all.',
      visual: () => ({
        kind: 'compare', relation: 'versus',
        left: { label: 'at the start: all 0', visual: heatImage(cn().zero) },
        right: { label: 'after training', visual: heatImage(cn().control) },
        caption: 'one control signal, 64 × 64',
      }),
    },
    {
      layerId: C, part: 'added to the U-Net', shape: [1, 320, 64, 64], op: 'U-Net skip + control',
      text: 'Each control signal is added to the matching skip connection of the frozen U-Net (here the 64×64 one). The U-Net is not modified: it only receives the lines as a hint.',
      visual: () => ({ kind: 'flow', diagram: 'residual', x: cn().skip, fx: cn().control, sum: cn().sum, names: ['frozen skip', 'control signal', 'skip + control'] }),
    },
    {
      layerId: C, part: 'predicted noise', shape: [1, 4, 64, 64], op: 'frozen U-Net, with the hints',
      text: 'The frozen U-Net finishes its pass with the hints in its skips: the predicted noise ε̂ now removes noise in a way that keeps the lines. One pass, one noise prediction.',
      visual: () => ({ kind: 'image', channels: cn().hatRgb, caption: 'ε̂, channels 1–3 of 4, 64 × 64' }),
    },
    {
      layerId: C, part: 'sampling loop', context: 'downstream', shape: [1, 4, 64, 64], op: 'repeat 20–50 times',
      text: 'The same sketch is used at every step. Static (t = 999) becomes a cat whose outline follows the drawing, while the prompt chooses colours and style.',
      visual: () => ({
        kind: 'strip',
        frames: [
          ...STEPS_T.slice(0, 4).map((t, i) => ({ label: `t = ${t}`, visual: { kind: 'image' as const, channels: cn().path[i] } })),
          { label: 't = 0', visual: { kind: 'overlay' as const, base: cn().final, regions: [inkOf()] } },
        ],
        caption: 'the final latent follows the lines',
      }),
    },
  ],
  training: {
    op: 'mean squared error',
    text: 'The loss is the one of Stable Diffusion: the squared gap between the true noise ε and ε̂, now with the sketch as an extra input. 0.008 here, where always answering 0 would score 1.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'true noise ε', visual: { kind: 'image', channels: cn().epsRgb } },
        { label: 'predicted ε̂', visual: { kind: 'image', channels: cn().hatRgb } },
        { label: '(ε − ε̂)²', visual: heatImage(cn().err) },
      ],
      caption: 'illustrative prediction',
    }),
    backprop: 'The error goes through the frozen U-Net without changing it, to the 13 zero convs, the trainable copy and the hint encoder. Only those learn (361 279 120 weights); the 859 520 964 frozen weights stay.',
  },
  outputVisual: () => ({ kind: 'image', channels: cn().hatRgb, caption: 'one conditioned noise prediction · 4 × 64 × 64' }),
  output:
    'One call predicts 4×64×64 noise. The external sampler uses it to update the latent, then the VAE decodes the final clean latent into a 512×512 picture.',
}
