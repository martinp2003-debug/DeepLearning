import { type Patch, alphaBar, catLatent, gaussGrids, latentRgb, meanOf, noisy, noisyRgb, patchHeat, positionMaps, predictedNoise, rgbPath, squaredGap, timestepEmbedding, tokenVectors, varianceMaps } from '../diffusion.synth'
import { lazy } from './lazy'
import { mapsVisual, randomVector } from '../synth'
import type { Visual, WorkedExample } from '../types'

/** Named patches on the 16×16 patch grid of the cat (row, col). */
const PATCHES: Patch[] = [
  { label: 'ear L', r: 5, c: 5 }, { label: 'ear R', r: 5, c: 11 }, { label: 'eye L', r: 8, c: 6 }, { label: 'eye R', r: 8, c: 10 },
  { label: 'nose', r: 10, c: 8 }, { label: 'forehead', r: 6, c: 8 }, { label: 'cheek', r: 11, c: 6 }, { label: 'bg top-left', r: 1, c: 1 },
]
const T = 500
const STEPS_T = [900, 500, 100, 0]

const dit = lazy(() => {
  const ab = alphaBar(T)
  const x0 = catLatent(32)
  const eps = gaussGrids(32, 32, 11, 4)
  const xt = noisy(x0, eps, ab)
  const epsHat = predictedNoise(x0, eps, ab)
  return {
    xt, x0, eps, epsHat,
    xtRgb: noisyRgb(x0, eps, T), cleanRgb: latentRgb(x0),
    tokens: tokenVectors(xt, PATCHES, 48, 5),
    pos: positionMaps(8),
    heat: patchHeat(x0, PATCHES[2], 3),
    epsRgb: latentRgb(eps, 0.25, 0.2),
    hatRgb: latentRgb(epsHat, 0.25, 0.2),
    out: [...epsHat, ...varianceMaps(x0, 4)],
    path: rgbPath(x0, eps, STEPS_T),
    err: squaredGap(eps, epsHat),
    mse: meanOf(squaredGap(eps, epsHat)),
  }
})

const cond = () => [
  { label: `timestep t = ${T}`, values: timestepEmbedding(T) },
  { label: 'class “tabby cat”', values: randomVector(64, 21) },
  { label: 'class “null”', values: randomVector(64, 99) },
]

const strip = (): Visual => ({
  kind: 'strip',
  frames: STEPS_T.map((t, i) => ({ label: `t = ${t}`, visual: { kind: 'image', channels: dit().path[i] } })),
  caption: 'the same latent, one network call per step',
})

export const ditSExample: WorkedExample = {
  presetId: 'dit-s2',
  title: 'Denoising a cat latent with DiT-S/2',
  input: {
    kind: 'latent',
    description:
      'A cartoon cat, squeezed by a VAE into a 4×32×32 latent, then noised to step t = 500 of 1000. The batch holds 2 copies: one labelled “tabby cat”, one with no label (for guidance).',
    visual: () => ({ kind: 'image', channels: dit().xtRgb, caption: 'noisy latent x_500, 4 × 32 × 32 (3 channels as RGB)' }),
  },
  steps: [
    {
      layerId: 'patch_embed', part: 'cut into patches', shape: [2, 256, 16], op: 'cut into 2×2 patches',
      text: 'The latent is cut into 2×2 patches: 32 / 2 = 16, so a 16×16 grid of 256 patches. Each holds 4 channels × 2 × 2 = 16 numbers. Eight patches are outlined.',
      visual: () => ({ kind: 'overlay', base: dit().xtRgb, lattice: { cols: 16, rows: 16, active: PATCHES.map((p) => [p.c, p.r]) }, caption: '16 × 16 = 256 patches' }),
    },
    {
      layerId: 'patch_embed', part: 'tokens', op: 'linear 16 → 384',
      text: 'One linear layer turns the 16 numbers of each patch into a vector of 384 numbers, a token, like a word embedding. 256 patches give 256 tokens.',
      visual: () => ({ kind: 'vectors', rows: dit().tokens, caption: '8 of the 256 tokens, first 48 of 384 values' }),
    },
    {
      layerId: 'pos_embed', op: '+ position code',
      text: 'A transformer ignores order, so each token gets a position code added (fixed sine waves). Per channel on the 16×16 grid, they are waves of growing frequency: “where am I?”.',
      visual: () => mapsVisual(dit().pos, 384, '8 of the 384 channels, on the 16 × 16 grid'),
    },
    {
      layerId: 'conditioning', part: 'Time and class embeddings', context: 'side input', shape: [2, 384], op: 'embed t and label',
      text: 'The timestep and the class label become vectors that are added into one conditioning vector c per image. It tells every block how noisy the input is and what to draw. “null” is for guidance.',
      visual: () => ({ kind: 'vectors', rows: cond(), caption: 'first 64 values of each embedding' }),
    },
    {
      layerId: 'blocks', op: '12 × (attention + MLP)',
      text: '12 blocks of 6-head attention let the 256 tokens talk; c steers them through adaLN. Here the left eye (outlined) looks mostly at the right eye and at itself. Illustrative values.',
      visual: () => ({ kind: 'overlay', base: dit().cleanRgb, lattice: { cols: 16, rows: 16, active: [[PATCHES[2].c, PATCHES[2].r]], heat: dit().heat }, caption: 'where one patch looks, one head' }),
    },
    {
      layerId: 'final', part: 'predicted noise', shape: [2, 8, 32, 32], op: 'linear 384 → 2×2×8, glue',
      text: 'A last linear layer turns each token into 2×2 patches of 8 channels, and the 256 patches are glued back: 4 channels for the predicted noise ε̂, 4 for a variance. Here the noise ε̂.',
      visual: () => ({ kind: 'image', channels: dit().hatRgb, caption: 'ε̂, channels 1–3 of 4, 32 × 32' }),
    },
    {
      layerId: 'final', part: 'denoising loop', context: 'downstream', shape: [1, 4, 32, 32], op: 'repeat 250 times',
      text: 'One call predicts noise only. The sampler subtracts a fraction of ε̂ from x_t, then calls the network again at a lower t. A typical run has 250 steps, here four of them from t = 900 to 0.',
      visual: strip,
    },
  ],
  training: {
    op: 'mean squared error',
    text: 'Training shows x_500 and asks for the noise ε that was added. The 4 noise channels use mean squared error (0.006 here). The other 4 predict variance and use a separate objective outside this example.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'true noise ε', visual: { kind: 'image', channels: dit().epsRgb } },
        { label: 'predicted ε̂', visual: { kind: 'image', channels: dit().hatRgb } },
        { label: '(ε − ε̂)²', visual: { kind: 'image', channels: [dit().err], scale: 'heat' } },
      ],
      caption: 'illustrative prediction',
    }),
    backprop: 'The error flows back through the final layer and the 12 blocks, including their adaLN layers, then the timestep and label embeddings and the patch projection. The fixed position codes have no weights.',
  },
  outputVisual: () => ({ kind: 'image', channels: dit().hatRgb, caption: '3 of 4 predicted noise channels · 4 variance channels omitted' }),
  output:
    'A predicted noise ε̂ of 4×32×32 (plus a variance). The sampler uses it to make x_t slightly cleaner and repeats. A VAE decoder finally turns the clean latent into the 256×256 picture.',
}
