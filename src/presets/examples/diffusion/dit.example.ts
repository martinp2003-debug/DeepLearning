import { type Patch, alphaBar, catLatent, gaussGrids, noisy, predictedNoise, tokenVectors, positionMaps, patchAttention, varianceMaps, timestepEmbedding, showRgb } from '../diffusion.synth'
import { lazy } from './lazy'
import { randomVector, mapsVisual } from '../synth'
import type { WorkedExample } from '../types'

/** Named patches on the 16×16 patch grid of the cat (row, col). */
const PATCHES: Patch[] = [
  { label: 'ear L', r: 5, c: 5 }, { label: 'ear R', r: 5, c: 11 }, { label: 'eye L', r: 8, c: 6 }, { label: 'eye R', r: 8, c: 10 },
  { label: 'nose', r: 10, c: 8 }, { label: 'forehead', r: 6, c: 8 }, { label: 'cheek', r: 11, c: 6 },
  { label: 'bg top-left', r: 1, c: 1 }, { label: 'bg top-right', r: 1, c: 14 }, { label: 'bg bottom', r: 14, c: 12 },
]

// ---------------------------------------------------------------- DiT-S/2
const ditS = lazy(() => {
  const t = 200
  const ab = alphaBar(t)
  const x0 = catLatent(32)
  const eps = gaussGrids(32, 32, 11, 4)
  const xt = noisy(x0, eps, ab)
  const epsHat = predictedNoise(x0, eps, ab)
  return {
    ab,
    xt,
    tokens: tokenVectors(xt, PATCHES.slice(0, 8), 48, 5),
    pos: positionMaps(8),
    attn: patchAttention(x0, PATCHES, 3),
    out: [...epsHat, ...varianceMaps(x0, 4)],
  }
})

const cond = (t: number, label: string, seed: number) => ({
  rows: [
    { label: `timestep t = ${t}`, values: timestepEmbedding(t) },
    { label: `class “${label}”`, values: randomVector(64, seed) },
    { label: 'class “null” (no label)', values: randomVector(64, 99) },
  ],
})

export const ditSExample: WorkedExample = {
  presetId: 'dit-s2',
  title: 'Denoising a cat latent with DiT-S/2',
  input: {
    kind: 'latent',
    description:
      'A cartoon cat, squeezed by a VAE into a 4×32×32 latent, then noised to step t = 200 of 1000 (about 2/3 signal, 1/3 noise). The batch holds 2 copies: one with the label “tabby cat”, one with no label (for guidance).',
    visual: () => ({ kind: 'image', channels: showRgb(ditS().xt, 0.7), caption: 'noisy latent x_t, 4 × 32 × 32 (3 channels shown as RGB)' }),
  },
  steps: [
    {
      layerId: 'patch_embed',
      text: 'The latent is cut into 2×2 patches: a 16×16 grid, so 256 tokens. Each patch (4 channels × 2 × 2 = 16 numbers) becomes a vector of 384 numbers, like a word embedding.',
      visual: () => ({ kind: 'vectors', rows: ditS().tokens, caption: '8 of the 256 tokens, first 48 of 384 values each' }),
    },
    {
      layerId: 'pos_embed',
      text: 'A transformer ignores order, so each token gets a position code added. Plotted per channel on the 16×16 grid, these are waves of growing frequency: “where am I in the picture?”.',
      visual: () => mapsVisual(ditS().pos, 384, '8 of the 384 channels, drawn on the 16 × 16 patch grid'),
    },
    {
      layerId: 'conditioning',
      text: 'The timestep and the class label become vectors and are summed into one conditioning vector c per image. It tells every block how noisy the input is and what to draw. The batch of 2 is for classifier-free guidance.',
      visual: () => ({ kind: 'vectors', rows: cond(200, 'tabby cat', 21).rows, caption: 'first 64 of the embedding values (c = timestep + class)' }),
    },
    {
      layerId: 'blocks',
      text: '12 blocks, each with 6 attention heads, let the 256 patches talk to each other; c steers them through adaLN. Late blocks link parts that belong together: an eye looks at the other eye, background at background.',
      visual: () => ({ kind: 'attention', rows: PATCHES.map((p) => p.label), cols: PATCHES.map((p) => p.label), weights: ditS().attn, caption: 'one head, 10 of the 256 patches (rows look at columns)' }),
    },
    {
      layerId: 'final',
      text: 'A last linear layer turns each token back into a 2×2 patch of 8 channels and the 16×16 patches are glued into 8×32×32: 4 for the predicted noise ε̂ and 4 for the variance.',
      visual: () => mapsVisual(ditS().out, 8, 'ε̂ (channels 1–4, edges of the cat leak through) and variance (5–8)'),
    },
  ],
  output:
    'A predicted noise ε̂ of 4×32×32 (plus a variance). The sampler subtracts a fraction of ε̂ from x_t to get a slightly cleaner latent, then repeats from t = 199, 198… down to 0. A VAE decoder finally turns the latent into the 256×256 picture.',
}
