import type { Patch } from './diffusion.synth'
import {
  alphaBar, catLatent, edgeHint, gaussGrids, headMaps, noisy, patchAttention, positionMaps, predictedNoise, shrink,
  showRgb, timestepEmbedding, tokenVectors, varianceMaps, blur,
} from './diffusion.synth'
import type { WorkedExample } from './types'
import { at, grid, mapsVisual, randomVector } from './synth'

// ---- Diffusion demos. A cartoon cat latent is noised to step t; each layer's output is *approximated*
// (seeded noise + the known clean cat), with the real tensor sizes of the preset.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

/** Named patches on the 16×16 patch grid of the cat (row, col). */
const PATCHES: Patch[] = [
  { label: 'ear L', r: 5, c: 5 }, { label: 'ear R', r: 5, c: 11 }, { label: 'eye L', r: 8, c: 6 }, { label: 'eye R', r: 8, c: 10 },
  { label: 'nose', r: 10, c: 8 }, { label: 'forehead', r: 6, c: 8 }, { label: 'cheek', r: 11, c: 6 },
  { label: 'bg top-left', r: 1, c: 1 }, { label: 'bg top-right', r: 1, c: 14 }, { label: 'bg bottom', r: 14, c: 12 },
]

// ---------------------------------------------------------------- DiT-S/2

const ditS = lazy(() => {
  const t = 250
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

const ditSExample: WorkedExample = {
  presetId: 'dit-s2',
  title: 'Denoising a cat latent with DiT-S/2',
  input: {
    kind: 'latent',
    description:
      'A cartoon cat, squeezed by a VAE into a 4×32×32 latent, then noised to step t = 250 of 1000 (about half signal, half noise). The batch holds 2 copies: one with the label “tabby cat”, one with no label (for guidance).',
    visual: () => ({ kind: 'image', channels: showRgb(ditS().xt, 0.4), caption: 'noisy latent x_t, 4 × 32 × 32 (3 channels shown as RGB)' }),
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
      visual: () => ({ kind: 'vectors', rows: cond(250, 'tabby cat', 21).rows, caption: 'first 64 of the embedding values (c = timestep + class)' }),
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
    'A predicted noise ε̂ of 4×32×32 (plus a variance). The sampler subtracts a fraction of ε̂ from x_t to get a slightly cleaner latent, then repeats from t = 249, 248… down to 0. A VAE decoder finally turns the latent into the 256×256 picture.',
}

// ---------------------------------------------------------------- DiT-XL/2

const ditXl = lazy(() => {
  const t = 999
  const ab = alphaBar(t)
  const x0 = catLatent(32)
  const eps = gaussGrids(32, 32, 23, 4)
  const xt = noisy(x0, eps, ab)
  const epsHat = predictedNoise(x0, eps, ab, 2)
  const emb = gaussGrids(16, 16, 77, 8).map((g) => grid(16, 16, (x, y) => at(g, x, y)))
  return {
    xt,
    emb,
    pos: positionMaps(8),
    heads: headMaps(x0, [8, 6], 16, 4),
    out: [...epsHat, ...varianceMaps(x0, 4)],
  }
})

const ditXlExample: WorkedExample = {
  presetId: 'dit-xl2',
  title: 'First sampling step: pure noise to a cat (DiT-XL/2)',
  input: {
    kind: 'noise',
    description:
      'Generation starts from pure noise: a 4×32×32 latent with t = 999 (the cat is 0.005 % of it). Label: “tabby cat”. The batch of 2 again pairs the labelled and the unlabelled version.',
    visual: () => ({ kind: 'image', channels: showRgb(ditXl().xt, 0.25), caption: 'latent x_999, 4 × 32 × 32: static' }),
  },
  steps: [
    {
      layerId: 'patch_embed',
      text: 'Same cut into 256 patches of 2×2, but now each token is a 1152-number vector (3× wider than DiT-S). On pure noise the tokens carry no structure yet: neighbours are no more alike than strangers.',
      visual: () => mapsVisual(ditXl().emb, 1152, '8 of the 1152 channels, on the 16 × 16 patch grid'),
    },
    {
      layerId: 'pos_embed',
      text: 'The positions are the only structure the network can lean on at first: it adds waves on the 16×16 grid, so that “top-left patch” and “centre patch” are different tokens even when both are noise.',
      visual: () => mapsVisual(ditXl().pos, 1152, '8 of the 1152 channels, drawn on the 16 × 16 patch grid'),
    },
    {
      layerId: 'conditioning',
      text: 't = 999 and the label “tabby cat” give a 1152-number conditioning vector. At t = 999 it says: “nothing to see, draw the average tabby cat”; at t = 10 it will say: “polish the whiskers”.',
      visual: () => ({ kind: 'vectors', rows: cond(999, 'tabby cat', 21).rows, caption: 'first 64 of the embedding values' }),
    },
    {
      layerId: 'blocks',
      text: '28 blocks of 16 heads (72 numbers each). Here is where the patch “eye L” looks, head by head: some heads stay local, some seek similar patches, some look everywhere. Together they place a face in the noise.',
      visual: () => mapsVisual(ditXl().heads, 16, '8 of the 16 heads of one late block: where “eye L” looks on the 16 × 16 grid'),
    },
    {
      layerId: 'final',
      text: 'The final layer rebuilds 8×32×32. The predicted noise ε̂ is almost the input noise itself; the tiny difference (the average cat) is what the sampler will subtract.',
      visual: () => mapsVisual(ditXl().out, 8, 'ε̂ (channels 1–4) and variance (5–8)'),
    },
  ],
  output:
    'ε̂ ≈ the noise that was added. Removing a little of it moves the latent one step toward a cat. After about 250 steps like this one (each is a full pass through 28 blocks), the VAE decoder turns the latent into a 256×256 picture.',
}

// ---------------------------------------------------------------- Stable Diffusion U-Net

const sd = lazy(() => {
  const t = 300
  const ab = alphaBar(t)
  const x0 = catLatent(64)
  const eps = gaussGrids(64, 64, 41, 4)
  return { xt: noisy(x0, eps, ab), out: predictedNoise(x0, eps, ab) }
})

const sdExample: WorkedExample = {
  presetId: 'ldm-sd15-unet',
  title: 'Prompt: “a cartoon cat with green eyes”',
  input: {
    kind: 'latent',
    description:
      'The prompt becomes 77 tokens × 768 numbers (CLIP). The 512×512 picture lives as a 4×64×64 latent, noised to t = 300. The U-Net receives the latent, t and the 77×768 prompt.',
    visual: () => ({ kind: 'image', channels: showRgb(sd().xt, 0.4), caption: 'noisy latent x_300, 4 × 64 × 64 (3 channels shown as RGB)' }),
  },
  steps: [
    {
      layerId: 'unet',
      text: 'The latent shrinks 64→32→16→8 while channels grow 320→640→1280, crosses the middle block, then climbs back using skip connections. Cross-attention (3 of 4 levels) lets each latent pixel read the prompt tokens. Out: predicted noise.',
      visual: () => mapsVisual(sd().out, 4, 'predicted noise ε̂, 4 × 64 × 64: faint cat edges mark what it could not call noise'),
    },
  ],
  output:
    'ε̂ with the shape of the latent (4×64×64). The sampler subtracts a part of it, then calls the U-Net again (about 20 to 50 times), twice per step with and without the prompt for guidance. The VAE decoder finally paints the 512×512 picture.',
}

// ---------------------------------------------------------------- ControlNet

const cn = lazy(() => {
  const hint = edgeHint(128)
  const small = shrink(hint[0], 2) // 64×64: where the drawn lines are
  const soft = blur(small)
  const r = gaussGrids(64, 64, 63, 4)
  const control = [1, -0.8, 0.6, -0.4].map((k, c) => grid(64, 64, (x, y) => k * at(soft, x, y) + 0.12 * at(r[c], x, y)))
  return { hint, control }
})

const controlnetExample: WorkedExample = {
  presetId: 'controlnet-sd15',
  title: 'Redraw my sketch: ControlNet with edges',
  input: {
    kind: 'image',
    description:
      'A line drawing of a cat (3×512×512, shown at 128) is the hint. The ControlNet also gets the same noisy 4×64×64 latent as the U-Net, the timestep and the 77×768 prompt.',
    visual: () => ({ kind: 'image', channels: cn().hint, caption: 'hint, 3 × 512 × 512 (shown at 128 × 128)' }),
  },
  steps: [
    {
      layerId: 'controlnet',
      text: 'A small conv stack (16, 32, 96, 256 channels) squeezes the 512×512 hint to 64×64, so it can be added to the latent. A trainable copy of the U-Net encoder reads it, and zero-initialised convs send the control signal into the frozen U-Net.',
      visual: () => mapsVisual(cn().control, 4, 'control signal at 64 × 64: it follows the lines of the sketch'),
    },
  ],
  output:
    'Residuals added to the frozen U-Net’s skip connections. The U-Net then predicts noise that respects the lines of the sketch while the prompt decides colours and style. Only the 361 279 120 ControlNet parameters were trained.',
}

export const examples: WorkedExample[] = [ditSExample, ditXlExample, sdExample, controlnetExample]
