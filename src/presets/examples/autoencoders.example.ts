import type { Visual, WorkedExample } from './types'
import { catImage, conv, digitImage, flatten, gauss, kernels, mapsVisual, mix, relu, resize, rng } from './synth'
import { blurEdge, boxDown, cells, clamp01, codebookSlice, decoderMaps, decoderMapsRaw, firstMaps, lazy, latentCode, quantize, reconstruct, squaredError, stridedMaps, toLogits } from './autoencoders.synth'

// ---- VAE: a handwritten 3 becomes a Gaussian cloud, one draw z is decoded back into a 3 ----
const vae = lazy(() => {
  const img = digitImage(3)
  const c1 = firstMaps(img, 8)
  const c2 = stridedMaps(c1, 8, 12)
  const flat = flatten(stridedMaps(c1, 32, 12).map((m) => resize(m, 7, 7)))
  const mu = latentCode(20, 33).map((v) => v * 1.2)
  const sigma = new Float32Array(20).map((_, i) => 0.25 + 0.5 * Math.abs(Math.sin(i * 1.7 + 1)))
  mu[0] = 0.9; mu[1] = -0.6; sigma[0] = 0.45; sigma[1] = 0.5
  const r = rng(77)
  const eps = new Float32Array(20).map(() => gauss(r))
  const z = mu.map((m, i) => m + sigma[i] * eps[i])
  const rs = rng(5)
  const samples: [number, number][] = Array.from({ length: 24 }, () => [mu[0] + sigma[0] * gauss(rs), mu[1] + sigma[1] * gauss(rs)])
  const rec = reconstruct(img, 2, 1, 9)
  const raw7 = decoderMapsRaw(rec, 7, 32, 31)
  return {
    img, c1, c2, flat, mu, sigma, eps, z, samples, rec,
    fc: flatten(raw7), reshape: raw7.map(relu), d1: decoderMaps(rec, 14, 8, 32), logits: toLogits(rec),
    err: squaredError(img, rec),
  }
})

const pair = (a: Visual & { kind: 'image' }, b: Visual & { kind: 'image' }, labels: [string, string]): Visual => ({
  kind: 'compare', relation: 'versus', left: { label: labels[0], visual: a }, right: { label: labels[1], visual: b },
})

const vaeExample: WorkedExample = {
  presetId: 'vae-mnist',
  title: 'A handwritten 3 becomes a cloud, not a point',
  input: {
    kind: 'image',
    description: 'A batch of 64 handwritten digits, 28×28 grey pixels each. Follow one of them, a 3.',
    visual: () => ({ kind: 'image', channels: [vae().img], caption: '1 × 28 × 28' }),
  },
  steps: [
    { layerId: 'enc_conv1', op: '3×3 conv, 16 filters, /2', text: '16 small 3×3 filters slide over the 3 with stride 2: strokes, edges and curves light up. The picture shrinks from 28×28 to 14×14.', visual: () => mapsVisual(vae().c1, 16, '8 of the 16 maps, 14 × 14') },
    { layerId: 'enc_conv2', op: '3×3 conv, 32 filters, /2', text: '32 filters combine those strokes into bigger pieces (a corner, a junction, a loop). Stride 2 again: 14×14 → 7×7.', visual: () => mapsVisual(vae().c2, 32, '8 of the 32 maps, 7 × 7') },
    { layerId: 'flatten', op: 'unroll 32 × 7 × 7', text: 'Unrolled into a list of 32 × 7 × 7 = 1 568 numbers, ready for the bottleneck.', visual: () => ({ kind: 'vector', values: vae().flat, caption: '1 568 values' }) },
    {
      layerId: 'vae', part: 'μ and log variance', shape: [64, 20], op: 'two linear layers',
      text: 'Two linear layers read the 1 568 numbers and write 20 means μ (where the 3 sits) and 20 log variances. Together they describe a distribution.',
      visual: () => ({ kind: 'vectors', rows: [{ label: 'μ', values: vae().mu }, { label: 'log variance', values: vae().sigma.map((v) => 2 * Math.log(v)) }], caption: 'latent dimension 20' }),
    },
    {
      layerId: 'vae', part: 'draw z', shape: [64, 20], op: 'exp(logvar/2), then sample',
      text: 'Convert log variance to standard deviation σ, then draw standard normal noise ε. The sample z = μ + σ·ε is one point in the cloud. Two of the 20 dimensions are drawn here; the other digits sit in other places.',
      visual: () => ({
        kind: 'latent', space: 'gaussian', mu: [vae().mu[0], vae().mu[1]], sigma: [vae().sigma[0], vae().sigma[1]], z: [vae().z[0], vae().z[1]],
        samples: vae().samples, label: '3',
        others: [{ mu: [-1.4, 0.9], sigma: [0.4, 0.4], label: '1' }, { mu: [-0.3, 1.6], sigma: [0.45, 0.35], label: '7' }, { mu: [1.7, 0.9], sigma: [0.4, 0.45], label: '0' }, { mu: [0.1, -1.6], sigma: [0.4, 0.4], label: '8' }],
        caption: 'dims 1–2 of z, 24 other draws',
      }),
    },
    { layerId: 'dec_fc', op: 'linear 20 → 1 568', text: 'The decoder expands the 20 numbers of z into 1 568. Draw z again and you get a slightly different plan: that is where new digits come from.', visual: () => ({ kind: 'vector', values: vae().fc, caption: '1 568 values, before ReLU' }) },
    { layerId: 'reshape', op: 'ReLU, fold to 32 × 7 × 7', text: 'ReLU keeps the positive values and the list is folded into 32 maps of 7×7: a coarse sketch of a 3, two bumps stacked on the right.', visual: () => mapsVisual(vae().reshape, 32, '8 of the 32 maps, 7 × 7') },
    { layerId: 'dec_conv1', op: '3×3 transposed conv, ×2', text: 'The first transposed convolution doubles the size (7 → 14) and draws the strokes: 16 maps.', visual: () => mapsVisual(vae().d1, 16, '8 of the 16 maps, 14 × 14') },
    { layerId: 'dec_conv2', op: '3×3 transposed conv, ×2', text: 'The last one paints 28×28 pixel scores: ink where they are high, background where they are low.', visual: () => ({ kind: 'image', channels: [vae().logits], scale: 'heat', caption: '1 × 28 × 28, raw scores' }) },
    {
      layerId: 'sigmoid', op: 'sigmoid → grey levels',
      text: 'Sigmoid turns scores into grey levels in 0..1. The 3 is back, a little blurrier: sampling noise costs some detail. To generate, skip the encoder and decode z ~ N(0, I).',
      visual: () => pair({ kind: 'image', channels: [vae().img] }, { kind: 'image', channels: [vae().rec] }, ['input x', 'reconstruction x̂']),
    },
  ],
  training: {
    op: 'reconstruction + KL',
    text: 'Reconstruction: the squared error between x and x̂ over the 784 pixels (6.6 here) pulls the output towards the input. KL (12.3 here) pulls this cloud towards N(0, I): μ towards 0, σ towards 1.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'input x', visual: { kind: 'image', channels: [vae().img] } },
        { label: 'output x̂', visual: { kind: 'image', channels: [vae().rec] } },
        { label: '(x − x̂)²', visual: { kind: 'image', channels: [vae().err], scale: 'heat' } },
      ],
      caption: 'the error sits on the blurred strokes',
    }),
    backprop: 'The error flows back through the decoder, then across the sampling z = μ + σ·ε to μ and σ (ε is fixed noise), then the encoder. The 4 convs and 3 linear layers (two heads, one decoder) learn; ReLU, flatten and sigmoid have no weights.',
  },
  output: 'A reconstruction of the digit. Because training also pulls every cloud towards N(0, I), decoding random noise gives new, plausible digits too.',
}

// ---- VQ-VAE: a cartoon cat becomes a 16×16 grid of codebook indices, then is rebuilt from them ----
const vq = lazy(() => {
  const img = catImage(64)
  const lum = mix(img, [0.3, 0.6, 0.1])
  const c1 = [
    conv(lum, kernels.edgeX, 2, 1), conv(lum, kernels.edgeY, 2, 1), conv(lum, kernels.diag, 2, 1), conv(lum, kernels.laplace, 2, 1),
    mix([img[0], img[2]], [1, -1]), mix([img[1], img[0]], [1, -0.6]), conv(img[0], kernels.blur, 2, 1), conv(img[2], kernels.sharpen, 2, 1),
  ].map((g, i) => relu(i >= 4 && i < 6 ? resize(g, 32, 32) : g))
  const c2 = stridedMaps(c1, 8, 13)
  const toCodes = stridedMaps(c1, 8, 14).map((m) => resize(m, 16, 16))
  const small = img.map((g) => boxDown(g, 4))
  const { snapped } = quantize(small)
  const up = snapped.map((g) => blurEdge(resize(g, 64, 64), 3))
  const recon = img.map((g, c) => clamp01(mix([up[c], g, blurEdge(g, 2)], [0.6, 0.15, 0.25])))
  const lowRes = (n: number, seed: number) => decoderMaps(mix(snapped, [0.3, 0.6, 0.1]), n, 8, seed, 0.015)
  const slice = codebookSlice(36, [3, 9, 14, 22, 27, 33], 8)
  return { img, c1, c2, toCodes, snapped, grid: cells(snapped, 64), slice, d1: lowRes(16, 41), d2: lowRes(32, 42), recon }
})

const vqExample: WorkedExample = {
  presetId: 'vqvae',
  title: 'A cartoon cat spelled with 512 "words"',
  input: {
    kind: 'image',
    description: 'A batch of 8 colour images, 64×64 pixels. Follow one of them, a cartoon cat: 3 × 64 × 64 numbers.',
    visual: () => ({ kind: 'image', channels: vq().img, caption: '3 × 64 × 64' }),
  },
  steps: [
    { layerId: 'enc_conv1', op: '4×4 conv, 128 filters, /2', text: '128 filters of 4×4 with stride 2 look for edges, colour contrasts and fur texture. The cat shrinks from 64×64 to 32×32.', visual: () => mapsVisual(vq().c1, 128, '8 of the 128 maps, 32 × 32') },
    { layerId: 'enc_conv2', op: '4×4 conv, 256 filters, /2', text: '256 filters combine them into bigger shapes (ear tips, eyes, whiskers). Stride 2 again: 32×32 → 16×16.', visual: () => mapsVisual(vq().c2, 256, '8 of the 256 maps, 16 × 16') },
    { layerId: 'to_codes', op: '1×1 conv, 256 → 64', text: 'A 1×1 convolution squeezes the 256 channels into 64: each of the 16×16 = 256 cells is now a vector z_e of 64 numbers.', visual: () => mapsVisual(vq().toCodes, 64, '8 of the 64 channels, 16 × 16') },
    {
      layerId: 'vq', part: 'nearest entry', shape: [8, 64, 16, 16], op: 'nearest of 512 vectors',
      text: 'Each cell vector z_e is compared with the 512 vectors of the codebook and replaced by the closest one. Here 6 cells, 36 of the 512 entries, 2 of the 64 dimensions.',
      visual: () => ({ kind: 'latent', space: 'codebook', codes: vq().slice.codes, vectors: vq().slice.vectors, caption: 'each vector snaps to its nearest entry' }),
    },
    {
      layerId: 'vq', part: 'grid of codes', shape: [8, 16, 16], op: '256 cells → 256 indices',
      text: 'The indices form an 8×16×16 batch. Each index selects one 64-value codebook vector, so the decoder gets 8×64×16×16 values. Colours are illustrative.',
      visual: () => ({ kind: 'overlay', base: vq().grid, lattice: { cols: 16, rows: 16 }, caption: '16 × 16 codes, one entry per cell' }),
    },
    { layerId: 'dec_conv1', op: '3×3 conv, 256 filters', text: 'The decoder only sees the snapped vectors. A 3×3 convolution mixes each cell with its neighbours into 256 maps, still 16×16.', visual: () => mapsVisual(vq().d1, 256, '8 of the 256 maps, 16 × 16') },
    { layerId: 'dec_conv2', op: '4×4 transposed conv, ×2', text: 'A transposed convolution doubles the size: 16×16 → 32×32, 128 maps. Blocky cells start to blend into smooth shapes.', visual: () => mapsVisual(vq().d2, 128, '8 of the 128 maps, 32 × 32') },
    {
      layerId: 'dec_conv3', op: '4×4 transposed conv, ×2',
      text: 'The last transposed convolution paints 3×64×64. The cat is back, but its colours are flattened: only 512 vectors were available to describe it.',
      visual: () => pair({ kind: 'image', channels: vq().img }, { kind: 'image', channels: vq().recon }, ['input x', 'reconstruction x̂']),
    },
  ],
  training: {
    op: 'recon + codebook + β·commit',
    text: 'Three terms: reconstruction (x against x̂), codebook (moves the chosen vector e towards z_e) and commitment (β = 0.25: keeps z_e close to e). The loss on x̂ alone cannot teach the codebook.',
    visual: () => pair({ kind: 'image', channels: vq().img }, { kind: 'image', channels: vq().recon }, ['input x', 'reconstruction x̂']),
    backprop: 'Rounding to the nearest entry has no gradient. Straight-through: the gradient reaching the decoder input is copied to z_e. The convs and the 512 × 64 codebook learn; the codebook through its own term.',
  },
  output: 'A reconstruction of the image from just 256 code indices. Those discrete codes are what later models (a Transformer prior, as in DALL·E 1) learn to generate, like words in a sentence.',
}

export const examples: WorkedExample[] = [vaeExample, vqExample]
