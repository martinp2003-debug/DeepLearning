import type { WorkedExample } from './types'
import { catImage, conv, digitImage, flatten, gauss, kernels, mapsVisual, mix, relu, resize, rng } from './synth'
import { blurEdge, boxDown, clamp01, decoderMaps, firstMaps, lazy, latentCode, quantize, reconstruct, stridedMaps, toLogits } from './autoencoders.synth'

// ---- Auto-encoder: a handwritten 4 is squeezed into 32 numbers, then redrawn ----
const ae = lazy(() => {
  const img = digitImage(4)
  const c1 = firstMaps(img, 8)
  const c2 = stridedMaps(c1, 8, 11)
  const flat = flatten(stridedMaps(c1, 32, 11).map((m) => resize(m, 7, 7)))
  const code = latentCode(32, 4)
  const rec = reconstruct(img, 1)
  const fc = latentCode(1568, 5)
  const reshape = decoderMaps(rec, 7, 8, 21)
  const d1 = decoderMaps(rec, 14, 8, 22)
  return { img, c1, c2, flat, code, rec, fc, reshape, d1, logits: toLogits(rec) }
})

// ---- VAE: a handwritten 3, but the bottleneck predicts a Gaussian and samples from it ----
const vae = lazy(() => {
  const img = digitImage(3)
  const c1 = firstMaps(img, 8)
  const c2 = stridedMaps(c1, 8, 12)
  const flat = flatten(stridedMaps(c1, 32, 12).map((m) => resize(m, 7, 7)))
  const mu = latentCode(20, 33).map((v) => v * 1.2)
  const sigma = new Float32Array(20).map((_, i) => 0.25 + 0.5 * Math.abs(Math.sin(i * 1.7 + 1)))
  const r = rng(77)
  const eps = new Float32Array(20).map(() => gauss(r))
  const z = mu.map((m, i) => m + sigma[i] * eps[i])
  const rec = reconstruct(img, 2, 1, 9)
  const fc = latentCode(1568, 6)
  const reshape = decoderMaps(rec, 7, 8, 31)
  const d1 = decoderMaps(rec, 14, 8, 32)
  return { img, c1, c2, flat, mu, sigma, eps, z, rec, fc, reshape, d1, logits: toLogits(rec) }
})

const encoderTexts = (n: string) => ({
  c1: `16 small 3×3 filters slide over the ${n} with stride 2: strokes, edges and curves light up. The picture shrinks from 28×28 to 14×14.`,
  c2: '32 filters combine those strokes into bigger pieces (a corner, a junction, a loop). Stride 2 again: 14×14 → 7×7.',
})

const base: WorkedExample[] = [
  {
    presetId: 'ae-mnist',
    title: 'Squeeze a handwritten 4 into 32 numbers',
    input: {
      kind: 'image',
      description: 'A batch of 64 handwritten digits, 28×28 grey pixels each. Follow one of them, a 4: 784 numbers between 0 (black) and 1 (white).',
      visual: () => ({ kind: 'image', channels: [ae().img], caption: '1 × 28 × 28' }),
    },
    steps: [
      { layerId: 'enc_conv1', text: encoderTexts('4').c1, visual: () => mapsVisual(ae().c1, 16, '8 of the 16 maps, 14 × 14') },
      { layerId: 'enc_conv2', text: encoderTexts('4').c2, visual: () => mapsVisual(ae().c2, 32, '8 of the 32 maps, 7 × 7') },
      { layerId: 'flatten', text: 'The 32 maps of 7×7 are unrolled into one long list of 32 × 7 × 7 = 1 568 numbers. Still no compression: the picture is only reshaped.', visual: () => ({ kind: 'vector', values: ae().flat, caption: '1 568 values' }) },
      { layerId: 'bottleneck', text: 'The squeeze: a Linear layer keeps only 32 numbers, about 4 % of the 784 pixels. This code is all the decoder will ever know about this 4.', visual: () => ({ kind: 'vector', values: ae().code, caption: 'the code: 32 values' }) },
      { layerId: 'dec_fc', text: 'The decoder starts from the code and expands it back to 1 568 numbers. At this point they are only a blurry plan of the picture.', visual: () => ({ kind: 'vector', values: ae().fc, caption: '1 568 values' }) },
      { layerId: 'reshape', text: 'The list is folded into 32 maps of 7×7: a coarse sketch, one blob where the vertical bar of the 4 will be.', visual: () => mapsVisual(ae().reshape, 32, '8 of the 32 maps, 7 × 7') },
      { layerId: 'dec_conv1', text: 'A transposed convolution doubles the size (7 → 14) and starts to draw strokes: the plan gets sharper.', visual: () => mapsVisual(ae().d1, 16, '8 of the 16 maps, 14 × 14') },
      { layerId: 'dec_conv2', text: 'A last transposed convolution paints 28×28 pixel scores, one channel. Positive where there is ink, negative on the background.', visual: () => ({ kind: 'image', channels: [ae().logits], caption: '1 × 28 × 28, raw scores' }) },
      { layerId: 'sigmoid', text: 'Sigmoid squeezes the scores into [0, 1]: grey levels again. The 4 is back, a bit smoother than the original: the 32 numbers dropped the finest details.', visual: () => ({ kind: 'image', channels: [ae().rec], caption: 'reconstruction, 1 × 28 × 28' }) },
    ],
    output: 'A reconstruction of the input digit. Training minimises its distance to the original; afterwards the 32-number code is useful on its own (compression, search, anomaly detection).',
  },
  {
    presetId: 'vae-mnist',
    title: 'A handwritten 3 becomes a cloud, not a point',
    input: {
      kind: 'image',
      description: 'A batch of 64 handwritten digits, 28×28 grey pixels each. Follow one of them, a 3.',
      visual: () => ({ kind: 'image', channels: [vae().img], caption: '1 × 28 × 28' }),
    },
    steps: [
      { layerId: 'enc_conv1', text: encoderTexts('3').c1, visual: () => mapsVisual(vae().c1, 16, '8 of the 16 maps, 14 × 14') },
      { layerId: 'enc_conv2', text: encoderTexts('3').c2, visual: () => mapsVisual(vae().c2, 32, '8 of the 32 maps, 7 × 7') },
      { layerId: 'flatten', text: 'Unrolled into a list of 32 × 7 × 7 = 1 568 numbers, ready for the bottleneck.', visual: () => ({ kind: 'vector', values: vae().flat, caption: '1 568 values' }) },
      {
        layerId: 'vae',
        text: 'Unlike a plain auto-encoder, the encoder outputs 20 means μ and 20 spreads σ. A fresh noise ε ~ N(0, 1) is drawn and z = μ + σ·ε: this 3 is a small cloud of codes, not one point.',
        visual: () => ({
          kind: 'vectors',
          rows: [
            { label: 'μ', values: vae().mu },
            { label: 'σ', values: vae().sigma },
            { label: 'ε (noise)', values: vae().eps },
            { label: 'z = μ + σ·ε', values: vae().z },
          ],
          caption: 'latent dimension 20',
        }),
      },
      { layerId: 'dec_fc', text: 'The decoder expands the sampled z (20 numbers) to 1 568 numbers. Sample z again and you get a slightly different plan: that is where new digits come from.', visual: () => ({ kind: 'vector', values: vae().fc, caption: '1 568 values' }) },
      { layerId: 'reshape', text: 'Folded into 32 maps of 7×7: a coarse sketch of a 3, two bumps stacked on the right.', visual: () => mapsVisual(vae().reshape, 32, '8 of the 32 maps, 7 × 7') },
      { layerId: 'dec_conv1', text: 'The first transposed convolution doubles the size (7 → 14) and draws the strokes.', visual: () => mapsVisual(vae().d1, 16, '8 of the 16 maps, 14 × 14') },
      { layerId: 'dec_conv2', text: 'The last one paints 28×28 pixel scores: ink where positive, background where negative.', visual: () => ({ kind: 'image', channels: [vae().logits], caption: '1 × 28 × 28, raw scores' }) },
      { layerId: 'sigmoid', text: 'Sigmoid turns the scores into grey levels. A 3, a little blurrier than the original: the sampling noise costs some detail. At generation time you skip the encoder and decode z ~ N(0, I) directly.', visual: () => ({ kind: 'image', channels: [vae().rec], caption: 'reconstruction, 1 × 28 × 28' }) },
    ],
    output: 'A reconstruction of the digit. Because training also pulls every cloud towards N(0, I), decoding random noise gives new, plausible digits too.',
  },
]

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
  const { snapped, codes } = quantize(small)
  const up = snapped.map((g) => blurEdge(resize(g, 64, 64), 3))
  const recon = img.map((g, c) => clamp01(mix([up[c], g, blurEdge(g, 2)], [0.6, 0.15, 0.25])))
  const lowRes = (n: number, seed: number) => decoderMaps(mix(snapped, [0.3, 0.6, 0.1]), n, 8, seed, 0.05)
  return { img, c1, c2, toCodes, snapped, codes, d1: lowRes(16, 41), d2: lowRes(32, 42), recon }
})

base.push({
  presetId: 'vqvae',
  title: 'A cartoon cat spelled with 512 "words"',
  input: {
    kind: 'image',
    description: 'A batch of 8 colour images, 64×64 pixels. Follow one of them, a cartoon cat: 3 × 64 × 64 numbers.',
    visual: () => ({ kind: 'image', channels: vq().img, caption: '3 × 64 × 64' }),
  },
  steps: [
    { layerId: 'enc_conv1', text: '128 filters of 4×4 with stride 2 look for edges, colour contrasts and fur texture. The cat shrinks from 64×64 to 32×32.', visual: () => mapsVisual(vq().c1, 128, '8 of the 128 maps, 32 × 32') },
    { layerId: 'enc_conv2', text: '256 filters combine them into bigger shapes (ear tips, eyes, whiskers). Stride 2 again: 32×32 → 16×16.', visual: () => mapsVisual(vq().c2, 256, '8 of the 256 maps, 16 × 16') },
    { layerId: 'to_codes', text: 'A 1×1 convolution squeezes the 256 channels into 64: each of the 16×16 = 256 cells is now described by a 64-number vector z_e.', visual: () => mapsVisual(vq().toCodes, 64, '8 of the 64 channels, 16 × 16') },
    { layerId: 'vq', text: 'The key step: every cell\'s 64-number vector is replaced by the closest of 512 learned vectors of the codebook. The cat becomes a 16×16 grid of whole numbers from 0 to 511, nothing in between.', visual: () => ({ kind: 'image', channels: vq().snapped, caption: 'each cell snapped to its nearest codebook entry (16 × 16, 512 possible codes)' }) },
    { layerId: 'dec_conv1', text: 'The decoder only sees the snapped vectors. A 3×3 convolution (stride 1, padding 1) mixes each cell with its neighbours into 256 maps, still 16×16.', visual: () => mapsVisual(vq().d1, 256, '8 of the 256 maps, 16 × 16') },
    { layerId: 'dec_conv2', text: 'A transposed convolution doubles the size: 16×16 → 32×32, 128 channels. Blocky cells start to blend into smooth shapes.', visual: () => mapsVisual(vq().d2, 128, '8 of the 128 maps, 32 × 32') },
    { layerId: 'dec_conv3', text: 'A last transposed convolution paints a 3×64×64 picture: the cat is back, with slightly flattened colours, because only 512 colours-and-textures were available.', visual: () => ({ kind: 'image', channels: vq().recon, caption: 'reconstruction, 3 × 64 × 64' }) },
  ],
  output: 'A reconstruction of the image from just 256 code indices. Those discrete codes are what later models (a Transformer prior, as in DALL·E 1) learn to generate, like words in a sentence.',
})

export const examples: WorkedExample[] = base
