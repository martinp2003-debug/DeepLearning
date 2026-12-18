import type { Grid, WorkedExample } from './types'
import { gauss, grid, mapsVisual, mix, rng } from './synth'
import { addCheckerboard, blurImage, criticTrace, faces, featureMaps, modulate, noiseVector, resample, styleVector, suspectField } from './gans.synth'

// ---- GAN demos. Activations are approximated: maps are built from the target picture, with noise that fades as layers refine it. ----

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

const img = (channels: Grid[], caption: string) => ({ kind: 'image' as const, channels, caption })

// ===== DCGAN generator: noise → face =====

const gen = lazy(() => {
  const face = faces.fake(64)
  const z = noiseVector(100, 11)
  const d1 = featureMaps(blurImage(face, 4), 4, 8, 21, 0.75)
  const d2 = featureMaps(blurImage(face, 3), 8, 8, 22, 0.55)
  const d3 = featureMaps(blurImage(face, 2), 16, 8, 23, 0.35)
  const d4 = featureMaps(blurImage(face, 1), 32, 8, 24, 0.18)
  const rn = rng(25)
  const raw = face.map((g) => grid(64, 64, (x, y) => 0.5 + 0.55 * (g.data[y * 64 + x] - 0.5) + 0.09 * gauss(rn)))
  return { face, z, d1, d2, d3, d4, raw }
})

const dcganGenerator: WorkedExample = {
  presetId: 'dcgan-generator',
  title: 'Noise in, a face out',
  input: {
    kind: 'noise',
    description: 'A batch of 16 noise vectors z, each made of 100 random numbers. Follow one of them: nothing in it looks like a face yet, but the generator will turn it into one.',
    visual: () => ({ kind: 'vector', values: gen().z, caption: 'z: 100 random numbers, shape 100 × 1 × 1' }),
  },
  steps: [
    { layerId: 'deconv1', text: 'A transposed convolution (4×4, stride 1, 819 200 weights) blows the 100 numbers up into 512 tiny 4×4 maps. This is only a rough layout: dark on top (hair), brighter in the middle.', visual: () => mapsVisual(gen().d1, 512, '8 of the 512 maps, 4 × 4') },
    { layerId: 'deconv2', text: 'Stride 2 doubles the size: 256 maps of 8×8. Zones start to separate: head, hair, background. Each output pixel is a weighted sum of the 4×4 patches that "paint" it.', visual: () => mapsVisual(gen().d2, 256, '8 of the 256 maps, 8 × 8') },
    { layerId: 'deconv3', text: '128 maps of 16×16. Two eye blobs and a mouth band appear. Fewer channels, more pixels: the network trades "what" for "where".', visual: () => mapsVisual(gen().d3, 128, '8 of the 128 maps, 16 × 16') },
    { layerId: 'deconv4', text: '64 maps of 32×32: hair outline, cheeks, shading. Noise is fading out as every layer is more constrained by the previous one.', visual: () => mapsVisual(gen().d4, 64, '8 of the 64 maps, 32 × 32') },
    { layerId: 'deconv5', text: 'The last deconvolution merges the 64 maps into 3 channels (red, green, blue) of 64×64. Raw values: a face, but washed out and grainy.', visual: () => img(gen().raw, 'raw output, 3 × 64 × 64') },
    { layerId: 'tanh', text: 'Tanh squashes every value into [−1, 1], the range real images were rescaled to. Contrast comes back: a smiling face that never existed.', visual: () => img(gen().face, 'generated face, 3 × 64 × 64') },
  ],
  output: '16 fake 64×64 colour images, one per z. Nudge z a little and the face changes smoothly. The discriminator judges them during training.',
}

// ===== DCGAN discriminator: real or fake face? =====

const disc = lazy(() => {
  const fake = addCheckerboard(faces.glitchy(64), 0.05)
  return { fake, t: criticTrace(fake, 31, suspectField(0.07, 1)) }
})

const dcganDiscriminator: WorkedExample = {
  presetId: 'dcgan-discriminator',
  title: 'Real or fake face?',
  input: {
    kind: 'image',
    description: 'A batch of 16 colour images, 64×64. Follow one produced by a generator: its right eye sits a bit too low and a faint checkerboard texture covers it.',
    visual: () => img(disc().fake, '3 × 64 × 64'),
  },
  steps: [
    { layerId: 'conv1', text: '64 filters of 4×4, stride 2: edges, colour contrasts… and one filter that responds to the checkerboard texture, lit up everywhere. Size 64 → 32.', visual: () => mapsVisual(disc().t.c1, 64, '8 of the 64 maps, 32 × 32') },
    { layerId: 'conv2', text: '128 maps of 16×16 combine edges into textures (hair, skin). BatchNorm and LeakyReLU follow each convolution. The same size-halving trick as a CNN, but with strides instead of pooling.', visual: () => mapsVisual(disc().t.c2, 128, '8 of the 128 maps, 16 × 16') },
    { layerId: 'conv3', text: '256 maps of 8×8: facial parts. One map lights up on the misplaced right eye, a first red flag.', visual: () => mapsVisual(disc().t.c3, 256, '8 of the 256 maps, 8 × 8') },
    { layerId: 'conv4', text: '512 maps of 4×4 summarise the whole image: "eyes not aligned", "texture too regular". Each value now sees almost the entire picture.', visual: () => mapsVisual(disc().t.c4, 512, '8 of the 512 maps, 4 × 4') },
    { layerId: 'score', text: 'A last 4×4 convolution looks at all 512×4×4 = 8 192 values at once and returns a single number, the logit: −2.6, strongly negative.', visual: () => ({ kind: 'tokens', tokens: ['logit = −2.6'], weights: [0.1], caption: 'one number per image, shape 1 × 1 × 1' }) },
    { layerId: 'sigmoid', text: 'Sigmoid turns −2.6 into a probability: 7 % real, 93 % fake. The generator gets caught, and learns from this verdict.', visual: () => ({ kind: 'probs', items: [{ label: 'fake', p: 0.931 }, { label: 'real', p: 0.069 }], caption: 'sigmoid(−2.6) ≈ 0.07 = P(real)' }) },
  ],
  output: 'One probability of "real" per image (here 0.07). During training it is compared with the true label, real or fake, for both players.',
}

// ===== WGAN critic: an unbounded score =====

const wgan = lazy(() => {
  const real = faces.real(64)
  return { real, t: criticTrace(real, 41) }
})

const wganCritic: WorkedExample = {
  presetId: 'wgan-critic',
  title: 'A critic that scores, not judges',
  input: {
    kind: 'image',
    description: 'A batch of 16 colour images, 64×64. Follow one real portrait from the training set. The critic has the same convolutions as a DCGAN discriminator.',
    visual: () => img(wgan().real, '3 × 64 × 64'),
  },
  steps: [
    { layerId: 'conv1', text: '64 filters of 4×4, stride 2 find edges and colour contrasts. This photo is clean, so the checkerboard filter stays nearly silent. Size 64 → 32.', visual: () => mapsVisual(wgan().t.c1, 64, '8 of the 64 maps, 32 × 32') },
    { layerId: 'conv2', text: '128 maps of 16×16: hair strands, skin texture, eye outlines.', visual: () => mapsVisual(wgan().t.c2, 128, '8 of the 128 maps, 16 × 16') },
    { layerId: 'conv3', text: '256 maps of 8×8: face parts, in the right places and with consistent lighting.', visual: () => mapsVisual(wgan().t.c3, 256, '8 of the 256 maps, 8 × 8') },
    { layerId: 'conv4', text: '512 maps of 4×4: a global summary of the portrait. Nothing odd to report.', visual: () => mapsVisual(wgan().t.c4, 512, '8 of the 512 maps, 4 × 4') },
    { layerId: 'score', text: 'The last convolution outputs one raw score, +3.2, and no Sigmoid squashes it. A fake face scores around −2.9: the gap (≈ 6) estimates how far apart the two distributions are.', visual: () => ({ kind: 'tokens', tokens: ['real face: +3.2', 'fake face: −2.9'], weights: [1, 0.05], caption: 'unbounded scores, no probability' }) },
  ],
  output: 'One real number per image, any sign and any size. Training pushes real scores up and fake scores down, as long as the weights stay clipped to keep the critic 1-Lipschitz.',
}

// ===== WGAN-GP critic: scoring a real/fake blend =====

const gp = lazy(() => {
  const a = faces.real(64)
  const b = faces.fake(64)
  const mixed = a.map((g, c) => mix([g, b[c]], [0.5, 0.5]))
  return { mixed, t: criticTrace(mixed, 51) }
})

const wganGpCritic: WorkedExample = {
  presetId: 'wgan-gp-critic',
  title: 'Scoring a real/fake blend (gradient penalty)',
  input: {
    kind: 'image',
    description: 'During training the critic also sees x̂, a random point on the line between a real image and a fake one (here 50/50). The penalty is computed there.',
    visual: () => img(gp().mixed, 'x̂ = 0.5·real + 0.5·fake, 3 × 64 × 64'),
  },
  steps: [
    { layerId: 'conv1', text: 'Same strided 4×4 convolutions as the other critics: 64 maps of 32×32. The ghostly double outline of the two faces shows up as doubled edges.', visual: () => mapsVisual(gp().t.c1, 64, '8 of the 64 maps, 32 × 32') },
    { layerId: 'conv2', text: '128 maps of 16×16, still before any normalisation.', visual: () => mapsVisual(gp().t.c2, 128, '8 of the 128 maps, 16 × 16') },
    { layerId: 'norm2', text: 'InstanceNorm rescales each map of this image on its own (mean 0, variance 1). It never mixes in the other 15 images, so the score depends only on x̂ and its gradient is well defined.', visual: () => mapsVisual(gp().t.n2, 128, 'each map normalised alone, 16 × 16') },
    { layerId: 'conv3', text: '256 maps of 8×8: the critic is unsure, since the blend has features of both a real and a fake face.', visual: () => mapsVisual(gp().t.c3, 256, '8 of the 256 maps, 8 × 8') },
    { layerId: 'conv4', text: '512 maps of 4×4 summarise the whole blend.', visual: () => mapsVisual(gp().t.c4, 512, '8 of the 512 maps, 4 × 4') },
    { layerId: 'score', text: 'The blend scores −0.4, between the real (+3.2) and fake (−2.9) scores. Backprop through the critic gives ∇ of this score with respect to the pixels; training pushes its norm to 1.', visual: () => ({ kind: 'tokens', tokens: ['real: +3.2', 'blend: −0.4', 'fake: −2.9'], weights: [1, 0.5, 0.05], caption: 'the score slides smoothly from fake to real' }) },
  ],
  output: 'A raw score for x̂. The penalty λ·(‖∇ₓ̂ score‖ − 1)² keeps the critic 1-Lipschitz without clipping its weights.',
}

// ===== StyleGAN mapping network: z → w =====

const mapping = lazy(() => {
  const z = noiseVector(512, 61)
  const w = (t: number) => styleVector(z, t, 62)
  return { z, w }
})

const mappingRows = (layer: string, t: number) => () => ({
  kind: 'vectors' as const,
  rows: [{ label: 'z (input)', values: mapping().z }, { label: layer, values: mapping().w(t) }],
  caption: '512 values per row. Illustration: the layer output is more organised than z',
})

const styleganMapping: WorkedExample = {
  presetId: 'stylegan-mapping',
  title: 'From noise z to style vector w',
  input: {
    kind: 'latent',
    description: 'A batch of 16 noise vectors z of 512 numbers. Follow one: pure Gaussian noise, with no structure at all (a "face identity" nobody can read).',
    visual: () => ({ kind: 'vector', values: mapping().z, caption: 'z, 512 numbers ~ N(0, 1)' }),
  },
  steps: [
    { layerId: 'fc1', text: 'A fully connected layer (512 × 512 weights + 512 biases = 262 656 parameters) mixes all 512 numbers, then a LeakyReLU. Each output is already a different blend of z.', visual: mappingRows('after fc1', 0.2) },
    { layerId: 'fc2', text: 'Second layer, same size. Mixing again and again lets the network untangle z: directions that matter (age, smile…) start to line up with single values.', visual: mappingRows('after fc2', 0.35) },
    { layerId: 'fc4', text: 'Halfway through the 8 layers: bands of neighbouring values begin to move together.', visual: mappingRows('after fc4', 0.6) },
    { layerId: 'fc6', text: 'Almost there: the vector is organised in groups, unlike the raw noise on the first row.', visual: mappingRows('after fc6', 0.8) },
    { layerId: 'fc8', text: 'The 8th layer outputs w, still 512 numbers. The 8 layers cost 2 101 248 parameters, and w feeds every synthesis block.', visual: mappingRows('w (output)', 1) },
  ],
  output: 'A style vector w of 512 numbers per image. Each synthesis block turns it into per-channel scales that control the picture at its own resolution.',
}

// ===== StyleGAN2 synthesis block: 64 → 128 =====

const synth = lazy(() => {
  const face = faces.fake(128)
  const low = blurImage([resample(face[0], 64, 64), resample(face[1], 64, 64), resample(face[2], 64, 64)], 1)
  const input = featureMaps(low, 64, 8, 71, 0.25)
  const up = input.map((m) => resample(m, 128, 128))
  const s1 = modulate(featureMaps(blurImage(face, 2), 128, 8, 72, 0.2), 73)
  const s2 = modulate(featureMaps(blurImage(face, 1), 128, 8, 74, 0.1), 75)
  return { face, input, up, s1, s2 }
})

const styleganSynthesisBlock: WorkedExample = {
  presetId: 'stylegan-synthesis-block',
  title: 'One StyleGAN block: 64×64 → 128×128',
  input: {
    kind: 'latent',
    description: 'A batch of 4 stacks of 512 feature maps of 64×64 coming from the previous block (a blurry face). The style w is an implicit second input.',
    visual: () => mapsVisual(synth().input, 512, '8 of the 512 maps, 64 × 64'),
  },
  steps: [
    { layerId: 'upsample', text: 'Bilinear upsampling doubles each of the 512 maps to 128×128. No new detail yet, only a smooth enlargement: the face is as blurry as before, just bigger.', visual: () => mapsVisual(synth().up, 512, '8 of the 512 maps, 128 × 128') },
    { layerId: 'style1', text: 'w is turned into one scale per channel. Those scales modulate the 3×3 kernels (some maps amplified, others muted), then a convolution mixes them into 256 maps. Coarse details sharpen.', visual: () => mapsVisual(synth().s1, 256, '8 of the 256 maps, 128 × 128') },
    { layerId: 'style2', text: 'Second styled convolution, with a new set of scales: finer details such as hair strands and skin texture. Demodulation keeps the amplitudes stable.', visual: () => mapsVisual(synth().s2, 256, '8 of the 256 maps, 128 × 128') },
    { layerId: 'to_rgb', text: 'A 1×1 modulated convolution reads the 256 maps into 3 colour channels: a 128×128 face, sharper than the 64×64 input of this block.', visual: () => img(synth().face, '3 × 128 × 128') },
  ],
  output: 'An RGB image of 128×128 that the next block will refine. The block uses the same style w throughout: change w here and only this resolution\'s details change.',
}

export const examples: WorkedExample[] = [dcganGenerator, dcganDiscriminator, wganCritic, wganGpCritic, styleganMapping, styleganSynthesisBlock]

