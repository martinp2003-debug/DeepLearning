import type { Grid, Panel, Visual, WorkedExample } from './types'
import { gauss, grid, mapsVisual, mix, rng } from './synth'
import { blurImage, criticTrace, faces, gradientMap, noiseVector, preview, responseMap, styleB, styleScales, featureMaps } from './gans.synth'

// ---- GAN demos. Pictures are approximated: they are built from the target face, with noise that fades as layers refine it. ----

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

const img = (channels: Grid[], caption?: string) => ({ kind: 'image' as const, channels, caption })
const versus = (left: Panel, right: Panel, caption?: string): Visual => ({ kind: 'compare', relation: 'versus', left, right, caption })

// ===== DCGAN generator: noise → face =====

const SIZES = [4, 8, 16, 32, 64]
const gen = lazy(() => {
  const face = faces.fake(64)
  const z = noiseVector(100, 11)
  const noise = [0.2, 0.14, 0.09, 0.05]
  const frames = SIZES.slice(0, 4).map((r, i) => preview(face, r, noise[i], 20 + i))
  const rn = rng(25)
  const raw = face.map((g) => grid(64, 64, (x, y) => 0.5 + 0.55 * (g.data[y * 64 + x] - 0.5) + 0.09 * gauss(rn)))
  frames.push(raw)
  return { face, z, d1: featureMaps(frames[0], 4, 8, 21, 0.75), frames, raw }
})

/** The first `n` stages of the picture: 4×4, 8×8, … */
const stages = (n: number, caption: string): Visual => ({
  kind: 'strip',
  frames: SIZES.slice(0, n).map((r, i) => ({ label: `${r}×${r}`, visual: img(gen().frames[i]) })),
  caption,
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
    { layerId: 'deconv1', op: '4×4 transposed conv, 512', text: 'A transposed convolution (4×4, 819 200 weights) blows the 100 numbers up into 512 maps of 4×4. Only a rough layout: dark on top (hair), brighter in the middle.', visual: () => mapsVisual(gen().d1, 512, '8 of the 512 maps, 4 × 4') },
    { layerId: 'deconv2', op: '4×4 transposed conv, ×2', text: 'Stride 2 doubles the size: 256 maps of 8×8. Zones separate: head, hair, background. Below, what the maps say so far, drawn as colours.', visual: () => stages(2, 'preview of the maps in RGB') },
    { layerId: 'deconv3', op: '4×4 transposed conv, ×2', text: '128 maps of 16×16. Two eye blobs and a mouth band appear. Fewer channels, more pixels: the network trades "what" for "where".', visual: () => stages(3, 'preview of the maps in RGB') },
    { layerId: 'deconv4', op: '4×4 transposed conv, ×2', text: '64 maps of 32×32: hair outline, cheeks, shading. Each layer only refines what the previous one drew, so the noise fades.', visual: () => stages(4, 'preview of the maps in RGB') },
    { layerId: 'deconv5', op: '4×4 transposed conv, 3 ch', text: 'The last deconvolution merges the 64 maps into 3 channels (red, green, blue) of 64×64. Raw values: the same face, but washed out and grainy.', visual: () => stages(5, 'the same face, sharper at each layer') },
    { layerId: 'tanh', op: 'tanh → range −1 … 1', text: 'Tanh squashes every value into [−1, 1], the range real images were rescaled to. Contrast comes back: a smiling face that never existed.', visual: () => img(gen().face, 'generated face, 3 × 64 × 64') },
  ],
  training: {
    op: '−log D(G(z))',
    text: 'The discriminator D looks at this face and says "real" with probability 0.18. The generator wants it close to 1: its loss −log D(G(z)) = 1.7 is large. (The paper writes log(1 − D(G(z))).)',
    visual: () => ({ kind: 'probs', items: [{ label: 'real', p: 0.18 }, { label: 'fake', p: 0.82 }], target: 'real', caption: 'D’s verdict on G(z)' }),
    backprop: 'The error passes through D (not updated in this step), reaches the 64×64 pixels, then goes back through tanh and the 5 transposed convs. They and the BatchNorm layers learn. z is not learned.',
  },
  output: '16 fake 64×64 colour images, one per z. Nudge z a little and the face changes smoothly. During training, the DCGAN discriminator downsamples an image with strided convolutions and applies sigmoid to estimate the chance it is real.',
}

// ===== WGAN-GP critic: a real and a fake image, scored =====

const crit = lazy(() => {
  const real = faces.real(64)
  const fake = faces.fake(64)
  const blend = real.map((g, c) => mix([g, fake[c]], [0.5, 0.5]))
  const tr = criticTrace(real, 51)
  const tf = criticTrace(fake, 51)
  const avg = (t: typeof tr) => ({ c1: responseMap(t.c1), c2: responseMap(t.c2), n2: responseMap(t.n2), c3: responseMap(t.c3), c4: responseMap(t.c4) })
  return { real, fake, blend, r: avg(tr), f: avg(tf), grad: gradientMap(blend) }
})

type CritKey = 'c1' | 'c2' | 'n2' | 'c3' | 'c4'
const both = (k: CritKey, caption: string): Visual =>
  versus(
    { label: 'real', visual: { kind: 'image', channels: [crit().r[k]], scale: 'heat' } },
    { label: 'fake', visual: { kind: 'image', channels: [crit().f[k]], scale: 'heat' } },
    caption,
  )

const wganGpCritic: WorkedExample = {
  presetId: 'wgan-gp-critic',
  title: 'Scoring a real face and a fake one',
  input: {
    kind: 'image',
    description: 'A batch of 16 images, real or generated. Follow two of them through the same critic: a real face and a fake one.',
    visual: () => versus({ label: 'real', visual: img(crit().real) }, { label: 'fake', visual: img(crit().fake) }, '3 × 64 × 64 each'),
  },
  steps: [
    { layerId: 'conv1', op: '4×4 conv, 64 filters, /2', text: '64 filters of 4×4, stride 2, look for edges and colour contrasts. Brighter = stronger response, averaged over the maps. Two faces, two different layouts of edges.', visual: () => both('c1', 'mean of 64 maps, 32 × 32') },
    { layerId: 'conv2', op: '4×4 conv, 128 filters, /2', text: '128 maps of 16×16 combine edges into pieces of face. Both pictures are still drawn with the scale of their own maps.', visual: () => both('c2', 'mean of 128 maps, 16 × 16') },
    { layerId: 'norm2', op: 'normalise each map alone', text: 'InstanceNorm rescales each map of one image on its own (mean 0, variance 1). It never mixes in the other 15 images, so a score depends only on its image: a gradient penalty needs that.', visual: () => both('n2', 'same maps, each normalised alone') },
    { layerId: 'conv3', op: '4×4 conv, 256 filters, /2', text: '256 maps of 8×8: whole features (an eye, the hair) rather than edges. The two faces now respond in different places.', visual: () => both('c3', 'mean of 256 maps, 8 × 8') },
    { layerId: 'conv4', op: '4×4 conv, 512 filters, /2', text: '512 maps of 4×4 summarise the whole picture. One last convolution will turn them into one number.', visual: () => both('c4', 'mean of 512 maps, 4 × 4') },
    {
      layerId: 'score', op: '4×4 conv → 1 score',
      text: 'A 4×4 convolution reads all 512 maps and writes one raw score per image. Not a probability: the real face gets +3.2, the fake −2.9 (illustrative values). Training widens that gap.',
      visual: () => versus({ label: 'real · +3.2', visual: img(crit().real) }, { label: 'fake · −2.9', visual: img(crit().fake) }, 'critic scores, higher = more real'),
    },
  ],
  training: {
    op: 'gap + 10·(‖∇‖ − 1)²',
    text: 'The loss = score(fake) − score(real) + λ·(‖∇ₓ̂ D(x̂)‖ − 1)², with λ = 10. The penalty is measured on x̂, a blend of the two: here its gradient has norm 1.3, so it adds 10 × 0.09 = 0.9.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'real · +3.2', visual: img(crit().real) },
        { label: 'x̂ · −0.4', visual: img(crit().blend) },
        { label: 'fake · −2.9', visual: img(crit().fake) },
        { label: '|∇ₓ̂ score|', visual: { kind: 'image', channels: [crit().grad], scale: 'heat' } },
      ],
      caption: 'the penalty keeps the slope at x̂ near 1',
    }),
    backprop: 'Backprop runs twice: through the critic for the two scores, and through the gradient itself at x̂ (a second derivative). All 5 convs and InstanceNorm scales learn; the generator is not touched here.',
  },
  output: 'A raw score for each image. The penalty λ·(‖∇ₓ̂ score‖ − 1)² keeps the critic 1-Lipschitz without clipping its weights.',
}

// ===== StyleGAN2 synthesis block: 64 → 128 =====

const sty = lazy(() => {
  const a = faces.fake(128)
  const b = styleB(128)
  const blurs = (f: Grid[], n: number) => blurImage(f, n)
  const a64 = preview(a, 64, 0, 1)
  return {
    a, b,
    a64: blurImage(a64, 1),
    a128: blurImage(preview(a, 128, 0, 2), 3),
    coarseA: blurs(a, 12), coarseB: blurs(b, 12),
    midA: blurs(a, 4), midB: blurs(b, 4),
    sA: styleScales(128, 91), sB: styleScales(128, 92),
  }
})

const styleganSynthesisBlock: WorkedExample = {
  presetId: 'stylegan-synthesis-block',
  title: 'One style, two looks: 64×64 → 128×128',
  input: {
    kind: 'latent',
    description: 'A batch of 4 stacks of 512 feature maps of 64×64 coming from the previous block: a blurry face. The style w is a second input, which enters the filters.',
    visual: () => img(sty().a64, 'the 512 maps, shown as colours, 64 × 64'),
  },
  steps: [
    { layerId: 'upsample', op: 'bilinear ×2', text: 'Bilinear upsampling doubles each of the 512 maps to 128×128. No new detail, only a smooth enlargement: the face is as blurry as before, just bigger.', visual: () => img(sty().a128, 'the 512 maps, 128 × 128') },
    {
      layerId: 'style1', part: 'two styles', shape: [4, 512], op: 's = A·w',
      text: 'A style w becomes one scale per input channel. Two different styles, A and B, give two different sets of scales: some channels amplified, others muted.',
      visual: () => ({ kind: 'vectors', rows: [{ label: 'scales, style A', values: sty().sA }, { label: 'scales, style B', values: sty().sB }], caption: 'first 128 of the 512 scales' }),
    },
    {
      layerId: 'style1', part: 'modulated conv', op: 'scale weights, 3×3 conv',
      text: 'The scales multiply the 3×3 kernels, then a convolution writes 256 maps. Same input, two styles: the colours and the overall look already differ, the layout is the same.',
      visual: () => versus({ label: 'style A', visual: img(sty().coarseA) }, { label: 'style B', visual: img(sty().coarseB) }, 'same input, 256 maps in colours'),
    },
    {
      layerId: 'style2', op: 'scale weights, 3×3 conv',
      text: 'Second styled convolution, with its own scales: finer details such as hair strands and skin texture. Demodulation keeps the amplitudes stable.',
      visual: () => versus({ label: 'style A', visual: img(sty().midA) }, { label: 'style B', visual: img(sty().midB) }, 'finer detail, 256 maps in colours'),
    },
    {
      layerId: 'to_rgb', op: '1×1 conv → RGB',
      text: 'A 1×1 modulated convolution reads the 256 maps into 3 colour channels: two 128×128 faces from the same input, with a different look.',
      visual: () => versus({ label: 'style A', visual: img(sty().a) }, { label: 'style B', visual: img(sty().b) }, '3 × 128 × 128'),
    },
  ],
  training: {
    op: 'softplus(−D(G(z)))',
    text: 'This block has no loss of its own. The image it helps to make goes to the discriminator after the last block; G is trained so that D rates it as real (logistic loss). Values here are illustrative.',
    visual: () => ({ kind: 'probs', items: [{ label: 'real', p: 0.3 }, { label: 'fake', p: 0.7 }], target: 'real', caption: 'D’s verdict on the final image' }),
    backprop: 'The gradient comes from D, through the later blocks. Here it reaches to_rgb, both styled convs, and each one’s affine layer A, then goes on through the scales to the mapping network. Upsampling has no weights.',
  },
  output: 'An RGB image of 128×128 that the next block will refine. The same style w is used throughout the block: change w and the look changes, the layout stays.',
}

export const examples: WorkedExample[] = [dcganGenerator, wganGpCritic, styleganSynthesisBlock]
