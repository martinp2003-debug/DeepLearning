/**
 * What an architecture diagram alone does not say: the idea that made each model matter, the block
 * that carries it, and how to read its training objective. Keyed by preset id.
 */
export interface FormulaTerm {
  /** KaTeX. */
  tex: string
  meaning: string
}

/** What training does with the output: compare it with something that is not part of the network. */
export interface Loss {
  /** A few words. */
  name: string
  /** What the output is compared with. Often a target from the data; for a GAN, the other network. */
  against: { title: string; detail: string; kind?: 'token-ids' | 'external-model' | 'noise-slice' }
}

export interface KeyIdea {
  /** One sentence, always visible above the results. */
  headline: string
  /** Layer types that carry the idea, drawn in the "key" colour. Empty: the idea is not in one block. */
  blocks: string[]
  /** Is `Preset.objective` what training minimizes, or the mechanism of the block? */
  formula: 'loss' | 'mechanism'
  /** Drawn after the output in the 3D view. Only with `formula: 'loss'`. */
  loss?: Loss
  /** The objective, piece by piece. */
  terms: FormulaTerm[]
}

const target = (name: string, detail: string): Loss => ({ name, against: { title: 'Target', detail } })
const CLASSIFICATION = target('cross-entropy', 'the true class')
const DENOISING = target('error on the noise', 'the noise really added')

const CROSS_ENTROPY: FormulaTerm[] = [
  { tex: 'p_y', meaning: 'probability the softmax gives to the true class y. The loss is 0 when it reaches 1, and grows fast when the model is confidently wrong.' },
]
const NOISE: FormulaTerm[] = [
  { tex: '\\varepsilon', meaning: 'the Gaussian noise that was really added to the clean latent.' },
  { tex: '\\varepsilon_\\theta(x_t, t, c)', meaning: 'the noise the network sees in the noisy latent x_t, knowing the step t and the condition c.' },
]

export const keyIdeas: Record<string, KeyIdea> = {
  'reference-cnn': {
    headline: 'The same small filters slide over the whole image, so a pattern is recognised wherever it appears.',
    blocks: [], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  lenet5: {
    headline: 'Filters are learned from the data instead of being designed by hand.',
    blocks: [], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  mlp: {
    headline: 'Stacked linear layers need an activation between them: without it, they collapse into a single one.',
    blocks: [], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  bilstm: {
    headline: 'Gates decide what to keep, forget and output, so the memory survives long sentences.',
    blocks: ['LSTM'], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  'transformer-full': {
    headline: 'Attention lets every token look directly at every other one, with no recurrence.',
    blocks: ['Transformer'], formula: 'loss', loss: { name: 'cross-entropy per word', against: { title: 'Target token IDs', detail: 'one correct ID per position', kind: 'token-ids' } },
    terms: [
      { tex: 'y_{<t}', meaning: 'the correct previous words. In training the decoder receives them all at once, and a mask hides the future.' },
      { tex: 'x', meaning: 'the source sentence, read through cross-attention.' },
    ],
  },
  googlenet: {
    headline: 'Each block looks at several scales at once, and 1×1 convolutions keep it cheap.',
    blocks: ['Inception'], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  resnet18: {
    headline: 'Each block learns only a correction to its input, so gradients reach the first layers.',
    blocks: ['BasicBlock'], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  resnet50: {
    headline: 'Shortcuts make depth trainable, and squeezing the channels before the 3×3 makes it affordable.',
    blocks: ['Bottleneck'], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  'efficientnet-b0': {
    headline: 'Depthwise convolutions and channel gates give more accuracy for each multiplication.',
    blocks: ['InvertedResidual'], formula: 'loss', loss: CLASSIFICATION, terms: CROSS_ENTROPY,
  },
  yolov1: {
    headline: 'Detection becomes one regression: a single loss trains boxes, confidence and classes together.',
    blocks: ['YOLOv1Head'], formula: 'loss', loss: target('boxes + confidence + classes', 'the real boxes and classes'),
    terms: [
      { tex: '\\mathcal{L}_{box}=\\sum_{i,j}\\mathbb{1}^{obj}_{ij}\\big[(x_i-\\hat{x}_i)^2+(y_i-\\hat{y}_i)^2+(\\sqrt{w_i}-\\sqrt{\\hat{w}_i})^2+(\\sqrt{h_i}-\\sqrt{\\hat{h}_i})^2\\big]', meaning: 'position and size of the box. Only the box of the cell that overlaps the object best is trained. The square roots make an error of a few pixels cost more on a small box.' },
      { tex: '\\mathcal{L}_{obj}=\\sum_{i,j}\\mathbb{1}^{obj}_{ij}(C_i-\\hat{C}_i)^2', meaning: 'confidence of that box. Its target C is its overlap (IoU) with the real one.' },
      { tex: '\\mathcal{L}_{noobj}=\\sum_{i,j}\\mathbb{1}^{noobj}_{ij}(C_i-\\hat{C}_i)^2', meaning: 'confidence of all the other boxes, pushed towards 0.' },
      { tex: '\\mathcal{L}_{class}=\\sum_i\\mathbb{1}^{obj}_i\\sum_c(p_i(c)-\\hat{p}_i(c))^2', meaning: 'class scores, only in cells that contain an object.' },
      { tex: '\\lambda_{coord}=5,\\ \\lambda_{noobj}=0.5', meaning: 'most cells are empty. Without these weights, they would drown the few cells that matter.' },
    ],
  },
  retinanet: {
    headline: 'The focal loss silences easy background boxes, so a one-stage detector can match two-stage ones.',
    blocks: ['RetinaNetHead'], formula: 'loss', loss: target('focal loss', 'the real class of each anchor'),
    terms: [
      { tex: 'p_t', meaning: 'probability given to the correct answer for this anchor.' },
      { tex: '(1-p_t)^\\gamma', meaning: 'almost 0 when the anchor is easy. With γ = 2, an anchor at p_t = 0.9 counts 100 times less.' },
      { tex: '\\alpha_t', meaning: 'balances objects against background.' },
    ],
  },
  'unet-2015': {
    headline: 'Skip connections hand the fine details of the encoder to the decoder, so borders stay sharp.',
    blocks: ['UNetClassic'], formula: 'loss', loss: target('cross-entropy per pixel', 'the true class of each pixel'),
    terms: [
      { tex: 'p_{y(x)}(x)', meaning: 'probability given to the true class of pixel x: every pixel is a small classification.' },
      { tex: 'w(x)', meaning: 'weight map, larger on the thin gaps between touching cells, so the network learns to separate them.' },
    ],
  },
  'mask-rcnn': {
    headline: 'RoIAlign crops features without rounding, and a small extra branch draws a mask for each object.',
    blocks: ['RoIHeads'], formula: 'loss', loss: target('class + box + mask', 'the real classes, boxes and masks'),
    terms: [
      { tex: '\\mathcal{L}_{cls}', meaning: 'cross-entropy on the class of each region.' },
      { tex: '\\mathcal{L}_{box}', meaning: 'smooth L1 on the four box corrections.' },
      { tex: '\\mathcal{L}_{mask}', meaning: 'binary cross-entropy per pixel, only on the mask of the true class, so classes do not compete.' },
      { tex: '\\mathcal{L}_{RPN}', meaning: 'object or background, plus box corrections, for the proposals.' },
    ],
  },
  'vae-mnist': {
    headline: 'Each image becomes a small cloud of codes, so the space between images can be decoded too.',
    blocks: ['VAEBottleneck'], formula: 'loss', loss: target('reconstruction + KL', 'the input image itself'),
    terms: [
      { tex: '\\lVert x-\\hat{x}\\rVert^2', meaning: 'reconstruction: the decoded image must look like the input.' },
      { tex: 'D_{KL}', meaning: 'pulls every cloud towards the standard Gaussian, which makes random codes decodable.' },
    ],
  },
  vqvae: {
    headline: 'The code is a grid of integers, each naming one vector of a learned dictionary.',
    blocks: ['VectorQuantizer'], formula: 'loss', loss: target('reconstruction + codebook', 'the input image itself'),
    terms: [
      { tex: '\\lVert x-\\hat{x}\\rVert^2', meaning: 'reconstruction. Its gradient skips the rounding step (straight-through).' },
      { tex: '\\lVert\\mathrm{sg}[z_e]-e\\rVert^2', meaning: 'moves the chosen dictionary vector towards the encoder output.' },
      { tex: '\\beta\\lVert z_e-\\mathrm{sg}[e]\\rVert^2', meaning: 'commitment: keeps the encoder close to the vector it chose.' },
    ],
  },
  'dcgan-generator': {
    headline: 'The generator never sees a real image: it learns only from a discriminator trying to catch it.',
    blocks: [], formula: 'loss', loss: { name: 'fool the discriminator', against: { title: 'Discriminator', detail: 'scores the generated image', kind: 'external-model' } },
    terms: [
      { tex: '\\log D(x)', meaning: 'the discriminator wants a high score for real images.' },
      { tex: '\\log(1-D(G(z)))', meaning: 'it wants a low score for generated ones, and the generator wants the opposite.' },
    ],
  },
  'wgan-gp-critic': {
    headline: 'The idea is in the loss: the critic gives a score, not a probability, and its slope is kept near 1.',
    blocks: [], formula: 'loss', loss: { name: 'score gap + gradient penalty', against: { title: 'Fake score', detail: 'same critic on a generated image' } },
    terms: [
      { tex: '\\mathbb{E}[D(G(z))]-\\mathbb{E}[D(x)]', meaning: 'minimizing it widens the gap between the scores of real and fake images. The gap estimates the distance between the two distributions.' },
      { tex: '\\lambda\\,\\mathbb{E}(\\lVert\\nabla_{\\hat{x}}D(\\hat{x})\\rVert_2-1)^2', meaning: 'gradient penalty: a slope near 1 keeps the estimate valid and the generator always gets a useful gradient.' },
    ],
  },
  'stylegan-synthesis-block': {
    headline: 'The style does not enter as an input: it rescales the weights of each convolution.',
    blocks: ['StyleBlock'], formula: 'mechanism',
    terms: [
      { tex: 's=A\\,w', meaning: 'one scale per input channel, computed from the style w.' },
      { tex: '\\mathrm{demod}', meaning: 'brings each filter back to unit norm, so one style cannot blow up the activations.' },
    ],
  },
  'dit-s2': {
    headline: 'A plain Transformer replaces the U-Net, and the timestep steers it through its normalizations.',
    blocks: ['DiTBlock'], formula: 'loss', loss: { name: DENOISING.name, against: { title: 'Noise target', detail: 'compared with 4 of 8 channels', kind: 'noise-slice' } }, terms: NOISE,
  },
  'ldm-sd15-unet': {
    headline: 'Predicting noise is a simple regression, and doing it in a small latent makes it affordable.',
    blocks: ['UNet2D'], formula: 'loss', loss: DENOISING, terms: NOISE,
  },
  'controlnet-sd15': {
    headline: 'A trainable copy steers a frozen model through convolutions that start at zero, so nothing breaks.',
    blocks: ['ControlNet'], formula: 'mechanism',
    terms: [
      { tex: 'F(x;\\Theta)', meaning: 'the original block, with frozen weights.' },
      { tex: '\\mathcal{Z}', meaning: 'convolutions initialized at 0: at the first step they add nothing.' },
      { tex: 'F(\\cdot;\\Theta_c)', meaning: 'the trainable copy, which reads the condition c_f.' },
    ],
  },
}
