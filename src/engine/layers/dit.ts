/**
 * Diffusion Transformer (Peebles & Xie 2023): PatchEmbed, DiTConditioning, DiTBlock, DiTFinalLayer.
 *
 * Counts follow facebookresearch/DiT. Per block: attention 4E² + 4E, MLP 2EF + F + E (F = ratio·E),
 * adaLN Linear(E → 6E) 6E² + 6E; the LayerNorms have no parameters. DiT-XL/2: 674 834 720 trainable
 * + the fixed position table 256 × 1152 = 675 129 632, the 675M of the paper.
 * Checked against hand-written torch modules: scripts/torch_generative.py.
 */
import { expand, group, n, rankMismatch, sequenceHint, shapeTex } from '../tex'
import { lookup } from '../internals'
import { conditioningInternals, ditBlockInternals, finalLayerInternals, patchEmbedInternals } from './dit-internals'
import { DimensionError, type ComputeResult, type ExplainSection, type LayerDef, type ParamGroup, type Shape } from '../types'

const linear = (name: string, out: number, inp: number): ParamGroup[] => [group(`${name}.weight`, 'weight', [out, inp]), group(`${name}.bias`, 'bias', [out])]
const count = (gs: ParamGroup[]) => gs.reduce((a, g) => a + g.count, 0)

function requireTokens(type: string, input: Shape): void {
  if (input.length !== 3) {
    throw new DimensionError(rankMismatch(type, '3', 'of tokens (N, T, E)', input) + (input.length === 4 ? ' Add a PatchEmbed layer first.' : sequenceHint(input)))
  }
}

/** What a diffusion or flow-matching network is trained to output. Shared with the U-Net. */
export const denoisingSection: ExplainSection = {
  title: 'Training objective (denoising)',
  steps: [
    { label: 'Step 1, diffusion: mix a clean image x₀ with random noise ε. The factor ᾱ_t goes from 1 (clean) to 0 (pure noise) as t grows', formula: 'x_t = \\sqrt{\\bar\\alpha_t}\\, x_0 + \\sqrt{1 - \\bar\\alpha_t}\\, \\varepsilon,\\quad \\varepsilon \\sim \\mathcal{N}(0, I)' },
    { label: 'Step 2, diffusion: the network ε_θ sees the noisy image x_t and learns to predict the noise ε', formula: '\\mathcal{L} = \\mathbb{E}_{x_0, \\varepsilon, t}\\, \\lVert \\varepsilon - \\varepsilon_\\theta(x_t, t, c) \\rVert^2' },
    { label: 'Flow matching, another recipe: move from image to noise in a straight line and learn the direction v_θ of that line', formula: 'x_t = (1 - t)\\, x_0 + t\\, \\varepsilon,\\quad \\mathcal{L} = \\mathbb{E}\\, \\lVert (\\varepsilon - x_0) - v_\\theta(x_t, t, c) \\rVert^2' },
    { label: 'Generation: start from pure noise and apply the same network many times, removing a little noise each time', formula: 'x_T \\sim \\mathcal{N}(0, I) \\to x_{T-1} \\to \\dots \\to x_0' },
  ],
}

/* --------------------------------- PatchEmbed -------------------------------- */

const patchEmbed: LayerDef = {
  type: 'PatchEmbed',
  label: 'PatchEmbed',
  category: 'conv',
  description: 'Turns an image into a list of tokens that a Transformer can read, one per p × p patch. Shapes: (N, C, H, W) → (N, T, E), with T = H·W / p² tokens.',
  params: [
    { key: 'patch_size', label: 'patch_size', kind: 'int', default: 2, min: 1, help: 'Side p of a patch, in pixels; it must divide H and W. Halving p keeps more detail but gives 4 times more tokens.' },
    { key: 'embed_dim', label: 'embed_dim', kind: 'int', default: 384, min: 1, help: 'Size E of the vector that represents one patch. The blocks that follow keep this size.' },
  ],
  compute(input, p): ComputeResult {
    if (input.length !== 4) throw new DimensionError(rankMismatch('PatchEmbed', '4', '(N, C, H, W)', input))
    const [N, C, H, W] = input
    const ps = p.patch_size as number
    const E = p.embed_dim as number
    if (H % ps || W % ps) throw new DimensionError(`patch_size = ${ps} must divide H = ${H} and W = ${W}. Change patch_size or the image size.`)
    const T = (H / ps) * (W / ps)
    const params = [group('proj.weight', 'weight', [E, C, ps, ps]), group('proj.bias', 'bias', [E])]
    return {
      output: [N, T, E],
      params,
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Grid of patches', formula: '\\frac{H}{p} \\times \\frac{W}{p}', substitution: `\\frac{${n(H)}}{${ps}} \\times \\frac{${n(W)}}{${ps}}`, result: `${n(H / ps)} \\times ${n(W / ps)}` },
            { label: 'Number of tokens', formula: 'T = \\frac{H W}{p^2}', substitution: `${n(H / ps)} \\times ${n(W / ps)}`, result: n(T) },
            { label: 'Output', formula: '(N, T, E)', result: shapeTex([N, T, E]) },
          ],
        },
        {
          title: 'Parameters',
          steps: [
            { label: 'Weights: each of the C·p² numbers of a patch is connected to the E features of its token', formula: 'E \\times C \\times p^2', substitution: `${n(E)} \\times ${n(C)} \\times ${ps}^2`, result: n(E * C * ps * ps) },
            { label: 'Bias', formula: 'E', result: n(E) },
            { label: 'Total', formula: '\\text{weights} + \\text{bias}', substitution: `${n(E * C * ps * ps)} + ${n(E)}`, result: n(count(params)) },
          ],
        },
      ],
      internals: patchEmbedInternals(N, C, H, W, ps, E, lookup(params)),
    }
  },
}

/* ------------------------------ DiTConditioning ------------------------------- */

const conditioning: LayerDef = {
  type: 'DiTConditioning',
  label: 'DiTConditioning',
  category: 'transformer',
  description: 'Tells a diffusion Transformer how noisy the image is and what to draw, by turning the step t and the class y into one vector c. The tokens (N, T, E) pass through unchanged.',
  params: [
    { key: 'num_classes', label: 'num_classes', kind: 'int', default: 1000, min: 0, help: 'Number of classes the model can draw; each one adds a learned vector. 0 removes the class input, so the model draws without instructions.' },
    { key: 'null_class', label: 'null_class', kind: 'bool', default: true, help: 'Adds one learned vector that means "no class". Comparing the predictions with and without the class makes the image follow it more closely (classifier-free guidance).' },
    { key: 'frequency_dim', label: 'frequency_dim', kind: 'int', default: 256, min: 2, help: 'Number of sine and cosine waves used to describe the step t. It must be even: half sines, half cosines.' },
  ],
  compute(input, p): ComputeResult {
    requireTokens('DiTConditioning', input)
    const [N, T, E] = input
    const classes = p.num_classes as number
    const freq = p.frequency_dim as number
    if (freq % 2) throw new DimensionError(`frequency_dim = ${freq} must be even: half sines, half cosines. Use ${freq + 1}.`)
    const rows = classes > 0 ? classes + (p.null_class ? 1 : 0) : 0
    const mlp = [...linear('t_embedder.mlp.0', E, freq), ...linear('t_embedder.mlp.2', E, E)]
    const params = rows ? [...mlp, group('y_embedder.embedding_table.weight', 'weight', [rows, E])] : mlp
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          { label: 'Conditioning vector (side output)', formula: '(N, E)', result: shapeTex([N, E]) },
          { label: 'Output: the tokens, unchanged', formula: '(N, T, E)', result: shapeTex(input) },
        ],
      },
      {
        title: 'Conditioning',
        steps: [
          { label: 'The vectors of the step t and of the class y are added into c', formula: rows ? 'c = \\mathrm{MLP}(\\mathrm{PE}(t)) + W_y[y]' : 'c = \\mathrm{MLP}(\\mathrm{PE}(t))' },
          ...(rows > classes
            ? [{ label: 'Classifier-free guidance: start from the prediction without class (∅) and move s times towards the prediction with class', formula: '\\tilde\\varepsilon = \\varepsilon_\\theta(x_t, \\varnothing) + s\\,(\\varepsilon_\\theta(x_t, y) - \\varepsilon_\\theta(x_t, \\varnothing))' }]
            : []),
        ],
      },
      {
        title: 'Parameters',
        steps: [
          { label: 'Timestep MLP (d → E → E)', formula: '(d E + E) + (E^2 + E)', substitution: `(${n(freq)} \\cdot ${n(E)} + ${n(E)}) + (${n(E)}^2 + ${n(E)})`, result: n(count(mlp)) },
          { label: rows > classes ? 'Class table, with the "no class" row' : 'Class table', formula: rows ? `${rows > classes ? '(K + 1)' : 'K'} \\times E` : '\\text{none}', substitution: rows ? `${n(rows)} \\times ${n(E)}` : undefined, result: n(rows * E) },
          { label: 'Total', formula: '\\text{MLP} + \\text{table}', substitution: `${n(count(mlp))} + ${n(rows * E)}`, result: n(count(params)) },
        ],
      },
    ]
    return { output: [...input], params, explain, internals: conditioningInternals(N, T, E, freq, classes, lookup(params)) }
  },
}

/* ---------------------------------- DiTBlock ---------------------------------- */

const ditBlock: LayerDef = {
  type: 'DiTBlock',
  label: 'DiTBlock',
  category: 'transformer',
  description: 'A Transformer block for diffusion models: patches exchange information, then each one is processed. The noise level and the class control its normalization and the strength of its effect (adaLN-Zero).',
  params: [
    { key: 'num_layers', label: 'num_layers', kind: 'int', default: 1, min: 1, help: 'Number of identical blocks in a row, each with its own weights. Parameters grow in proportion.' },
    { key: 'num_heads', label: 'num_heads', kind: 'int', default: 6, min: 1, help: 'Number of attention heads that compare the patches in parallel. Each works on E / h features, so h must divide E.' },
    { key: 'mlp_ratio', label: 'mlp_ratio', kind: 'float', default: 4, min: 0.01, help: 'How much the MLP widens each token before shrinking it back: its hidden size is F = ratio · E.' },
  ],
  compute(input, p): ComputeResult {
    requireTokens('DiTBlock', input)
    const [N, T, E] = input
    const layers = p.num_layers as number
    const h = p.num_heads as number
    const F = Math.floor(E * (p.mlp_ratio as number))
    if (E % h) throw new DimensionError(`The token size E = ${E} must be divisible by the number of heads h = ${h}, because each head gets d_k = E / h features. Change num_heads, or embed_dim of the PatchEmbed layer.`)
    if (F < 1) throw new DimensionError(`mlp_ratio is too small: the MLP would have ${F} hidden units for E = ${E}.`)
    const params = Array.from({ length: layers }, (_, l) => `blocks.${l}.`).flatMap((b) => [
      ...linear(`${b}attn.qkv`, 3 * E, E),
      ...linear(`${b}attn.proj`, E, E),
      ...linear(`${b}mlp.fc1`, F, E),
      ...linear(`${b}mlp.fc2`, E, F),
      ...linear(`${b}adaLN_modulation.1`, 6 * E, E),
    ])
    const attn = 4 * E * E + 4 * E
    const mlp = 2 * E * F + F + E
    const ada = 6 * E * E + 6 * E
    const per = attn + mlp + ada
    return {
      output: [...input],
      params,
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Constraint', formula: 'E \\bmod h = 0', substitution: `${n(E)} \\bmod ${h} = 0`, result: '\\checkmark' },
            { label: 'Second input: the conditioning vector c, one per image', formula: '(N, E)', result: shapeTex([N, E]) },
            { label: 'Output (shape preserved)', formula: '(N, T, E)', result: shapeTex(input) },
          ],
        },
        {
          title: 'adaLN-Zero modulation',
          steps: [
            { label: 'Scale γ, shift β and gate α for each of the two branches, computed from the condition c', formula: '(\\gamma_1, \\beta_1, \\alpha_1, \\gamma_2, \\beta_2, \\alpha_2) = W\\,\\mathrm{SiLU}(c) + b' },
            { label: 'Attention branch: normalize (LN), scale by 1 + γ₁, shift by β₁, attend, then weigh the result by α₁', formula: 'x \\leftarrow x + \\alpha_1 \\odot \\mathrm{Attn}\\big((1 + \\gamma_1) \\odot \\mathrm{LN}(x) + \\beta_1\\big)' },
            { label: 'MLP branch: the same steps with γ₂, β₂ and α₂', formula: 'x \\leftarrow x + \\alpha_2 \\odot \\mathrm{MLP}\\big((1 + \\gamma_2) \\odot \\mathrm{LN}(x) + \\beta_2\\big)' },
            { label: 'Zero initialization: the block starts as the identity', formula: 'W = 0,\\ b = 0 \\ \\Rightarrow\\ \\alpha_1 = \\alpha_2 = 0 \\ \\Rightarrow\\ x \\leftarrow x' },
          ],
        },
        {
          title: 'Parameters',
          steps: [
            { label: 'Attention (qkv and output projections)', formula: '4E^2 + 4E', substitution: `4 \\cdot ${n(E)}^2 + 4 \\cdot ${n(E)}`, result: n(attn) },
            { label: 'MLP, F = ratio · E', formula: '2EF + F + E', substitution: `2 \\cdot ${n(E)} \\cdot ${n(F)} + ${n(F)} + ${n(E)}`, result: n(mlp) },
            { label: 'adaLN modulation (E → 6E)', formula: '6E^2 + 6E', substitution: `6 \\cdot ${n(E)}^2 + 6 \\cdot ${n(E)}`, result: n(ada) },
            { label: 'LayerNorm without learned γ, β', formula: '\\text{none}', result: '0' },
            { label: 'Per block', formula: '\\text{attn} + \\text{mlp} + \\text{adaLN}', substitution: `${n(attn)} + ${n(mlp)} + ${n(ada)}`, result: n(per) },
            { label: 'Total', formula: '\\text{num\\_layers} \\times \\text{params per block}', substitution: `${layers} \\times ${n(per)}`, result: n(layers * per) },
          ],
        },
      ],
      internals: ditBlockInternals({ N, T, E, h, F, layers }, lookup(params)),
    }
  },
}

/* -------------------------------- DiTFinalLayer -------------------------------- */

const finalLayer: LayerDef = {
  type: 'DiTFinalLayer',
  label: 'DiTFinalLayer',
  category: 'transformer',
  description: 'Turns the tokens back into an image: each token predicts its own patch, and the patches are put back in place. Shapes: (N, T, E) → (N, C_out, H, W).',
  params: [
    { key: 'patch_size', label: 'patch_size', kind: 'int', default: 2, min: 1, help: 'Side p of the patch that each token predicts. Use the same value as in PatchEmbed to recover the original image size.' },
    { key: 'out_channels', label: 'out_channels', kind: 'int', default: 8, min: 1, help: 'Number of channels of the predicted image. DiT uses twice the input channels: one half for the noise, the other for its variance.' },
    { key: 'grid_size', label: 'grid_size', kind: 'ints', default: 0, min: 0, help: 'Number of patches along H and W, such as 16,16, needed to rebuild a non-square image. 0 assumes a square grid with √T patches per side.' },
  ],
  compute(input, p): ComputeResult {
    requireTokens('DiTFinalLayer', input)
    const [N, T, E] = input
    const ps = p.patch_size as number
    const Cout = p.out_channels as number
    const auto = p.grid_size === 0
    const [gh, gw] = auto ? [Math.sqrt(T), Math.sqrt(T)] : expand(p.grid_size, 2, 'grid_size')
    if (auto && !Number.isInteger(gh)) throw new DimensionError(`T = ${T} tokens do not form a square grid. Set grid_size to the number of patches along H and W, with a product of ${T}.`)
    if (gh * gw !== T) throw new DimensionError(`grid_size ${gh} × ${gw} = ${gh * gw} does not match the T = ${T} tokens received.`)
    const ada = linear('adaLN_modulation.1', 2 * E, E)
    const out = linear('linear', ps * ps * Cout, E)
    const params = [...ada, ...out]
    const output = [N, Cout, gh * ps, gw * ps]
    return {
      output,
      params,
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Each token predicts its patch', formula: '(N, T, E) \\to (N, T, p^2 C_{out})', result: shapeTex([N, T, ps * ps * Cout]) },
            { label: 'Grid of patches', formula: auto ? '\\sqrt{T} \\times \\sqrt{T}' : 'G_H \\times G_W', result: `${n(gh)} \\times ${n(gw)}` },
            { label: 'Unpatchify', formula: '(N, C_{out}, G_H\\, p, G_W\\, p)', substitution: `(${n(N)}, ${n(Cout)}, ${n(gh)} \\cdot ${ps}, ${n(gw)} \\cdot ${ps})`, result: shapeTex(output) },
          ],
        },
        {
          title: 'Parameters',
          steps: [
            { label: 'adaLN modulation (E → 2E: γ, β)', formula: '2E^2 + 2E', substitution: `2 \\cdot ${n(E)}^2 + 2 \\cdot ${n(E)}`, result: n(count(ada)) },
            { label: 'Linear (E → p²·C_out)', formula: '(E + 1)\\, p^2 C_{out}', substitution: `${n(E + 1)} \\cdot ${ps}^2 \\cdot ${n(Cout)}`, result: n(count(out)) },
            { label: 'Total', formula: '\\text{adaLN} + \\text{Linear}', substitution: `${n(count(ada))} + ${n(count(out))}`, result: n(count(params)) },
          ],
        },
        denoisingSection,
      ],
      internals: finalLayerInternals(N, gh, gw, E, ps, Cout, lookup(params)),
    }
  },
}

export const ditLayers: LayerDef[] = [patchEmbed, conditioning, ditBlock, finalLayer]
