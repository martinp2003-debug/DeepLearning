import { n, shapeTex } from '../../tex'
import type { UNetConfig } from './config'
import type { Skip } from './paths'
import type { ExplainStep, ExplainSection } from '../../types'
import { Builder } from './builder'

export const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0)

export const plus = (xs: number[]) => xs.map(n).join(' + ')

/** Dimensions of the levels and of the concatenations. */
export function pathSteps(cfg: UNetConfig, skips: Skip[]): ExplainStep[] {
  const { channels, layers, H, W } = cfg
  const last = channels[channels.length - 1]
  const s = skips[skips.length - 1].shape[1]
  return [
    ...channels.map((c, i) => ({ label: `Level ${i + 1}${cfg.attention[i] ? ', with attention' : ''}`, formula: `(N, C_${i + 1}, H / 2^${i}, W / 2^${i})`, result: shapeTex([cfg.N, c, H / 2 ** i, W / 2 ** i]) })),
    { label: 'Number of skips (L levels, n ResNet blocks each): one for the input convolution, one per ResNet block, one per downsampling', formula: '1 + L \\cdot n + (L - 1)', substitution: `1 + ${channels.length} \\cdot ${layers} + ${channels.length - 1}`, result: n(skips.length) },
    { label: 'First skip read on the way up: its channels are placed next to the current ones, so the sizes add up', formula: 'C_{in} = C_{prev} + C_{skip}', substitution: `${n(last)} + ${n(s)}`, result: n(last + s) },
  ]
}

export function blockSteps(cfg: UNetConfig, b: Builder): ExplainStep[] {
  const { channels, context: X, time: T } = cfg
  const c = channels[0]
  const cl = channels[channels.length - 1]
  const cin = 2 * cl // mid block output + last skip
  const res = (a: number, o: number) => [2 * a, 9 * a * o + o, T * o + o, 2 * o, 9 * o * o + o, ...(a === o ? [] : [a * o + o])]
  const tr = [2 * c, 2 * (c * c + c), 2 * c + 4 * c * c + c, ...(X ? [2 * c + 2 * c * c + 2 * X * c + c] : []), 2 * c + 8 * c * c + 8 * c + 4 * c * c + c]
  const withAttn = cfg.attention[0]
  return [
    { label: `One ResNet block, ${c} → ${c} channels: GroupNorm, 3×3 convolution, time projection, GroupNorm, 3×3 convolution`, formula: '2C_{in} + (9C_{in}C + C) + (TC + C) + 2C + (9C^2 + C)', substitution: plus(res(c, c)), result: n(b.count('down_blocks.0.resnets.0')) },
    { label: `ResNet block after a skip, ${cin} → ${cl} channels: a 1×1 convolution is added so the shortcut has the right size`, formula: '\\dots + (C_{in} C + C)', substitution: plus(res(cin, cl)), result: n(b.count('up_blocks.0.resnets.0')) },
    ...(withAttn
      ? [{ label: `Transformer at ${c} channels: norm, 1×1 convs, self-attention${X ? ', cross-attention' : ''}, feed-forward`, formula: X ? '2C + 2(C^2 + C) + (4C^2 + 3C) + (2C^2 + 2 d_c C + 3C) + (12C^2 + 11C)' : '2C + 2(C^2 + C) + (4C^2 + 3C) + (12C^2 + 11C)', substitution: plus(tr), result: n(b.count('down_blocks.0.attentions.0')) }]
      : []),
  ]
}

export const downTotals = (cfg: UNetConfig, b: Builder) => cfg.channels.map((_, i) => b.count(`down_blocks.${i}.`))

export function conditioningSection(cfg: UNetConfig): ExplainSection {
  const firstAttention = cfg.attention.indexOf(true)
  const level = firstAttention === -1 ? cfg.channels.length - 1 : firstAttention
  const positions = (cfg.H / 2 ** level) * (cfg.W / 2 ** level)
  return {
    title: 'Conditioning',
    steps: [
      { label: 'Noise level t: turned into a vector (PE, then MLP), projected to one number per channel and added in every ResNet block', formula: 'h \\leftarrow h + W_t\\,\\mathrm{SiLU}(\\mathrm{MLP}(\\mathrm{PE}(t))) + b_t' },
      ...(cfg.context
        ? [
            { label: 'Prompt: in cross-attention, each image position (query) looks up the prompt tokens (keys and values)', formula: '\\mathrm{softmax}\\!\\left(\\frac{Q_{img} K_{text}^\\top}{\\sqrt{d_k}}\\right) V_{text}' },
            { label: `Attention map in the ${firstAttention === -1 ? 'mid block' : `level ${level + 1} down block`}`, formula: '(N, h, H_\\ell W_\\ell, S)', result: shapeTex([cfg.N, cfg.heads, positions, cfg.contextLength]) },
          ]
        : []),
    ],
  }
}
