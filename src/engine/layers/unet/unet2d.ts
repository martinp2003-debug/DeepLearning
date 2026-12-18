import type { LayerDef, ComputeResult } from '../../types'
import { unetParams, readConfig } from './config'
import { Builder, merge } from './builder'
import { timeEmbedding, downPath, midBlock, upPath, inputs } from './paths'
import { chain, node } from '../../internals'
import { downTotals, pathSteps, conditioningSection, blockSteps, plus, sum } from './explanation'
import { shapeTex, n } from '../../tex'
import { denoisingSection } from '../dit'

/* ----------------------------------- UNet2D ----------------------------------- */
export const unet2d: LayerDef = {
  type: 'UNet2D',
  label: 'UNet2D',
  category: 'conv',
  description: 'Predicts the noise contained in an image, guided by the noise level and a text prompt: the core of Stable Diffusion. The output has the same shape as the input, one noise value per input value.',
  params: unetParams,
  compute(input, p): ComputeResult {
    const cfg = readConfig('UNet2D', input, p)
    const b = new Builder(cfg)
    const time = timeEmbedding(b)
    const down = downPath(b)
    const mid = midBlock(b)
    const up = upPath(b, down.skips)
    const { nodes, edges } = merge(
      { nodes: inputs(cfg), edges: chain('x', 'conv_in') },
      time,
      down,
      mid,
      up,
      { nodes: [node('y', 'predicted noise', 'output', [input], [], '\\varepsilon_\\theta(x_t, t, c)', 'The noise ε that the network believes was added, one value per input value. The sampler subtracts part of it, then runs the network again on the cleaner result.')], edges: chain('conv_out', 'y') },
    )
    const downs = downTotals(cfg, b)
    const ups = cfg.channels.map((_, j) => b.count(`up_blocks.${j}.`))
    const inCount = b.count('conv_in')
    const timeCount = b.count('time_embedding')
    const midCount = b.count('mid_block')
    const outCount = b.count('conv_norm_out') + b.count('conv_out')
    const all = [inCount, timeCount, ...downs, midCount, ...ups, outCount]
    return {
      output: [...input],
      params: b.params,
      explain: [
        { title: 'Dimensions', steps: [...pathSteps(cfg, down.skips), { label: 'Output (shape preserved)', formula: '(N, C, H, W)', result: shapeTex(input) }] },
        conditioningSection(cfg),
        denoisingSection,
        {
          title: 'Parameters',
          steps: [
            ...blockSteps(cfg, b),
            { label: 'Input convolution 3×3', formula: '9\\, C\\, C_1 + C_1', substitution: `9 \\cdot ${n(cfg.C)} \\cdot ${n(cfg.channels[0])} + ${n(cfg.channels[0])}`, result: n(inCount) },
            { label: 'Time embedding', formula: '(C_1 T + T) + (T^2 + T)', substitution: `(${n(cfg.channels[0])} \\cdot ${n(cfg.time)} + ${n(cfg.time)}) + (${n(cfg.time)}^2 + ${n(cfg.time)})`, result: n(timeCount) },
            { label: 'Down blocks', formula: '\\textstyle\\sum_i D_i', substitution: plus(downs), result: n(sum(downs)) },
            { label: 'Mid block (2 ResNet blocks, 1 transformer)', formula: 'M', result: n(midCount) },
            { label: 'Up blocks (larger than the down blocks: their inputs include the skips, and they have one more ResNet block)', formula: '\\textstyle\\sum_j U_j', substitution: plus(ups), result: n(sum(ups)) },
            { label: 'Output GroupNorm and convolution', formula: '2C_1 + (9\\, C_1 C + C)', result: n(outCount) },
            { label: 'Total', formula: '\\text{in} + \\text{time} + \\text{down} + \\text{mid} + \\text{up} + \\text{out}', substitution: plus([inCount, timeCount, sum(downs), midCount, sum(ups), outCount]), result: n(sum(all)) },
          ],
        },
      ],
      internals: {
        graphs: [
          {
            id: 'unet',
            title: 'Diffusion U-Net',
            subtitle: 'This network looks at a noisy image and predicts the noise in it. The down path shrinks the image so that each position sees a wider area and can recognize what is there. The up path returns to full size, and skip connections hand it the fine details that were lost while shrinking. Open a block to see its ResNet and attention layers.',
            nodes,
            edges,
            repeat: 1,
            facts: [
              { label: 'Lowest resolution', tex: `${n(cfg.H / 2 ** (cfg.channels.length - 1))} \\times ${n(cfg.W / 2 ** (cfg.channels.length - 1))}`, note: `H and W are halved ${cfg.channels.length - 1} times. At this size one position summarizes a large part of the image.` },
              { label: 'Skip connections', tex: n(down.skips.length), note: `1 from the input convolution, ${cfg.channels.length * cfg.layers} from the ResNet blocks and ${cfg.channels.length - 1} from the downsamplings.` },
            ],
          },
        ],
      },
    }
  },
}
