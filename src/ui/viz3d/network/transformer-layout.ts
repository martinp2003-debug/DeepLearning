import type { LayerResult } from '@/engine'
import type { Block } from '../layout'
import type { V3 } from '../stage/scene'

export interface TransformerBranch {
  encoder: Block
  decoder: Block
  shiftedTarget: Block
  encoderLayers?: number
  decoderLayers?: number
  memory: [V3, V3, V3]
  targetInput: [V3, V3]
  shell: { min: V3; max: V3 }
  title: V3
  feedback: { output: Block; curve: [V3, V3, V3, V3] }
}

/** Read repeat counts for the two stacks from the engine representation. */
export function transformerDepths(layer: LayerResult) {
  const stacks = layer.internals?.graphs[0]?.nodes
  return {
    encoderLayers: stacks?.find((node) => node.id === 'encoder')?.detail?.repeat,
    decoderLayers: stacks?.find((node) => node.id === 'decoder')?.detail?.repeat,
  }
}

/** Position both stacks and the shifted target relative to the incoming lane. */
export function placeTransformer(encoder: Block, incoming: Block, repeats: ReturnType<typeof transformerDepths>): TransformerBranch {
  const decoder = { ...incoming, x: incoming.x + 6.8, z: incoming.z + (encoder.d + incoming.d) / 2 + 1.3 }
  const shiftedTarget = { ...decoder, x: encoder.x - 1.2 }
  const right = decoder.x + decoder.w / 2 + 0.35
  const back = encoder.z - encoder.d / 2 - 0.35
  const front = decoder.z + decoder.d / 2 + 0.35
  const memoryY = Math.min(encoder.h, decoder.h) * 0.52
  const arch: V3 = [encoder.x + (decoder.x - encoder.x) * 0.58, Math.max(encoder.h, decoder.h) + 0.45, (encoder.z + decoder.z) / 2]
  return {
    encoder, decoder, shiftedTarget, ...repeats,
    memory: [
      [encoder.x + encoder.w / 2, memoryY, encoder.z + encoder.d / 2 - 0.13],
      arch,
      [decoder.x - decoder.w / 2, memoryY, decoder.z - decoder.d / 2 + 0.13],
    ],
    targetInput: [
      [shiftedTarget.x + shiftedTarget.w / 2 + 0.06, 0.06, decoder.z],
      [decoder.x - decoder.w / 2 - 0.06, 0.06, decoder.z],
    ],
    shell: { min: [encoder.x - encoder.w / 2 - 0.35, 0, back], max: [right, arch[1] + 0.3, front] },
    title: [arch[0], arch[1] + 0.6, arch[2]],
    feedback: inferenceFeedback(decoder, shiftedTarget),
  }
}

export function inferenceFeedback(output: Block, target: Block): TransformerBranch['feedback'] {
  const from = output.z + output.d / 2
  const to = target.z + target.d / 2
  const bow = Math.max(from, to) + 2.45
  return {
    output,
    curve: [[output.x, 0.12, from], [output.x + 0.25, 0.12, bow], [target.x - 0.3, 0.12, bow], [target.x, 0.12, to]],
  }
}

/** The next Linear head on this lane supplies token scores; without one, show decoder states. */
export function finalizeTransformerBranches(
  blocks: Block[], transformers: Map<string, TransformerBranch>,
  include: (block: Block) => void, includePoints: (points: V3[]) => void,
): void {
  let nextLinear: Block | undefined
  for (let i = blocks.length - 1; i >= 0; i--) {
    const block = blocks[i]
    if (block.type === 'Linear') nextLinear = block
    const branch = transformers.get(block.id)
    if (!branch) continue
    if (nextLinear) branch.feedback = inferenceFeedback(nextLinear, branch.shiftedTarget)
    nextLinear = undefined
    include(branch.encoder)
    include(branch.shiftedTarget)
    includePoints([branch.title, branch.shell.min, branch.shell.max, ...branch.memory, ...branch.feedback.curve])
  }
}
