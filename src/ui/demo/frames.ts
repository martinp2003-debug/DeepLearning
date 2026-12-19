/** The stops of a demo: input → layers → output, then loss → backprop. Pure. */
import { shapeStr, type RunResult } from '@/engine'
import type { Visual, WorkedExample } from '@/presets/examples'
import type { Loss } from '@/presets/key-ideas'

export type Phase = 'forward' | 'loss' | 'backprop'

export interface DemoFrame {
  key: string
  phase: Phase
  /** Layer being traversed; null = the input, or a stop that is not a layer (loss, backprop). */
  layerId: string | null
  /** Position of this sub-step inside the layer's block (0-based), and how many sub-steps the layer has. */
  partIndex: number
  partCount: number
  title: string
  shortTitle?: string
  anchor?: WorkedExample['steps'][number]['anchor']
  context?: WorkedExample['steps'][number]['context']
  shape?: string
  text: string
  /** What leads from `before` to `visual`. */
  op?: string
  before?: () => Visual
  beforeShape?: string
  visual?: () => Visual
  /** Loss stop without a picture: what the output is compared with. */
  against?: Loss['against']
}

/** What the table, the 3D view and the card show. `run` changes when the same stop is asked again: it replays. */
export interface DemoState extends DemoFrame {
  run: number
}

const SINGLE = { partIndex: 0, partCount: 1 }

/** `loss`: what training compares the output with. Without it, training stops appear only if the example has its own notes. */
export function demoFrames(example: WorkedExample, result: RunResult | null, loss?: Loss): DemoFrame[] {
  const layers = new Map((result?.layers ?? []).map((l) => [l.id, l]))
  const input = result?.input
  const frames: DemoFrame[] = [
    { key: 'input', phase: 'forward', layerId: null, ...SINGLE, title: 'Input', shape: input ? shapeStr(input) : undefined, text: example.input.description, visual: example.input.visual },
  ]
  let state = example.input.visual // the last thing seen: what the next step starts from
  let previousIndex = -1
  for (const s of example.steps) {
    const l = layers.get(s.layerId)
    const siblings = example.steps.filter((o) => o.layerId === s.layerId && !o.context)
    const base = l ? `${l.index + 1} · ${l.type}` : s.layerId
    const shape = s.shape ?? l?.output
    const skipped = l && (result?.layers.slice(previousIndex + 1, l.index).some(({ type }) =>
      !/^(relu|gelu|silu|tanh|sigmoid|leakyrelu|dropout|batchnorm|layernorm|instancenorm|groupnorm)/i.test(type)))
    const beforeShape = !s.before && skipped && l?.input ? shapeStr(l.input) : undefined
    frames.push({
      key: `${s.layerId}/${s.part ?? ''}`, phase: 'forward', layerId: s.context ? null : s.layerId,
      anchor: s.anchor, context: s.context,
      partIndex: s.context ? 0 : siblings.indexOf(s), partCount: s.context ? 1 : siblings.length,
      title: s.context ? `${s.part ?? base} · ${s.context}` : s.part ? `${base} · ${s.part}` : base,
      shortTitle: s.context ? undefined : s.part,
      shape: shape ? shapeStr(shape) : undefined,
      text: s.text, op: s.op ?? l?.type, before: s.before ?? (beforeShape ? undefined : state), beforeShape, visual: s.visual,
    })
    if (!s.context) {
      state = s.visual ?? state
      previousIndex = l?.index ?? previousIndex
    }
  }
  const last = result?.layers[result.layers.length - 1]
  frames.push({
    key: 'output', phase: 'forward', layerId: last?.id ?? null, ...SINGLE, title: 'Output',
    shape: last?.output ? shapeStr(last.output) : undefined, text: example.output, visual: example.outputVisual ?? state,
  })
  const note = example.training
  if (!loss && !note) return frames
  frames.push(
    {
      key: 'loss', phase: 'loss', layerId: null, ...SINGLE, title: 'Loss',
      text: note?.text ?? `In training, the output is compared with ${loss!.against.detail}. The loss (${loss!.name}) is one number: how wrong this answer is.`,
      op: note?.op ?? loss?.name, before: note?.visual ? undefined : example.outputVisual ?? state, visual: note?.visual, against: loss?.against,
    },
    {
      key: 'backprop', phase: 'backprop', layerId: null, ...SINGLE, title: 'Backprop',
      text: note?.backprop ?? 'Backpropagation computes gradients using the chain rule. The optimizer uses those gradients to update trainable parameters. Fixed operations can transform or pass gradients along.',
    },
  )
  return frames
}
