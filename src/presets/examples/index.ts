import type { WorkedExample } from './types'

export type {
  BasicVisual, Box, ExampleInput, ExampleInputKind, ExampleStep, FlowVisual, Grid, LatentVisual, Lattice, Panel,
  Point2, Region, Tone, TrainingNote, Visual, WorkedExample,
} from './types'

// Every `*.example.ts` file in this folder exports `examples: WorkedExample[]`.
const modules = import.meta.glob<{ examples: WorkedExample[] }>('./*.example.ts', { eager: true })

export const workedExamples: WorkedExample[] = Object.values(modules).flatMap((m) => m.examples)

export function exampleFor(presetId: string): WorkedExample | undefined {
  return workedExamples.find((e) => e.presetId === presetId)
}
