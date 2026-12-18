/**
 * Worked examples: a concrete input (an image, a sentence, a noise vector…) followed through a preset,
 * layer by layer, in plain words. Pure data, no React. One file per model family: `<family>.example.ts`.
 */

export type ExampleInputKind = 'image' | 'text' | 'sequence' | 'noise' | 'latent' | 'tabular'

export interface ExampleInput {
  kind: ExampleInputKind
  /** One short sentence: what goes in, in everyday words ("A 128×128 photo of a cat, 16 of them in a batch"). */
  description: string
  /** Optional illustration served from /public, e.g. "/examples/reference-cnn/cat.svg". Self-made or CC0 only. */
  asset?: string
  /** For text inputs: the tokens as the model sees them (shown as chips). */
  tokens?: string[]
}

export interface ExampleStep {
  /** Layer id in the preset architecture. */
  layerId: string
  /** 1–2 short sentences: what happened to *this* input here. The live output shape is shown next to it. */
  text: string
  /** Optional illustration for this step (feature maps, attention pattern…), served from /public. */
  asset?: string
}

export interface WorkedExample {
  /** Preset id this example belongs to. */
  presetId: string
  /** Short title ("Is it a cat?"). */
  title: string
  input: ExampleInput
  /** Not every layer needs a step: skip trivial ones (activations, dropout) unless they teach something. */
  steps: ExampleStep[]
  /** What comes out, in everyday words, and how it is used. */
  output: string
}
