/**
 * Pure 3D layout of the inside view (no Three.js, no DOM: unit-tested).
 *
 * Axes, the same everywhere: X = data flow (or time), Y = parallel branches (or stacked layers),
 * Z = copies of one tensor (attention heads, RNN directions, repeated layers).
 *
 * Every tensor is a block sized from its shape without the batch, on the log scale of the network
 * view. Parts of a concatenation are drawn additive, so cutting and joining is visible:
 *   attention  tensors face the viewer: height = L (rows), width = E (columns); a head is a strip of
 *              width E / h, the score matrix an L × S slab per head, all stacked in depth.
 *   RNN cell   a (N, H) vector is a bar; a (N, G·H) tensor is G bars on top of each other.
 *   others     like the network view: height = features, depth = positions.
 *   images     (N, C, H, W): height = H, depth = W, thickness = channels.
 * Generative layers have their own arrangement and drawings: see layout3d-generative.ts.
 */

export type { V3, Box3D, Part3D, Node3D, Edge3D, Text3D, Layout3D } from './layout3d/types'
export { MAX_SLICES, headSlices, gateSlices, nodeParts } from './layout3d/parts'
export { layoutGraph3D, streamRows } from './layout3d/graph'
export { layoutUnrolled3D } from './layout3d/unrolled'
