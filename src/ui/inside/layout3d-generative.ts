/**
 * 3D treatments of the generative layers: where the blocks go and what the special tensors look like.
 * Pure data for layout3d.ts (no Three.js, no DOM). Colours and random patterns are illustrations:
 * they show which tensors correspond to each other, never real values.
 */

export { type Cell, type CellPlan, cellPlan } from './layout3d-generative/plan'
export { codeMap, spatialMiniature, generativeParts } from './layout3d-generative/parts'
