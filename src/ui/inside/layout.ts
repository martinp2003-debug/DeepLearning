/**
 * Pure layout of the inside-view diagrams (no React, no DOM: unit-tested).
 *
 * layoutGraph: layered left→right layout of an InternalGraph (a DAG).
 *   1. rank = longest path from the sources; a source with no predecessor sits just before its
 *      first consumer (so c_{t-1} or the decoder memory appear where they are used).
 *   2. order inside a rank by the barycenter of the predecessors (sources first).
 *   3. y: each node aims at the mean y of its predecessors, then overlaps are pushed apart.
 *   4. edges leave the right side and enter the left side, ports spread by the other end's y;
 *      an edge that skips ranks and would cross a box detours through a lane above or below.
 *
 * layoutUnrolled: a grid for RNNs, time steps as columns, layers × directions as rows.
 */

export type { Pt } from './layout/route'
export { type NodeBox, type EdgeRoute, type GraphLayout, PAD, type Dir, layoutGraph, fitScale, bestLayout } from './layout/graph'
export { SLICE_OFFSET, shapesText, paramText, inputSourceText, measureNode } from './layout/measure'
export { computeRanks, bandSplit } from './layout/ranks'
export { type StepCol, type UCell, type UBox, type UArrow, type UnrolledLayout, stepColumns, layoutUnrolled } from './layout/unrolled'
