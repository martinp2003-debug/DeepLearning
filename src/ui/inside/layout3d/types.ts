import type { InternalKind } from '@/engine'
import type { Role } from '../../palette'
import { spatialBoxes } from '../layout-vision'

export type V3 = [number, number, number]

/** Axis-aligned box given by its centre and extents. */
export interface Box3D {
  x: number
  y: number
  z: number
  w: number
  h: number
  d: number
}

export interface Part3D extends Box3D {
  kind: InternalKind
  /** Colour role, when `kind` alone is not precise enough (a convolution is a `linear` kind). */
  role?: Role
  /** Short text written on the front face ("Q", "f"). */
  face?: string
  /** Vertical rules on the front face: the heads side by side. */
  bands?: number
  /** Matrix cells on the front face; `masked` shades the cells above the diagonal, `fills` colours them row by row. */
  grid?: { rows: number; cols: number; masked: boolean; fills?: string[] }
  /** Outlines for example anchor templates or an RoI crop, in normalized face coordinates. */
  outlines?: ReturnType<typeof spatialBoxes>
  /** See-through container around other parts. */
  glass?: boolean
  /** Replaces the colour of the role. */
  color?: string
  /** Random dots: this tensor is noise. */
  speckle?: boolean
}

export interface Node3D extends Box3D {
  id: string
  /** Nodes sharing a key are selected together. */
  key: string
  parts: Part3D[]
  /** null: drawn without its own label. */
  label: string | null
  /** Monospace lines under the label (shape, heads, params). */
  lines: string[]
  /** Holds its own diagram. */
  composite: boolean
}

export interface Edge3D {
  from: string
  to: string
  /** `time` = between two steps of an unrolled RNN. */
  kind: 'data' | 'residual' | 'state' | 'time'
  /** Axis the curve leaves and enters along; `free`: the points are the curve. */
  axis: 'x' | 'y' | 'free'
  points: V3[]
  /** Faint until one of its ends is selected. */
  quiet?: boolean
}

export interface Text3D {
  text: string
  at: V3
}

export interface Layout3D {
  nodes: Node3D[]
  edges: Edge3D[]
  /** Outlines of the repeated copies (× N layers, × D directions) behind the diagram. */
  ghosts: Box3D[][]
  texts: Text3D[]
  min: V3
  max: V3
}
