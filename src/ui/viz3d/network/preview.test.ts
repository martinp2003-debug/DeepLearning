import { expect, it } from 'vitest'
import * as THREE from 'three'
import { runArchitecture } from '@/engine'
import { addSolid, disposeTree } from '../stage/scene'
import { addInsidePreview } from './preview'

it('reveals the real residual graph inside thin blocks and restores their opacity', () => {
  const { layers } = runArchitecture({
    version: 1, framework: 'pytorch', input: [1, 8, 24, 24],
    layers: [{ id: 'residual', type: 'BasicBlock', params: { out_channels: 8 } }],
  })
  const graph = layers[0].internals?.graphs[0]
  expect(graph?.edges.some((edge) => edge.kind === 'residual')).toBe(true)
  const group = new THREE.Group()
  const solid = addSolid(group, [0, 0, 0], [0.2, 2, 2], '#ffa94d', '#1e1e1e', 'residual')
  const count = group.children.length
  const interaction = addInsidePreview(group, solid, [0, 0, 0], [0.2, 2, 2], layers[0].internals!)
  expect(group.children).toHaveLength(count)
  interaction?.onHighlight?.(true)
  const preview = group.children.at(-1)!
  expect(preview.children.filter((child) => child instanceof THREE.Mesh)).toHaveLength(graph!.nodes.length)
  expect(preview.children.filter((child) => child instanceof THREE.LineSegments)).toHaveLength(2)
  const bounds = new THREE.Box3().setFromObject(preview)
  expect(new THREE.Box3(new THREE.Vector3(-0.1, -1, -1), new THREE.Vector3(0.1, 1, 1)).containsBox(bounds)).toBe(true)
  expect(solid.mats.every((mat) => mat.transparent && mat.opacity < 1)).toBe(true)
  interaction?.onPulseScale?.(1.16)
  expect(preview.scale.x).toBe(1.16)
  interaction?.onPulseScale?.(1)
  expect(preview.scale.x).toBe(1)
  interaction?.onHighlight?.(false)
  expect(preview.visible).toBe(false)
  expect(solid.mats.every((mat) => !mat.transparent && mat.opacity === 1)).toBe(true)
  disposeTree(group)
})
