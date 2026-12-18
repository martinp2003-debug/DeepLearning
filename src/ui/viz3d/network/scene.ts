import { type Block, INPUT_ID, shapeLabel, type Layout } from '../layout'
import { labelStyle, HAND_FONT, MONO_FONT } from '../stage/overlay'
import { fmt } from '@/engine'
import * as THREE from 'three'
import { type StageItem, THEMES, addSolid, lineGeometry } from '../stage/scene'
import { sketchArrow } from '../sketch'
import { isOpenable, ROLES, styleOf } from '../../palette'

/** Above this many blocks, activation / norm / dropout labels appear only on hover or selection. */
export const DENSE_BLOCKS = 14

/** Name, shape and parameter count of a block, as an overlay label. */
function makeLabel(block: Block, index: number, theme: 'light' | 'dark', dense: boolean): HTMLDivElement {
  const el = document.createElement('div')
  el.dataset.testid = `label3d-${block.id}`
  Object.assign(el.style, labelStyle(theme))
  const type = document.createElement('div')
  // "#5 Bottleneck ↗": the number is the row of the layer in the table, the arrow says it opens.
  type.textContent = block.id === INPUT_ID ? block.type : `#${index} ${block.type}${isOpenable(block.type) ? ' ↗' : ''}`
  Object.assign(type.style, { fontFamily: HAND_FONT, fontSize: block.marker ? '11px' : '14px' })
  el.appendChild(type)
  if (!block.marker) {
    const shape = document.createElement('div')
    shape.textContent = shapeLabel(block.shape)
    Object.assign(shape.style, { fontFamily: MONO_FONT, fontSize: '11px' })
    el.appendChild(shape)
    // Dense networks: two lines per label, the parameter count lives in the table.
    if (block.params > 0 && !dense) {
      const params = document.createElement('div')
      params.textContent = `${fmt(block.params)} params`
      Object.assign(params.style, { fontFamily: MONO_FONT, fontSize: '10px', opacity: '0.7' })
      el.appendChild(params)
    }
  }
  return el
}

/** Boxes, labels and ground arrows of the network. */
export function buildNetwork(layout: Layout, theme: 'light' | 'dark', keyBlocks: readonly string[]): { group: THREE.Group; items: StageItem[] } {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const dense = layout.blocks.length > DENSE_BLOCKS
  const items = layout.blocks.map((block, index): StageItem => {
    const { x, y, z, w, h, d } = block
    const { color } = block.id === INPUT_ID ? ROLES.tensor : styleOf(block.type, keyBlocks)
    return {
      key: block.id,
      solids: [addSolid(group, [x, y, z], [w, h, d], color, t.stroke, block.id)],
      label: makeLabel(block, index, theme, dense),
      quiet: dense && block.marker,
      min: [x - w / 2, 0, z - d / 2],
      max: [x + w / 2, y + h / 2, z + d / 2],
      labelOffset: block.marker ? 24 : 0,
    }
  })
  // Hand-drawn arrows between consecutive blocks, at ground level.
  const arrows: number[] = []
  for (let i = 1; i < layout.blocks.length; i++) {
    const a = layout.blocks[i - 1]
    const b = layout.blocks[i]
    arrows.push(...sketchArrow([a.x + a.w / 2 + 0.06, 0.06, a.z], [b.x - b.w / 2 - 0.06, 0.06, b.z], b.id + '>', 0.015))
  }
  if (arrows.length) group.add(new THREE.LineSegments(lineGeometry(arrows), new THREE.LineBasicMaterial({ color: t.stroke })))
  return { group, items }
}
