import { type Block, INPUT_ID, LOSS_ID, shapeLabel, type Layout, type LossBlock } from '../layout'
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

/** The loss: where the output goes during training. A click on the block or its label opens the explanation. */
function buildLoss(group: THREE.Group, loss: LossBlock, theme: 'light' | 'dark', onOpen?: () => void): StageItem {
  const { x, y, z, size, from } = loss
  const t = THEMES[theme]
  const label = document.createElement('button')
  label.type = 'button'
  label.title = 'What does training minimize?'
  label.dataset.testid = 'label3d-loss'
  label.onclick = () => onOpen?.()
  Object.assign(label.style, labelStyle(theme), { pointerEvents: 'auto', cursor: 'pointer' })
  for (const [text, fontSize] of [['Loss', '15px'], [loss.name, '12px']]) {
    const line = document.createElement('div')
    line.textContent = text
    Object.assign(line.style, { fontFamily: HAND_FONT, fontSize })
    label.appendChild(line)
  }
  const tip = y - size / 2 - 0.06
  const head = size * 0.16
  group.add(new THREE.LineSegments(
    lineGeometry([x, from + 0.06, z, x, tip, z, x, tip, z, x - head, tip - 1.4 * head, z, x, tip, z, x + head, tip - 1.4 * head, z]),
    new THREE.LineBasicMaterial({ color: t.stroke }),
  ))
  const h = size / 2
  return {
    key: LOSS_ID, label, labelAbove: true,
    solids: [addSolid(group, [x, y, z], [size, size, size], ROLES.loss.color, t.stroke, LOSS_ID)],
    min: [x - h, y - h, z - h], max: [x + h, y + h, z + h],
  }
}

/** Boxes, labels and ground arrows of the network. */
export function buildNetwork(layout: Layout, theme: 'light' | 'dark', keyBlocks: readonly string[], onOpenLoss?: () => void): { group: THREE.Group; items: StageItem[] } {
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
  if (layout.loss) items.push(buildLoss(group, layout.loss, theme, onOpenLoss))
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
