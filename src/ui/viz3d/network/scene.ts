import { type Block, INPUT_ID, LOSS_ID, shapeLabel, type Layout, type LossLink } from '../layout'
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

/** Two lines of handwriting: a name and what it means. */
function fillLabel(el: HTMLElement, title: string, detail: string): void {
  for (const [text, fontSize] of [[title, '15px'], [detail, '12px']]) {
    const line = document.createElement('div')
    line.textContent = text
    Object.assign(line.style, { fontFamily: HAND_FONT, fontSize })
    el.appendChild(line)
  }
}

export interface LossHandlers {
  onOpen: () => void
  /** The pointer or the focus is on the label. Over the 3D link, the stage reports the hover itself. */
  onHover: (over: boolean) => void
}

/**
 * The loss is not a layer, so it is not a box: it is the link that compares the output with something
 * outside the network, drawn as a ghost. `showReturn` draws the error travelling back to the first layer.
 */
function buildLoss(group: THREE.Group, loss: LossLink, startX: number, theme: 'light' | 'dark', on?: LossHandlers): { items: StageItem[]; showReturn: (visible: boolean) => void } {
  const { info, ghost: g, from, to, returnY } = loss
  const t = THEMES[theme]
  const pink = new THREE.Color(ROLES.loss.color)
  const mid = (from + to) / 2
  const size = (to - from) / 2.4 // 1 for a short network
  const { y, z } = g

  // Two arrows that meet: the output and its counterpart are compared.
  const mat = new THREE.MeshBasicMaterial({ color: pink })
  const half = (to - from) / 2 - 0.1
  const head = 0.34 * size
  for (const side of [-1, 1]) {
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.045 * size, 0.045 * size, half - head, 10), mat)
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.15 * size, head, 14), mat)
    rod.position.set(mid + side * (0.04 + head + (half - head) / 2), y, z)
    tip.position.set(mid + side * (0.04 + head / 2), y, z)
    rod.rotation.z = Math.PI / 2
    tip.rotation.z = (side * Math.PI) / 2
    group.add(rod, tip)
  }
  // The link is thin: an invisible box around it takes the pointer.
  const reach = 0.4 * size
  const target = new THREE.Mesh(new THREE.BoxGeometry(to - from, 2 * reach, 2 * reach), new THREE.MeshBasicMaterial({ visible: false }))
  target.position.set(mid, y, z)
  const none = new THREE.LineSegments()
  group.add(target, none)

  const label = document.createElement('button')
  label.type = 'button'
  label.title = 'What does training minimize?'
  label.dataset.testid = 'label3d-loss'
  Object.assign(label.style, labelStyle(theme), { pointerEvents: 'auto', cursor: 'pointer' })
  fillLabel(label, 'Loss', info.name)
  label.onclick = () => on?.onOpen()
  label.onpointerenter = label.onfocus = () => on?.onHover(true)
  label.onpointerleave = label.onblur = () => on?.onHover(false)

  const ghostLabel = document.createElement('div')
  ghostLabel.dataset.testid = 'label3d-target'
  Object.assign(ghostLabel.style, labelStyle(theme))
  fillLabel(ghostLabel, info.against.title, info.against.detail)

  // Training: the error leaves the loss and goes back over the whole network.
  const path = new THREE.Group()
  const corners = [[mid, y + reach], [mid, returnY], [startX, returnY], [startX, returnY - 0.5 + head / 2]].map(([px, py]) => new THREE.Vector3(px, py, z))
  for (let i = 1; i < corners.length; i++) {
    // Thin rods: WebGL lines are always 1 px wide, too pale in pink.
    const way = new THREE.LineCurve3(corners[i - 1], corners[i])
    path.add(new THREE.Mesh(new THREE.TubeGeometry(way, 1, 0.028 * size, 8), mat))
  }
  const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.15 * size, head, 14), mat)
  arrow.position.set(startX, returnY - 0.5, z)
  arrow.rotation.z = Math.PI
  path.add(arrow)
  path.visible = false
  group.add(path)
  const returnLabel = document.createElement('div')
  returnLabel.dataset.testid = 'loss-return'
  Object.assign(returnLabel.style, labelStyle(theme), { fontFamily: HAND_FONT, fontSize: '13px' })
  const top: StageItem['min'] = [(startX + mid) / 2, returnY, z]

  return {
    items: [
      {
        key: LOSS_ID, label, labelAbove: true,
        solids: [{ mesh: target, mats: [mat], baseColors: [pink], strokeMat: new THREE.LineBasicMaterial(), extra: none }],
        min: [from, y - reach, z - reach], max: [to, y + reach, z + reach],
      },
      {
        key: LOSS_ID, label: ghostLabel,
        solids: [addSolid(group, [g.x, y, z], [g.w, g.h, g.d], ROLES.tensor.color, t.stroke, LOSS_ID, { opacity: 0.3, dash: 0.12 * size })],
        min: [to, 0, z - g.d / 2], max: [to + g.w, g.h, z + g.d / 2],
      },
      { key: '', label: returnLabel, labelAbove: true, solids: [], min: top, max: top },
    ],
    showReturn: (visible) => {
      path.visible = visible
      returnLabel.textContent = visible ? 'training sends the error back' : '' // an empty label is not placed
    },
  }
}

/** Boxes, labels and ground arrows of the network. */
export function buildNetwork(layout: Layout, theme: 'light' | 'dark', keyBlocks: readonly string[], lossHandlers?: LossHandlers): { group: THREE.Group; items: StageItem[]; showReturn?: (visible: boolean) => void } {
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
  const loss = layout.loss && buildLoss(group, layout.loss, layout.blocks[0].x, theme, lossHandlers)
  if (loss) items.push(...loss.items)
  // Hand-drawn arrows between consecutive blocks, at ground level.
  const arrows: number[] = []
  for (let i = 1; i < layout.blocks.length; i++) {
    const a = layout.blocks[i - 1]
    const b = layout.blocks[i]
    arrows.push(...sketchArrow([a.x + a.w / 2 + 0.06, 0.06, a.z], [b.x - b.w / 2 - 0.06, 0.06, b.z], b.id + '>', 0.015))
  }
  if (arrows.length) group.add(new THREE.LineSegments(lineGeometry(arrows), new THREE.LineBasicMaterial({ color: t.stroke })))
  return { group, items, showReturn: loss?.showReturn }
}
