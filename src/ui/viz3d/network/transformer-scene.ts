import { fmt } from '@/engine'
import * as THREE from 'three'
import { ROLES } from '../../palette'
import { type Block, shapeLabel } from '../layout'
import { sketchArrow, sketchCurve } from '../sketch'
import { HAND_FONT, labelStyle, MONO_FONT } from '../stage/overlay'
import { addSolid, lineGeometry, type StageItem, THEMES, type ThemeName, type V3 } from '../stage/scene'
import type { TransformerBranch } from './transformer-layout'
import { addLayerNumber } from './layer-number'

export interface TransformerHandlers {
  onSelect: (id: string) => void
  onOpen: (id: string) => void
  onHover: (id: string | null) => void
}

function boxItem(block: Block, key: string, label: HTMLElement): StageItem {
  const { x, z, w, h, d } = block
  return { key, label, solids: [], min: [x - w / 2, 0, z - d / 2], max: [x + w / 2, h, z + d / 2] }
}

function textLabel(el: HTMLElement, testId: string, title: string, theme: ThemeName, detail?: string, shape?: number[]): void {
  el.dataset.testid = testId
  Object.assign(el.style, labelStyle(theme), { fontFamily: HAND_FONT, fontSize: '13px' })
  el.textContent = title
  if (detail) {
    const line = document.createElement('div')
    line.textContent = detail
    Object.assign(line.style, { fontSize: '11px' })
    el.appendChild(line)
  }
  if (shape) {
    const dims = document.createElement('div')
    dims.textContent = shapeLabel(shape)
    Object.assign(dims.style, { fontFamily: MONO_FONT, fontSize: '11px' })
    el.appendChild(dims)
  }
}

export function buildTransformer(
  group: THREE.Group, branch: TransformerBranch, index: number, color: string, theme: ThemeName, on?: TransformerHandlers,
): { items: StageItem[]; emphasize: (active: boolean) => void; setTraining: (training: boolean) => void } {
  const { encoder, decoder, shiftedTarget, memory, targetInput, shell, feedback } = branch
  const id = decoder.id
  const t = THEMES[theme]
  const shellCenter = shell.min.map((n, i) => (n + shell.max[i]) / 2) as V3
  const shellSize = shell.max.map((n, i) => n - shell.min[i]) as V3
  const enclosure = addSolid(group, shellCenter, shellSize, color, t.stroke, id + 'enclosure', { opacity: 0.13, amp: 0.035 })
  enclosure.mesh.renderOrder = -1
  enclosure.strokeMat.transparent = true
  const items: StageItem[] = [{ key: id, label: null, solids: [enclosure], ...shell, fallbackPick: true }]
  for (const [block, name, count] of [[encoder, 'Encoder', branch.encoderLayers], [decoder, 'Decoder', branch.decoderLayers]] as const) {
    const label = document.createElement('div')
    const detail = block === decoder && feedback.output === decoder ? 'next-token states' : undefined
    textLabel(label, `transformer3d-${id}-${name.toLowerCase()}`, count === undefined ? name : `${name} × ${count}`, theme, detail, block.shape)
    const item = boxItem(block, id, label)
    if (block === encoder) item.labelAbove = true
    item.solids.push(addSolid(group, [block.x, block.y, block.z], [block.w, block.h, block.d], color, t.stroke, id + name))
    items.push(item)
  }

  const ghost = document.createElement('div')
  textLabel(ghost, `transformer3d-${id}-shifted-target`, 'Target so far (y<t)', theme, 'generated prefix · embeddings', shiftedTarget.shape)
  const targetTitle = ghost.firstChild!
  const targetDetail = ghost.firstElementChild!
  ghost.title = 'The shifted tokens are embedded before the decoder. Gradients reach those continuous embeddings.'
  const target = boxItem(shiftedTarget, '', ghost)
  // The target tensor is prepared outside the layer, like the comparison tensor at Loss.
  addSolid(group, [shiftedTarget.x, shiftedTarget.y, shiftedTarget.z], [shiftedTarget.w, shiftedTarget.h, shiftedTarget.d],
    ROLES.tensor.color, t.stroke, id + 'target', { opacity: 0.3, dash: 0.12 })
  items.push(target)

  const title = document.createElement('button')
  title.type = 'button'
  title.setAttribute('aria-pressed', 'false')
  title.title = 'Select Transformer. Double-click to open the Inside view.'
  textLabel(title, `label3d-${id}`, `#${index} Transformer ↗`, theme, `${fmt(decoder.params)} params`)
  addLayerNumber(title, index)
  Object.assign(title.style, { pointerEvents: 'auto', cursor: 'pointer' })
  title.onclick = () => on?.onSelect(id)
  title.ondblclick = () => on?.onOpen(id)
  title.onpointerenter = title.onfocus = () => on?.onHover(id)
  title.onpointerleave = title.onblur = () => on?.onHover(null)
  items.push({ key: id, label: title, solids: [], min: branch.title, max: branch.title, labelAbove: true, labelPriority: 2 })

  const addArrowLabel = (suffix: string, text: string, point: V3, detail?: string, labelPriority?: number) => {
    const label = document.createElement('div')
    textLabel(label, `transformer3d-${id}-${suffix}`, text, theme, detail)
    Object.assign(label.style, { fontSize: '12px' })
    items.push({ key: '', label, solids: [], min: point, max: point, labelPriority })
    return label
  }
  addArrowLabel('memory', 'memory', memory[1], '(cross-attention)', 1)
  const memoryStroke = sketchCurve(memory, 'x', id + 'memory', 0.045)
  group.add(new THREE.LineSegments(lineGeometry(memoryStroke), new THREE.LineBasicMaterial({ color: t.accent })))
  group.add(new THREE.LineSegments(lineGeometry(sketchArrow(...targetInput, id + 'target input', 0.03)), new THREE.LineBasicMaterial({ color: t.stroke })))
  const [a, b, c, d] = feedback.curve.map((point) => new THREE.Vector3(...point))
  const curve = new THREE.CubicBezierCurve3(a, b, c, d)
  const points = curve.getPoints(36).map((point) => point.toArray() as V3)
  const line = new THREE.LineBasicMaterial({ color: t.accent, transparent: true, opacity: 0.54 })
  const feedbackPath = new THREE.LineSegments(lineGeometry(sketchCurve(points, 'free', id + 'inference', 0.05, true)), line)
  group.add(feedbackPath)
  const feedbackLabel = addArrowLabel('feedback', 'at inference: predicted token fed back', points[18])
  feedbackLabel.style.opacity = '0.8'
  return {
    items,
    setTraining: (training) => {
      targetTitle.textContent = training ? 'Shifted target' : 'Target so far (y<t)'
      targetDetail.textContent = training ? 'embeddings of previous correct tokens' : 'generated prefix · embeddings'
      feedbackPath.visible = !training
      feedbackLabel.textContent = training ? '' : 'at inference: predicted token fed back'
    },
    emphasize: (active) => {
      for (const face of enclosure.mats) face.colorWrite = !active
      enclosure.strokeMat.opacity = active ? 0.34 : 0.57
      enclosure.extra.visible = false
      line.opacity = active ? 1 : 0.54
      feedbackLabel.style.opacity = active ? '1' : '0.8'
    },
  }
}
