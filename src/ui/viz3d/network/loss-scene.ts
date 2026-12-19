import * as THREE from 'three'
import { LOSS_ID, type LossLink } from '../layout'
import { HAND_FONT, labelStyle } from '../stage/overlay'
import { addSolid, THEMES, type StageItem, type V3 } from '../stage/scene'
import { ROLES } from '../../palette'
import type { TransformerBranch } from './transformer-layout'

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
export function buildLoss(group: THREE.Group, loss: LossLink, startX: number, transformers: Map<string, TransformerBranch>, theme: 'light' | 'dark', on?: LossHandlers): { items: StageItem[]; showReturn: (visible: boolean) => void } {
  const { info, ghost: g, from, to, returnY } = loss
  const t = THEMES[theme]
  const pink = new THREE.Color(ROLES.loss.color)
  const mid = (from + to) / 2
  const size = (to - from) / 2.4 // 1 for a short network
  const { z } = g
  const outputY = loss.outputY ?? g.y
  const y = (outputY + g.y) / 2

  // Two arrows that meet: the output and its counterpart are compared.
  const mat = new THREE.MeshBasicMaterial({ color: pink })
  const half = (to - from) / 2 - 0.1
  const head = 0.34 * size
  for (const side of [-1, 1]) {
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.045 * size, 0.045 * size, half - head, 10), mat)
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.15 * size, head, 14), mat)
    const start = new THREE.Vector3(side < 0 ? from : to, side < 0 ? outputY : g.y, z)
    const end = new THREE.Vector3(mid, y, z)
    const tangent = end.clone().sub(start).normalize()
    rod.position.copy(start).lerp(end, 0.35)
    tip.position.copy(end).addScaledVector(tangent, -head * 0.6)
    const up = new THREE.Vector3(0, 1, 0)
    rod.quaternion.setFromUnitVectors(up, tangent)
    tip.quaternion.setFromUnitVectors(up, tangent)
    group.add(rod, tip)
  }
  // The link is thin: an invisible box around it takes the pointer.
  const reach = 0.4 * size
  const target = new THREE.Mesh(new THREE.BoxGeometry(to - from, 2 * reach + Math.abs(outputY - g.y), 2 * reach), new THREE.MeshBasicMaterial({ visible: false }))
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
  const rod = (a: V3, b: V3) => {
    // Thin rods: WebGL lines are always 1 px wide, too pale in pink.
    const way = new THREE.LineCurve3(new THREE.Vector3(...a), new THREE.Vector3(...b))
    path.add(new THREE.Mesh(new THREE.TubeGeometry(way, 1, 0.028 * size, 8), mat))
  }
  const descend = (start: V3, endY: number) => {
    const [x, , z] = start
    rod(start, [x, endY + head / 2, z])
    const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.15 * size, head, 14), mat)
    arrow.position.set(x, endY, z)
    arrow.rotation.z = Math.PI
    path.add(arrow)
  }
  let upstream: V3 = [mid, returnY, z]
  rod([mid, y + reach, z], upstream)
  for (const { encoder, decoder, shiftedTarget } of [...transformers.values()].reverse()) {
    const junction: V3 = [decoder.x, returnY, decoder.z]
    rod(upstream, junction)
    rod(junction, [decoder.x, decoder.h + 0.05, decoder.z])
    // Both continuous decoder inputs receive gradients: the target embeddings and encoder memory.
    const target: V3 = [shiftedTarget.x, returnY, shiftedTarget.z]
    rod(junction, target)
    descend(target, shiftedTarget.h + 0.15 + head / 2)
    upstream = [encoder.x, returnY, encoder.z]
    rod(junction, upstream)
  }
  const source: V3 = [startX, returnY, 0]
  rod(upstream, source)
  descend(source, returnY - 0.5)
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
        min: [from, Math.min(outputY, g.y) - reach, z - reach], max: [to, Math.max(outputY, g.y) + reach, z + reach],
      },
      {
        key: LOSS_ID, label: ghostLabel, labelPriority: 1,
        solids: [addSolid(group, [g.x, g.y, z], [g.w, g.h, g.d], ROLES[info.against.kind === 'external-model' ? 'fixed' : 'tensor'].color, t.stroke, LOSS_ID, { opacity: 0.3, dash: 0.12 * size })],
        min: [to, 0, z - g.d / 2], max: [to + g.w, g.h, z + g.d / 2],
      },
      { key: '', label: returnLabel, labelAbove: true, solids: [], min: top, max: top },
    ],
    showReturn: (visible) => {
      path.visible = visible
      returnLabel.textContent = visible ? 'gradients flow backward' : '' // an empty label is not placed
    },
  }
}
