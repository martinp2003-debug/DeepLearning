import { type ThemeName, THEMES, type StageItem, type V3 } from './scene'
import * as THREE from 'three'
import { type Rect, placeLabels } from '../labels'
import { cornersOf } from './camera'

export const HAND_FONT = '"Excalifont", "Virgil", "Comic Shanns", cursive'

export const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'

/** Base style of an overlay label: paper-coloured backing, readable over a block or an arrow. */
export const labelStyle = (theme: ThemeName): Partial<CSSStyleDeclaration> => ({
  position: 'absolute',
  left: '0',
  top: '0',
  whiteSpace: 'nowrap',
  textAlign: 'center',
  lineHeight: '1.15',
  color: THEMES[theme].stroke,
  willChange: 'transform',
  visibility: 'hidden',
  background: `color-mix(in srgb, ${THEMES[theme].bg} 82%, transparent)`,
  padding: '1px 4px',
  borderRadius: '4px',
})

export function createOverlay(host: HTMLDivElement) {
  const overlay = document.createElement('div')
  Object.assign(overlay.style, { position: 'absolute', inset: '0', overflow: 'hidden', pointerEvents: 'none' })
  host.appendChild(overlay)
  // Leader lines for labels moved away from their block (outside `overlay`, which is cleared on rebuild).
  const leaderSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  Object.assign(leaderSvg.style, { position: 'absolute', inset: '0', width: '100%', height: '100%', pointerEvents: 'none', overflow: 'visible' })
  const leaders = document.createElementNS('http://www.w3.org/2000/svg', 'path')
  leaders.setAttribute('fill', 'none')
  leaders.setAttribute('stroke-width', '1')
  leaders.setAttribute('stroke-dasharray', '3 3')
  leaders.setAttribute('opacity', '0.55')
  leaderSvg.appendChild(leaders)
  host.insertBefore(leaderSvg, overlay)
  return { overlay, leaderSvg, leaders }
}

/** Project labels to screen and place them without overlap, prioritizing the current interaction. */
export function updateLabels({ camera, width, height, diagram, spread, compact, items, labelObstacles, screenObstacles, hoverKey, selectedKey, leadersPath, theme }: {
  camera: THREE.PerspectiveCamera
  width: number
  height: number
  diagram?: boolean
  spread?: boolean
  compact?: boolean
  items: StageItem[]
  labelObstacles: [V3, V3][]
  screenObstacles: () => Rect[]
  hoverKey: string | null
  selectedKey: string | null
  leadersPath: SVGPathElement
  theme: ThemeName
}): void {
  const p = new THREE.Vector3()
  const project = (x: number, y: number, z: number) => {
    p.set(x, y, z).project(camera)
    return { x: (p.x * 0.5 + 0.5) * width, y: (-p.y * 0.5 + 0.5) * height, inFront: p.z < 1 && p.z > -1 }
  }
  const screenBox = ({ min, max }: StageItem): Rect => {
    const pts = cornersOf(min, max).map((c) => project(c.x, c.y, c.z))
    const xs = pts.map((q) => q.x)
    const ys = pts.map((q) => q.y)
    return { l: Math.min(...xs), r: Math.max(...xs), t: Math.min(...ys), b: Math.max(...ys) }
  }
  const labelled = items.filter((it): it is StageItem & { label: HTMLElement } => !!it.label)
  const focusedLayer = compact && labelled.some((it) => it.key === hoverKey && it.label.hasAttribute('data-numbered-layer'))
    ? hoverKey : selectedKey
  const placedItems = labelled.map((it) => {
    const { min, max, label, labelOffset = 0, labelAbove } = it
    const cx = (min[0] + max[0]) / 2
    const below = project(cx, min[1], max[2])
    // Topmost on-screen point of the box (its back top edge, seen from above).
    const top = Math.min(project(cx, max[1], max[2]).y, project(cx, max[1], min[2]).y)
    const size = { w: label.offsetWidth, h: label.offsetHeight, prio: Number(label.dataset.priority ?? 0) }
    // Quiet labels show only for the hovered or selected block.
    const numbered = label.hasAttribute('data-numbered-layer')
    const quiet = it.quiet || (spread && width < 960 && it.compactQuiet)
    const hidden = !label.textContent || (compact && numbered ? it.key !== focusedLayer : quiet && it.key !== hoverKey && it.key !== selectedKey)
    if (diagram) {
      // Hang from the outline on screen, so that a label never counts as covering its own block.
      const r = screenBox(it)
      const x = (r.l + r.r) / 2
      // Free-standing texts (no block) are centred on their point.
      const y = it.solids.length ? 0 : size.h / 2 + 6
      return { visible: below.inFront && !hidden, below: { x, y: r.b - y }, above: { x, y: r.t + y }, ...size }
    }
    // The first slot hangs 6 px under `below`: raise it so that this slot is the one just over the box.
    const y = labelAbove ? screenBox(it).t - size.h - 12 : below.y + labelOffset
    return { visible: below.inFront && !hidden, below: { x: below.x, y }, above: { x: below.x, y: top }, ...size }
  })
  const room = diagram && {
    avoid: [
      ...items.filter((it) => it.solids.length).map(screenBox),
      ...labelObstacles.map(([start, end]) => {
        const a = project(...start)
        const b = project(...end)
        return { l: Math.min(a.x, b.x) - 2, t: Math.min(a.y, b.y) - 2, r: Math.max(a.x, b.x) + 2, b: Math.max(a.y, b.y) + 2 }
      }),
    ],
    area: { l: 0, t: 0, r: width, b: height },
  }
  const protectedItems = items.filter((it) => !diagram && it.solids.length && !it.fallbackPick)
  const area = { l: 0, t: 0, r: width, b: height }
  const limits = { area, obstacles: screenObstacles(), spread }
  const placements = placeLabels(placedItems.filter((it) => it.visible), room || undefined, { ...limits, avoid: protectedItems.map(screenBox) })
  const leaders: string[] = []
  let k = 0
  placedItems.forEach((it, i) => {
    const label = labelled[i].label
    if (!it.visible) {
      label.style.visibility = 'hidden'
      return
    }
    const pl = placements[k++]
    if (pl.hidden) {
      label.style.visibility = 'hidden'
      return
    }
    label.style.visibility = 'visible'
    label.style.transform = `translate(${pl.x}px, ${pl.y}px)`
    if (pl.leader) leaders.push(`M${pl.leader.from.x.toFixed(1)} ${pl.leader.from.y.toFixed(1)}L${pl.leader.to.x.toFixed(1)} ${pl.leader.to.y.toFixed(1)}`)
  })
  leadersPath.setAttribute('d', leaders.join(''))
  leadersPath.setAttribute('stroke', THEMES[theme].stroke)
}
