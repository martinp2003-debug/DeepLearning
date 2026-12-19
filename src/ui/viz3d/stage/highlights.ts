import * as THREE from 'three'
import { THEMES, type Solid, type StageItem, type ThemeName } from './scene'

/** A passing emphasis on a block: its size (1 = at rest) and how much of `color` covers it (0..1). */
export interface Pulse {
  scale: number
  tint: number
  color: string
}

/** Scales a box and its strokes together about the centre of the box. */
export function scaleSolid({ mesh, outline, extra }: Solid, scale: number): void {
  mesh.scale.setScalar(scale)
  // The strokes are drawn in scene coordinates: scaling them about c is scaling about 0, then moving by c(1 - s).
  for (const strokes of [outline, extra]) {
    if (!strokes) continue
    strokes.scale.setScalar(scale)
    strokes.position.copy(mesh.position).multiplyScalar(1 - scale)
  }
}

/** Runs after highlightItems, which resets the colours. Items without a pulse go back to rest. */
export function pulseItems(items: StageItem[], pulses: ReadonlyMap<string, Pulse>): void {
  for (const it of items) {
    const p = it.fallbackPick ? undefined : pulses.get(it.key)
    const color = p && new THREE.Color(p.color)
    const scale = p?.scale ?? 1
    it.onPulseScale?.(scale)
    for (const s of it.solids) {
      scaleSolid(s, scale)
      if (p && color) s.mats.forEach((m) => m.color.lerp(color, p.tint))
    }
  }
}

export function highlightItems(items: StageItem[], theme: ThemeName, selectedKey: string | null, hoverKey: string | null, stickyKey: string | null): void {
  const t = THEMES[theme]
  const white = new THREE.Color('#ffffff')
  const accent = new THREE.Color(t.accent)
  for (const it of items) {
    const selected = !!it.key && it.key === selectedKey
    const hovered = !!it.key && (it.key === hoverKey || it.key === stickyKey)
    const emphasized = selected || !!it.accent || (!!it.key && it.key === stickyKey)
    it.onHighlight?.(selected || hovered)
    for (const s of it.solids) {
      s.mats.forEach((m, i) => {
        m.color.copy(s.baseColors[i])
        if (hovered) m.color.lerp(white, 0.35)
        if (selected) m.color.lerp(accent, 0.28)
      })
      s.extra.visible = emphasized || hovered
      s.strokeMat.color.set(emphasized ? t.accent : t.stroke)
    }
    if (it.label) {
      it.label.style.fontWeight = emphasized ? '700' : '400'
      it.label.style.color = emphasized ? t.accent : t.stroke
      it.label.dataset.priority = String((it.labelPriority ?? 0) + (selected || it.labelAbove ? 1 : 0)) // hover never reshuffles labels
      if (it.label.hasAttribute('aria-pressed')) it.label.setAttribute('aria-pressed', String(selected))
    }
  }
}
