import { subscriptRuns } from '../text'
import { type ThemeName, labelStyle, HAND_FONT, MONO_FONT, THEMES } from '../../viz3d/stage'
import type { Node3D } from '../layout3d/types'

function fillLabel(el: HTMLElement, text: string): void {
  for (const r of subscriptRuns(text)) {
    const s = document.createElement(r.sub ? 'sub' : r.sup ? 'sup' : 'span')
    s.textContent = r.text
    el.appendChild(s)
  }
}

export function textLabel(text: string, theme: ThemeName): HTMLDivElement {
  const el = document.createElement('div')
  Object.assign(el.style, labelStyle(theme), { fontFamily: HAND_FONT, fontSize: '15px' })
  el.textContent = text
  return el
}

/** Focusable overlay label: the keyboard and screen-reader handle of a block. */
export function nodeLabel(n: Node3D, theme: ThemeName, testid: string, act: { select: () => void; open: () => void; hover: () => void } | null, accent = false): HTMLDivElement {
  const el = document.createElement('div')
  el.dataset.testid = testid
  Object.assign(el.style, labelStyle(theme))
  const name = document.createElement('div')
  fillLabel(name, n.label!)
  Object.assign(name.style, { fontFamily: HAND_FONT, fontSize: '14px' })
  el.appendChild(name)
  n.lines.forEach((l, i) => {
    const line = document.createElement('div')
    fillLabel(line, l)
    Object.assign(line.style, { fontFamily: MONO_FONT, fontSize: i === 0 ? '11px' : '10px', opacity: i === 0 || accent ? '1' : '0.75' })
    el.appendChild(line)
  })
  if (n.composite) {
    const open = document.createElement('div')
    open.textContent = 'open ↗'
    Object.assign(open.style, { fontFamily: HAND_FONT, fontSize: '12px', color: THEMES[theme].accent })
    el.appendChild(open)
  }
  if (act) {
    el.tabIndex = 0
    el.setAttribute('role', 'button')
    el.setAttribute('aria-pressed', 'false')
    el.setAttribute('aria-label', `${n.label}, ${n.lines.join(', ')}${n.composite ? ', press Enter to open' : ''}`)
    el.style.pointerEvents = 'auto'
    el.style.cursor = 'pointer'
    el.addEventListener('focus', act.select)
    el.addEventListener('mouseenter', act.hover)
    el.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return
      e.preventDefault()
      if (n.composite && e.key === 'Enter') act.open()
      else act.select()
    })
  }
  return el
}
