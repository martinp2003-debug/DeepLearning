import { useState } from 'react'
import { X } from 'lucide-react'
import { STORAGE_KEY } from './draft'

const DISMISSED_KEY = 'nn-dims:intro'

/** Shown on the very first visit only: no saved network yet, never dismissed. */
function isFirstVisit(): boolean {
  try {
    return !localStorage.getItem(DISMISSED_KEY) && !localStorage.getItem(STORAGE_KEY)
  } catch {
    return false
  }
}

/** Dismissible first-visit hint. */
export function Intro() {
  const [open, setOpen] = useState(isFirstVisit)
  if (!open) return null
  const dismiss = () => {
    setOpen(false)
    try {
      localStorage.setItem(DISMISSED_KEY, '1')
    } catch {
      /* private mode: it will show again, harmless */
    }
  }
  return (
    <section aria-label="Getting started" data-testid="intro" className="mx-3 mb-2 flex items-center justify-between gap-3 rounded-md bg-accent px-3 py-1 text-[12px]">
      <p>
        Edit layers and press <strong className="font-medium">Calculate</strong> · click a row for the math · open <strong className="font-medium">Inside ↗</strong> for block diagrams, or press <strong className="font-medium">▶ Demo</strong> for a step-by-step walkthrough.
      </p>
      <button type="button" aria-label="Hide this hint" title="Hide this hint" data-testid="intro-dismiss" className="btn-ghost size-6 shrink-0" onClick={dismiss}>
        <X className="size-3.5" />
      </button>
    </section>
  )
}
