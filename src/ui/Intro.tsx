import { useState } from 'react'
import { X } from 'lucide-react'
import { STORAGE_KEY } from './draft'
import { MOD } from './Shortcuts'

const DISMISSED_KEY = 'nn-dims:intro'

/** Shown on the very first visit only: no saved network yet, never dismissed. */
function isFirstVisit(): boolean {
  try {
    return !localStorage.getItem(DISMISSED_KEY) && !localStorage.getItem(STORAGE_KEY)
  } catch {
    return false
  }
}

/** One-time hint: the three steps of the app, then where the explanations are. */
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
    <section aria-label="Getting started" data-testid="intro" className="sketch mx-3 mb-2 flex max-w-[60rem] items-start gap-3 bg-accent px-3 py-2">
      <div className="min-w-0 flex-1">
        <p className="font-medium">This is an example network. To solve your own exercise:</p>
        <ol className="mt-1 list-decimal space-y-0.5 pl-5">
          <li>
            Set the <strong className="font-medium">input tensor</strong> on the left, batch size first.
          </li>
          <li>
            Press <strong className="font-medium">Clear</strong> and add your layers, or start from <strong className="font-medium">Presets</strong> or{' '}
            <strong className="font-medium">File</strong> (PyTorch code).
          </li>
          <li>
            Press <strong className="font-medium">Calculate</strong> ({MOD}+Enter). Then click a table row to read the formulas with your numbers.
          </li>
        </ol>
      </div>
      <button type="button" aria-label="Hide this hint" title="Hide this hint" data-testid="intro-dismiss" className="btn-ghost size-6 shrink-0" onClick={dismiss}>
        <X className="size-3.5" />
      </button>
    </section>
  )
}
