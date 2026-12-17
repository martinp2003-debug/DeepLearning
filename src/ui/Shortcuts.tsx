import { useEffect, useState } from 'react'
import { Popover } from '@base-ui/react/popover'
import { Keyboard } from 'lucide-react'

export const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)
export const MOD = isMac ? '⌘' : 'Ctrl'

const SHORTCUTS: [keys: string[], what: string][] = [
  [[MOD, 'Enter'], 'Calculate'],
  [['Alt', '↑ / ↓'], 'Move the focused layer up / down'],
  [['Shift', 'Enter'], 'In a layer field: add a layer'],
  [['↑ / ↓', 'Enter'], 'In “Add a layer”: choose and add'],
  [['Enter', 'Space'], 'On a table row: show / hide the formulas'],
  [['Enter'], 'Inside view: open the focused sub-block'],
  [['?'], 'Show this list'],
  [['Esc'], 'Close a menu or dialog'],
]

/** True when the key event comes from a place where typing "?" is text, not a command. */
const isTyping = (t: EventTarget | null) =>
  t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))

export function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="inline-flex h-5 min-w-5 items-center justify-center rounded-[4px_5px_4px_6px] border border-border bg-background px-1 font-mono text-[11px] shadow-[1px_1px_0_rgb(0_0_0/0.08)]">{children}</kbd>
}

/** "?" button in the top bar; the "?" key opens it from anywhere outside a text field. */
export function ShortcutsPopover() {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.key === '?' && !e.metaKey && !e.ctrlKey && !e.altKey && !isTyping(e.target)) {
        e.preventDefault()
        setOpen((o) => !o)
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger className="btn-ghost size-8" aria-label="Keyboard shortcuts (?)" title="Keyboard shortcuts (?)" data-testid="shortcuts-button">
        <Keyboard className="size-4" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner sideOffset={6} align="end" className="z-50">
          <Popover.Popup className="sketch-pop w-80 bg-popover p-3 text-popover-foreground outline-none" data-testid="shortcuts-popover">
            <Popover.Title className="mb-2 font-hand text-[17px] leading-none">Keyboard shortcuts</Popover.Title>
            <dl className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1.5">
              {SHORTCUTS.map(([keys, what]) => (
                <div key={what} className="contents">
                  <dt className="flex gap-1">
                    {keys.map((k) => (
                      <Kbd key={k}>{k}</Kbd>
                    ))}
                  </dt>
                  <dd className="text-[12px]">{what}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-2.5 border-t border-dashed border-border pt-2 text-[11px] text-muted-foreground">
              Typing never recalculates: results update only when you press Calculate.
            </p>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}
