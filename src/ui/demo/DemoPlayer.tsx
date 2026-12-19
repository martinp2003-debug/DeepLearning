import { useEffect, useMemo, useState } from 'react'
import { Pause, Play, SkipBack, SkipForward, X } from 'lucide-react'
import type { RunResult } from '@/engine'
import type { Loss } from '@/presets/key-ideas'
import { ROLES } from '@/ui/palette'
import type { Theme } from '@/ui/theme'
import { demoFrames, type DemoState, type Phase } from './frames'
import type { ExampleMatch } from './match'
import { DemoTheme } from './themeContext'
import { Transformation } from './Transformation'

interface Props {
  match: ExampleMatch
  result: RunResult
  theme: Theme
  keyBlocks: readonly string[]
  /** What training compares the output with: adds the Loss and Backprop stops. */
  loss?: Loss
  /** Called with the current stop, so the table and the 3D view highlight it; null when the player closes. */
  onStep: (state: DemoState | null) => void
  onClose: () => void
  /** The 3D view has its own card for the picture: keep only the text here. */
  compact?: boolean
}

/** Time on each stop: long enough to read its text. */
const MIN_STEP_MS = 4000
const MS_PER_CHAR = 60

const PHASES: { phase: Phase; name: string; title: string }[] = [
  { phase: 'forward', name: 'Forward', title: 'The input goes through the network, block by block' },
  { phase: 'loss', name: 'Loss', title: 'The output is compared with the target' },
  { phase: 'backprop', name: 'Backprop', title: 'Compute gradients by working backward' },
]

/** Plays a worked example: the input travels through the network, then the error travels back. */
export function DemoPlayer({ match, result, theme, keyBlocks, loss, onStep, onClose, compact = false }: Props) {
  const { example, modified } = match
  const frames = useMemo(() => demoFrames(example, result, loss), [example, result, loss])
  // `run` grows when a stop is asked again, so clicking Backprop twice plays the wave twice.
  const [{ i, run }, setStop] = useState({ i: 0, run: 0 })
  const [playing, setPlaying] = useState(true)
  const last = frames.length - 1
  const frame = frames[Math.min(i, last)]
  const done = i === last && !playing
  const move = (d: number) => {
    setPlaying(false)
    setStop((s) => ({ ...s, i: Math.max(0, Math.min(last, s.i + d)) }))
  }
  const goTo = (k: number) => {
    setPlaying(false)
    setStop((s) => ({ i: k, run: s.run + 1 }))
  }

  useEffect(() => onStep({ ...frame, run }), [frame, run]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => onStep(null), []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!playing) return
    if (i >= last) {
      setPlaying(false)
      return
    }
    const t = window.setTimeout(() => setStop((s) => ({ ...s, i: Math.min(last, s.i + 1) })), Math.max(MIN_STEP_MS, frame.text.length * MS_PER_CHAR))
    return () => window.clearTimeout(t)
  }, [playing, i, last, frame])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (e.defaultPrevented || document.querySelector('[role="dialog"][aria-modal="true"]')) return
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      if (e.key === 'ArrowRight') move(1)
      else if (e.key === 'ArrowLeft') move(-1)
      else if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [last, onClose]) // eslint-disable-line react-hooks/exhaustive-deps -- `move` only reads `last`

  const at = (k: number) => `${(last === 0 ? 1 : k / last) * 100}%`
  const back = frame.phase !== 'forward'
  const railColor = back ? ROLES.loss.color : 'var(--primary)'

  return (
    <section className="sketch mx-3 mb-2 flex shrink-0 flex-col gap-1 bg-card px-3 py-1.5" data-testid="demo-player" data-phase={frame.phase} aria-label={`Demo: ${example.title}`}>
      <header className="flex items-center gap-3">
        <h2 className="min-w-0 truncate font-hand text-[15px] leading-none" title={`${example.title} Activations are illustrative: plausible patterns, not computed with trained weights.`}>{example.title}</h2>
        <span className="shrink-0 text-[11px] text-muted-foreground" title="These illustrations use synthetic activations">Illustrative values</span>
        {modified && <span className="shrink-0 text-[11px] text-muted-foreground" data-testid="demo-modified" title="The texts describe the original values of the preset">original values</span>}
        <div className="flex shrink-0 overflow-hidden rounded-[6px_8px_7px_9px] border-[1.5px] border-border text-[11.5px]" role="group" aria-label="Phase">
          {PHASES.map((p) => {
            const k = frames.findIndex((f) => f.phase === p.phase)
            if (k < 0) return null
            const on = p.phase === frame.phase
            return (
              <button key={p.phase} type="button" title={p.title} aria-pressed={on} data-testid={`demo-phase-${p.phase}`} onClick={() => goTo(k)} className={`cursor-pointer px-2 leading-5 ${on ? (back ? 'font-medium text-[#1e1e1e]' : 'bg-primary font-medium text-primary-foreground') : 'text-muted-foreground hover:bg-accent'}`} style={on && back ? { background: ROLES.loss.color } : undefined}>
                {p.name}
              </button>
            )
          })}
        </div>

        {/* The rail: one dot per stop, the ring slides along as the input travels through the network. */}
        <div className="relative mx-1.5 h-5 min-w-24 flex-1" aria-hidden>
          <div className="absolute inset-x-0 top-1/2 h-[2px] -translate-y-1/2 bg-border" />
          <div className="absolute left-0 top-1/2 h-[2px] -translate-y-1/2 transition-[width] duration-500 ease-out motion-reduce:transition-none" style={{ width: at(i), background: railColor }} />
          {frames.map((f, k) => (
            <button key={f.key} type="button" tabIndex={-1} title={f.title} onClick={() => goTo(k)} className="absolute top-1/2 grid h-5 w-3.5 -translate-x-1/2 -translate-y-1/2 cursor-pointer place-items-center" style={{ left: at(k) }}>
              <span className="size-2 rounded-full border-[1.5px]" style={{ borderColor: f.phase !== 'forward' ? ROLES.loss.color : k <= i ? 'var(--primary)' : 'var(--border)', background: k > i ? 'var(--card)' : f.phase !== 'forward' ? ROLES.loss.color : 'var(--primary)' }} />
            </button>
          ))}
          <div className="pointer-events-none absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 transition-[left] duration-500 ease-out motion-reduce:transition-none" style={{ left: at(i), borderColor: railColor }} />
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button type="button" className="btn-ghost size-6" aria-label="Previous step" title="Previous step (←)" onClick={() => move(-1)} disabled={i === 0}>
            <SkipBack className="size-3.5" />
          </button>
          <button type="button" className="btn h-6 gap-1 px-2" data-testid="demo-play" onClick={() => { if (done) setStop((s) => ({ i: 0, run: s.run + 1 })); setPlaying((p) => !p || done) }}>
            {playing ? <Pause className="size-3" /> : <Play className="size-3" />}
            {playing ? 'Pause' : done ? 'Replay' : 'Play'}
          </button>
          <button type="button" className="btn-ghost size-6" aria-label="Next step" title="Next step (→)" data-testid="demo-next" onClick={() => move(1)} disabled={i === last}>
            <SkipForward className="size-3.5" />
          </button>
          <button type="button" className="btn-ghost size-6" aria-label="Close demo" title="Close (Esc)" data-testid="demo-close" onClick={onClose}>
            <X className="size-3.5" />
          </button>
        </div>
      </header>

      <div key={frame.key} data-testid="demo-frame" className="motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300">
        {/* Two lines are always reserved: the 3D view above does not jump from stop to stop. */}
        <p className="min-h-[2lh] text-[13px] leading-snug" data-testid={frame.key === 'output' ? 'demo-output' : undefined} aria-live="polite">
          <strong className="font-semibold">{frame.title}</strong>
          {frame.shape && <span className="ml-1.5 font-mono text-[12px] tabular-nums text-muted-foreground" data-testid="demo-shape">{frame.shape}</span>}
          <span className="mx-1.5 text-muted-foreground">·</span>
          {frame.text}
        </p>
        {!compact && (
          <DemoTheme value={theme}>
            <div className="mt-1.5 border-t-[1.5px] border-dashed border-border pt-2"><Transformation frame={frame} result={result} keyBlocks={keyBlocks} wide maxHeight={210} /></div>
          </DemoTheme>
        )}
      </div>
    </section>
  )
}
