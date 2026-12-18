import { useEffect, useMemo, useState } from 'react'
import { Pause, Play, SkipBack, SkipForward, X } from 'lucide-react'
import { shapeStr, type RunResult } from '@/engine'
import type { Visual } from '@/presets/examples'
import type { ExampleMatch } from './match'
import { VisualView } from './VisualView'

/** What the 3D view needs to show the input travelling through the network. */
export interface DemoState {
  /** Layer being traversed; null = the input. */
  layerId: string | null
  /** Position of this sub-step inside the layer's block (0-based), and how many sub-steps the layer has. */
  partIndex: number
  partCount: number
  title: string
  visual?: () => Visual
}

interface Frame {
  key: string
  layerId: string | null
  partIndex: number
  partCount: number
  title: string
  shape?: string
  text: string
  visual?: () => Visual
}

interface Props {
  match: ExampleMatch
  result: RunResult | null
  /** Called with the current stop, so the table and the 3D view highlight it; null when the player closes. */
  onStep: (state: DemoState | null) => void
  onClose: () => void
  /** The 3D view shows the output as a floating card: keep only the text here. */
  compact?: boolean
}

/** Time on each stop: long enough to read its text. */
const MIN_STEP_MS = 4000
const MS_PER_CHAR = 60

/** Plays a worked example through the network: the input travels layer by layer, each with its (approximated) output. */
export function DemoPlayer({ match, result, onStep, onClose, compact = false }: Props) {
  const { example, modified } = match
  const frames = useMemo<Frame[]>(() => {
    const layers = new Map((result?.layers ?? []).map((l) => [l.id, l]))
    const input = result?.layers[0]?.input
    return [
      { key: 'input', layerId: null, partIndex: 0, partCount: 1, title: 'Input', shape: input ? shapeStr(input) : undefined, text: example.input.description, visual: example.input.visual },
      ...example.steps.map((s) => {
        const l = layers.get(s.layerId)
        const siblings = example.steps.filter((o) => o.layerId === s.layerId)
        const base = l ? `${l.index + 1} · ${l.type}` : s.layerId
        const shape = s.shape ?? l?.output
        return {
          key: `${s.layerId}/${s.part ?? ''}`,
          layerId: s.layerId,
          partIndex: siblings.indexOf(s),
          partCount: siblings.length,
          title: s.part ? `${base} · ${s.part}` : base,
          shape: shape ? shapeStr(shape) : undefined,
          text: s.text,
          visual: s.visual,
        }
      }),
    ]
  }, [example, result])

  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(true)
  const last = frames.length - 1
  const frame = frames[i]
  const done = i === last && !playing

  useEffect(
    () => onStep({ layerId: frame.layerId, partIndex: frame.partIndex, partCount: frame.partCount, title: frame.title, visual: frame.visual }),
    [frame], // eslint-disable-line react-hooks/exhaustive-deps
  )
  useEffect(() => () => onStep(null), []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!playing) return
    if (i >= last) {
      setPlaying(false)
      return
    }
    const t = window.setTimeout(() => setI((v) => Math.min(last, v + 1)), Math.max(MIN_STEP_MS, frame.text.length * MS_PER_CHAR))
    return () => window.clearTimeout(t)
  }, [playing, i, last, frame])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      if (e.key === 'ArrowRight') setI((v) => Math.min(last, v + 1))
      else if (e.key === 'ArrowLeft') setI((v) => Math.max(0, v - 1))
      else if (e.key === 'Escape') onClose()
      else return
      setPlaying(false)
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [last, onClose])

  const visual = useMemo(() => frame.visual?.(), [frame])
  const progress = last === 0 ? 1 : i / last

  return (
    <section className="sketch mx-3 mb-3 flex shrink-0 flex-col gap-2 bg-card p-3" data-testid="demo-player" aria-label={`Demo: ${example.title}`}>
      <header className="flex items-center gap-2">
        <h2 className="font-hand text-lg leading-none">{example.title}</h2>
        <span className="cursor-help text-[11px] text-muted-foreground underline decoration-dotted" title="Activations are illustrative: plausible patterns, not computed with trained weights.">approximated</span>
        {modified && <span className="text-[11px] text-muted-foreground" data-testid="demo-modified">· written for the original preset values</span>}
        <div className="flex-1" />
        <button type="button" className="btn size-7 p-0" aria-label="Previous layer" onClick={() => { setPlaying(false); setI((v) => Math.max(0, v - 1)) }} disabled={i === 0}>
          <SkipBack className="size-3.5" />
        </button>
        <button type="button" className="btn h-7 gap-1 px-2" data-testid="demo-play" onClick={() => { if (done) setI(0); setPlaying((p) => !p || done) }}>
          {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
          {playing ? 'Pause' : done ? 'Replay' : 'Play'}
        </button>
        <button type="button" className="btn size-7 p-0" aria-label="Next layer" data-testid="demo-next" onClick={() => { setPlaying(false); setI((v) => Math.min(last, v + 1)) }} disabled={i === last}>
          <SkipForward className="size-3.5" />
        </button>
        <button type="button" className="btn size-7 p-0" aria-label="Close demo" data-testid="demo-close" onClick={onClose}>
          <X className="size-3.5" />
        </button>
      </header>

      {/* The rail: one dot per stop, the packet slides along as the input travels through the network. */}
      <div className="relative mx-2 h-4" aria-hidden>
        <div className="absolute inset-x-0 top-1/2 h-[2px] -translate-y-1/2 bg-border" />
        <div className="absolute left-0 top-1/2 h-[2px] -translate-y-1/2 bg-primary transition-[width] duration-700 ease-out" style={{ width: `${progress * 100}%` }} />
        {frames.map((f, k) => (
          <button
            key={f.key}
            type="button"
            tabIndex={-1}
            title={f.title}
            onClick={() => { setPlaying(false); setI(k) }}
            className={`absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-[1.5px] ${k <= i ? 'border-primary bg-primary' : 'border-border bg-card'}`}
            style={{ left: `${(last === 0 ? 1 : k / last) * 100}%` }}
          />
        ))}
        <div className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary/30 ring-2 ring-primary transition-[left] duration-700 ease-out" style={{ left: `${progress * 100}%` }} />
      </div>

      <div key={frame.key} className={`grid animate-in fade-in-0 slide-in-from-right-4 gap-4 duration-500 ${compact ? 'grid-cols-1' : 'grid-cols-[minmax(12rem,18rem)_1fr]'}`} data-testid="demo-frame">
        <div className="flex flex-col gap-1">
          <div className="flex flex-wrap items-baseline gap-x-2">
            <span className="font-medium">{frame.title}</span>
            {frame.shape && <span className="font-mono text-[12px] tabular-nums text-muted-foreground" data-testid="demo-shape">{frame.shape}</span>}
          </div>
          <p className="text-[13px] leading-snug">{frame.text}</p>
          {i === last && <p className="mt-1 border-t-[1.5px] border-dashed border-border pt-1 text-[13px]" data-testid="demo-output">{example.output}</p>}
        </div>
        {!compact && <div className="flex min-h-[9rem] min-w-0 items-center justify-center">{visual ? <VisualView visual={visual} /> : null}</div>}
      </div>
    </section>
  )
}
