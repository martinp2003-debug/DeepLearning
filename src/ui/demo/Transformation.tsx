import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { RunResult } from '@/engine'
import { MARKS } from '@/ui/palette'
import type { DemoFrame } from './frames'
import { Thumb } from './visuals/Thumb'
import { VisualView } from './VisualView'
import { Gradient } from './Gradient'

/** Lays its content out at `width` px (more if it needs it), then shrinks it to the room it has: a card never scrolls and never spills. */
function Fit({ width, maxHeight, children }: { width: number; maxHeight: number; children: ReactNode }) {
  const outer = useRef<HTMLDivElement>(null)
  const inner = useRef<HTMLDivElement>(null)
  const [box, setBox] = useState({ k: 1, h: 0 })
  useLayoutEffect(() => {
    const measure = () => {
      if (!outer.current || !inner.current) return
      const { offsetWidth: w, offsetHeight: h } = inner.current
      const k = Math.min(1, maxHeight / Math.max(1, h), outer.current.clientWidth / Math.max(1, w))
      setBox((b) => (b.k === k && b.h === h * k ? b : { k, h: h * k }))
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(inner.current!)
    ro.observe(outer.current!)
    return () => ro.disconnect()
  }, [maxHeight])
  return (
    <div ref={outer} className="relative w-full" style={{ height: box.h }}>
      <div ref={inner} className="absolute left-1/2 flex w-max origin-top justify-center" style={{ minWidth: width, transform: `translateX(-50%) scale(${box.k})` }}>{children}</div>
    </div>
  )
}

/** Before ──[ operation ]──▶ : the state the step starts from, and what is done to it. `across`: the result is beside, not below. */
function Lead({ before, op, pink, across }: { before: ReactNode; op?: string; pink?: boolean; across?: boolean }) {
  const color = pink ? MARKS.pink : 'var(--primary)'
  return (
    <div className="flex items-center gap-2" data-testid="demo-before">
      <div className="flex shrink-0 flex-col items-start gap-0.5">
        <span className="font-hand text-[12px] leading-none text-muted-foreground">{pink ? 'prediction' : 'before'}</span>
        {before}
      </div>
      <div className="flex min-w-0 flex-1 items-center">
        <span className="h-[2px] min-w-2 flex-1" style={{ background: color }} />
        {op && <span className="max-w-[13rem] rounded-[6px_8px_7px_9px] border-[1.5px] px-2 py-0.5 text-center font-hand text-[14px] leading-tight" style={{ borderColor: color }} data-testid="demo-op">{op}</span>}
        <span className="h-[2px] min-w-2 flex-1" style={{ background: color }} />
        <svg width="14" height="26" className="-ml-px shrink-0" aria-hidden>
          <path d={across ? 'M0 13H12M7 8L12 13L7 18' : 'M0 13C9 13 8 15 8 23M4 18L8 24L12 18'} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
    </div>
  )
}

/** One stop as a picture: before → operation → after. `maxHeight` bounds the "after" part. */
export function Transformation({ frame, result, keyBlocks, wide = false, maxHeight }: { frame: DemoFrame; result: RunResult; keyBlocks?: readonly string[]; wide?: boolean; maxHeight: number }) {
  const before = useMemo(() => frame.before?.(), [frame])
  const after = useMemo(() => frame.visual?.(), [frame])
  const width = wide ? 420 : 336
  if (frame.phase === 'backprop') return <Fit width={width} maxHeight={maxHeight}><Gradient result={result} keyBlocks={keyBlocks} /></Fit>
  const target = !after && frame.against && (
    <p className="rounded-[6px_8px_7px_9px] border-[1.5px] border-dashed px-3 py-2 text-center" style={{ borderColor: MARKS.pink }}>
      <span className="block font-hand text-[15px]">{frame.against.title}</span>
      <span className="text-[12px]">{frame.against.detail}</span>
    </p>
  )
  const input = before ? <Thumb visual={before} size={wide ? 72 : 48} /> : frame.beforeShape && (
    <span className="text-[11px] leading-tight"><span className="block font-mono">{frame.beforeShape}</span>intermediate steps omitted</span>
  )
  const lead = input && <Lead before={input} op={frame.op} pink={frame.phase === 'loss'} across={wide} />
  return (
    <div className={wide ? 'mx-auto grid w-full max-w-[52rem] grid-cols-[minmax(13rem,20rem)_minmax(0,1fr)] items-center gap-3' : 'flex w-full flex-col gap-2'}>
      {lead}
      <div className={wide && !lead ? 'col-span-2' : ''}>
        {frame.phase === 'loss' && !lead && frame.op && (
          <p className="mb-1 text-center font-hand text-[14px]" data-testid="demo-op" style={{ color: MARKS.pink }}>{frame.op}</p>
        )}
        <Fit width={width} maxHeight={maxHeight - (wide || !lead ? 0 : 66) - (frame.phase === 'loss' && !lead && frame.op ? 24 : 0)}>{after ? <VisualView visual={after} width={width} /> : target}</Fit>
      </div>
    </div>
  )
}
