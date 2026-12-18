import { useState } from 'react'
import { ArrowRight, Moon, Sun } from 'lucide-react'
import { fmt } from '@/engine'
import { presetInfo, presets, type Preset } from '@/presets'
import { exampleFor } from '@/presets/examples'
import type { State } from '../draft'
import { NO_KEY_BLOCKS } from '../palette'
import { Tex } from '../Tex'
import type { Theme } from '../theme'
import { FAMILIES, barsOf, compactCount, firstSentence, presetStats, type Bar } from './stats'

/** What a new network reads. Sizes stay editable in the editor. */
const STARTS = [
  { id: 'image', label: 'Image', input: ['16', '3', '32', '32'], hint: 'batch, channels, height, width' },
  { id: 'text', label: 'Text', input: ['16', '100'], hint: 'batch, word positions: start with an Embedding' },
  { id: 'vector', label: 'Vector', input: ['16', '784'], hint: 'batch, features' },
] as const

interface Props {
  theme: Theme
  onToggleTheme: () => void
  /** The network of the last session, or of this one. Null: nothing to go back to yet. */
  current: State | null
  onContinue: () => void
  onPick: (id: string) => void
  /** Start an empty network. `custom`: the input size is the first thing to edit. */
  onCreate: (input: string[], custom?: boolean) => void
}

function Silhouette({ bars }: { bars: Bar[] }) {
  return (
    <div aria-hidden className="flex h-7 items-end gap-[2px] overflow-hidden">
      {bars.map((b, i) => (
        <span key={i} className="min-w-[2px] max-w-2.5 flex-1 rounded-[1.5px] border border-foreground/25" style={{ height: `${b.height * 100}%`, background: b.color }} />
      ))}
    </div>
  )
}

function Card({ preset, previewed, onPick, onPreview }: { preset: Preset; previewed: boolean; onPick: () => void; onPreview: () => void }) {
  const stats = presetStats(preset)
  return (
    <button
      type="button"
      data-testid={`preset-${preset.id}`}
      aria-describedby={previewed ? 'preset-description' : undefined}
      onClick={onPick}
      onFocus={onPreview}
      onMouseEnter={onPreview}
      className="flex flex-col gap-1 rounded-[6px_8px_7px_9px] border-[1.5px] border-border bg-card p-2 text-left transition-colors hover:bg-accent focus-visible:bg-accent focus-visible:outline-2 focus-visible:outline-ring"
    >
      <Silhouette bars={stats.bars} />
      <span className="flex items-baseline justify-between gap-2">
        <span className="truncate text-[13px] font-medium">{preset.name}</span>
        <span className="shrink-0 font-mono text-[11px] text-muted-foreground" title={`${fmt(stats.params)} trainable parameters`}>{compactCount(stats.params)}</span>
      </span>
      <span className="line-clamp-2 text-[11px] leading-snug text-muted-foreground">{firstSentence(preset.description)}</span>
      {exampleFor(preset.id) && <span className="w-fit rounded bg-accent px-1.5 py-px text-[10.5px]">▶ demo</span>}
    </button>
  )
}

function ContinueCard({ state, onContinue }: { state: State; onContinue: () => void }) {
  const { draft, committed } = state
  const blocks = presetInfo(draft.name)?.idea.blocks ?? NO_KEY_BLOCKS
  const n = draft.layers.length
  return (
    <button type="button" data-testid="continue" onClick={onContinue} className="sketch flex min-w-0 flex-col justify-between gap-2 bg-card p-4 text-left hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring">
      <span className="flex w-full items-center justify-between gap-2">
        <span className="font-hand text-[21px] leading-tight">Continue</span>
        <ArrowRight aria-hidden className="size-4 text-muted-foreground" />
      </span>
      <Silhouette bars={committed ? barsOf(committed.result.layers, blocks) : []} />
      <span className="truncate text-[12.5px]">
        <span className="font-medium">{draft.name ?? 'Untitled network'}</span>
        <span className="text-muted-foreground"> · {n} layer{n === 1 ? '' : 's'}</span>
      </span>
    </button>
  )
}

/** Where every session starts: build a network, go back to the last one, or open a known model. */
export function Home({ theme, onToggleTheme, current, onContinue, onPick, onCreate }: Props) {
  const [preview, setPreview] = useState<Preset>(presets[0])
  const stats = presetStats(preview)
  return (
    <div className="flex h-screen flex-col overflow-hidden" data-testid="home">
      <header className="flex h-12 shrink-0 items-center justify-between border-b-[1.5px] border-border bg-card px-4">
        <h1 className="font-hand text-[21px] leading-none">NN Dims</h1>
        <button type="button" data-testid="theme-toggle" aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title="Light / dark" className="btn-ghost size-8" onClick={onToggleTheme}>
          {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </button>
      </header>
      <main className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[76rem] px-6 py-6">
          <div className={`mb-7 grid gap-4 ${current ? 'md:grid-cols-[minmax(0,1fr)_19rem]' : ''}`}>
            <section aria-labelledby="create-title" className="sketch border-primary! bg-card p-4">
              <h2 id="create-title" className="font-hand text-[24px] leading-tight">Create your own model</h2>
              <p className="mt-1 mb-3 text-muted-foreground">Start from nothing and add one layer at a time. What does it read?</p>
              <div className="flex flex-wrap gap-2">
                {STARTS.map((s) => (
                  <button key={s.id} type="button" className="btn h-9 gap-2 px-3 text-[13px]" data-testid={`create-${s.id}`} title={s.hint} onClick={() => onCreate([...s.input])}>
                    <span className="font-medium">{s.label}</span>
                    <span className="font-mono text-[11px] text-muted-foreground">({s.input.join(', ')})</span>
                  </button>
                ))}
                <button type="button" className="btn h-9 border-dashed px-3 text-[13px]" data-testid="create-custom" title="Choose every dimension yourself" onClick={() => onCreate(['16', '10'], true)}>
                  Other size…
                </button>
              </div>
            </section>
            {current && <ContinueCard state={current} onContinue={onContinue} />}
          </div>

          <h2 className="mb-3 font-hand text-[21px] leading-tight">Or explore a known model</h2>
          <div className="flex items-start gap-6">
            <div className="min-w-0 flex-1">
              {FAMILIES.map(({ title, groups }) => (
                <section key={title} role="group" aria-label={title} className="mb-5">
                  <h3 className="mb-1.5 text-[12px] font-medium text-muted-foreground">{title}</h3>
                  <div className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-2">
                    {presets.filter((p) => groups.includes(p.group)).map((p) => (
                      <Card key={p.id} preset={p} previewed={p === preview} onPick={() => onPick(p.id)} onPreview={() => setPreview(p)} />
                    ))}
                  </div>
                </section>
              ))}
            </div>
            <aside data-testid="preset-preview" className="sticky top-4 hidden max-h-[calc(100vh-6rem)] w-64 shrink-0 overflow-y-auto border-l-[1.5px] border-border pl-4 text-[12px] lg:block">
              <p className="font-hand text-[20px] leading-tight">{preview.name}</p>
              <p className="mb-2 font-mono text-[11px] text-muted-foreground">{fmt(stats.params)} trainable parameters</p>
              <p id="preset-description" className="leading-relaxed">{preview.description}</p>
              <div className="mt-3 overflow-x-auto pb-1"><Tex tex={preview.objective} /></div>
            </aside>
          </div>
        </div>
      </main>
    </div>
  )
}
