import { useMemo, useState } from 'react'
import { fmt } from '@/engine'
import { presets, type Preset } from '@/presets'
import { exampleFor } from '@/presets/examples'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Tex } from '../Tex'
import { FAMILIES, compactCount, firstSentence, presetStats, type Bar } from './stats'

interface Props {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** The first visit gets a welcoming title; later visits a plain one. */
  welcome: boolean
  /** Name of the loaded architecture, to mark its card. */
  currentName?: string
  onPick: (id: string) => void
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

function Card({ preset, current, previewed, onPick, onPreview }: { preset: Preset; current: boolean; previewed: boolean; onPick: () => void; onPreview: () => void }) {
  const stats = presetStats(preset)
  return (
    <button
      type="button"
      data-testid={`preset-${preset.id}`}
      aria-current={current || undefined}
      aria-describedby={previewed ? 'preset-description' : undefined}
      onClick={onPick}
      onFocus={onPreview}
      onMouseEnter={onPreview}
      className={`flex flex-col gap-1 rounded-[6px_8px_7px_9px] border-[1.5px] bg-card p-2 text-left transition-colors hover:bg-accent focus-visible:bg-accent focus-visible:outline-none ${current ? 'border-primary' : 'border-border'}`}
    >
      <Silhouette bars={stats.bars} />
      <span className="flex items-baseline justify-between gap-2">
        <span className="truncate text-[13px] font-medium">{preset.name}</span>
        <span className="shrink-0 font-mono text-[11px] text-muted-foreground" title={`${fmt(stats.params)} trainable parameters`}>{compactCount(stats.params)}</span>
      </span>
      <span className="line-clamp-2 text-[11px] leading-snug text-muted-foreground">{firstSentence(preset.description)}</span>
      {(current || exampleFor(preset.id)) && (
        <span className="flex gap-1.5 text-[10.5px]">
          {current && <span className="rounded bg-primary/15 px-1.5 py-px text-primary">loaded</span>}
          {exampleFor(preset.id) && <span className="rounded bg-accent px-1.5 py-px">▶ demo</span>}
        </span>
      )}
    </button>
  )
}

/** Every preset as a card, grouped by family, with the full description of the hovered one beside. */
export function ModelGallery({ open, onOpenChange, welcome, currentName, onPick }: Props) {
  const current = useMemo(() => presets.find((p) => p.architecture.name === currentName), [currentName])
  const [hovered, setHovered] = useState<Preset | null>(null)
  const preview = hovered ?? current ?? presets[0]
  const stats = preview ? presetStats(preview) : null
  return (
    <Dialog open={open} onOpenChange={(o) => { onOpenChange(o); if (!o) setHovered(null) }}>
      <DialogContent data-testid="model-gallery" className="flex max-h-[min(88vh,52rem)] w-[min(72rem,calc(100vw-2rem))] flex-col gap-3 p-4 sm:max-w-none">
        <DialogHeader className="gap-1 pr-8">
          <DialogTitle className="font-hand text-[24px] font-normal leading-tight">{welcome ? 'Choose a model to start' : 'Models'}</DialogTitle>
          <DialogDescription className="text-[12.5px]">
            Each one shows its tensor shapes, parameters and memory layer by layer, with the math. You can edit it afterwards.
          </DialogDescription>
        </DialogHeader>
        <div className="flex min-h-0 flex-1 gap-4">
          <div className="min-h-0 flex-1 overflow-y-auto pr-1">
            {FAMILIES.map(({ title, groups }) => {
              const items = presets.filter((p) => groups.includes(p.group))
              if (!items.length) return null
              return (
                <section key={title} role="group" aria-label={title} className="mb-4">
                  <h3 className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{title}</h3>
                  <div className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-2">
                    {items.map((p) => (
                      <Card key={p.id} preset={p} current={p === current} previewed={p === preview} onPick={() => onPick(p.id)} onPreview={() => setHovered(p)} />
                    ))}
                  </div>
                </section>
              )
            })}
          </div>
          {preview && stats && (
            <aside data-testid="preset-preview" className="hidden w-64 shrink-0 overflow-y-auto border-l-[1.5px] border-border pl-4 text-[12px] md:block">
              <p className="font-hand text-[20px] leading-tight">{preview.name}</p>
              <p className="mb-2 font-mono text-[11px] text-muted-foreground">{fmt(stats.params)} trainable parameters</p>
              <p id="preset-description" className="leading-relaxed">{preview.description}</p>
              {preview.objective && <div className="mt-3 overflow-x-auto pb-1"><Tex tex={preview.objective} /></div>}
            </aside>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}
