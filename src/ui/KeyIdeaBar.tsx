import { ChevronRight } from 'lucide-react'
import type { PresetInfo } from '@/presets'
import { ROLES } from './palette'
import { Tex } from './Tex'

/** One line on why this model matters. Opens on its loss, term by term: the part no diagram shows. */
export function KeyIdeaBar({ model: { preset, idea }, open, onOpenChange }: { model: PresetInfo; open: boolean; onOpenChange: (open: boolean) => void }) {
  return (
    <details open={open} onToggle={(e) => onOpenChange(e.currentTarget.open)} className="group/idea mx-3 mb-2 text-[12.5px]" data-testid="key-idea">
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-md py-0.5 hover:bg-accent [&::-webkit-details-marker]:hidden">
        <ChevronRight aria-hidden className="size-3.5 shrink-0 text-muted-foreground transition-transform group-open/idea:rotate-90" />
        <span className="shrink-0 rounded-[4px_6px_5px_7px] border border-black/20 px-1.5 font-hand text-[14px] leading-5 text-[#1e1e1e]" style={{ background: ROLES.key.color }}>Key idea</span>
        <span className="min-w-0">{idea.headline}</span>
        <span className="ml-auto shrink-0 text-[11.5px] text-muted-foreground group-open/idea:hidden">{idea.formula === 'loss' ? 'See the loss' : 'See the formula'}</span>
      </summary>
      <div className="mt-1.5 max-h-[38vh] space-y-2 overflow-y-auto border-l-[1.5px] border-border pl-3 ml-1.5" data-testid="key-idea-details">
        <p className="text-[11.5px] text-muted-foreground">{idea.formula === 'loss' ? 'Training minimizes' : 'How it works'}</p>
        <div className="overflow-x-auto pb-1 text-[15px]"><Tex tex={preset.objective} /></div>
        <dl className="space-y-1.5">
          {idea.terms.map((t) => (
            <div key={t.tex}>
              <dt className="overflow-x-auto"><Tex tex={t.tex} /></dt>
              <dd className="max-w-[46rem] leading-snug text-muted-foreground">{t.meaning}</dd>
            </div>
          ))}
        </dl>
      </div>
    </details>
  )
}
