import { memo } from 'react'
import { fmt, shapeStr, type ExplainStep, type Framework, type LayerResult } from '@/engine'
import type { LayerFigures } from './draft'
import { changeNote, frameworkNote, symbolsFor } from './explain'
import { Tex } from './Tex'

/** A substitution may already end with a relation (e.g. `(16, 64) \to`): do not add "=" after it. */
const endsWithRelation = (tex: string) => /\\to\s*$|=\s*$/.test(tex)

/** Step labels that are a bare symbol such as `H_{out}` are TeX, not prose. */
const TEX_LABEL = /^[A-Za-z]+(_\{[^}]*\}|_[A-Za-z0-9])$/

/** formula = substitution = result, each part its own KaTeX island so long chains wrap between parts. */
function StepMath({ step }: { step: ExplainStep }) {
  const parts = [step.formula, step.substitution].filter((x): x is string => !!x)
  return (
    <span className="flex min-w-0 flex-wrap items-baseline gap-x-1.5 gap-y-0.5">
      {parts.map((p, i) => (
        <span key={i} className={`inline-flex items-baseline gap-x-1.5 ${i > 0 ? 'text-muted-foreground' : ''}`}>
          {i > 0 && !endsWithRelation(parts[i - 1]) && <Tex tex="=" />}
          <Tex tex={p} />
        </span>
      ))}
      {step.result && (
        <span className="inline-flex items-baseline gap-x-1.5">
          {parts.length > 0 && !endsWithRelation(parts[parts.length - 1]) && <Tex tex="=" />}
          <span className="rounded-[4px_6px_5px_7px] bg-primary/12 px-1.5 py-px font-semibold" data-testid="explain-result">
            <Tex tex={step.result} />
          </span>
        </span>
      )}
    </span>
  )
}

/** Prose with its figures in the number font, so grouped digits (197 632) read as one number. */
function MonoNumbers({ text }: { text: string }) {
  return (
    <>
      {text.split(/(\d+(?:\s\d{3})*)/).map((t, i) =>
        i % 2 ? (
          <span key={i} className="font-mono text-[12px] tabular-nums">
            {t}
          </span>
        ) : (
          t
        ),
      )}
    </>
  )
}

interface Props {
  res: LayerResult
  previous?: LayerFigures
  other?: LayerFigures
  framework: Framework
  onOpenInside?: (id: string) => void
}

export const Explanation = memo(function Explanation({ res, previous, other, framework, onOpenInside }: Props) {
  const change = changeNote(res, previous)
  const versus = frameworkNote(res, other, framework)
  const symbols = res.explain.length > 0 ? symbolsFor(res.type) : []
  if (!res.error && res.input === null)
    return (
      <p className="px-4 py-3 text-muted-foreground" data-testid={`explain-${res.id}`}>
        Nothing to explain yet: an earlier layer has an error.
      </p>
    )
  return (
    <div className="sticky left-0 w-[min(60rem,100cqw)] space-y-3 px-4 py-3" data-testid={`explain-${res.id}`}>
      <p className="font-mono text-[12px] tabular-nums">
        <span className="text-muted-foreground">in</span> {shapeStr(res.input)} <span className="mx-1 text-muted-foreground">→</span>
        <span className="text-muted-foreground">out</span> <strong>{shapeStr(res.output)}</strong>
        {res.internals && onOpenInside && (
          <button type="button" className="btn ml-3 h-6 font-hand text-[14px]" data-testid={`explain-inside-${res.id}`} onClick={() => onOpenInside(res.id)}>
            Look inside this layer ↗
          </button>
        )}
      </p>
      {change && (
        <p data-testid={`explain-change-${res.id}`}>
          <span className="font-medium">Since the previous Calculate:</span> <span className="font-mono text-[12px] tabular-nums">{change}</span>
        </p>
      )}
      {versus && (
        <p className="max-w-[46rem]" data-testid={`explain-framework-${res.id}`}>
          <span className="font-medium">PyTorch vs Keras:</span> <MonoNumbers text={versus} />
        </p>
      )}
      {res.error && <p className="text-destructive">{res.error}</p>}
      {res.warnings.map((w, i) => (
        <p key={i} className="text-amber-700 dark:text-amber-300">
          Note: {w}
        </p>
      ))}
      {res.explain.map((sec) => (
        <section key={sec.title}>
          <h4 className="mb-1.5 font-hand text-[16px] leading-none">{sec.title}</h4>
          <dl className="grid grid-cols-[minmax(6rem,15rem)_minmax(0,3fr)] gap-x-4 gap-y-1.5">
            {sec.steps.map((st, i) => (
              <div key={i} className="contents">
                <dt className="pt-0.5 text-[12px] leading-snug text-muted-foreground">{TEX_LABEL.test(st.label) ? <Tex tex={st.label} /> : st.label}</dt>
                <dd className="min-w-0 overflow-x-auto text-[13px]">
                  <StepMath step={st} />
                </dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
      {symbols.length > 0 && (
        <p className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-[12px] text-muted-foreground" data-testid={`explain-symbols-${res.id}`}>
          {symbols.map(([tex, meaning]) => (
            <span key={tex}>
              <Tex tex={tex} /> = {meaning}
            </span>
          ))}
        </p>
      )}
      {res.params.length > 0 && (
        <section>
          <h4 className="mb-1.5 font-hand text-[16px] leading-none">Parameter tensors</h4>
          <table className="font-mono text-[12px] tabular-nums" data-testid={`param-groups-${res.id}`}>
            <thead>
              <tr className="text-left text-muted-foreground">
                <th className="border-b border-border pr-6 pb-0.5 font-normal">name</th>
                <th className="border-b border-border pr-6 pb-0.5 font-normal">kind</th>
                <th className="border-b border-border pr-6 pb-0.5 font-normal">shape</th>
                <th className="border-b border-border pb-0.5 text-right font-normal">count</th>
              </tr>
            </thead>
            <tbody>
              {res.params.map((g) => (
                <tr key={g.name}>
                  <td className="pr-6">{g.name}</td>
                  <td className="pr-6 text-muted-foreground">
                    {g.kind}
                    {!g.trainable && ' (non-trainable)'}
                  </td>
                  <td className="pr-6">{shapeStr(g.shape)}</td>
                  <td className="text-right">{fmt(g.count)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  )
})
