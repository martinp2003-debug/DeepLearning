import { shapeStr, type Architecture, type RunResult } from '@/engine'
import { presets } from '@/presets'
import { exampleFor, type WorkedExample } from '@/presets/examples'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'

export interface ExampleMatch {
  example: WorkedExample
  /** True when the committed hyperparameters differ from the preset the example was written for. */
  modified: boolean
}

/**
 * Finds the worked example of the preset the committed architecture comes from.
 * A preset matches when the layer ids and types are the same, in the same order.
 */
export function findExample(arch: Architecture | null | undefined): ExampleMatch | null {
  if (!arch) return null
  for (const p of presets) {
    const a = p.architecture
    if (a.layers.length !== arch.layers.length) continue
    if (!a.layers.every((l, i) => l.id === arch.layers[i].id && l.type === arch.layers[i].type)) continue
    const example = exampleFor(p.id)
    if (!example) return null
    const modified =
      JSON.stringify(a.input) !== JSON.stringify(arch.input) ||
      a.framework !== arch.framework ||
      a.layers.some((l, i) => Object.entries(l.params).some(([k, v]) => JSON.stringify(arch.layers[i].params[k]) !== JSON.stringify(v)))
    return { example, modified }
  }
  return null
}

interface Props {
  match: ExampleMatch | null
  result: RunResult | null
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function ExampleView({ match, result, open, onOpenChange }: Props) {
  if (!match) return null
  const { example, modified } = match
  const layers = new Map((result?.layers ?? []).map((l) => [l.id, l]))
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[85vh] gap-3 overflow-y-auto p-5 sm:max-w-2xl" data-testid="example-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-xl font-normal">{example.title}</DialogTitle>
          <DialogDescription className="text-[13px]">{example.input.description}</DialogDescription>
        </DialogHeader>

        {(example.input.asset || example.input.tokens) && (
          <div className="flex flex-wrap items-center gap-3">
            {example.input.asset && <img src={example.input.asset} alt="" className="sketch max-h-40 bg-card p-1" />}
            {example.input.tokens && (
              <div className="flex flex-wrap gap-1" data-testid="example-tokens">
                {example.input.tokens.map((t, i) => (
                  <span key={i} className="rounded-[5px_7px_6px_8px] border-[1.5px] border-border bg-card px-1.5 py-0.5 font-mono text-[12px]">
                    {t}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {modified && (
          <p className="text-[12px] text-muted-foreground" data-testid="example-modified">
            Written for the original preset values. The shapes below are yours; use Reset to see the example as written.
          </p>
        )}

        <ol className="flex flex-col gap-2.5">
          {example.steps.map((s) => {
            const l = layers.get(s.layerId)
            return (
              <li key={s.layerId} className="grid grid-cols-[auto_1fr] gap-x-3" data-testid="example-step">
                <span className="mt-0.5 font-mono text-[11px] text-muted-foreground tabular-nums">{l ? l.index + 1 : '·'}</span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-baseline gap-x-2">
                    <span className="font-medium">{l?.type ?? s.layerId}</span>
                    {l?.output && <span className="font-mono text-[12px] tabular-nums text-muted-foreground">→ {shapeStr(l.output)}</span>}
                  </div>
                  <p className="text-[13px] leading-snug">{s.text}</p>
                  {s.asset && <img src={s.asset} alt="" className="sketch mt-1 max-h-28 bg-card p-1" />}
                </div>
              </li>
            )
          })}
        </ol>

        <p className="border-t-[1.5px] border-dashed border-border pt-2 text-[13px]" data-testid="example-output">
          <span className="font-hand text-[15px]">Output · </span>
          {example.output}
        </p>
      </DialogContent>
    </Dialog>
  )
}
