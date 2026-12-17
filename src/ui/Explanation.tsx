import { memo } from 'react'
import { fmt, shapeStr, type ExplainStep, type LayerResult } from '@/engine'
import { Tex } from './Tex'

const stepTex = (s: ExplainStep) => [s.formula, s.substitution, s.result].filter((x) => x !== undefined && x !== '').join(' = ')

export const Explanation = memo(function Explanation({ res }: { res: LayerResult }) {
  return (
    <div className="space-y-2.5 p-3" data-testid={`explain-${res.id}`}>
      <div className="font-mono text-[12px] tabular-nums">
        <span className="text-muted-foreground">before</span> {shapeStr(res.input)} <span className="mx-1">→</span>
        <span className="text-muted-foreground">after</span> <strong>{shapeStr(res.output)}</strong>
      </div>
      {res.error && <p className="text-destructive">{res.error}</p>}
      {res.warnings.map((w, i) => (
        <p key={i} className="text-amber-700 dark:text-amber-300">⚠ {w}</p>
      ))}
      {res.explain.map((sec) => (
        <div key={sec.title}>
          <h4 className="mb-1 font-hand text-[15px] leading-none">{sec.title}</h4>
          <ul className="space-y-1">
            {sec.steps.map((st, i) => (
              <li key={i} className="flex flex-wrap items-baseline gap-x-2">
                <span className="text-muted-foreground">{st.label} :</span>
                <span className="max-w-full overflow-x-auto">
                  <Tex tex={stepTex(st)} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      ))}
      {res.params.length > 0 && (
        <table className="font-mono text-[12px] tabular-nums" data-testid={`param-groups-${res.id}`}>
          <thead>
            <tr className="text-left text-muted-foreground">
              <th className="pr-4 font-normal">name</th>
              <th className="pr-4 font-normal">kind</th>
              <th className="pr-4 font-normal">shape</th>
              <th className="text-right font-normal">count</th>
            </tr>
          </thead>
          <tbody>
            {res.params.map((g) => (
              <tr key={g.name}>
                <td className="pr-4">{g.name}</td>
                <td className="pr-4">{g.kind}{!g.trainable && ' (non-trainable)'}</td>
                <td className="pr-4">{shapeStr(g.shape)}</td>
                <td className="text-right">{fmt(g.count)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
})
