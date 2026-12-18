import { type UnrolledRecurrent, fmt, shapeStr } from '@/engine'
import { ParamTable } from './GraphDetails'
import { Tex } from '../../Tex'

export function UnrolledPanel({ info, selected, onSelect }: { info: UnrolledRecurrent; selected: number | null; onSelect: (l: number) => void }) {
  const sel = selected !== null ? info.layers[selected] : null
  const D = info.directions
  const all = info.layers.reduce((a, l) => a + l.directions.reduce((b, d) => b + d.total, 0), 0)
  return (
    <div className="space-y-3 text-[12.5px]" data-testid="inside-unrolled-panel">
      <p className="text-muted-foreground">
        The same cell is applied at every time step with the <strong className="text-foreground">same weights</strong>. Each layer{D === 2 ? ' and each direction' : ''} has its own weights. Click a cell for its tensors.
      </p>
      <table className="w-full font-mono text-[11.5px] tabular-nums">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="border-b border-border font-normal">layer</th>
            <th className="border-b border-border font-normal">
              I<sub>l</sub>
            </th>
            <th className="border-b border-border text-right font-normal">θ / dir</th>
            <th className="border-b border-border text-right font-normal">× D</th>
          </tr>
        </thead>
        <tbody>
          {info.layers.map((l) => (
            <tr key={l.index} className={`cursor-pointer ${selected === l.index ? 'bg-primary/12' : 'hover:bg-accent'}`} onClick={() => onSelect(l.index)}>
              <td>{l.index}</td>
              <td>{fmt(l.inputSize)}</td>
              <td className="text-right">{fmt(l.directions[0].total)}</td>
              <td className="text-right">{fmt(l.directions.reduce((a, d) => a + d.total, 0))}</td>
            </tr>
          ))}
          <tr className="font-semibold">
            <td colSpan={3}>total</td>
            <td className="text-right">{fmt(all)}</td>
          </tr>
        </tbody>
      </table>
      {sel && (
        <div className="space-y-2">
          <p className="font-hand text-[16px]">Layer {sel.index} tensors</p>
          {sel.directions.map((d) => (
            <div key={d.dir}>
              {D === 2 && <p className="text-[11px] text-muted-foreground">{d.dir}</p>}
              <ParamTable params={d.params} />
            </div>
          ))}
        </div>
      )}
      <div className="space-y-1 border-t border-dashed border-border pt-2">
        <p className="font-hand text-[16px]">Output {shapeStr(info.output)}</p>
        <div className="overflow-x-auto">
          <Tex tex={info.outputFormula} />
        </div>
        <p>{info.outputNote}</p>
      </div>
    </div>
  )
}
