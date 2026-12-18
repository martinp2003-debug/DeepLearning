import { type InternalGraph, type DType, shapeStr, fmt, formatBytes, bytesFor, DTYPE_LABEL, BYTES_PER_ELEMENT, type InternalNode, type LayerResult } from '@/engine'
import { Tex } from '../../Tex'
import { RichLabel } from './RichLabel'
import { isBufferName, nodeSplit, splitText, graphSplit } from '../paramSplit'
import { ROLES, roleOfNode } from '../../palette'
import { NO_PARAMS } from '../kinds'
import { shapesText } from '../layout/measure'

/** What the non-trainable count of a layer is made of: buffers (BatchNorm statistics), frozen weights, or both. */
export function nonTrainableLabel(layer: LayerResult): string {
  const s = layer.internals ? layer.internals.graphs.reduce((a, g) => ({ buffers: a.buffers + graphSplit(g).buffers, frozen: a.frozen + graphSplit(g).frozen }), { buffers: 0, frozen: 0 }) : { buffers: 0, frozen: 0 }
  if (s.frozen > 0 && s.buffers === 0) return 'non-trainable (frozen weights)'
  if (s.buffers > 0 && s.frozen === 0) return 'non-trainable (buffers)'
  return 'non-trainable'
}

export function Facts({ graph, dtype }: { graph: InternalGraph; dtype: DType }) {
  const a = graph.attention
  if (!graph.facts?.length && !a) return null
  return (
    <div className="space-y-3 text-[12px] leading-snug" data-testid="inside-facts">
      {graph.facts?.map((f) => (
        <div key={f.label} className="space-y-0.5">
          <p className="font-medium">{f.label}</p>
          <div className="overflow-x-auto"><Tex tex={f.tex} /></div>
          {f.note && <p className="text-muted-foreground"><RichLabel label={f.note} /></p>}
        </div>
      ))}
      {a && (
        <div className="space-y-0.5" data-testid="inside-attention-size">
          <p className="font-medium">Scores {shapeStr(a.scoreShape)}</p>
          <p className="font-mono tabular-nums">
            {fmt(a.scoreElements)} elements · {formatBytes(bytesFor(a.scoreElements, dtype))} in {DTYPE_LABEL[dtype]} ({BYTES_PER_ELEMENT[dtype]} B each)
          </p>
          <p className="text-muted-foreground">
            {a.cross
              ? 'There is one score per pair (query, key), so doubling one of the two lengths doubles this size.'
              : 'There is one score per pair of positions, so doubling the length multiplies this size by 4.'}
          </p>
        </div>
      )}
      {a && (
        <p className="text-muted-foreground" data-testid="inside-attention-symbols">
          N = batch size · h = heads · L = {fmt(a.queryLength)} query positions · S = {fmt(a.keyLength)} key positions{a.cross ? '' : ' (same sequence, so S = L)'} · E = {fmt(a.embed)} features · <RichLabel label="d_k" /> = E / h = features per head
        </p>
      )}
    </div>
  )
}

export function ParamTable({ params }: { params: InternalNode['params'] }) {
  return (
    <table className="w-full font-mono text-[11.5px] tabular-nums">
      <thead>
        <tr className="text-left text-muted-foreground">
          <th className="border-b border-border pb-0.5 font-normal">tensor</th>
          <th className="border-b border-border pb-0.5 font-normal">shape</th>
          <th className="border-b border-border pb-0.5 text-right font-normal">count</th>
        </tr>
      </thead>
      <tbody>
        {params.map((p, i) => (
          <tr key={i} className="align-top">
            <td className="pr-2 break-all">
              {p.name}
              {isBufferName(p.name) && <span className="text-muted-foreground"> (buffer)</span>}
              {p.slice && <span className="text-muted-foreground">{p.slice}</span>}
            </td>
            <td className="pr-2 whitespace-nowrap">{shapeStr(p.shape)}</td>
            <td className="text-right">{fmt(p.count)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function NodePanel({ node, onOpen, onBack }: { node: InternalNode; onOpen: (n: InternalNode) => void; onBack: () => void }) {
  const split = nodeSplit(node)
  const total = split.trainable + split.frozen + split.buffers
  return (
    <div className="space-y-3" data-testid="inside-node-details">
      <button type="button" className="text-[11.5px] text-muted-foreground underline decoration-dashed underline-offset-4 hover:text-primary" onClick={onBack} data-testid="inside-back-to-diagram">
        ← Diagram details
      </button>
      <div>
        <h3 className="font-hand text-[19px] leading-tight">
          <RichLabel label={node.label} />
        </h3>
        <p className="text-[11px] text-muted-foreground">{ROLES[roleOfNode(node)].name}</p>
      </div>
      <div>
        <p className="text-[11px] text-muted-foreground">Output shape</p>
        <p className="font-mono text-[13px] tabular-nums" data-testid="inside-node-shape">{shapesText(node.shapes)}</p>
      </div>
      {node.formula && (
        <div className="overflow-x-auto text-[14px]">
          <Tex tex={node.formula} display />
        </div>
      )}
      {node.note && <p className="text-[12.5px] leading-snug"><RichLabel label={node.note} /></p>}
      {node.params.length > 0 && (
        <div>
          <p className="mb-1 text-[11px] text-muted-foreground">Parameters owned</p>
          <ParamTable params={node.params} />
        </div>
      )}
      {total > 0 && (
        <p className="font-mono text-[12px] tabular-nums">
          Parameters θ = <strong>{splitText(split, 'trainable')}</strong>
          {node.detail && <span className="text-muted-foreground"> (inside the block)</span>}
        </p>
      )}
      {total === 0 && !node.detail && <p className="text-[12px] text-muted-foreground">{NO_PARAMS[node.kind] ?? 'Nothing to learn in this step: it has no parameters.'}</p>}
      {node.detail && (
        <button type="button" className="btn-primary" onClick={() => onOpen(node)} data-testid="inside-open-block">
          Open {node.label} ↗
        </button>
      )}
    </div>
  )
}

/** `showLayerTotal`: only with several diagrams. With a single one, its own total (copies included) is already the layer total. */
export function GraphPanel({ graph, showLayerTotal, layer, mode3d }: { graph: InternalGraph; showLayerTotal: boolean; layer: LayerResult; mode3d: boolean }) {
  const one = graphSplit({ ...graph, repeat: 1 })
  return (
    <div className="space-y-3 text-[12.5px]">
      {graph.subtitle && <p><RichLabel label={graph.subtitle} /></p>}
      <div className="font-mono text-[12px] tabular-nums" data-testid="inside-param-sum">
        <p>
          Parameters (θ) in this diagram: <strong>{splitText(one, 'trainable') ?? '0'}</strong>
        </p>
        {graph.repeat > 1 && (
          <p>
            × {graph.repeat} copies = <strong>{splitText(graphSplit(graph), 'trainable')}</strong>
          </p>
        )}
        {showLayerTotal && (
          <p className="text-muted-foreground">
            Whole layer, all diagrams: {fmt(layer.trainable)} trainable{layer.nonTrainable > 0 && <> + {fmt(layer.nonTrainable)} {nonTrainableLabel(layer)}</>}
          </p>
        )}
      </div>
      {mode3d && <p className="text-muted-foreground">Drag to turn the view, scroll to zoom, right-drag to move it.</p>}
    </div>
  )
}
