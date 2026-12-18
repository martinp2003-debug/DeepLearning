import type { Internals, InternalNode } from '@/engine'
import { useState, useMemo } from 'react'
import { diffusionGraph } from '../diffusion'

export function useInsideNavigation(type: string, internals: Internals) {
  const [view, setView] = useState<'cell' | 'unrolled'>('cell')
  const [graphIdx, setGraphIdx] = useState(0)
  const [path, setPath] = useState<InternalNode[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [hovered, setHovered] = useState<string | null>(null)
  const [uLayer, setULayer] = useState<number | null>(null)
  const [conditioning, setConditioning] = useState(false)

  const top = internals.graphs[graphIdx] ?? internals.graphs[0]
  const fullGraph = path.length ? path[path.length - 1].detail! : top
  const diffusion = type === 'UNet2D' || type === 'ControlNet'
  const graph = useMemo(() => diffusion ? diffusionGraph(fullGraph, conditioning) : fullGraph, [conditioning, diffusion, fullGraph])
  const unrolled = view === 'unrolled' ? internals.unrolled : undefined

  // `hovered` is sticky: the last block the pointer passed over stays in the details panel, so the
  // user can move to the panel (scroll, "Open …") without clicking the block first.
  // A clicked block (`selected`) is pinned: hovering others on the way to the panel does not replace it.
  // Only these reset them: clear(), open(), goTo(), layer picker, conditioning toggle, background click.
  const clear = () => {
    setSelected(null)
    setHovered(null)
  }
  const hover = (id: string | null) => {
    if (id !== null) setHovered(id) // leaving a block (null) keeps the last one
  }
  const pick = (id: string) => {
    setSelected(id)
    setHovered(id)
  }
  const open = (n: InternalNode) => {
    if (!n.detail) return
    setPath((p) => [...p, n])
    clear()
  }
  const goTo = (depth: number) => {
    setPath((p) => p.slice(0, depth))
    clear()
  }
  const focusId = selected ?? hovered
  const focus = focusId ? graph.nodes.find((n) => n.id === focusId) ?? null : null
  // The highlight follows the node shown in the panel.
  const shownId = focus?.id ?? null
  const accentId = !unrolled && path.length === 0 && internals.graphs.length > 1 && graphIdx > 0 ? 'ih' : undefined
  return {
    view, setView, graphIdx, setGraphIdx, path, selected, uLayer, setULayer, conditioning, setConditioning,
    top, fullGraph, diffusion, graph, unrolled, clear, hover, pick, open, goTo, focus, shownId, accentId,
  }
}
