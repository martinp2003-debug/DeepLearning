import { type Block, INPUT_ID, shapeLabel, type Layout } from '../layout'
import { labelStyle, HAND_FONT, MONO_FONT } from '../stage/overlay'
import { fmt, type Internals } from '@/engine'
import * as THREE from 'three'
import { type StageItem, THEMES, addSolid, lineGeometry } from '../stage/scene'
import { sketchArrow } from '../sketch'
import { ROLES, styleOf } from '../../palette'
import { addOperation } from './operations'
import { addLayerNumber } from './layer-number'
import { addInsidePreview } from './preview'
import { buildTransformer, type TransformerHandlers } from './transformer-scene'
import { buildLoss, type LossHandlers } from './loss-scene'

/** Above this many blocks, activation / norm / dropout labels appear only on hover or selection. */
export const DENSE_BLOCKS = 14

/** Name, shape and parameter count of a block, as an overlay label. */
function makeLabel(block: Block, index: number, theme: 'light' | 'dark', dense: boolean, openable: boolean, detail?: string, on?: TransformerHandlers): HTMLElement {
  const el = block.id === INPUT_ID ? document.createElement('div') : document.createElement('button')
  if (el instanceof HTMLButtonElement) {
    el.type = 'button'
    if (dense && !openable) el.tabIndex = -1
    el.setAttribute('aria-pressed', 'false')
    el.onclick = (event) => {
      if (event.detail === 0) on?.onSelect(block.id)
    }
    el.onfocus = () => on?.onHover(block.id)
    el.onblur = () => on?.onHover(null)
    el.title = openable ? 'Select to reveal the Inside button, or double-click to open' : 'Select layer'
    if (block.operation?.kind === 'window') el.title += ' · Representative input window and output position'
  }
  el.dataset.testid = `label3d-${block.id}`
  Object.assign(el.style, labelStyle(theme), el instanceof HTMLButtonElement && { pointerEvents: 'auto', cursor: 'pointer' })
  const type = document.createElement('div')
  // "#5 Bottleneck ↗": the number is the row of the layer in the table, the arrow says it opens.
  type.textContent = block.id === INPUT_ID ? (detail ? 'Source input' : block.type) : `#${index} ${block.type}${openable ? ' ↗' : ''}`
  Object.assign(type.style, { fontFamily: HAND_FONT, fontSize: block.marker ? '11px' : '14px' })
  el.appendChild(type)
  if (detail) {
    const role = document.createElement('div')
    role.textContent = detail
    Object.assign(role.style, { fontFamily: HAND_FONT, fontSize: '11px' })
    el.appendChild(role)
  }
  if (!block.marker) {
    const shape = document.createElement('div')
    shape.textContent = shapeLabel(block.shape)
    Object.assign(shape.style, { fontFamily: MONO_FONT, fontSize: '11px' })
    el.appendChild(shape)
    // Dense networks: two lines per label, the parameter count lives in the table.
    if (block.operation?.kind === 'window' || (block.params > 0 && !dense)) {
      const params = document.createElement('div')
      params.textContent = block.operation?.kind === 'window' ? block.operation.label : `${fmt(block.params)} params`
      Object.assign(params.style, { fontFamily: MONO_FONT, fontSize: '10px', opacity: '0.7' })
      el.appendChild(params)
    }
  }
  if (block.id !== INPUT_ID) addLayerNumber(el, index)
  return el
}

/** Boxes, labels and ground arrows of the network. */
export function buildNetwork(layout: Layout, theme: 'light' | 'dark', keyBlocks: readonly string[], lossHandlers?: LossHandlers, transformerHandlers?: TransformerHandlers, internals?: ReadonlyMap<string, Internals>) {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const dense = layout.blocks.length > DENSE_BLOCKS
  const feedback = new Map<string, ReturnType<typeof buildTransformer>>()
  const predictions = new Set([...layout.transformers.values()].map(({ feedback }) => feedback.output))
  const items = layout.blocks.flatMap((block, index): StageItem[] => {
    const { x, y, z, w, h, d } = block
    const { color } = block.id === INPUT_ID ? ROLES.tensor : styleOf(block.type, keyBlocks)
    const transformer = layout.transformers.get(block.id)
    if (transformer) {
      const rendered = buildTransformer(group, transformer, index, color, theme, transformerHandlers)
      feedback.set(block.id, rendered)
      return rendered.items
    }
    const detail = block.id === INPUT_ID && layout.sourceInput ? 'source tokens x' : predictions.has(block) ? 'next-token scores ŷₜ' : undefined
    const solid = addSolid(group, [x, y, z], [w, h, d], color, t.stroke, block.id, { opacity: block.spatialMarker ? 0.56 : 1 })
    const inside = internals?.get(block.id)
    return [{
      key: block.id,
      solids: [solid],
      ...(inside && addInsidePreview(group, solid, [x, y, z], [w, h, d], inside)),
      label: makeLabel(block, index, theme, dense, !!inside, detail, transformerHandlers),
      labelPriority: block.id === INPUT_ID ? 2 : 0,
      quiet: dense && block.marker,
      compactQuiet: layout.blocks.length > 30 && index > 1 && block.operation?.kind === 'window'
        && block.operation.role === 'conv',
      min: [x - w / 2, 0, z - d / 2],
      max: [x + w / 2, y + h / 2, z + d / 2],
      labelOffset: block.marker ? 24 : 0,
    }]
  })
  const itemByKey = new Map(items.map((item) => [item.key, item]))
  const loss = layout.loss && buildLoss(group, layout.loss, layout.blocks[0].x, layout.transformers, theme, lossHandlers)
  if (loss) items.push(...loss.items)
  // Unannotated transitions keep the ground arrow.
  const arrows: number[] = []
  for (let i = 1; i < layout.blocks.length; i++) {
    const a = layout.blocks[i - 1]
    const output = layout.blocks[i]
    const b = layout.transformers.get(output.id)?.encoder ?? output
    const highlight = addOperation(group, a, b, theme, dense)
    const item = itemByKey.get(b.id)
    if (highlight && item) {
      const previewHighlight = item.onHighlight
      item.onHighlight = (active) => { previewHighlight?.(active); highlight(active) }
      continue
    }
    arrows.push(...sketchArrow([a.x + a.w / 2 + 0.06, 0.06, a.z], [b.x - b.w / 2 - 0.06, 0.06, b.z], b.id + '>', 0.015))
  }
  if (arrows.length) group.add(new THREE.LineSegments(lineGeometry(arrows), new THREE.LineBasicMaterial({ color: t.stroke })))
  return {
    group, items, showReturn: loss?.showReturn,
    setTransformerTraining: (training: boolean) => {
      for (const rendered of feedback.values()) rendered.setTraining(training)
    },
    emphasizeFeedback: (selected: string | null, hovered: string | null) => {
      for (const [id, rendered] of feedback) rendered.emphasize(id === selected || id === hovered)
    },
  }
}
