import { useMemo } from 'react'
import type { BasicVisual, Region } from '@/presets/examples'
import { MARKS } from '@/ui/palette'
import { maskImage, maskOutline } from '../gridRaster'
import { Picture, RasterCanvas } from './Picture'

type OverlayVisual = Extract<BasicVisual, { kind: 'overlay' }>

function RegionLayer({ region, width, height }: { region: Region; width: number; height: number }) {
  const { mask, style = 'fill', tone = 'violet' } = region
  const color = MARKS[tone]
  const img = useMemo(() => (style === 'contour' ? null : maskImage(mask, color, style === 'ink')), [mask, color, style])
  const outline = useMemo(() => (style === 'ink' ? '' : maskOutline(mask)), [mask, style])
  return (
    <div className="absolute inset-0">
      {img && <RasterCanvas img={img} width={width} height={height} />}
      {outline && (
        <svg className="absolute inset-0" width={width} height={height} viewBox={`0 0 ${mask.w} ${mask.h}`} preserveAspectRatio="none">
          <path d={outline} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
        </svg>
      )}
    </div>
  )
}

/** Colour swatches for the regions that have a name. */
export function RegionKey({ regions }: { regions?: Region[] }) {
  const named = regions?.filter((r) => r.label) ?? []
  if (!named.length) return null
  return (
    <ul className="flex flex-wrap justify-center gap-x-3 text-[11.5px]">
      {named.map((r) => (
        <li key={r.label} className="flex items-center gap-1">
          <span className="size-2.5 rounded-[2px_3px_2px_4px]" style={{ background: MARKS[r.tone ?? 'violet'] }} />
          {r.label}
        </li>
      ))}
    </ul>
  )
}

/** A picture under its regions, lattice and boxes. `bare`: no text, for a thumbnail. */
export function Overlay({ visual, size, bare = false }: { visual: OverlayVisual; size: number; bare?: boolean }) {
  const { base, scale = 'gray', regions, lattice, boxes } = visual
  return (
    <Picture channels={base} size={size} scale={scale}>
      {(W, H) => (
        <>
          {regions?.map((r, i) => <RegionLayer key={i} region={r} width={W} height={H} />)}
          <svg className="absolute inset-0" width={W} height={H}>
            {lattice && (
              <g>
                {lattice.heat && [...lattice.heat.data].map((v, i) => v > 0.02 && (
                  <rect key={i} x={((i % lattice.cols) * W) / lattice.cols} y={(Math.floor(i / lattice.cols) * H) / lattice.rows} width={W / lattice.cols} height={H / lattice.rows} fill={MARKS.violet} opacity={0.72 * v} />
                ))}
                {Array.from({ length: lattice.cols - 1 }, (_, i) => <path key={`c${i}`} d={`M${((i + 1) * W) / lattice.cols} 0V${H}`} stroke="#fff" strokeOpacity="0.75" strokeWidth={bare ? 0.5 : 1} />)}
                {Array.from({ length: lattice.rows - 1 }, (_, i) => <path key={`r${i}`} d={`M0 ${((i + 1) * H) / lattice.rows}H${W}`} stroke="#fff" strokeOpacity="0.75" strokeWidth={bare ? 0.5 : 1} />)}
                {lattice.active?.map(([x, y]) => (
                  <rect key={`${x},${y}`} x={(x * W) / lattice.cols + 1} y={(y * H) / lattice.rows + 1} width={W / lattice.cols - 2} height={H / lattice.rows - 2} rx="1.5" fill="none" stroke={MARKS.orange} strokeWidth={bare ? 1.5 : 2.5} />
                ))}
              </g>
            )}
            {boxes?.map((b, i) => (
              <rect key={i} x={b.x * W} y={b.y * H} width={b.w * W} height={b.h * H} rx="2" fill="none" stroke={MARKS[b.tone ?? 'violet']} strokeWidth={bare ? 1.5 : 2.5} strokeDasharray={b.dashed ? '5 3' : undefined} />
            ))}
          </svg>
          {!bare && boxes?.map((b, i) => (b.label || b.score !== undefined) && (
            // Above the box, or inside it when the box touches the top of the picture. Never past the right edge.
            <span
              key={i}
              className="absolute whitespace-nowrap rounded-[3px_4px_3px_0] px-1 font-hand text-[12px] leading-4 text-white"
              style={{ background: MARKS[b.tone ?? 'violet'], top: b.y * H >= 17 ? b.y * H - 17 : b.y * H, ...(b.x > 0.55 ? { right: Math.max(0, (1 - b.x - b.w) * W - 1) } : { left: Math.max(0, b.x * W - 1) }) }}
            >
              {[b.label, b.score !== undefined && `${Math.round(b.score * 100)}%`].filter(Boolean).join(' ')}
            </span>
          ))}
        </>
      )}
    </Picture>
  )
}
