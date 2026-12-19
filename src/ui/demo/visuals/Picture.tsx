import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import type { Grid } from '@/presets/examples'
import { gridImage, type Scale } from '../gridRaster'
import { useDemoTheme } from '../themeContext'

function paint(cv: HTMLCanvasElement | null, img: ImageData): void {
  const ctx = cv?.getContext('2d')
  if (!cv || !ctx) return
  cv.width = img.width
  cv.height = img.height
  ctx.putImageData(img, 0, 0)
}

/** An ImageData at native resolution, scaled by CSS: big pixels stay sharp, shrunk pictures stay smooth. */
export function RasterCanvas({ img, width, height, className = '' }: { img: ImageData; width: number; height: number; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => paint(ref.current, img), [img])
  return <canvas ref={ref} className={`block ${className}`} style={{ width, height, imageRendering: img.width <= width ? 'pixelated' : 'auto' }} />
}

/** Size in px of a w×h grid whose longest side is `size`. */
function frameOf(g: Grid, size: number): { width: number; height: number } {
  const k = size / Math.max(g.w, g.h)
  return { width: Math.round(g.w * k), height: Math.round(g.h * k) }
}

/** A grid or an RGB picture, `size` px on its longest side. Children are drawn over it. */
export function Picture({ channels, size, scale = 'heat', children }: { channels: Grid[]; size: number; scale?: Scale; children?: (width: number, height: number) => ReactNode }) {
  const theme = useDemoTheme()
  const img = useMemo(() => gridImage(channels, scale, theme), [channels, scale, theme])
  const { width, height } = frameOf(channels[0], size)
  return (
    <div className="relative shrink-0 overflow-hidden rounded-[3px_4px_3px_5px] outline outline-[1.5px] outline-border" style={{ width, height }}>
      <RasterCanvas img={img} width={width} height={height} />
      {children?.(width, height)}
    </div>
  )
}

/** One feature map. Keeps the channel array stable: a new one would repaint the canvas on every render. */
export function MapPicture({ map, size, scale }: { map: Grid; size: number; scale?: Scale }) {
  const channels = useMemo(() => [map], [map])
  return <Picture channels={channels} size={size} scale={scale} />
}

/** A vector as a bar code filling the width of its parent. */
export function VectorStrip({ values, height }: { values: Float32Array; height: number }) {
  const theme = useDemoTheme()
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => paint(ref.current, gridImage([{ w: values.length, h: 1, data: values }], 'linear', theme)), [values, theme])
  return <canvas ref={ref} className="block w-full rounded-[3px] outline outline-[1.5px] outline-border" style={{ height, imageRendering: 'pixelated' }} />
}
