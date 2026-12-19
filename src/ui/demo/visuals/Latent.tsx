import type { LatentVisual, Point2 } from '@/presets/examples'
import { MARKS } from '@/ui/palette'

/** Maps the plane to the drawing, same scale on both axes, with a margin around everything drawn. */
function framing(points: Point2[], width: number, height: number, pad: number) {
  const xs = points.map((p) => p[0])
  const ys = points.map((p) => p[1])
  const spanX = Math.max(1e-6, Math.max(...xs) - Math.min(...xs))
  const spanY = Math.max(1e-6, Math.max(...ys) - Math.min(...ys))
  const k = Math.min((width - 2 * pad) / spanX, (height - 2 * pad) / spanY)
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2
  const cy = (Math.max(...ys) + Math.min(...ys)) / 2
  return { k, x: (v: number) => width / 2 + (v - cx) * k, y: (v: number) => height / 2 - (v - cy) * k }
}

const reach = (mu: Point2, sigma: Point2, n: number): Point2[] => [[mu[0] - n * sigma[0], mu[1] - n * sigma[1]], [mu[0] + n * sigma[0], mu[1] + n * sigma[1]]]

/** One colour per code in use, so a vector and its code read as a pair. */
const CODE_COLORS = [MARKS.violet, MARKS.orange, MARKS.blue, MARKS.green, MARKS.pink]

export function Latent({ visual, width, height, bare = false }: { visual: LatentVisual; width: number; height: number; bare?: boolean }) {
  const text = 'font-hand text-[13px] fill-foreground'
  if (visual.space === 'codebook') {
    const { codes, vectors } = visual
    const { x, y } = framing([...codes, ...vectors.map((v) => v.at)], width, height, bare ? 4 : 16)
    const used = [...new Set(vectors.map((v) => v.code))]
    const colorOf = (code: number) => CODE_COLORS[used.indexOf(code) % CODE_COLORS.length]
    return (
      <svg width={width} height={height} className="max-w-full" role="img" aria-label="Encoder vectors snapping to the nearest codebook entries">
        {vectors.map((v, i) => {
          const [a, b, c, d] = [x(v.at[0]), y(v.at[1]), x(codes[v.code][0]), y(codes[v.code][1])]
          const len = Math.hypot(c - a, d - b) || 1
          const stop = Math.max(0, len - 8) / len // the arrow stops at the edge of the code
          return (
            <g key={i}>
              <path d={`M${a} ${b}L${a + (c - a) * stop} ${b + (d - b) * stop}`} stroke={colorOf(v.code)} strokeWidth="1.5" strokeDasharray="4 2.5" />
              <circle cx={a} cy={b} r={bare ? 2 : 3.5} fill={colorOf(v.code)} />
            </g>
          )
        })}
        {codes.map((c, i) => {
          const on = used.includes(i)
          const r = bare ? 3 : on ? 6 : 4
          return (
            <g key={i}>
              <rect x={x(c[0]) - r} y={y(c[1]) - r} width={2 * r} height={2 * r} rx="1.5" fill={on ? colorOf(i) : 'var(--card)'} stroke={on ? 'var(--foreground)' : 'var(--muted-foreground)'} strokeWidth="1.5" />
              {on && !bare && <text x={x(c[0]) + 9} y={y(c[1]) - 6} className={text}>#{i}</text>}
            </g>
          )
        })}
      </svg>
    )
  }
  const { mu, sigma, z, samples = [], others = [], label } = visual
  const { k, x, y } = framing([...reach([0, 0], [1, 1], 2), ...reach(mu, sigma, 2), z, ...samples, ...others.flatMap((o) => reach(o.mu, o.sigma, 2))], width, height, bare ? 3 : 16)
  const cloud = (m: Point2, s: Point2, color: string, strong: boolean) =>
    [2, 1].map((n) => <ellipse key={n} cx={x(m[0])} cy={y(m[1])} rx={n * s[0] * k} ry={n * s[1] * k} fill={color} fillOpacity={strong ? (n === 2 ? 0.14 : 0.26) : 0.08} stroke={color} strokeWidth={strong ? 1.5 : 1} strokeOpacity={strong ? 1 : 0.5} />)
  // z is written on the side away from μ, so the two names never touch.
  const side = z[0] >= mu[0] ? 1 : -1
  return (
    <svg width={width} height={height} className="max-w-full" role="img" aria-label="Gaussian cloud of the input in the latent space, with one sampled point z">
      <path d={`M0 ${y(0)}H${width}M${x(0)} 0V${height}`} stroke="var(--border)" strokeWidth="1" />
      {[1, 2].map((n) => <circle key={n} cx={x(0)} cy={y(0)} r={n * k} fill="none" stroke="var(--muted-foreground)" strokeWidth="1" strokeDasharray="3 4" />)}
      {!bare && <text x={x(-1.42) - 4} y={y(1.42) - 2} textAnchor="end" className="fill-muted-foreground font-mono text-[10px]">N(0, I)</text>}
      {others.map((o) => (
        <g key={o.label}>
          {cloud(o.mu, o.sigma, MARKS.grey, false)}
          {!bare && <text x={x(o.mu[0])} y={y(o.mu[1]) + 4} textAnchor="middle" className="fill-muted-foreground font-hand text-[13px]">{o.label}</text>}
        </g>
      ))}
      {cloud(mu, sigma, MARKS.violet, true)}
      {!bare && samples.map((s, i) => <circle key={i} cx={x(s[0])} cy={y(s[1])} r="1.6" fill={MARKS.violet} />)}
      {!bare && label && <text x={x(mu[0])} y={Math.max(12, y(mu[1] + 2 * sigma[1]) - 4)} textAnchor="middle" className={text}>{label}</text>}
      <path d={`M${x(mu[0])} ${y(mu[1])}L${x(z[0])} ${y(z[1])}`} stroke={MARKS.orange} strokeWidth="2" strokeDasharray="4 2.5" />
      <path d={`M${x(mu[0]) - 4} ${y(mu[1])}h8m-4 -4v8`} stroke="var(--foreground)" strokeWidth="2" />
      <circle cx={x(z[0])} cy={y(z[1])} r={bare ? 3.5 : 5.5} fill={MARKS.orange} stroke="var(--card)" strokeWidth="1.5" />
      {!bare && <text x={x(mu[0]) - side * 7} y={y(mu[1]) + 4} textAnchor={side > 0 ? 'end' : 'start'} className={text}>μ</text>}
      {!bare && <text x={x(z[0]) + side * 9} y={y(z[1]) + 4} textAnchor={side > 0 ? 'start' : 'end'} className={text}>z</text>}
    </svg>
  )
}
