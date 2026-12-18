/** Greedy word wrap to a pixel width (at most 3 lines, the last one ellipsised). */
export function wrap(text: string, font: string, width: number): string[] {
  const ctx = document.createElement('canvas').getContext('2d')!
  ctx.font = font
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word
    if (ctx.measureText(next).width <= width || !line) line = next
    else {
      lines.push(line)
      line = word
    }
  }
  if (line) lines.push(line)
  if (lines.length > 3) lines.splice(2, lines.length - 2, `${lines[2]}…`)
  return lines
}

export const measure = (() => {
  let ctx: CanvasRenderingContext2D | null = null
  return (text: string, font: string): number => {
    ctx ??= document.createElement('canvas').getContext('2d')!
    ctx.font = font
    return ctx.measureText(text).width
  }
})()

/** `text` cut to `max` pixels, with an ellipsis only when it genuinely overflows. */
export function fit(text: string, font: string, max: number): string {
  if (measure(text, font) <= max) return text
  let t = text
  while (t.length > 1 && measure(`${t}…`, font) > max) t = t.slice(0, -1)
  return `${t}…`
}
