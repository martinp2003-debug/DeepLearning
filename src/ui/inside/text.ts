/**
 * Plain labels use a light TeX-like subscript notation ("h_{t-1}", "W_ih·x_t").
 * Split them into runs so SVG can draw subscripts with <tspan>.
 */
export interface Run {
  text: string
  sub: boolean
}

export function subscriptRuns(label: string): Run[] {
  const runs: Run[] = []
  let buf = ''
  const push = (text: string, sub: boolean) => {
    if (!text) return
    const last = runs[runs.length - 1]
    if (last && last.sub === sub) last.text += text
    else runs.push({ text, sub })
  }
  for (let i = 0; i < label.length; i++) {
    const ch = label[i]
    // Subscript only after a one-letter symbol (h_t, W_ih, I_0); "norm_first" or "in_proj" stay literal.
    if (ch === '_' && i + 1 < label.length && /[A-Za-z]/.test(label[i - 1] ?? '') && !/[A-Za-z]/.test(label[i - 2] ?? '')) {
      push(buf, false)
      buf = ''
      if (label[i + 1] === '{') {
        const end = label.indexOf('}', i + 2)
        const stop = end === -1 ? label.length : end
        push(label.slice(i + 2, stop), true)
        i = stop
      } else {
        // Bare subscript: letters/digits up to the next separator.
        let k = i + 1
        while (k < label.length && /[A-Za-z0-9]/.test(label[k])) k++
        push(label.slice(i + 1, k), true)
        i = k - 1
      }
    } else {
      buf += ch
    }
  }
  push(buf, false)
  return runs
}

/** Visible length (braces and underscores removed), for width estimates. */
export const visibleLength = (label: string) => subscriptRuns(label).reduce((a, r) => a + r.text.length * (r.sub ? 0.75 : 1), 0)
