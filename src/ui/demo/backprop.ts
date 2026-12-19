/** Timing of the backprop wave and of the bump of each block it reaches. Pure. */

/** Peak growth of a block. Weights change (ΔW) only where there are some: the others just let the gradient through. */
export const SWELL = { trainable: 0.16, passive: 0.045 }

const RISE_MS = 130
const DECAY_MS = 210
const PERIOD_MS = 480
/** After this, a bump is over. */
export const BUMP_MS = 1300

/** 0 → 1 fast, then a damped spring back to 0: it dips slightly under its rest size before settling. */
export function spring(ms: number): number {
  if (ms <= 0 || ms >= BUMP_MS) return 0
  if (ms < RISE_MS) return Math.sin((Math.PI / 2) * (ms / RISE_MS))
  const t = ms - RISE_MS
  return Math.exp(-t / DECAY_MS) * Math.cos((2 * Math.PI * t) / PERIOD_MS)
}

/** Pink flash: same attack, fades without bouncing. */
export function flash(ms: number): number {
  if (ms <= 0 || ms >= BUMP_MS) return 0
  return ms < RISE_MS ? ms / RISE_MS : Math.exp(-(ms - RISE_MS) / 330) * (1 - (ms - RISE_MS) / (BUMP_MS - RISE_MS))
}

/** Time for the wave to cross the network: slow enough to see each block react, never boring. */
export const sweepMs = (blocks: number): number => Math.max(2200, Math.min(6000, blocks * 320))

/** When a wave going from `from` to `to` (right to left) reaches `x`, at constant speed. */
export function arrivalMs(x: number, from: number, to: number, duration: number): number {
  return from === to ? 0 : Math.max(0, Math.min(1, (from - x) / (from - to))) * duration
}
