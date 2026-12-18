import { fmt, toMB, toMiB } from '@/engine'

/** Integer count formatted with regular space thousands separators (e.g. "1 676 602"). */
export function fmtCount(value: number): string {
  return fmt(value).replaceAll('\u202f', ' ')
}

/**
 * Decimal megabytes (1 MB = 10^6 bytes), rounded for display: 2 decimals, or 3 below 1 MB.
 * Use `formatMBExact` for the tooltip so no precision is lost.
 */
export function formatMB(bytes: number): string {
  if (!Number.isFinite(bytes)) return String(bytes)
  if (bytes === 0) return '0 MB'
  const mb = toMB(bytes)
  const abs = Math.abs(mb)
  if (abs < 0.0005) return '< 0.001 MB'
  const str = mb.toFixed(abs < 1 ? 3 : 2).replace(/\.?0+$/, '')
  return `${str} MB`
}

/** Exact decimal MB (up to 6 decimals) plus the raw byte count, for `title` tooltips. */
export function formatMBExact(bytes: number): string {
  if (!Number.isFinite(bytes)) return String(bytes)
  const str = toMB(bytes).toFixed(6).replace(/\.?0+$/, '')
  return `${str || '0'} MB (${fmtCount(bytes)} bytes)`
}

/**
 * Binary mebibytes (1 MiB = 2^20 bytes), up to 3 decimals with trailing zeros stripped.
 */
export function formatMiB(bytes: number): string {
  if (!Number.isFinite(bytes)) return String(bytes)
  if (bytes === 0) return '0 MiB'
  const mib = toMiB(bytes)
  if (mib > 0 && mib < 0.0005) return '< 0.001 MiB'
  const str = mib.toFixed(3).replace(/\.?0+$/, '')
  return `${str} MiB`
}

export interface NonTrainableSplit {
  /** Running statistics etc. (`kind === 'buffer'`). */
  buffers: number
  /** Frozen weights/biases (`!trainable && kind !== 'buffer'`), e.g. ControlNet's locked U-Net. */
  frozen: number
}

/** Split non-trainable parameter groups into buffers vs frozen weights. */
export function splitNonTrainable(groups: { kind: string; trainable: boolean; count: number }[]): NonTrainableSplit {
  let buffers = 0
  let frozen = 0
  for (const g of groups) {
    if (g.trainable) continue
    if (g.kind === 'buffer') buffers += g.count
    else frozen += g.count
  }
  return { buffers, frozen }
}
