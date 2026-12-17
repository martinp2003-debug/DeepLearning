import type { DType } from './types'

export const DTYPES: DType[] = ['fp64', 'fp32', 'fp16', 'bf16', 'int8']

export const BYTES_PER_ELEMENT: Record<DType, number> = {
  fp64: 8,
  fp32: 4,
  fp16: 2,
  bf16: 2,
  int8: 1,
}

export const DTYPE_LABEL: Record<DType, string> = {
  fp64: 'FP64',
  fp32: 'FP32',
  fp16: 'FP16',
  bf16: 'BF16',
  int8: 'INT8',
}

/** Decimal megabyte (SI): 1 MB = 10^6 bytes. */
export const MB = 1_000_000
/** Binary mebibyte (IEC): 1 MiB = 2^20 bytes. */
export const MiB = 1_048_576

export function bytesFor(elements: number, dtype: DType): number {
  return elements * BYTES_PER_ELEMENT[dtype]
}

export function toMB(bytes: number): number {
  return bytes / MB
}

export function toMiB(bytes: number): number {
  return bytes / MiB
}

export function mbToMiB(mb: number): number {
  return (mb * MB) / MiB
}

export function mibToMB(mib: number): number {
  return (mib * MiB) / MB
}

export type ByteUnit = 'B' | 'KB' | 'MB' | 'GB' | 'KiB' | 'MiB' | 'GiB'

/** Human readable size, SI (default) or IEC. */
export function formatBytes(bytes: number, system: 'si' | 'iec' = 'si', digits = 3): string {
  const base = system === 'si' ? 1000 : 1024
  const units = system === 'si' ? ['B', 'KB', 'MB', 'GB', 'TB'] : ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let v = bytes
  let i = 0
  while (Math.abs(v) >= base && i < units.length - 1) {
    v /= base
    i++
  }
  return `${i === 0 ? v : v.toFixed(digits)} ${units[i]}`
}
