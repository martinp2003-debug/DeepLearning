const nf = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 })
/** Memory number with 2 decimals. */
export const num = (x: number): string => nf.format(x)
/** Integer with thin-space-free grouping, e.g. 1 676 602 (always regular spaces, test friendly). */
export { fmt } from '@/engine'
