export const num = (v: unknown, digits = 3): string => {
  if (v === null || v === undefined) return 'n/a'
  if (typeof v !== 'number') return String(v)
  if (Math.abs(v) >= 1000) return v.toLocaleString('en', { maximumFractionDigits: 0 })
  if (Number.isInteger(v)) return String(v)
  return Math.abs(v) < 0.001 ? v.toPrecision(2) : String(Number(v.toFixed(digits)))
}
export const pct = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? 'n/a' : `${(100 * v).toFixed(digits)}%`)
export const compact = (v: number) => (Math.abs(v) >= 10000 ? v.toLocaleString('en', { notation: 'compact', maximumFractionDigits: 1 }) : num(v, 2))
export const plural = (n: number, word: string) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`
export const megabytes = (bytes: number) => (bytes / 1e6).toFixed(0)
