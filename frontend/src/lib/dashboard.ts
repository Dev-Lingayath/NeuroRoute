// Pure helpers for the Traces, Components, Evaluation and Configuration
// views. No DOM and no runtime imports, so the Python tests can run them.
// Nothing here measures or decides anything: it formats what the backend
// recorded and says "not recorded" when the backend did not.
import type { QueryResult, TraceDetail, TraceItem } from './api'

export const NOT_RECORDED = 'not recorded'
export const NOT_MEASURED = 'NOT MEASURED'

// A trace detail as the QueryResult the R1 execution view already draws.
// There is no answer, statement or passage text: the backend does not send it.
export function traceAsResult(detail: TraceDetail): QueryResult {
  return {
    request_id: detail.request_id, mode: detail.mode === 'live' ? 'live' : 'offline',
    status: detail.status, status_meaning: detail.status_meaning ?? '', reason: detail.reason ?? null,
    stopped_early: detail.stopped_early === true, problem: null,
    high_risk_outcome: detail.high_risk_outcome ?? null, warnings: [],
    graph: detail.graph_info ?? null, route: detail.route ?? null, answer: null, statement: null,
    checks: detail.checks ?? [], escalations: detail.escalation_list ?? [], steps: [], usage: null,
    passages: [], reliability_text: null, trace_saved: true, composition: detail.composition ?? null,
    recomposition: (detail.recomposition ?? []) as QueryResult['recomposition'],
    passages_withheld: true,
  }
}

// Where a listed trace came from, in words that cannot be mistaken for a
// measurement of a real model.
export function traceOrigin(item: Pick<TraceItem, 'source' | 'mode'>): { text: string; real: boolean } {
  if (item.source === 'stored')
    return { text: 'Stored in the trace database (the mode it ran in was not recorded)', real: false }
  if (item.mode === 'live') return { text: 'This API session, live', real: true }
  return { text: 'This API session, offline demonstration (scripted)', real: false }
}

export function fmtWhen(iso: string | null | undefined): string {
  if (!iso) return 'time not recorded'
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? String(iso) : d.toLocaleString(undefined, {
    day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

export const fmtInt = (value: unknown): string =>
  typeof value === 'number' && Number.isFinite(value) ? String(value) : NOT_RECORDED

export function fmtWall(ms: unknown): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return NOT_RECORDED
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`
}

// '50% (15 of 30), 95% interval 33% to 67%' from a metrics entry.
export function fmtRate(rate: unknown): string {
  const r = (rate && typeof rate === 'object' ? rate : {}) as Record<string, unknown>
  const ci = r.wilson_95
  if (typeof r.value !== 'number' || typeof r.k !== 'number' || typeof r.n !== 'number'
    || !Array.isArray(ci) || typeof ci[0] !== 'number' || typeof ci[1] !== 'number') return NOT_RECORDED
  const pct = (x: number) => `${Math.round(x * 100)}%`
  return `${pct(r.value)} (${r.k} of ${r.n}), 95% interval ${pct(ci[0])} to ${pct(ci[1])}`
}

// ------------------------------------------------------------ components
export type ComponentSource =
  'real' | 'scripted' | 'fake' | 'off' | 'unavailable' | 'untested' | 'not_built' | 'unknown'

export function componentSource(source: unknown): ComponentSource {
  return source === 'real' || source === 'scripted' || source === 'fake' || source === 'off'
    || source === 'unavailable' || source === 'untested' || source === 'not_built' ? source : 'unknown'
}

export const COMPONENT_LABEL: Record<ComponentSource, string> = {
  real: 'Real', scripted: 'Simulated', fake: 'Simulator', off: 'Off',
  unavailable: 'Unavailable', untested: 'Untested', not_built: 'Not built', unknown: 'Status unavailable',
}
export const COMPONENT_NOTE: Record<ComponentSource, string> = {
  real: 'Code or files that really run in this server.',
  scripted: 'Text from a script. Nothing is generated.',
  fake: 'A stand-in. It checks nothing.',
  off: 'Switched off in this server.',
  unavailable: 'Cannot run here.',
  untested: 'Present or switched on, never validated.',
  not_built: 'Does not exist yet.',
  unknown: 'The backend did not say.',
}

// 'Active' is the backend's own flag. Anything but a literal true is not
// active, so a missing field never reads as working.
export const isActive = (row: { active?: unknown }): boolean => row.active === true

// ---------------------------------------------------------- configuration
export function configText(value: unknown): string {
  if (value === null || value === undefined) return NOT_RECORDED
  if (Array.isArray(value)) return value.length ? value.map(String).join(', ') : 'none'
  if (typeof value === 'boolean') return value ? 'on' : 'off'
  return String(value)
}

// Defence in depth: the backend already redacts. A value that still looks
// like a credential is masked before it reaches the screen.
const SECRET = /AIza[0-9A-Za-z_-]{16,}|sk-[A-Za-z0-9_-]{16,}|bearer\s+[A-Za-z0-9._-]{16,}/i
export const screenSafe = (text: string): string => (SECRET.test(text) ? '[redacted]' : text)

// ------------------------------------------------------------ evaluation
// Anything the backend marks NOT MEASURED stays that way. A missing value
// is never turned into a number.
export const measured = (text: unknown): boolean =>
  typeof text === 'string' && text !== '' && text !== NOT_MEASURED && !text.includes(NOT_MEASURED)

export function tableColumns(rows: Record<string, unknown>[]): string[] {
  const seen: string[] = []
  for (const row of rows) for (const key of Object.keys(row)) if (!seen.includes(key)) seen.push(key)
  return seen
}
