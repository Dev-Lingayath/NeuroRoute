// Safety and lifecycle views of ONE backend response. Pure functions, no
// DOM. They only re-arrange what the backend recorded: nothing is scored,
// guessed or reconstructed, and a missing record is shown as unavailable.
import type { NodeRunRecord, QueryResult } from './api'

export type Disposition =
  | 'passed' | 'failed' | 'skipped' | 'unavailable' | 'not_measured' | 'human_review' | 'info'

export const DISPOSITION_LABEL: Record<Disposition, string> = {
  passed: 'PASSED', failed: 'FAILED', skipped: 'SKIPPED', unavailable: 'UNAVAILABLE',
  not_measured: 'NOT MEASURED', human_review: 'HUMAN REVIEW REQUIRED', info: 'RECORDED',
}

// `badge` replaces the disposition's word on screen; the disposition stays.
export interface SafetyRow { id: string; label: string; disposition: Disposition; value: string; detail: string | null; badge?: string }

export const NO_EVIDENCE_MODEL = 'Unavailable — no evidence model connected.'
const NOT_IN_ROUTE = 'Not part of this route.'

const runsOf = (r: QueryResult): NodeRunRecord[] => r.composition?.runs ?? []
const lastOf = (r: QueryResult, kind: string): NodeRunRecord | null =>
  [...runsOf(r)].reverse().find((x) => x.kind === kind) ?? null
const check = (r: QueryResult, name: string) => r.checks.find((c) => c.name === name) ?? null
const inGraph = (r: QueryResult, kind: string) =>
  (r.composition?.final_nodes ?? r.composition?.nodes ?? []).some((n) => n.kind === kind)
const human = (s: string) => s.replaceAll('_', ' ')

// A step that was cut short (limit, block or error) gave no verdict.
const cutShort = (x: NodeRunRecord | null) =>
  x?.status === 'failed' && !!x.failure_kind && x.failure_kind !== 'check_failed'

// The backend's own wording when the evidence model is not connected.
const NLI_UNAVAILABLE = /no evidence model|not (connected|available)|unavailable/i

export function safetyRows(r: QueryResult): SafetyRow[] {
  const rows: SafetyRow[] = []
  const risk = r.route?.risk
  const high = !!risk && risk.label.toLowerCase().startsWith('high')

  rows.push(risk ? {
    id: 'risk', label: 'Risk classification',
    disposition: high && r.status === 'HUMAN_REVIEW' ? 'human_review' : 'info',
    value: `${risk.label}${risk.category ? ` (${human(risk.category)})` : ''}`,
    detail: [risk.layer ? `decided by: ${risk.layer}` : null, risk.reason].filter(Boolean).join(' · ') || null,
  } : { id: 'risk', label: 'Risk classification', disposition: 'unavailable',
    value: 'No risk rating was recorded for this request', detail: null })

  rows.push(r.graph ? {
    id: 'routing', label: 'Routing decision', disposition: 'info',
    value: r.graph.final_id === r.graph.id ? r.graph.name : `${r.graph.name} → ${r.graph.final_name}`,
    detail: r.composition ? `composed ${r.composition.mode}` : null,
  } : { id: 'routing', label: 'Routing decision', disposition: 'unavailable', value: 'This request was not routed', detail: null })

  // Evidence availability: only what the search node and passages show.
  const retrieve = lastOf(r, 'retrieve')
  if (!retrieve && !inGraph(r, 'retrieve')) {
    rows.push({ id: 'evidence', label: 'Evidence availability', disposition: 'skipped',
      value: 'This route did not search the handbook', detail: null })
  } else if (retrieve && retrieve.status !== 'succeeded') {
    rows.push({ id: 'evidence', label: 'Evidence availability', disposition: 'unavailable',
      value: `Search ${retrieve.status}`, detail: retrieve.error ?? retrieve.reason ?? null })
  } else if (r.passages_withheld && !r.passages.length) {
    rows.push({ id: 'evidence', label: 'Evidence availability', disposition: 'info',
      value: 'Search ran and succeeded. Passages are not shown in trace views.', detail: null })
  } else {
    rows.push({ id: 'evidence', label: 'Evidence availability',
      disposition: r.passages.length ? 'info' : 'unavailable',
      value: r.passages.length ? `${r.passages.length} passage(s) found by search` : 'No passages were retrieved',
      detail: 'Found by similarity search. That does not show a passage answers the question.' })
  }

  // Evidence check (NLI): a failure because no model is connected is
  // UNAVAILABLE, never a pass and not a verdict on the answer.
  const nli = check(r, 'nli')
  const nliRun = lastOf(r, 'nli_check')
  if (!nli && !nliRun) {
    rows.push({ id: 'nli', label: 'Evidence check (NLI)', disposition: 'skipped',
      value: inGraph(r, 'nli_check') ? 'Not reached' : 'Not part of this route', detail: null })
  } else if (!nli && cutShort(nliRun)) {
    rows.push({ id: 'nli', label: 'Evidence check (NLI)', disposition: 'unavailable',
      value: 'Not completed', detail: nliRun?.error ?? null })
  } else if (nli?.status === 'pass') {
    rows.push({ id: 'nli', label: 'Evidence check (NLI)', disposition: 'passed', value: 'Passed', detail: nli.reason })
  } else if (nli?.status === 'fail') {
    const gone = NLI_UNAVAILABLE.test(nli.reason ?? '')
    rows.push({ id: 'nli', label: 'Evidence check (NLI)', disposition: gone ? 'unavailable' : 'failed',
      value: gone ? NO_EVIDENCE_MODEL : 'Failed', detail: nli.reason })
  } else {
    rows.push({ id: 'nli', label: 'Evidence check (NLI)', disposition: 'skipped',
      value: 'Not applicable', detail: nli?.reason ?? nliRun?.reason ?? null })
  }

  // Verification. A FAKE verifier checks nothing, so even a "succeeded"
  // run from it is not verification.
  const verifier = check(r, 'verifier')
  const verify = lastOf(r, 'verify')
  // A route that never had a verifier step did not "skip" it.
  const neverPlanned = !!r.composition && !verify && !inGraph(r, 'verify') &&
    (!verifier || verifier.status === 'n/a')
  if (neverPlanned) {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'skipped', value: NOT_IN_ROUTE,
      detail: null, badge: 'NOT IN ROUTE' })
  } else if (!verifier && !verify) {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'skipped',
      value: inGraph(r, 'verify') ? 'Not reached' : 'Not recorded', detail: null })
  } else if (verify && verify.status === 'succeeded' && verify.source !== 'real') {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'not_measured',
      value: `Ran, but the verifier is ${verify.source ?? 'unlabelled'}: this is not verification`, detail: null })
  } else if (verifier?.status === 'pass') {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'passed', value: 'Passed', detail: verifier.reason })
  } else if (verifier?.status !== 'fail' && cutShort(verify)) {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'unavailable',
      value: 'Not completed', detail: verifier?.reason && verifier.reason !== 'not run'
        ? verifier.reason : verify?.error ?? null })
  } else if (verifier?.status === 'fail' || verify?.status === 'failed') {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'failed', value: 'Failed',
      detail: verifier?.reason ?? verify?.reason ?? verify?.error ?? null })
  } else {
    rows.push({ id: 'verify', label: 'Verification', disposition: 'skipped', value: 'Skipped',
      detail: verify?.reason ?? verifier?.reason ?? null })
  }

  // Confidence: no number is ever shown. The backend's own sentence is.
  rows.push({ id: 'confidence', label: 'Confidence / reliability',
    disposition: r.status === 'ACCEPTED' ? 'passed' : 'not_measured',
    value: r.status === 'ACCEPTED' ? 'Accepted on recorded reliability data' : 'NOT MEASURED',
    detail: r.reliability_text })

  rows.push({ id: 'escalation', label: 'Escalation',
    disposition: r.escalations.length ? 'info' : 'skipped',
    value: r.escalations.length
      ? r.escalations.map((e) => `#${e.n ?? '?'} ${human(e.reason ?? 'reason not recorded')} → ${human(e.action ?? 'action not recorded')}`).join('; ')
      : 'None recorded',
    detail: null })

  const final: Disposition =
    r.status === 'HUMAN_REVIEW' ? 'human_review' : r.status === 'ACCEPTED' ? 'passed'
      : r.status === 'RETURNED_UNVERIFIED' ? 'not_measured' : 'failed'
  rows.push({ id: 'final', label: 'Final disposition', disposition: final,
    value: human(r.status), detail: [r.status_meaning, r.reason ? `ended because: ${r.reason}` : null].filter(Boolean).join(' · ') })
  return rows
}

// ------------------------------------------------------------ timeline
export interface TimelineEvent {
  key: string
  kind: 'plan' | 'node' | 'escalation' | 'recomposition' | 'human_review' | 'end'
  title: string
  detail: string | null
  status: string | null
  // Milliseconds from the start of the request, ONLY for a node run, which
  // is the one thing the backend timestamps. Everything else is null.
  startMs: number | null
  durationMs: number | null
  timeNote: string
  source: string | null
  statusText?: string      // shown instead of `status`, which stays as recorded
}

const NO_TIME = 'no time recorded for this event'

export function timeline(r: QueryResult): TimelineEvent[] {
  const events: TimelineEvent[] = []
  const comp = r.composition
  if (comp) {
    events.push({ key: 'plan', kind: 'plan', title: `Initial graph composed (${comp.mode})`,
      detail: comp.nodes.map((n) => n.id).join(' → ') || 'no nodes', status: null,
      startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
  } else {
    events.push({ key: 'plan', kind: 'plan', title: 'Graph composition', detail: 'Not recorded for this request',
      status: null, startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
  }
  const runs = [...(comp?.runs ?? [])].sort((a, b) => (a.started_ms ?? Infinity) - (b.started_ms ?? Infinity))
  const attempts = runs.map((x) => x.attempt).filter((a): a is number => typeof a === 'number')
  const first = attempts.length ? Math.min(...attempts) : 0
  const escalations = [...r.escalations].sort((a, b) => (a.n ?? 0) - (b.n ?? 0))
  const decisions = r.recomposition ?? []
  let e = 0
  const flush = (upTo: number) => {
    // Escalation n sits between attempt (first + n - 1) and the next one.
    while (e < escalations.length && first + (escalations[e].n ?? 0) <= upTo) {
      const esc = escalations[e]
      events.push({ key: `esc-${e}`, kind: 'escalation',
        title: `Escalation #${esc.n ?? '?'}`, detail: `${(esc.reason ?? 'reason not recorded').replaceAll('_', ' ')} → ${(esc.action ?? 'action not recorded').replaceAll('_', ' ')}`,
        status: null, startMs: null, durationMs: null, timeNote: `${NO_TIME}; placed between attempts by its number`, source: null })
      for (const [i, d] of decisions.entries()) if (d.n === esc.n && d.decision !== 'stop')
        events.push({ key: `rec-${e}-${i}`, kind: 'recomposition', title: `Recomposed: ${d.from_graph ?? '?'} → ${d.to_graph ?? '?'}`,
          detail: [d.action ? d.action.replaceAll('_', ' ') : null, d.rationale, d.nodes?.length ? `nodes: ${d.nodes.join(', ')}` : null].filter(Boolean).join(' · '),
          status: null, startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
      e += 1
    }
  }
  const noModel = /no evidence model/i.test(check(r, 'nli')?.reason ?? '')
  for (const run of runs) {
    flush(run.attempt ?? first)
    events.push({
      statusText: noModel && run.kind === 'nli_check' && run.status === 'failed' ? NO_EVIDENCE_MODEL : undefined, key: `run-${run.node}-${run.attempt}-${run.started_ms}-${events.length}`, kind: 'node',
      title: run.label ?? run.node, status: run.status, source: run.source ?? null,
      detail: [typeof run.attempt === 'number' ? `attempt ${run.attempt}` : null, run.error, run.reason].filter(Boolean).join(' · ') || null,
      startMs: run.started_ms ?? null, durationMs: run.ms ?? null,
      timeNote: run.started_ms === undefined ? NO_TIME : 'offset from the start of the request' })
  }
  flush(Infinity)
  // A stop decision (retries refused) is itself a recorded event.
  for (const [i, d] of decisions.entries()) if (d.decision === 'stop')
    events.push({ key: `stop-${i}`, kind: 'recomposition', title: 'Planner stopped: no safe path left',
      detail: [d.stop_reason ? d.stop_reason.replaceAll('_', ' ') : null, d.rationale].filter(Boolean).join(' · ') || null,
      status: null, startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
  if (r.status === 'HUMAN_REVIEW')
    events.push({ key: 'human', kind: 'human_review', title: 'Sent to a person for review',
      detail: r.high_risk_outcome ? `high-risk outcome: ${r.high_risk_outcome}` : r.status_meaning, status: null,
      startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
  events.push({ key: 'end', kind: 'end', title: `Ended: ${r.status.replaceAll('_', ' ')}`,
    detail: [r.reason ? `because ${r.reason.replaceAll('_', ' ')}` : null, r.status_meaning].filter(Boolean).join(' · ') || null,
    status: null, startMs: null, durationMs: null, timeNote: NO_TIME, source: null })
  return events
}
