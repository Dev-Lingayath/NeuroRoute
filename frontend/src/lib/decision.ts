// The Decision Summary for ONE backend response: what came in, why that path,
// what actually ran, and what could not be verified. Pure functions with no
// runtime imports, so the Python tests can run them under Node.
//
// Every sentence here is built from a field the backend recorded. The safety
// rows are passed in (lib/lifecycle.ts) so verification is judged in exactly
// one place. Nothing is scored, estimated or filled in.
import type { NodeRunRecord, QueryResult } from './api'
import type { SafetyRow } from './lifecycle'

export type Origin = 'real' | 'scripted' | 'fake' | 'unknown'

export interface Executed {
  id: string
  label: string
  origin: Origin
  outcome: string        // ran | passed | failed | stopped | skipped | not reached
  times: number          // how often it actually ran
  history: string[]      // every attempt in order, when an earlier one failed
}

export interface Decision {
  input: { text: string; chars: number; modality: string }
  pathway: { name: string; finalName: string | null; override: string | null; reasons: string[] }
  executed: Executed[]
  notExecuted: string[]
  simulated: string[]    // labels of components that were scripted or fake
  genuine: string[]      // labels of components the backend marked real
  retrieval: { used: boolean; text: string; note: string | null; sources: string[] }
  verification: { verified: boolean; headline: string; rows: { label: string; value: string }[] }
  escalation: { count: number; items: string[] }
  limitations: string[]
}

const human = (s: string) => s.replaceAll('_', ' ')
const originOf = (s: unknown): Origin => (s === 'real' || s === 'scripted' || s === 'fake' ? s : 'unknown')
const CHECKS = new Set(['format_check', 'calc_check', 'nli_check', 'verify'])
const ran = (x: NodeRunRecord) => x.status === 'succeeded' || x.status === 'failed'

function outcomeOf(x: NodeRunRecord): string {
  if (x.status === 'succeeded') {
    if (!CHECKS.has(x.kind)) return 'ran'
    // A fake verifier "succeeding" verifies nothing.
    return x.kind === 'verify' && x.source !== 'real' ? 'ran' : 'passed'
  }
  if (x.status === 'failed') return x.failure_kind && x.failure_kind !== 'check_failed' ? 'stopped' : 'failed'
  return x.status.replaceAll('_', ' ')
}

export function decisionSummary(r: QueryResult, question: string, rows: SafetyRow[]): Decision {
  const route = r.route
  const risk = route?.risk
  const high = !!risk && risk.label.toLowerCase().startsWith('high')
  const row = (id: string) => rows.find((x) => x.id === id) ?? null

  // ---- pathway
  const reasons: string[] = []
  const override = high && r.graph?.id === 'safe'
    ? `Safety gate override: rated high risk, so the request took ${r.graph.name} whatever its reasoning and document labels were.`
    : null
  if (route) {
    const cx = route.complexity
    if (cx?.calculation_tool) reasons.push('The whole request is plain arithmetic.')
    const need = (name: string, label: string | undefined, cues: string[] | undefined) => {
      if (!label) return
      reasons.push(`${name}: ${label}${cues?.length ? ` (matched: ${cues.join(', ')})` : ''}`)
    }
    need('Reasoning', route.reasoning?.label, cx?.reasoning?.cues)
    need('Needs documents', route.retrieval?.label, cx?.retrieval?.cues)
    if (risk) {
      reasons.push(`Risk: ${risk.label}${risk.category ? `, ${human(risk.category)}` : ''}${risk.reason ? ` (${risk.reason})` : ''}`)
    }
  }

  // ---- what ran, from node records only
  const runs = [...(r.composition?.runs ?? [])].sort((a, b) => (a.started_ms ?? 0) - (b.started_ms ?? 0))
  const byNode = new Map<string, NodeRunRecord[]>()
  for (const x of runs) byNode.set(x.node, [...(byNode.get(x.node) ?? []), x])
  const executed: Executed[] = []
  const unavailable: string[] = []
  const noEvidenceModel = row('nli')?.disposition === 'unavailable'
  for (const [id, all] of byNode) {
    const real = all.filter(ran)
    if (!real.length) continue
    // An evidence check with no model connected is recorded as an error. No
    // model ran, so it is not listed as executed.
    if (noEvidenceModel && real.every((x) => x.kind === 'nli_check' && x.source !== 'real' && x.failure_kind === 'error')) {
      unavailable.push(`${real[0].label || 'Evidence check'} (unavailable — no evidence model connected)`)
      continue
    }
    const last = real[real.length - 1]
    const outcomes = real.map(outcomeOf)
    const retried = outcomes.slice(0, -1).some((o) => o === 'failed' || o === 'stopped')
    executed.push({ id, label: last.label || human(last.kind), origin: originOf(last.source),
      outcome: retried ? `${outcomeOf(last)} after retry` : outcomeOf(last), times: real.length,
      history: retried ? outcomes.map((o, i) => `${i === 0 ? 'First attempt' : 'Retry'}: ${o}`) : [] })
  }
  const done = new Set(executed.map((x) => x.id))
  const planned = r.composition?.final_nodes ?? r.composition?.nodes ?? []
  const skipped = planned.filter((n) => !done.has(n.id) && !(noEvidenceModel && n.kind === 'nli_check'))
  const notExecuted = [...unavailable, ...skipped.map((n) => n.label || human(n.kind))]
  const simulated = executed.filter((x) => x.origin === 'scripted' || x.origin === 'fake').map((x) => x.label)
  const genuine = executed.filter((x) => x.origin === 'real').map((x) => x.label)

  // ---- retrieval
  const searched = executed.some((x) => runs.some((y) => y.node === x.id && y.kind === 'retrieve'))
  const evidence = row('evidence')
  // The safety path always searches, whatever the ordinary label says.
  const anyway = !!override && searched && route?.retrieval?.label === 'no'
  if (anyway) {
    const at = reasons.findIndex((x) => x.startsWith('Needs documents:'))
    if (at >= 0) reasons[at] += ' (ordinary label; the safety path searches regardless)'
  }
  const retrieval = {
    used: searched,
    text: evidence?.value ?? 'Not recorded',
    note: anyway
      ? 'The safety path runs its configured handbook search independently of the “Needs documents” label. These passages are not shown to support the request.'
      : null,
    sources: (r.passages ?? []).map((p) =>
      `${p.title || p.id} · similarity ${typeof p.score === 'number' ? p.score.toFixed(3) : 'not recorded'}`),
  }

  // ---- verification: only the backend's ACCEPTED counts
  const verified = r.status === 'ACCEPTED' && !r.stopped_early
  const vrows: { label: string; value: string }[] = []
  const kindOf: Record<string, string> = { format: 'format_check', calculator: 'calc_check' }
  const retriedChecks = executed.filter((x) => x.history.length > 0 && CHECKS.has(byNode.get(x.id)?.[0]?.kind ?? ''))
  for (const c of r.checks ?? []) {
    if (c.name === 'nli' || c.name === 'verifier') continue
    const value = c.status === 'pass' ? 'passed' : c.status === 'fail' ? 'failed' : human(c.status)
    const retried = retriedChecks.some((x) => byNode.get(x.id)?.[0]?.kind === kindOf[c.name])
    vrows.push({ label: `${human(c.name)} check`,
      value: retried ? `${value} after retry (first attempt failed)` : value })
  }
  for (const id of ['nli', 'verify']) {
    const x = row(id)
    if (x) vrows.push({ label: x.label, value: x.value })
  }
  if (r.independent_review) vrows.push({ label: 'Independent review', value: r.independent_review })

  // ---- what could not be established
  const limitations: string[] = []
  if (!verified) limitations.push('The answer was not independently verified.')
  if (r.answer?.source === 'scripted') limitations.push('The answer text was written in advance for this demonstration; no model produced it.')
  const failed = (r.answer?.failed_checks ?? []).filter((c) => !(c === 'nli' && noEvidenceModel))
  if (failed.length) limitations.push(`Checks not passed by this answer: ${failed.join(', ')}.`)
  if (noEvidenceModel) limitations.push(`Evidence check: ${row('nli')?.value}`)
  const evidenceNote = (r.checks ?? []).find((c) => c.name === 'nli' && c.status === 'fail')?.reason
  if (evidenceNote && !noEvidenceModel) limitations.push(`Evidence check: ${evidenceNote}.`)
  if (r.stopped_early) limitations.push('The request stopped early, so any answer is from before that point.')
  if (r.problem) limitations.push(r.problem)
  if (searched && r.passages?.length) limitations.push('Passages were found by text similarity. That does not show they support the answer.')
  if (executed.some((x) => runs.some((y) => y.node === x.id && y.kind === 'calc_check')))
    limitations.push('The calculator check tests the arithmetic, not whether the right sum was chosen.')
  if (route?.complexity?.uncertain?.length)
    limitations.push(`The wording did not settle: ${route.complexity.uncertain.join(', ')}.`)
  if (r.reliability_text) limitations.push(r.reliability_text)
  if (route) limitations.push('Routing and risk ratings come from rules that are not validated and can miss cases.')

  return {
    input: { text: question, chars: question.length, modality: route?.modality ?? 'not recorded' },
    pathway: {
      name: r.graph?.name ?? 'Not routed',
      finalName: r.graph && r.graph.final_id !== r.graph.id ? r.graph.final_name : null,
      override, reasons,
    },
    executed, notExecuted, simulated, genuine, retrieval,
    verification: { verified, headline: verified ? 'Accepted by the backend' : 'Independent verification not performed', rows: vrows },
    escalation: {
      count: r.escalations.length,
      items: [
        ...r.escalations.map((e) => `${human(e.reason ?? 'reason not recorded')}, so: ${human(e.action ?? 'action not recorded')}`),
        ...retriedChecks.map((x) => `${x.label}: ${x.history.join('; ').toLowerCase()}. Final outcome: ${x.outcome.replace('after retry', r.escalations.length ? 'after escalation' : 'after retry')}.`),
      ],
    },
    limitations,
  }
}
