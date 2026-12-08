// What a response RECORDED, turned into things to draw. Pure functions: no
// DOM and no runtime imports, so the Python tests can run them under Node.
//
// Nothing here decides, guesses or simulates execution. A node's state is
// the status of a record the backend wrote; a node with no record says so.
// The only inventions this file avoids are the ones that matter most: a
// scripted reply is never shown as a real model, a scripted token count is
// never shown as a token count, and a calculator is never a language model.
import type { NodeRunRecord, NodeSpec, QueryResult } from './api'

// ------------------------------------------------------------- sources
export type SourceKind = 'real' | 'scripted' | 'fake' | 'unknown'

// Anything the backend adds later that this build does not know is
// 'unknown', never promoted to 'real'.
export function sourceOf(source: unknown): SourceKind {
  return source === 'real' || source === 'scripted' || source === 'fake' ? source : 'unknown'
}

export const SOURCE_LABEL: Record<SourceKind, string> = {
  real: 'Executed component',
  scripted: 'Simulated response (scripted, no model)',
  fake: 'Offline simulator',
  unknown: 'Source unavailable',
}
export const SOURCE_SHORT: Record<SourceKind, string> = {
  // Empty for an executed component: only the exceptions are marked.
  real: '', scripted: 'Simulated', fake: 'Simulator', unknown: 'Source unavailable',
}
export const SOURCE_NOTE: Record<SourceKind, string> = {
  real: 'Code or a model that really ran in this request.',
  scripted: 'Text read from a script written for the demonstration. No model produced it.',
  fake: 'A stand-in that returns a fixed answer. It verifies nothing.',
  unknown: 'The backend did not say what ran, so none is claimed.',
}

// --------------------------------------------------- "ran" or "passed"
// Only a check can pass. A search or a model reply that finished merely ran,
// and a scripted reply was never checked by finishing.
export const isCheckKind = (kind: string): boolean =>
  kind === 'format_check' || kind === 'calc_check' || kind === 'nli_check' || kind === 'verify'

export const stateLabel = (state: NodeState, kind: string): string =>
  state === 'succeeded' && !isCheckKind(kind) ? 'Completed' : STATE_LABEL[state]

// A model request that really went out and failed.
export const liveFailure = (state: NodeState, kind: string, source: SourceKind | null): boolean =>
  state === 'failed' && source === 'real' && (kind === 'llm_small' || kind === 'llm_large')

// ------------------------------------------------------- evidence model
// The backend records the evidence check as FAILED when no model is
// connected. That record is kept; screens say what it means.
export const NO_EVIDENCE_MODEL = 'Unavailable — no evidence model connected.'

export function evidenceUnavailable(result: QueryResult | null | undefined): boolean {
  const nli = (result?.checks ?? []).find((c) => c.name === 'nli')
  return nli?.status === 'fail' && /no evidence model/i.test(nli.reason ?? '')
}

// The backend's warnings, with a missing evidence model not worded as a
// check the answer failed.
export function displayWarnings(result: QueryResult): string[] {
  if (!evidenceUnavailable(result)) return result.warnings
  return result.warnings.flatMap((warning) => {
    const match = /^Checks not passed: (.*?)\.?$/.exec(warning)
    if (!match) return [warning]
    const others = match[1].split(',').map((s) => s.trim()).filter((s) => s && s !== 'nli')
    return [...(others.length ? [`Checks not passed: ${others.join(', ')}`] : []),
      `Evidence check: ${NO_EVIDENCE_MODEL}`]
  })
}

// ---------------------------------------------------------------- kinds
export type Category = 'generator' | 'tool' | 'context' | 'check' | 'other'

const CATEGORY: Record<string, Category> = {
  llm_small: 'generator', llm_large: 'generator', calc_tool: 'tool',
  retrieve: 'context', format_check: 'check', calc_check: 'check',
  nli_check: 'check', verify: 'check',
}
export const CATEGORY_LABEL: Record<Category, string> = {
  generator: 'Language model', tool: 'Deterministic tool', context: 'Retrieval',
  check: 'Check', other: 'Unrecognised kind',
}
export const categoryOf = (kind: string): Category => CATEGORY[kind] ?? 'other'

// ---------------------------------------------------------------- states
export type NodeState = 'succeeded' | 'failed' | 'skipped' | 'not_reached' | 'no_record' | 'unrecognised'

export const STATE_LABEL: Record<NodeState, string> = {
  succeeded: 'Passed', failed: 'Failed', skipped: 'Skipped', not_reached: 'Not reached',
  no_record: 'No record', unrecognised: 'Unrecognised status',
}
export const STATE_SYMBOL: Record<NodeState, string> = {
  succeeded: '✓', failed: '✕', skipped: '↷', not_reached: '○', no_record: '·', unrecognised: '?',
}

export function stateOf(status: unknown): NodeState {
  return status === 'succeeded' || status === 'failed' || status === 'skipped' || status === 'not_reached'
    ? status : 'unrecognised'
}

// ------------------------------------------------------------ the graph
export interface ExecNode {
  id: string
  kind: string
  label: string
  category: Category
  needs: string[]
  missingNeeds: string[]   // named as needed, but not part of this graph
  planned: boolean         // false: added by an escalation
  inFinalPath: boolean
  runs: NodeRunRecord[]    // every record, oldest first
  state: NodeState         // the status of the LATEST record
  earlierFailed: number    // failed records before the latest one
  source: SourceKind | null
  unavailable: boolean     // recorded as failed only because no model is connected
  layer: number
  row: number
}

export interface ExecGraph {
  mode: string
  nodes: ExecNode[]        // canonical backend order
  edges: { from: string; to: string }[]   // from must finish before to
  layers: number
  rows: number
  attempts: number
  runCount: number
}

const num = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null

const runOrder = (a: NodeRunRecord, b: NodeRunRecord) =>
  (num(a.attempt) ?? 0) - (num(b.attempt) ?? 0) ||
  (num(a.escalation) ?? 0) - (num(b.escalation) ?? 0) ||
  (num(a.started_ms) ?? 0) - (num(b.started_ms) ?? 0)

// Longest dependency chain to each node. Bounded, so a malformed cycle in a
// response cannot loop: nodes that never settle are put after the others.
export function layerNodes(ids: string[], needs: Map<string, string[]>): Map<string, number> {
  const layer = new Map<string, number>(ids.map((id) => [id, 0]))
  for (let pass = 0; pass <= ids.length; pass++) {
    let moved = false
    for (const id of ids) {
      for (const need of needs.get(id) ?? []) {
        if (!layer.has(need)) continue
        const wanted = (layer.get(need) as number) + 1
        if (wanted > (layer.get(id) as number) && wanted <= ids.length) {
          layer.set(id, wanted)
          moved = true
        }
      }
    }
    if (!moved) break
  }
  return layer
}

// The graph the backend composed and ran, built only from
// result.composition. Null when the response has no composition (for
// example an input that was refused before any graph was composed).
export function buildExecutionGraph(result: QueryResult | null): ExecGraph | null {
  const comp = result?.composition
  if (!comp) return null
  const specs = new Map<string, NodeSpec>()
  const order: string[] = []
  const add = (spec: NodeSpec) => {
    if (!spec || typeof spec.id !== 'string') return
    if (!specs.has(spec.id)) order.push(spec.id)
    specs.set(spec.id, { ...specs.get(spec.id), ...spec })
  }
  for (const spec of comp.nodes ?? []) add(spec)
  const finalIds = new Set<string>()
  for (const spec of comp.final_nodes ?? []) { add(spec); finalIds.add(spec.id) }

  const byNode = new Map<string, NodeRunRecord[]>()
  for (const run of comp.runs ?? []) {
    const id = typeof run.node === 'string' ? run.node : String(run.kind)
    if (!specs.has(id)) {          // a node recorded but not composed, e.g. a query rewrite
      order.push(id)
      specs.set(id, { id, kind: run.kind, label: run.label, needs: run.needs ?? [], planned: run.planned })
    }
    byNode.set(id, [...(byNode.get(id) ?? []), run])
  }

  const needs = new Map<string, string[]>()
  const nodes: ExecNode[] = order.map((id) => {
    const spec = specs.get(id) as NodeSpec
    const runs = [...(byNode.get(id) ?? [])].sort(runOrder)
    const latest = runs.at(-1)
    const wanted = Array.isArray(spec.needs) ? spec.needs.filter((n) => typeof n === 'string') : []
    needs.set(id, wanted.filter((n) => specs.has(n)))
    return {
      id, kind: String(spec.kind ?? id),
      label: spec.label || String(spec.kind ?? id),
      category: categoryOf(String(spec.kind ?? id)),
      needs: wanted.filter((n) => specs.has(n)),
      missingNeeds: wanted.filter((n) => !specs.has(n)),
      planned: spec.planned !== false,
      inFinalPath: finalIds.size === 0 || finalIds.has(id),
      runs,
      state: latest ? stateOf(latest.status) : 'no_record',
      earlierFailed: runs.slice(0, -1).filter((r) => r.status === 'failed').length,
      source: latest ? sourceOf(latest.source) : null,
      unavailable: String(spec.kind ?? id) === 'nli_check' && latest?.status === 'failed' && evidenceUnavailable(result),
      layer: 0, row: 0,
    }
  })

  const layers = layerNodes(order, needs)
  const perLayer = new Map<number, number>()
  for (const node of nodes) {
    node.layer = layers.get(node.id) ?? 0
    node.row = perLayer.get(node.layer) ?? 0
    perLayer.set(node.layer, node.row + 1)
  }
  const edges = nodes.flatMap((node) => node.needs.map((from) => ({ from, to: node.id })))
  return {
    mode: String(comp.mode ?? 'unknown'), nodes, edges,
    layers: Math.max(0, ...nodes.map((n) => n.layer)) + 1,
    rows: Math.max(1, ...perLayer.values()),
    attempts: Math.max(0, ...(comp.runs ?? []).map((r) => num(r.attempt) ?? 0)),
    runCount: (comp.runs ?? []).length,
  }
}

export function stateCounts(graph: ExecGraph | null): Record<NodeState, number> {
  const out: Record<NodeState, number> = {
    succeeded: 0, failed: 0, skipped: 0, not_reached: 0, no_record: 0, unrecognised: 0,
  }
  for (const node of graph?.nodes ?? []) out[node.state]++
  return out
}

// ----------------------------------------------------------- formatting
export function fmtMs(ms: unknown): string {
  const value = num(ms)
  if (value === null) return 'not recorded'
  if (value === 0) return '0 ms'
  return value < 0.1 ? '< 0.1 ms' : value < 10 ? `${value.toFixed(2)} ms` : `${value.toFixed(1)} ms`
}

// Short "key: value" text for a run's input or output summary. Counts,
// codes and ids only: the backend never puts question or answer text here,
// and long strings are cut anyway.
export function summaryPairs(summary: unknown, source: SourceKind = 'real'): { key: string; value: string }[] {
  if (!summary || typeof summary !== 'object' || Array.isArray(summary)) return []
  return Object.entries(summary as Record<string, unknown>)
    // A scripted or fake component records 0 tokens. That is not a count.
    .filter(([key]) => source === 'real' || !key.startsWith('tokens_'))
    .map(([key, value]) => {
    const text = Array.isArray(value) ? value.join(', ')
      : value !== null && typeof value === 'object' ? JSON.stringify(value) : String(value)
    return { key: key.replaceAll('_', ' '), value: text.length > 160 ? `${text.slice(0, 160)}…` : text }
  })
}

// ------------------------------------------------------- model and usage
export interface UsageRow {
  node: string
  attempt: number | null
  label: string
  category: Category
  source: SourceKind
  model: string | null        // as recorded; a scripted name is flagged by `source`
  tokensIn: number | null
  tokensOut: number | null
  tokensNote: string
  durationMs: number | null
  latencyNote: string
  cached: boolean | null
}

// Token counts are shown only for a REAL component. A scripted reply
// records 0, which is not a measurement.
export function usageRows(result: QueryResult | null): UsageRow[] {
  const rows: UsageRow[] = []
  for (const run of result?.composition?.runs ?? []) {
    const category = categoryOf(String(run.kind))
    const modelKind = run.kind === 'llm_small' || run.kind === 'llm_large' || run.kind === 'verify'
    if (!modelKind && category !== 'tool') continue
    if (run.status === 'skipped' || run.status === 'not_reached') continue
    const source = sourceOf(run.source)
    const out = (run.output ?? {}) as Record<string, unknown>
    const real = source === 'real'
    rows.push({
      node: String(run.node), attempt: num(run.attempt), label: run.label || String(run.kind), category, source,
      model: typeof out.model === 'string' ? out.model : null,
      tokensIn: real && category !== 'tool' ? num(out.tokens_in) : null,
      tokensOut: real && category !== 'tool' ? num(out.tokens_out) : null,
      tokensNote: category === 'tool' ? 'no tokens: no language model ran'
        : real ? 'as recorded' : `not applicable: ${SOURCE_LABEL[source].toLowerCase()}`,
      durationMs: num(run.ms),
      latencyNote: real && category !== 'tool' ? 'model latency, as recorded'
        : category === 'tool' ? 'local calculation time'
          : 'time to read a stored reply, NOT model latency',
      cached: typeof out.cached === 'boolean' ? out.cached : null,
    })
  }
  return rows
}

// Wall time covered by the recorded node runs. It is not the engine's
// own total, which this response does not carry.
export function spanMs(result: QueryResult | null): number | null {
  const runs = result?.composition?.runs ?? []
  const ends = runs.map((r) => (num(r.started_ms) ?? 0) + (num(r.ms) ?? 0))
  return runs.length ? Math.max(...ends) : null
}

// What to tell the reader about the answer's origin. A calculator is never
// attributed to a model.
export function answerOrigin(result: QueryResult): { text: string; tone: 'tool' | 'scripted' | 'model' | 'none' } {
  const answer = result.answer
  if (!answer) return { text: 'No answer was produced.', tone: 'none' }
  if (answer.source === 'calculator')
    return { text: 'Computed by the local calculator tool. No language model was called.', tone: 'tool' }
  if (answer.source === 'scripted')
    return { text: 'Source: a script written for this demonstration. No model was called.', tone: 'scripted' }
  const cache = answer.source === 'cache' ? ' (replayed from the local cache, no new call)' : ''
  return {
    text: `Requested model: ${answer.requested_model ?? 'not recorded'} · Served model: ${answer.served_model ?? 'not recorded'}${cache}`,
    tone: 'model',
  }
}

// ------------------------------------------------------------ complexity
export const LEVEL_TEXT: Record<string, string> = {
  direct: 'Direct: a small model can answer it',
  reasoning: 'Needs reasoning: a larger model',
  grounded: 'Needs documents: search first',
  grounded_reasoning: 'Needs documents and reasoning',
  calculation: 'Calculation: the calculator tool',
}

export interface NeedView { label: string; uncertain: boolean; cues: string[] }
export interface ComplexityView {
  level: string
  levelText: string
  status: string
  statusText: string
  reasoning: NeedView
  retrieval: NeedView
  tool: boolean | null
  uncertain: string[]
  features: { name: string; count: string }[]
  truncated: boolean
  confidence: string
  accuracy: string
}

const need = (raw: unknown): NeedView => {
  const o = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  return {
    label: typeof o.label === 'string' ? o.label : 'not recorded',
    uncertain: o.uncertain === true,
    cues: Array.isArray(o.cues) ? o.cues.map(String) : [],
  }
}

// The estimator's own result, as the backend recorded it. Null for a
// backend that predates it. Confidence and accuracy are shown as the backend
// states them (NOT MEASURED): this file computes neither.
export function complexityView(result: QueryResult | null): ComplexityView | null {
  const raw = result?.route?.complexity
  if (!raw || typeof raw !== 'object') return null
  const level = typeof raw.level === 'string' ? raw.level : 'not recorded'
  const status = typeof raw.status === 'string' ? raw.status : 'not recorded'
  const features = raw.features && typeof raw.features === 'object' && !Array.isArray(raw.features)
    ? Object.entries(raw.features as Record<string, unknown>).map(([name, count]) => ({
      name: name.replaceAll('_', ' '), count: String(count) }))
    : []
  return {
    level, levelText: LEVEL_TEXT[level] ?? (level === 'not recorded' ? 'Not recorded' : `Unrecognised level: ${level}`),
    status,
    statusText: status === 'heuristic_uncalibrated'
      ? 'Heuristic keyword rules. Not trained, not validated.' : `Estimator status: ${status}`,
    reasoning: need(raw.reasoning), retrieval: need(raw.retrieval),
    tool: typeof raw.calculation_tool === 'boolean' ? raw.calculation_tool : null,
    uncertain: Array.isArray(raw.uncertain) ? raw.uncertain.map(String) : [],
    features, truncated: raw.truncated === true,
    confidence: typeof raw.calibrated_confidence === 'string' ? raw.calibrated_confidence : 'not recorded',
    accuracy: typeof raw.accuracy === 'string' ? raw.accuracy : 'not recorded',
  }
}

// ------------------------------------------------------------- retrieval
export interface PassageView {
  id: string
  title: string
  text: string
  similarity: number | null   // the backend's `score`: cosine similarity, defined as 1 - distance
  distance: number | null
}

export function passageViews(result: QueryResult | null): PassageView[] {
  return (result?.passages ?? []).map((p) => ({
    id: String(p.id), title: String(p.title ?? ''), text: String(p.text ?? ''),
    similarity: num(p.score), distance: num(p.distance),
  }))
}

export const fmtScore = (value: number | null) => (value === null ? 'not recorded' : value.toFixed(3))

// The retrieve node's own record, when there is one.
export function retrievalRun(result: QueryResult | null): NodeRunRecord | null {
  const runs = (result?.composition?.runs ?? []).filter((r) => r.kind === 'retrieve')
  return runs.length ? runs[runs.length - 1] : null
}

// -------------------------------------------------------------- timeline
export interface Bar { id: string; label: string; startMs: number; ms: number; state: NodeState; source: SourceKind }

export function timeline(result: QueryResult | null): { bars: Bar[]; totalMs: number } {
  const runs = result?.composition?.runs ?? []
  const bars = runs.map((r, index) => ({
    id: `${r.node}#${index}`, label: r.label || String(r.kind),
    startMs: num(r.started_ms) ?? 0, ms: num(r.ms) ?? 0,
    state: stateOf(r.status), source: sourceOf(r.source),
  }))
  return { bars, totalMs: Math.max(0, ...bars.map((b) => b.startMs + b.ms)) }
}
