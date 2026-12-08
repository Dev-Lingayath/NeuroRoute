// The shapes returned by the FastAPI server in app.py. The browser only
// displays them: routing, risk and checks are all decided in Python.

export type Mode = 'offline' | 'live'

export interface Example { id: string; question: string; shows: string | null }

export interface ServerStatus {
  mode: Mode
  model: string | null
  limits: { daily_cap: number; attempts_today: number | null } | null
  retrieval: { available: boolean; message: string | null }
  examples: Example[]
  max_question_chars: number
  busy: boolean
}

interface Label { label: string; source?: string; reason?: string }

// One need as the complexity estimator recorded it.
export interface ComplexityNeed { label?: string; uncertain?: boolean; cues?: string[] }

// route.complexity, exactly as the backend sends it. Every field is
// optional here: an older backend sends none of it.
export interface ComplexityResult {
  level?: string
  status?: string
  reasoning?: ComplexityNeed
  retrieval?: ComplexityNeed
  calculation_tool?: boolean
  quantity_present?: boolean
  uncertain?: string[]
  features?: Record<string, number | string>
  truncated?: boolean
  calibrated_confidence?: string
  accuracy?: string
}

// A node the composer planned. Optional fields: unknown kinds are shown,
// not rejected.
export interface NodeSpec {
  id: string
  kind: string
  label?: string
  needs?: string[]
  planned?: boolean
}

// One recorded execution of a node. `input` and `output` hold counts, codes
// and ids only, never question or answer text.
export interface NodeRunRecord {
  node: string
  kind: string
  label?: string
  status: string
  attempt?: number
  escalation?: number
  started_ms?: number
  ms?: number
  needs?: string[]
  planned?: boolean
  input?: Record<string, unknown>
  output?: Record<string, unknown>
  error?: string | null
  reason?: string | null
  source?: string
  // check_failed | limit | blocked | error, for a failed node only
  failure_kind?: string | null
}

export interface Recomposition {
  n?: number | null
  trigger?: string | null
  decision?: string | null
  action?: string | null
  from_graph?: string | null
  to_graph?: string | null
  nodes?: string[]
  stop_reason?: string | null
  rationale?: string | null
}

export interface Composition {
  mode: string
  nodes: NodeSpec[]
  final_nodes: NodeSpec[]
  runs: NodeRunRecord[]
}

export interface QueryResult {
  request_id: string
  mode: Mode
  status: string
  status_meaning: string
  reason: string | null
  stopped_early: boolean
  problem: string | null
  high_risk_outcome: string | null
  warnings: string[]
  graph: { id: string; name: string; final_id: string; final_name: string } | null
  route: {
    modality?: string
    reasoning?: Label
    retrieval?: Label
    risk?: { label: string; category: string | null; layer: string | null; reason: string | null }
    complexity?: ComplexityResult
  } | null
  answer: {
    text: string
    label: string
    source: 'scripted' | 'new' | 'cache' | 'calculator' | (string & {})
    earlier: boolean
    failed_checks: string[]
    requested_model: string | null
    served_model: string | null
  } | null
  statement: string | null
  checks: { name: string; status: string; reason: string | null }[]
  escalations: { n: number | null; reason: string | null; action: string | null }[]
  steps: { n: number; node: string; note: string; model: string | null; cached: boolean | null; ms: number | null;
    tokens_in?: number | null; tokens_out?: number | null; tokens_thinking?: number | null }[]
  usage: {
    new_replies: number | null
    cache_hits: number | null
    attempts: number | null
    retries: number | null
    query_rewrites: number
  } | null
  // score is cosine similarity and distance is 1 - score (data_prep.Hit).
  passages: { id: string; title: string; text: string; score?: number; distance?: number }[]
  reliability_text: string | null
  independent_review?: string | null
  trace_saved: boolean
  composition?: Composition | null
  recomposition?: Recomposition[]
  // True for a trace view, which never carries passage text: an empty
  // passage list there means "not shown", not "none found".
  passages_withheld?: boolean
}

// GET /api/graphs: a description of the five configurations. It is not a
// trace of any request.
export type Availability = 'active' | 'needs_component' | 'dormant'

export interface GraphNode {
  id: string
  label: string
  kind: string
  description: string
  source: string
  availability: Availability
  note: string | null
}

export interface GraphEdge {
  id: string
  source_node: string
  target_node: string
  condition: string
  availability: Availability
  action: string | null
  failures: string[]
}

export interface GraphDefinition {
  id: string
  name: string
  description: string
  entry: string
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export interface GraphCatalogue {
  version: string
  mode: Mode
  outcomes: string[]
  limits: { max_escalations: number; max_calls: number; max_seconds: number; top_k: number; max_verifier_calls: number }
  graphs: GraphDefinition[]
  limitations: string[]
}

async function readJson<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => null)
  if (!response.ok || body === null) {
    throw new Error(
      body?.error?.message ??
        `The local API did not answer properly (HTTP ${response.status}). Is it running?`,
    )
  }
  return body as T
}

export async function getGraphs(): Promise<GraphCatalogue> {
  const body = await readJson<Omit<GraphCatalogue, 'graphs'> & {
    graphs: (Omit<GraphDefinition, 'edges'> & {
      edges: (Omit<GraphEdge, 'source_node' | 'target_node'> & { from: string; to: string })[]
    })[]
  }>(await fetch('/api/graphs'))
  return {
    ...body,
    graphs: body.graphs.map((graph) => ({
      ...graph,
      edges: graph.edges.map(({ from, to, ...edge }) => ({ ...edge, source_node: from, target_node: to })),
    })),
  }
}

export async function getStatus(): Promise<ServerStatus> {
  return readJson(await fetch('/api/status'))
}

// Sent exactly once. Never retried automatically: in live mode a repeat
// could use quota.
export async function postQuery(question: string, scenarioId?: string): Promise<QueryResult> {
  let response: Response
  try {
    response = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, scenario_id: scenarioId ?? null }),
    })
  } catch {
    throw new Error('The connection failed. The server may or may not have received the question. It was not sent again.')
  }
  return readJson(response)
}

// ------------------------------------------------ dashboard views (R2)
// Read-only views of what the backend recorded. Every field is optional on
// the way in: a view must survive an older backend and a malformed row.
export interface TraceItem {
  id: string
  source: string
  mode: string | null
  at: string | null
  request_id: string
  input_chars: number | null
  status: string
  reason: string | null
  graph: string | null
  final_graph: string | null
  level: string | null
  ms: number | null
  escalations: number
  model_calls: number | null
  node_runs: number
  has_node_runs: boolean
}

export interface TraceList {
  persistence: { session_records: number; stored_records: number; session_note: string; stored_note: string; read_failed?: boolean }
  stats: {
    requests: number
    by_status: Record<string, number>
    by_graph: Record<string, number>
    escalated: number
    without_node_runs: number
    timing: Record<string, { n: number; min: number; median: number; max: number }>
  }
  records: TraceItem[]
  // Stored rows on this page that are damaged beyond reading.
  unreadable?: { id: string; request_id: string | null; at: string | null }[]
  // next_before asks for the page of older stored rows; null on the last.
  page?: { before: number | null; limit: number; next_before: number | null }
}

export interface AttemptEscalation {
  n: number | null
  reason: string | null
  action: string | null
  // executed | not_completed | not_run | unknown
  state: string
  stop_reason: string | null
}

// One answer attempt, from the node records.
export interface AnswerAttempt {
  attempt: number
  // not_completed | completed | completed_with_failure | unknown
  state: string
  graph: string | null
  first_graph: string | null
  ended_by: string | null
  path: string[]
  started_ms: number | null
  ended_ms: number | null
  checks: { name: string; state: string; result: string | null; code: string | null }[]
  failures: { check: string | null; code: string | null; reason: string | null }[]
}

type Row = Record<string, string | number | null>

export interface TraceDetail extends TraceItem {
  status_meaning: string
  stopped_early: boolean | null
  high_risk_outcome: string | null
  graph_info: { id: string; name: string; final_id: string; final_name: string } | null
  route: QueryResult['route']
  composition: Composition | null
  checks: { name: string; status: string; reason: string | null }[]
  escalation_list: { n: number | null; reason: string | null; action: string | null }[]
  recomposition: Record<string, unknown>[]
  // Absent from an older backend; "recorded: false" for an older trace.
  schema_version?: number
  started_at?: string | null
  answer_attempts?: {
    recorded: boolean
    attempts: AnswerAttempt[]
    between_attempts: { after_attempt: number; kind: string; state: string }[]
    escalations: AttemptEscalation[]
    not_reached: string[]
  } | null
  // A damaged record: nothing but id, request_id, at and message is sent.
  unreadable?: boolean
  message?: string
  damaged_parts?: string[]
  events?: { recorded: boolean; items: { type?: string; seq?: number; t_ms?: number; kind?: string }[] }
  diagnostics?: Record<string, unknown> | null
  budget: { limit: string; used: number | null; allowed: number; share: number | null }[]
  resources: {
    counts: Row[]
    latency: { complete?: boolean; total_ms?: number | null; missing?: string[]; min_samples?: number }
    latency_rows: Row[]
    has_plan: boolean
  }
}

export interface ComponentRow {
  component: string
  role: string
  type: string
  'local / offline': string
  available: string
  'load status': string
  notes: string
  source: string
  active: boolean
}

export interface ComponentReport { mode: Mode; rows: ComponentRow[] }

interface Rate { value?: number; k?: number; n?: number; wilson_95?: [number, number] }

export interface PairedView {
  components: string
  scripted_or_fake: boolean
  pairs: { eligible: number | null; completed: number | null; incomplete: number | null }
  incomplete_ids: string[]
  structural: Row[]
  latency: Row[]
  quality: Row[]
  difference: Row[]
  definitions: Record<string, string>
  conditions: string[]
  improvement: string
}

export interface EvaluationReport {
  files: { file: string; present: boolean; modified: string | null }[]
  gaps: { measurement: string; status: string; why: string }[]
  estimator: { what: string; status: string; note: string }[]
  paired: { view: PairedView | null; problem: string | null }
  development: {
    label?: string
    caveats?: string[]
    risk_gate?: {
      n?: number; fn?: number; fp?: number; recall?: Rate; precision?: Rate
      confusion_matrix?: Record<string, Record<string, number>>
    }
    keyword_routing_agreement?: Record<string, unknown>
    source_page_retrieval?: Record<string, Rate | unknown>
    run?: { calls_to_language_models?: unknown; similarity_risk_layer?: unknown; python?: unknown }
  } | null
  development_problem: string | null
  nli_diagnostic: {
    kind?: string; model?: string; device?: string
    agreement?: { agree?: number; of?: number }
    unrelated_passage_probe?: { vetoes?: number; trials?: number }
    inference_ms?: { median?: number }
    by_expected_label?: Record<string, { agree?: number; of?: number }>
  } | null
  nli_problem: string | null
  risk_diagnostic: string | null
  risk_problem: string | null
  final_present: boolean
}

export interface ConfigurationReport {
  read_only: boolean
  mode: Mode
  sections: { title: string; rows: { setting: string; value: unknown; note: string }[] }[]
}

export interface OriginCounts {
  requests: number
  first: string | null
  last: string | null
  outcomes: Record<string, number>
  routing: Record<string, number>
  escalated: number
  without_node_runs: number
}

export interface OverviewReport {
  mode: Mode
  readiness: { real: number; total: number; rows: { component: string; source: string; active: boolean; 'load status': string }[] }
  requests: {
    total: number
    by_origin: Record<'this session' | 'stored', OriginCounts>
    stored_note: string
    session_note: string
  }
  combined: { label: string; outcomes: Record<string, number>; routing: Record<string, number>; escalated: number; without_node_runs: number }
  latency: { by_origin: Record<string, { n: number; min: number; median: number; max: number }>; note: string }
  node_timing: { rows: Row[]; min_real_samples: number }
  measured: { measurement: string; status: string; why: string }[]
}
export const getOverview = async (): Promise<OverviewReport> => readJson(await fetch('/api/overview'))
export const getTraces = async (before?: number | null): Promise<TraceList> =>
  readJson(await fetch(before ? `/api/traces?before=${before}` : '/api/traces'))
export const getTrace = async (id: string): Promise<TraceDetail> =>
  readJson(await fetch(`/api/traces/${encodeURIComponent(id)}`))
export const getComponents = async (): Promise<ComponentReport> => readJson(await fetch('/api/components'))
export const getEvaluation = async (): Promise<EvaluationReport> => readJson(await fetch('/api/evaluation'))
export const getConfiguration = async (): Promise<ConfigurationReport> =>
  readJson(await fetch('/api/configuration'))

// ------------------------------------------------ reference diagram marks
// The marks a reference diagram can carry. The Graph Explorer's reference
// section passes none, because it describes configurations and does not
// trace a request. What a request did is drawn from result.composition
// (lib/execution.ts), never inferred from step names.
export type Mark = 'executed' | 'passed' | 'failed' | 'blocked' | 'noted' | 'completed' | 'caution'

export interface Highlight {
  nodes: Record<string, { mark: Mark; text: string }>
  taken: string[]
  notTaken: string[]
}
