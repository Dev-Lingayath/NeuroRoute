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
  } | null
  answer: {
    text: string
    label: string
    source: 'scripted' | 'new' | 'cache'
    earlier: boolean
    failed_checks: string[]
    requested_model: string | null
    served_model: string | null
  } | null
  statement: string | null
  checks: { name: string; status: string; reason: string | null }[]
  escalations: { n: number | null; reason: string | null; action: string | null }[]
  steps: { n: number; node: string; note: string; model: string | null; cached: boolean | null; ms: number | null }[]
  usage: {
    new_replies: number | null
    cache_hits: number | null
    attempts: number | null
    retries: number | null
    query_rewrites: number
  } | null
  passages: { id: string; title: string; text: string }[]
  reliability_text: string | null
  trace_saved: boolean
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

// ---------------------------------------------------- what a response proves
// Pure functions: no DOM, no imports, so the Python tests can run them.
// The response does not say which configuration a step belongs to, so
// anything that cannot be established stays unmarked.

// Which configuration an escalation moves to. Other actions stay put.
const MOVES: Record<string, Record<string, string>> = {
  use_large_model: { fast: 'reason' },
  add_retrieval: { fast: 'grounded', reason: 'grounded_reason' },
  add_retrieval_and_nli: { fast: 'grounded', reason: 'grounded_reason' },
}
// Why the engine stopped says which exit was taken. Limits, blocked calls and
// errors do not, so no exit is drawn for them.
const FROM_DECIDE = ['insufficient_data', 'below_bar', 'checks_passed_and_reliable']
const fromTriage = (reason: string) =>
  reason.startsWith('no_step_for_') || reason === 'escalation_limit' || reason === 'no_new_step'
// Steps of one attempt that always follow each other.
const IN_ORDER = [
  'retrieve>llm', 'llm>format', 'format>calc', 'calc>nli', 'calc>triage',
  'nli>triage', 'nli>verify', 'verify>triage', 'rewrite>retrieve',
]

export type Mark = 'executed' | 'passed' | 'failed' | 'blocked' | 'noted' | 'completed' | 'caution'

export interface Highlight {
  nodes: Record<string, { mark: Mark; text: string }>
  taken: string[]      // edge ids the response proves were followed
  notTaken: string[]   // other exits of a decision that went elsewhere
}

export function pathOf(result: QueryResult | null): string[] {
  if (!result?.graph) return []
  const path = [result.graph.id]
  for (const item of result.escalations) {
    const next = MOVES[item.action ?? '']?.[path[path.length - 1]]
    if (next) path.push(next)
  }
  return path
}

export function highlight(graph: GraphDefinition, result: QueryResult | null): Highlight {
  const nodes: Highlight['nodes'] = {}
  const taken = new Set<string>()
  const path = pathOf(result)
  if (!result?.graph || !path.includes(graph.id)) return { nodes, taken: [], notTaken: [] }

  const reached = new Set<string>()   // ran at least once in THIS configuration
  const has = (id: string) => graph.nodes.some((node) => node.id === id)
  const set = (id: string, mark: Mark, text: string) => { if (has(id)) nodes[id] = { mark, text } }
  const ran = (id: string, text: string) => { if (has(id)) { reached.add(id); set(id, 'executed', text) } }
  const recorded = (kind: string) => result.steps.some((step) => step.node === kind)

  const reason = result.reason ?? ''
  const moved = path.length > 1
  const started = path[0] === graph.id
  const last = path[path.length - 1] === graph.id
  // A later escalation, or a normal end, proves an attempt finished here.
  const completed = recorded('llm')
    && (!last || !result.stopped_early || (!moved && result.escalations.length > 0))

  if (started) ran('route', 'recorded step')
  if (!moved) {
    // Only one configuration, so every recorded step belongs to it.
    for (const kind of ['retrieve', 'llm', 'rewrite', 'nli', 'verify'])
      if (recorded(kind)) ran(kind, 'recorded step')
  }
  if (completed) {
    ran('retrieve', 'an attempt completed here')
    ran('llm', 'an attempt completed here')
    ran('format', 'ran; its result here is not in the response')
    ran('calc', 'ran; its result here is not in the response')
    if (recorded('nli')) ran('nli', 'ran; its result here is not in the response')
    if (graph.id === 'safe' && recorded('verify')) ran('verify', 'recorded step')
  }

  // Escalations decided while the request was in this configuration.
  let here = result.graph.id
  for (const item of result.escalations) {
    if (here === graph.id) {
      for (const edge of graph.edges) {
        if (edge.action !== item.action || edge.availability !== 'active') continue
        taken.add(edge.id)
        ran(edge.source_node, 'an escalation was recorded here')
        if (edge.target_node.startsWith('to_')) ran(edge.target_node, 'the request moved on')
        if (edge.target_node === 'rewrite' && recorded('rewrite')) ran('rewrite', 'recorded step')
      }
    }
    here = MOVES[item.action ?? '']?.[here] ?? here
  }

  if (last) {
    // Final checks belong to the last answer. After an early stop they may
    // belong to an earlier attempt, so their results are not drawn.
    if (!result.stopped_early) {
      for (const check of result.checks) {
        const id = check.name === 'calculator' ? 'calc' : check.name === 'verifier' ? 'verify' : check.name
        if (check.name === 'verifier' && check.status === 'n/a') continue
        if (has(id)) reached.add(id)
        if (check.status === 'pass') set(id, 'passed', 'passed (final answer)')
        else if (check.status === 'fail') set(id, 'failed', check.reason ?? 'failed')
        else set(id, 'noted', check.reason ?? 'not applicable')
      }
      if (result.checks.length) ran('triage', 'checks were recorded')
      if (FROM_DECIDE.includes(reason)) ran('decide', `the engine decided: ${reason}`)
    }
    const blocked = reason.startsWith('llm_blocked')
    if (blocked || reason === 'llm_error') {
      // Which call: the one that was due next.
      const action = result.escalations[result.escalations.length - 1]?.action
      const id = !result.escalations.length && recorded('llm') && has('verify') ? 'verify'
        : action === 'rewrite_query_and_retrieve_more' && !recorded('rewrite') ? 'rewrite'
          : action === 'add_verifier' && !recorded('verify') ? 'verify' : 'llm'
      const earlier = reached.has(id) ? 'ran earlier; a later call' : 'this call'
      set(id, blocked ? 'blocked' : 'failed',
        `${earlier} ${blocked ? 'was blocked' : 'failed'} and has no step`)
    }
    if (reason.startsWith('retriev')) set('retrieve', 'failed', 'search failed')
    if (graph.id === 'safe' && result.high_risk_outcome)
      set('gate', 'executed', 'applied after execution stopped, whichever way it stopped')
    set(result.status, result.status === 'ACCEPTED' ? 'completed'
      : result.status === 'ERROR' ? 'failed' : 'caution', `final outcome: ${reason}`)
  }

  const stopped = (id: string) => nodes[id]?.mark === 'blocked' || nodes[id]?.mark === 'failed'
  for (const edge of graph.edges) {
    if (edge.action || edge.availability !== 'active') continue
    const { source_node: from, target_node: to } = edge
    const arrived = reached.has(to) || stopped(to)
    const first = from === 'route' && started && arrived
    const followed = IN_ORDER.includes(`${from}>${to}`) && reached.has(from) && arrived
    const decided = from === 'triage' && to === 'decide' && reached.has('decide')
    const exit = last && !result.stopped_early && to === result.status && (
      (from === 'decide' && FROM_DECIDE.includes(reason)) || (from === 'triage' && fromTriage(reason)))
    if (first || followed || decided || exit) taken.add(edge.id)
  }

  const chose = new Set(graph.edges.filter((e) => taken.has(e.id)).map((e) => e.source_node))
  const notTaken = graph.edges.filter((e) => e.availability === 'active' && !taken.has(e.id)
    && (e.source_node === 'triage' || e.source_node === 'decide') && chose.has(e.source_node))
  return { nodes, taken: [...taken], notTaken: notTaken.map((e) => e.id) }
}
