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
