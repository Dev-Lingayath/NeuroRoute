// The browser side of POST /api/query/stream (Server-Sent Events over POST).
// Pure functions plus one fetch wrapper, no DOM and no runtime imports, so
// the Python tests can run them under Node.
//
// Everything here only RELAYS what the server sent. Nothing is scored,
// timed, guessed or reconstructed: a node is "running" only because a
// node_started event arrived, a duration is the number the server put in
// its node event, and the answer comes from final_result and nowhere else.
// A gap in the sequence numbers, a dropped event, a malformed frame or a
// missing closing event is recorded and reported, never papered over.
import type { QueryResult } from './api'

// ------------------------------------------------------------- SSE parser
export interface SseFrame { event: string; data: string }

export interface SseParser {
  push(chunk: string): SseFrame[]
  // Call once when the stream has ended. A line ending held back because it
  // might have been half of a CRLF is now final, so it may complete a frame.
  // dangling is true when bytes of an unfinished event were left over (the
  // connection closed mid-event).
  finish(): { dangling: boolean; frames: SseFrame[] }
  readonly comments: number     // every ":" line, including the opening one
  readonly pings: number        // only the ": ping" keep-alives
}

// Handles any chunk boundary (a chunk is NOT an event), CRLF, CR and LF
// line ends, ":" comment lines (heartbeats), several "data:" lines and
// events with no "event:" line (named "message", as the SSE standard says).
export function createSseParser(): SseParser {
  let heldReturn = ''       // a chunk ended in CR: it may be half of a CRLF
  let partial = ''          // the unfinished last line
  let event = ''
  let data: string[] = []
  let comments = 0
  let pings = 0

  function line(text: string, out: SseFrame[]) {
    if (text === '') {
      if (data.length || event) out.push({ event: event || 'message', data: data.join('\n') })
      event = ''; data = []
      return
    }
    if (text.startsWith(':')) {
      comments += 1
      if (text.slice(1).trim() === 'ping') pings += 1
      return
    }
    const colon = text.indexOf(':')
    const field = colon < 0 ? text : text.slice(0, colon)
    let value = colon < 0 ? '' : text.slice(colon + 1)
    if (value.startsWith(' ')) value = value.slice(1)
    if (field === 'event') event = value
    else if (field === 'data') data.push(value)
    // id and retry are not used by this protocol
  }

  return {
    push(chunk) {
      const out: SseFrame[] = []
      let text = heldReturn + chunk
      heldReturn = ''
      if (text.endsWith('\r')) { heldReturn = '\r'; text = text.slice(0, -1) }
      text = partial + text.replace(/\r\n?/g, '\n')
      const lines = text.split('\n')
      partial = lines.pop() ?? ''
      for (const item of lines) line(item, out)
      return out
    },
    finish() {
      const frames: SseFrame[] = []
      if (heldReturn) {
        heldReturn = ''
        const lines = (partial + '\n').split('\n')
        partial = lines.pop() ?? ''
        for (const item of lines) line(item, frames)
      }
      const dangling = partial !== '' || data.length > 0 || event !== ''
      partial = ''; event = ''; data = []
      return { dangling, frames }
    },
    get comments() { return comments },
    get pings() { return pings },
  }
}

// -------------------------------------------------------------- progress
export type LiveStatus = 'running' | 'succeeded' | 'failed' | 'skipped'

export interface LiveNode {
  node: string
  kind: string
  attempt: number | null
  status: LiveStatus
  durationMs: number | null     // as the server recorded it, or null
  source: string | null
  error: string | null
  reason: string | null
  startSeq: number | null
  endSeq: number | null
}

export interface LogLine { seq: number; type: string; tMs: number | null; text: string }

export interface FinalFrame {
  result: QueryResult
  complete: boolean
  lastSeq: number | null
  eventsReceived: number | null
  eventsDropped: number | null
  executorDropped: number | null
}

export interface Progress {
  graph: string | null
  mode: string | null
  planned: { id: string; kind: string; needs: string[] }[]
  nodes: LiveNode[]
  escalations: { seq: number; n: number | null; reason: string | null; action: string | null }[]
  recompositions: { seq: number; n: number | null; trigger: string | null; decision: string | null;
    action: string | null; from: string | null; to: string | null; stopReason: string | null }[]
  terminated: { status: string | null; reason: string | null; finalGraph: string | null;
    modelCalls: number | null; wallMs: number | null; dropped: number | null; emitted: number | null } | null
  log: LogLine[]
  events: number              // valid events applied
  lastSeq: number
  missing: number             // sequence numbers that never arrived
  outOfOrder: number          // stale or repeated sequence numbers (ignored)
  malformed: number           // frames that could not be understood
  unknown: number             // well-formed events of a type this build does not know
  heartbeats: number          // keep-alive comments: NOT events
  streamError: string | null
  final: FinalFrame | null
  truncated: boolean          // the connection closed in the middle of an event
}

export const emptyProgress = (): Progress => ({
  graph: null, mode: null, planned: [], nodes: [], escalations: [], recompositions: [],
  terminated: null, log: [], events: 0, lastSeq: 0, missing: 0, outOfOrder: 0, malformed: 0,
  unknown: 0, heartbeats: 0, streamError: null, final: null, truncated: false,
})

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)
const str = (v: unknown): string | null => (typeof v === 'string' ? v : null)
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

export const EVENT_TYPES = [
  'graph_composed', 'node_started', 'node_completed', 'node_failed', 'node_skipped',
  'escalation_requested', 'graph_recomposed', 'execution_terminated',
] as const

// One short line per event, from the event's own metadata only.
export function describeEvent(e: Record<string, unknown>): string {
  const node = str(e.node) ?? str(e.kind) ?? 'node'
  switch (e.type) {
    case 'graph_composed': return `graph ${str(e.graph) ?? '?'} composed (${num(e.node_count) ?? '?'} nodes, ${str(e.mode) ?? 'mode not recorded'})`
    case 'node_started': return `${node} started (attempt ${num(e.attempt) ?? '?'})`
    case 'node_completed': return `${node} ${/_check$|^verify$/.test(str(e.kind) ?? node) ? 'passed' : 'ran'}${e.duration_ms != null ? ` in ${num(e.duration_ms)} ms` : ''}`
    case 'node_failed': return `${node} FAILED${str(e.error) ? ` (${str(e.error)})` : ''}`
    case 'node_skipped': return `${node} skipped${str(e.reason) ? ` (${str(e.reason)})` : ''}`
    case 'escalation_requested': return `escalation ${num(e.n) ?? '?'}: ${str(e.reason) ?? 'reason not recorded'} → ${str(e.action) ?? 'action not recorded'}`
    case 'graph_recomposed': return `planner ${str(e.decision) ?? '?'}: ${str(e.trigger) ?? '?'} → ${str(e.action) ?? '?'}${str(e.stop_reason) ? ` (stop: ${str(e.stop_reason)})` : ''}`
    case 'execution_terminated': return `finished: ${str(e.status) ?? '?'}${str(e.reason) ? ` (${str(e.reason)})` : ''}`
    default: return String(e.type)
  }
}

function applyEvent(p: Progress, e: Record<string, unknown>): Progress {
  const seq = num(e.seq)
  const type = str(e.type)
  if (seq === null || type === null) return { ...p, malformed: p.malformed + 1 }
  if (seq <= p.lastSeq) return { ...p, outOfOrder: p.outOfOrder + 1 }   // never applied twice
  const next: Progress = {
    ...p, events: p.events + 1, lastSeq: seq, missing: p.missing + (seq - p.lastSeq - 1),
    log: [...p.log, { seq, type, tMs: num(e.t_ms), text: describeEvent(e) }],
  }
  const attempt = num(e.attempt)
  const nodeName = str(e.node) ?? str(e.kind)
  switch (type) {
    case 'graph_composed': {
      const nodes = Array.isArray(e.nodes) ? e.nodes.filter(isObject) : []
      next.graph = str(e.graph)
      next.mode = str(e.mode)
      next.planned = nodes.map((n) => ({
        id: str(n.id) ?? '?', kind: str(n.kind) ?? str(n.id) ?? '?',
        needs: Array.isArray(n.needs) ? n.needs.filter((x): x is string => typeof x === 'string') : [],
      }))
      return next
    }
    case 'node_started': {
      if (!nodeName) return { ...next, unknown: next.unknown + 1 }
      next.nodes = [...p.nodes, {
        node: nodeName, kind: str(e.kind) ?? nodeName, attempt, status: 'running', durationMs: null,
        source: null, error: null, reason: null, startSeq: seq, endSeq: null,
      }]
      return next
    }
    case 'node_completed': case 'node_failed': case 'node_skipped': {
      if (!nodeName) return { ...next, unknown: next.unknown + 1 }
      const status: LiveStatus = type === 'node_completed' ? 'succeeded' : type === 'node_failed' ? 'failed' : 'skipped'
      const done = {
        status, durationMs: num(e.duration_ms), source: str(e.source), error: str(e.error),
        reason: str(e.reason), endSeq: seq,
      }
      let index = -1
      for (let i = p.nodes.length - 1; i >= 0; i--) {
        const n = p.nodes[i]
        if (n.node === nodeName && n.attempt === attempt && n.status === 'running') { index = i; break }
      }
      if (index >= 0) {
        next.nodes = p.nodes.map((n, i) => (i === index ? { ...n, ...done } : n))
      } else {        // a skipped node never "starts": it has only this event
        next.nodes = [...p.nodes, { node: nodeName, kind: str(e.kind) ?? nodeName, attempt,
          startSeq: null, ...done }]
      }
      return next
    }
    case 'escalation_requested':
      next.escalations = [...p.escalations, { seq, n: num(e.n), reason: str(e.reason), action: str(e.action) }]
      return next
    case 'graph_recomposed':
      next.recompositions = [...p.recompositions, {
        seq, n: num(e.n), trigger: str(e.trigger), decision: str(e.decision), action: str(e.action),
        from: str(e.from_graph), to: str(e.to_graph), stopReason: str(e.stop_reason),
      }]
      return next
    case 'execution_terminated':
      next.terminated = {
        status: str(e.status), reason: str(e.reason), finalGraph: str(e.final_graph),
        modelCalls: num(e.model_calls), wallMs: num(e.wall_ms), dropped: num(e.events_dropped),
        emitted: num(e.events_emitted),
      }
      return next
    default:        // valid shape, type not known to this build: counted, not drawn
      return { ...next, unknown: next.unknown + 1 }
  }
}

function parseJson(text: string): unknown {
  try { return JSON.parse(text) } catch { return undefined }
}

export function applyFrame(p: Progress, frame: SseFrame): Progress {
  const body = parseJson(frame.data)
  if (!isObject(body)) return { ...p, malformed: p.malformed + 1 }
  if (frame.event === 'event') return applyEvent(p, body)
  if (frame.event === 'final_result') {
    const result = body.result
    if (!isObject(result) || typeof result.status !== 'string') return { ...p, malformed: p.malformed + 1 }
    return {
      ...p, final: {
        result: result as unknown as QueryResult, complete: body.complete === true,
        lastSeq: num(body.last_seq), eventsReceived: num(body.events_received),
        eventsDropped: num(body.events_dropped), executorDropped: num(body.executor_events_dropped),
      },
    }
  }
  if (frame.event === 'stream_error') {
    return { ...p, streamError: str(body.code) ?? 'unknown_error' }
  }
  return { ...p, unknown: p.unknown + 1 }
}

// ---------------------------------------------------------------- views
export type ChipState = 'waiting' | LiveStatus

// The planned nodes (from graph_composed), each with the state its event in
// the CURRENT attempt gave it. "waiting" means no event has arrived for it in
// this attempt, nothing more; what an earlier attempt did is kept apart in
// `earlier`, so a failed first try is never shown as the current state.
// Nodes the plan did not name (added by an escalation) follow, flagged.
export interface Chip {
  id: string; kind: string; state: ChipState; attempts: number; durationMs: number | null
  source: string | null; added: boolean; earlier: LiveStatus | null
}

export function chips(p: Progress): Chip[] {
  const attemptsSeen = p.nodes.map((n) => n.attempt).filter((a): a is number => a !== null)
  const current = attemptsSeen.length ? Math.max(...attemptsSeen) : null
  const build = (id: string, kind: string, added: boolean): Chip => {
    const mine = p.nodes.filter((n) => n.node === id)
    const now = current === null ? mine : mine.filter((n) => n.attempt === current)
    const last = now.at(-1)
    const before = mine.filter((n) => !now.includes(n)).at(-1)
    return {
      id, kind: last?.kind ?? kind, state: (last?.status ?? 'waiting') as ChipState, attempts: mine.length,
      durationMs: last?.durationMs ?? null, source: last?.source ?? null, added,
      earlier: last ? null : (before?.status ?? null),
    }
  }
  const planned = new Set(p.planned.map((n) => n.id))
  const out = p.planned.map((n) => build(n.id, n.kind, false))
  for (const id of new Set(p.nodes.map((n) => n.node))) if (!planned.has(id)) out.push(build(id, id, true))
  return out
}

// Every reason the received events cannot be called the whole history.
export function historyProblems(p: Progress): string[] {
  const out: string[] = []
  if (p.missing > 0) out.push(`${p.missing} event${p.missing === 1 ? '' : 's'} never arrived (gap in the sequence numbers)`)
  if (p.outOfOrder > 0) out.push(`${p.outOfOrder} repeated or out-of-order event${p.outOfOrder === 1 ? ' was' : 's were'} ignored`)
  if (p.malformed > 0) out.push(`${p.malformed} frame${p.malformed === 1 ? '' : 's'} could not be read`)
  if (p.truncated) out.push('the connection closed in the middle of an event')
  if (p.terminated === null) out.push('the closing execution_terminated event was not received')
  if (p.terminated?.dropped) out.push(`the executor dropped ${p.terminated.dropped} event${p.terminated.dropped === 1 ? '' : 's'}`)
  const f = p.final
  if (f) {
    if (f.eventsDropped) out.push(`the stream dropped ${f.eventsDropped} event${f.eventsDropped === 1 ? '' : 's'}`)
    if (f.executorDropped) out.push(`the executor reported ${f.executorDropped} dropped event${f.executorDropped === 1 ? '' : 's'}`)
    if (f.eventsReceived !== null && f.eventsReceived !== p.events) {
      out.push(`the server counted ${f.eventsReceived} events sent but ${p.events} were received`)
    }
    if (!f.complete && out.length === 0) out.push('the server marked the event history incomplete')
  }
  return out
}

// -------------------------------------------------------------- the call
export type Verdict =
  | 'confirmed'            // final_result arrived and the event history is whole
  | 'result_incomplete'    // final_result arrived but events are missing
  | 'stream_error'         // the server said "stream_error"
  | 'no_result'            // the stream ended with no final_result
  | 'interrupted'          // the connection broke while reading
  | 'left'                 // this page stopped watching (the server may still finish)
  | 'conflict'             // HTTP 409
  | 'invalid'              // HTTP 422
  | 'http_error'           // any other HTTP failure, or not a stream at all
  | 'connection_failed'    // the request never got an answer

export interface StreamOutcome {
  verdict: Verdict
  progress: Progress
  result: QueryResult | null
  message: string | null     // what to tell the user (an error, or a warning about the history)
  httpStatus: number | null
}

const NOT_SENT_AGAIN = 'It was not sent again.'
const FINISHES_ANYWAY = 'The server may still finish the request and keep its trace (see Traces). ' + NOT_SENT_AGAIN

export function outcomeOf(p: Progress, closed: 'ended' | 'interrupted' | 'left'): StreamOutcome {
  const base = { progress: p, httpStatus: null }
  if (p.final) {
    const problems = historyProblems(p)
    return problems.length === 0 && p.final.complete
      ? { ...base, verdict: 'confirmed', result: p.final.result, message: null }
      : { ...base, verdict: 'result_incomplete', result: p.final.result,
          message: `The result is confirmed, but the execution events shown are incomplete: ${problems.join('; ')}.` }
  }
  if (p.streamError) {
    return { ...base, verdict: 'stream_error', result: null,
      message: `The server reported an error after streaming began (${p.streamError}). No result was confirmed. ${FINISHES_ANYWAY}` }
  }
  if (closed === 'left') {
    return { ...base, verdict: 'left', result: null,
      message: `This page stopped watching before a result arrived. Leaving does not cancel the server's work. ${FINISHES_ANYWAY}` }
  }
  if (closed === 'interrupted') {
    return { ...base, verdict: 'interrupted', result: null,
      message: `The connection broke before a result arrived. ${FINISHES_ANYWAY}` }
  }
  return { ...base, verdict: 'no_result', result: null,
    message: `The stream ended without a confirmed result. ${FINISHES_ANYWAY}` }
}

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>

// Sent exactly once and never retried. After streaming has begun there is
// no fallback to /api/query and no second request: a missing result is
// reported as missing. onProgress is called after every network chunk.
export async function streamQuery(
  question: string,
  scenarioId: string | undefined,
  onProgress: (p: Progress) => void,
  options: { fetchImpl?: FetchLike; signal?: AbortSignal } = {},
): Promise<StreamOutcome> {
  const call: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init))
  const failure = (verdict: Verdict, message: string, httpStatus: number | null = null): StreamOutcome =>
    ({ verdict, progress: emptyProgress(), result: null, message, httpStatus })
  let response: Response
  try {
    response = await call('/api/query/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, scenario_id: scenarioId ?? null }),
      signal: options.signal,
    })
  } catch {
    if (options.signal?.aborted) return failure('left', `This page stopped watching. ${FINISHES_ANYWAY}`)
    return failure('connection_failed',
      `The connection failed. The server may or may not have received the question. ${NOT_SENT_AGAIN}`)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const told = isObject(body) && isObject(body.error) ? str(body.error.message) : null
    if (response.status === 409) {
      return failure('conflict', told ?? 'Another request is already running. Wait for it to finish, then ask again.', 409)
    }
    if (response.status === 422) {
      return failure('invalid', told ?? 'The question was not accepted. Check its length and try again.', 422)
    }
    return failure('http_error',
      told ?? `The local API did not answer properly (HTTP ${response.status}). Is it running?`, response.status)
  }
  const kind = response.headers.get('content-type') ?? ''
  if (!kind.startsWith('text/event-stream') || !response.body) {
    return failure('http_error',
      'The API answered, but not with an event stream. It may be an older version: restart the backend.', response.status)
  }

  const parser = createSseParser()
  const decoder = new TextDecoder()
  const reader = response.body.getReader()
  let progress = emptyProgress()
  const take = (text: string) => {
    for (const frame of parser.push(text)) progress = applyFrame(progress, frame)
    progress = { ...progress, heartbeats: parser.pings }
    onProgress(progress)
  }
  let closed: 'ended' | 'interrupted' | 'left' = 'ended'
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      take(decoder.decode(value, { stream: true }))
    }
    const rest = decoder.decode()
    if (rest) take(rest)
  } catch {
    closed = options.signal?.aborted ? 'left' : 'interrupted'
  }
  const end = parser.finish()
  for (const frame of end.frames) progress = applyFrame(progress, frame)
  if (end.dangling) progress = { ...progress, truncated: true }
  progress = { ...progress, heartbeats: parser.pings }
  onProgress(progress)
  return outcomeOf(progress, closed)
}
