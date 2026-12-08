// Conversation history kept in THIS browser only (localStorage). Pure
// functions over a Storage-like object so they can be tested without a
// browser. Nothing here makes a network request, and nothing is sent
// anywhere: the data never leaves the browser it was saved in.
import type { NodeRunRecord, QueryResult } from './api'

export const HISTORY_KEY = 'neuroroute.history.v1'
export const MAX_CONVERSATIONS = 20
export const MAX_TURNS = 20
export const MAX_BYTES = 400_000
export const REDACTED = '[redacted]'

export interface StorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}
export interface StoredTurn { question: string; result?: QueryResult; error?: string }
export interface StoredConversation { id: string; savedAt: string; turns: StoredTurn[] }

// Same shapes the backend masks, plus the names of secret fields.
const SECRET_VALUE = /AIza[0-9A-Za-z_-]{16,}|sk-[A-Za-z0-9_-]{16,}|bearer\s+[A-Za-z0-9._-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}/gi
const SECRET_WORDS = new Set(['key', 'apikey', 'secret', 'token', 'password', 'passwd', 'pwd', 'credential', 'credentials', 'auth', 'authorization', 'bearer', 'cookie'])
const SECRET_PARTS = ['apikey', 'secret', 'password', 'passwd', 'credential', 'accesstoken', 'authtoken', 'privatekey', 'bearertoken', 'sessiontoken']

export function secretName(name: string): boolean {
  const words = name.replace(/([a-z0-9])([A-Z])/g, '$1 $2').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)
  if (words.some((w) => SECRET_WORDS.has(w))) return true
  return [...words, words.join('')].some((w) => SECRET_PARTS.some((p) => w.includes(p)))
}

export const maskText = (text: string): string => text.replace(SECRET_VALUE, REDACTED)

export function maskValue(value: unknown, name = ''): unknown {
  if (name && secretName(name)) return REDACTED
  if (typeof value === 'string') return maskText(value)
  if (Array.isArray(value)) return value.map((v) => maskValue(v))
  if (value && typeof value === 'object')
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, maskValue(v, k)]))
  return value
}

// What is kept of a response: enough to show the answer and the graph
// again, and no more. Node inputs and outputs (which can hold text taken
// from the question, such as a calculator expression) and the text of the
// retrieved passages are dropped.
export function slimResult(result: QueryResult): QueryResult {
  const comp = result.composition
  const runs: NodeRunRecord[] = (comp?.runs ?? []).map((r) => {
    const { input: _input, output: _output, ...rest } = r
    void _input; void _output
    return rest
  })
  return maskValue({
    ...result,
    passages: result.passages.map((p) => ({ ...p, text: '' })),
    composition: comp ? { ...comp, runs } : comp,
  }) as QueryResult
}

export function sanitizeTurn(turn: StoredTurn): StoredTurn {
  return {
    question: maskText(String(turn.question)),
    ...(turn.result ? { result: slimResult(turn.result) } : {}),
    ...(turn.error ? { error: maskText(String(turn.error)) } : {}),
  }
}

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

function validTurn(v: unknown): v is StoredTurn {
  if (!isObject(v) || typeof v.question !== 'string') return false
  if (v.error !== undefined && typeof v.error !== 'string') return false
  if (v.result === undefined) return true
  const r = v.result
  return isObject(r) && typeof r.status === 'string' && typeof r.request_id === 'string'
    && Array.isArray(r.checks) && Array.isArray(r.escalations) && Array.isArray(r.steps) && Array.isArray(r.passages)
}

function validConversation(v: unknown): v is StoredConversation {
  return isObject(v) && typeof v.id === 'string' && typeof v.savedAt === 'string'
    && Array.isArray(v.turns) && v.turns.length > 0 && v.turns.every(validTurn)
}

export interface Loaded { conversations: StoredConversation[]; problem: string | null }

// Never throws. A broken or outdated store is ignored (and described),
// not trusted, and a single bad entry does not discard the others.
export function loadHistory(storage: StorageLike | null): Loaded {
  if (!storage) return { conversations: [], problem: 'This browser does not allow local storage, so history is not kept.' }
  let raw: string | null
  try { raw = storage.getItem(HISTORY_KEY) } catch { return { conversations: [], problem: 'Local storage could not be read, so history is not kept.' } }
  if (raw === null) return { conversations: [], problem: null }
  let data: unknown
  try { data = JSON.parse(raw) } catch { return { conversations: [], problem: 'Saved history was unreadable and was ignored.' } }
  if (!isObject(data) || data.v !== 1 || !Array.isArray(data.conversations))
    return { conversations: [], problem: 'Saved history is from an unknown version and was ignored.' }
  const good = data.conversations.filter(validConversation).slice(0, MAX_CONVERSATIONS)
  const dropped = data.conversations.length - good.length
  return { conversations: good, problem: dropped > 0 ? `${dropped} saved conversation(s) were damaged and ignored.` : null }
}

export interface Saved { conversations: StoredConversation[]; problem: string | null }

// Saves (or replaces) one conversation, newest first. Oldest ones are
// dropped to stay under the size limit. Never throws.
export function saveConversation(storage: StorageLike | null, current: Loaded['conversations'], conversation: StoredConversation): Saved {
  const clean: StoredConversation = {
    id: conversation.id, savedAt: conversation.savedAt,
    turns: conversation.turns.slice(-MAX_TURNS).map(sanitizeTurn),
  }
  let list = [clean, ...current.filter((c) => c.id !== clean.id)].slice(0, MAX_CONVERSATIONS)
  const encode = (l: StoredConversation[]) => JSON.stringify({ v: 1, conversations: l })
  while (list.length > 1 && encode(list).length > MAX_BYTES) list = list.slice(0, -1)
  if (!storage) return { conversations: list, problem: 'This browser does not allow local storage, so history is kept only until the page is closed.' }
  try {
    storage.setItem(HISTORY_KEY, encode(list))
    return { conversations: list, problem: null }
  } catch {
    return { conversations: list, problem: 'History could not be saved (storage is full or blocked). It is kept only until the page is closed.' }
  }
}

export function clearHistory(storage: StorageLike | null): string | null {
  if (!storage) return null
  try { storage.removeItem(HISTORY_KEY); return null } catch { return 'Local storage could not be cleared.' }
}

export function browserStorage(): StorageLike | null {
  try { return typeof localStorage === 'undefined' ? null : localStorage } catch { return null }
}

export const titleOf = (c: StoredConversation): string => c.turns[0].question.slice(0, 80)
