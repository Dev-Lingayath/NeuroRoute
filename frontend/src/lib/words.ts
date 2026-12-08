// Plain wording for what the backend recorded. Display only: no status is
// changed, and a value this file does not know is shown as recorded.

const PHRASES: [RegExp, string][] = [
  [/similarity layer not run/gi, 'similarity analysis not run'],
  [/\bfake ?verifier\b/gi, 'offline verification simulator'],
  [/the verifier is (fake|scripted)/g, 'the verifier is an offline simulator'],
  [/Shown, but NOT verified\./g, 'Returned without independent verification.'],
  [/\bNOT MEASURED\b/g, 'Not measured'],
  [/\bscripted replies\b/gi, 'simulated responses'],
  [/\bRETURNED_UNVERIFIED\b/g, 'returned unverified'],
]
export const plain = (text: string | null | undefined): string =>
  PHRASES.reduce((all, [from, to]) => all.replace(from, to), text ?? '')

const STATUS_WORD: Record<string, string> = {
  ACCEPTED: 'Accepted', RETURNED_UNVERIFIED: 'Unverified', HUMAN_REVIEW: 'Human review required',
  UNSUPPORTED_INPUT: 'Unsupported input', UNREADABLE_IMAGE: 'Unreadable image', ERROR: 'Failed',
}
export const statusWord = (status: string): string => STATUS_WORD[status] ?? status.replaceAll('_', ' ')

const REASON: Record<string, string> = {
  budget_time: 'time limit reached', budget_calls: 'model call limit reached',
  escalation_limit: 'retry limit reached', llm_error: 'model request failed',
  insufficient_data: 'no reliability data to accept it',
  no_step_for_nli_unavailable: 'evidence model not connected',
  no_step_for_format_not_found: 'no answer in the reply, and no further retry',
  no_step_for_format_other: 'reply format not usable, and no further retry',
}
export const reasonText = (reason: string): string =>
  reason.startsWith('llm_blocked') ? 'model call blocked by a safeguard' : REASON[reason] ?? reason.replaceAll('_', ' ')

const NODE_NAME: Record<string, string> = {
  retrieve: 'Handbook search', rewrite: 'Query rewrite', llm_small: 'Small model', llm_large: 'Large model',
  calc_tool: 'Calculator', format_check: 'Format check', calc_check: 'Arithmetic check',
  nli_check: 'Evidence check', verify: 'Verifier',
}
export const nodeName = (id: string): string => NODE_NAME[id] ?? id
