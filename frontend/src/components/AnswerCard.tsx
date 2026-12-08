// The answer, first and large. What cannot wait is shown with it: a person
// must check it, it failed, or it was cut short. Everything else about how it
// was produced is in the panel below (DecisionSummary).
import { useState } from 'react'
import { Check, Copy, RotateCcw, ShieldAlert } from 'lucide-react'
import { cn } from 'cn'
import { Artwork } from '@/components/Brand'
import type { QueryResult } from '@/lib/api'
import { plain, statusWord } from '@/lib/words'

export const isHighRisk = (r: QueryResult) => r.route?.risk?.label?.toLowerCase().startsWith('high') ?? false

// The one status shown with the answer. Only the backend's ACCEPTED passes.
export function outcomeBadge(result: QueryResult): { text: string; tone: string } {
  const bad = 'border-destructive/60 text-destructive'
  const warn = 'border-warning/60 text-warning'
  const none = !result.answer || result.answer.text.trim() === 'NOT_FOUND'
  if (result.status === 'ACCEPTED' && !result.stopped_early) return { text: 'Verification passed', tone: 'border-success/60 text-success' }
  if (result.status === 'HUMAN_REVIEW' || result.status === 'ERROR') return { text: statusWord(result.status), tone: bad }
  if (result.status === 'RETURNED_UNVERIFIED') return { text: none ? 'No response' : 'Unverified', tone: warn }
  return { text: result.status === 'ACCEPTED' ? 'Stopped early' : statusWord(result.status), tone: warn }
}

// Where the words came from, so a prepared reply never reads as a model's.
function originBadge(result: QueryResult): { text: string; tone: string } | null {
  const source = result.answer?.source
  if (!source || result.answer?.text.trim() === 'NOT_FOUND') return null
  if (source === 'scripted') return { text: 'Demonstration response', tone: 'border-scripted/60 text-scripted' }
  if (source === 'calculator') return { text: 'Calculator result', tone: 'text-muted-foreground' }
  if (source === 'cache') return { text: 'Cached model reply', tone: 'text-muted-foreground' }
  return { text: result.mode === 'live' ? 'Live model response' : 'Source unavailable', tone: 'text-muted-foreground' }
}

export function AnswerCard({ result, onRetry, busy }: { result: QueryResult; onRetry: () => void; busy: boolean }) {
  const [copied, setCopied] = useState<'yes' | 'failed' | null>(null)
  const { answer } = result
  const review = result.status === 'HUMAN_REVIEW' || isHighRisk(result)
  // The offline demonstration has no reply for a question without a script.
  const noReply = answer?.text.trim() === 'NOT_FOUND'
  const none = !answer || noReply
  // The LAST model attempt: an earlier failure that a retry fixed does not count.
  const modelFailed = result.mode === 'live' && (result.composition?.runs ?? [])
    .filter((r) => r.kind === 'llm_small' || r.kind === 'llm_large').at(-1)?.status === 'failed'
  const outcome = outcomeBadge(result)
  const origin = originBadge(result)
  const retries = result.escalations.length

  function copy() {
    const done = (state: 'yes' | 'failed') => { setCopied(state); window.setTimeout(() => setCopied(null), 2000) }
    if (!navigator.clipboard) { done('failed'); return }
    navigator.clipboard.writeText(answer?.text ?? '').then(() => done('yes'), () => done('failed'))
  }

  return (
    <article aria-label="Answer" data-slot="card" className="space-y-3">
      <div className="flex flex-wrap items-center gap-2" data-testid="status-row">
        {result.graph && (
          <span className="rounded-full bg-primary/15 px-3 py-1 text-sm font-semibold text-primary">{result.graph.final_name}</span>
        )}
        <span className={cn('rounded-full border px-2.5 py-0.5 text-xs font-medium', outcome.tone)} data-testid="verification-line">{outcome.text}</span>
        {origin && <span className={cn('rounded-full border px-2.5 py-0.5 text-xs', origin.tone)}>{origin.text}</span>}
        {retries > 0 && <span className="text-xs text-warning">Escalated {retries === 1 ? 'once' : `${retries} times`}</span>}
      </div>
      {review && (
        <p role="note" className="flex items-start gap-2 rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          <ShieldAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
          <span><span className="font-semibold">Human review required.</span> A person must check this before it is used.</span>
        </p>
      )}
      {result.status === 'ERROR' && !none && (
        <p role="alert" className="text-sm text-destructive">{result.problem ?? plain(result.status_meaning)}</p>
      )}
      {result.stopped_early && !none && (
        <p className="text-sm text-warning">Execution stopped early, so this response may be incomplete.</p>
      )}

      {none ? (
        <div className="space-y-1" role={result.status === 'ERROR' || modelFailed ? 'alert' : undefined}>
          <p className="text-xl font-semibold">No response generated</p>
          <p className={cn('text-sm', modelFailed || result.status === 'ERROR' ? 'text-destructive' : 'text-muted-foreground')}>
            {modelFailed ? `Live model request failed. ${result.problem ?? ''}`
              : result.problem ? result.problem
                : noReply && result.mode === 'offline'
                  ? 'Offline demonstration mode has no prepared response for this request. Try a suggested question or plain arithmetic.'
                  : noReply ? 'The model did not find an answer.' : plain(result.status_meaning)}
          </p>
        </div>
      ) : (
        // A short answer ("31", "21 days") is given the size of a headline.
        <p className={cn('max-w-[70ch] break-words whitespace-pre-wrap',
          answer!.text.length <= 40 ? 'text-3xl font-semibold tracking-tight' : 'text-[1.1875rem] leading-relaxed')}>{answer!.text}</p>
      )}

      <div className="flex flex-wrap items-center gap-x-1 gap-y-1">
        {answer && !noReply && (
          <button type="button" onClick={copy}
            className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
            {copied === 'yes' ? <Check aria-hidden className="size-3.5 text-success" /> : <Copy aria-hidden className="size-3.5" />}
            <span aria-live="polite" className={cn(copied === 'yes' && 'text-success', copied === 'failed' && 'text-warning')}>
              {copied === 'yes' ? 'Copied' : copied === 'failed' ? 'Copy failed, select the text' : 'Copy answer'}
            </span>
          </button>
        )}
        <button type="button" onClick={onRetry} disabled={busy}
          className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50">
          <RotateCcw aria-hidden className="size-3.5" /> Retry
        </button>
      </div>
    </article>
  )
}

export function Avatar() {
  return <Artwork art="symbol" className="mt-0.5 hidden w-10 self-start sm:block" />
}
