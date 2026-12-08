// The answer, first and large. What cannot wait is shown with it: a person
// must check it, it failed, or it was cut short. Everything else about how it
// was produced is in the panel below (DecisionSummary).
import { useState } from 'react'
import { Check, Copy, RotateCcw, ShieldAlert } from 'lucide-react'
import { cn } from 'cn'
import { Artwork } from '@/components/Brand'
import type { QueryResult } from '@/lib/api'

export const isHighRisk = (r: QueryResult) => r.route?.risk?.label?.toLowerCase().startsWith('high') ?? false

// One short, true word about checking. Only the backend's ACCEPTED passes.
export function verificationLine(result: QueryResult): { text: string; tone: string } {
  if (result.status === 'ACCEPTED' && !result.stopped_early) return { text: 'Verification passed', tone: 'text-success' }
  if (result.status === 'HUMAN_REVIEW') return { text: 'Human review required', tone: 'text-destructive' }
  if (result.status === 'ERROR') return { text: 'The request failed', tone: 'text-destructive' }
  return { text: 'Not independently verified', tone: 'text-muted-foreground' }
}

export function AnswerCard({ result, onRetry, busy }: { result: QueryResult; onRetry: () => void; busy: boolean }) {
  const [copied, setCopied] = useState<'yes' | 'failed' | null>(null)
  const { answer } = result
  const review = result.status === 'HUMAN_REVIEW' || isHighRisk(result)
  // The offline demonstration has no reply for a question without a script.
  const noReply = answer?.text.trim() === 'NOT_FOUND'
  const line = verificationLine(result)

  function copy() {
    const done = (state: 'yes' | 'failed') => { setCopied(state); window.setTimeout(() => setCopied(null), 2000) }
    if (!navigator.clipboard) { done('failed'); return }
    navigator.clipboard.writeText(answer?.text ?? '').then(() => done('yes'), () => done('failed'))
  }

  return (
    <article aria-label="Answer" data-slot="card" className="space-y-3">
      {review && (
        <p role="note" className="flex items-start gap-2 rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          <ShieldAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
          <span><span className="font-semibold">Human review required.</span> A person must check this before it is used.</span>
        </p>
      )}
      {result.status === 'ERROR' && (
        <p role="alert" className="text-sm text-destructive">{result.problem ?? result.status_meaning}</p>
      )}
      {result.stopped_early && (
        <p className="text-sm text-warning">The request stopped early, so this may be incomplete.</p>
      )}

      {!answer ? (
        <p className="text-base text-muted-foreground">No answer was produced.</p>
      ) : noReply ? (
        <p className="text-base text-muted-foreground">
          {result.mode === 'offline'
            ? 'No answer is available for that in demo mode. Try one of the suggested questions, or plain arithmetic.'
            : 'No answer was found.'}
        </p>
      ) : (
        // A short answer ("31", "21 days") is given the size of a headline.
        <p className={cn('max-w-[70ch] break-words whitespace-pre-wrap',
          answer.text.length <= 40 ? 'text-3xl font-semibold tracking-tight' : 'text-[1.1875rem] leading-relaxed')}>{answer.text}</p>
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
        {result.status !== 'HUMAN_REVIEW' && <span className={cn('ml-2 text-xs', line.tone)} data-testid="verification-line">{line.text}</span>}
      </div>
    </article>
  )
}

export function Avatar() {
  return <Artwork art="symbol" className="mt-0.5 hidden w-10 self-start sm:block" />
}
