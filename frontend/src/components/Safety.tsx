// Safety and verification, and the execution lifecycle, of one request.
// Everything is read from the backend response; a missing record is shown
// as unavailable, never filled in.
import { cn } from 'cn'
import { DISPOSITION_LABEL, safetyRows, timeline, type Disposition } from '@/lib/lifecycle'
import { fmtMs, SOURCE_SHORT } from '@/lib/execution'
import type { QueryResult } from '@/lib/api'
import { plain, reasonText, statusWord } from '@/lib/words'

const TONE: Record<Disposition, string> = {
  passed: 'border-success/50 text-success',
  failed: 'border-destructive/60 text-destructive',
  skipped: 'text-muted-foreground',
  unavailable: 'border-warning/60 text-warning',
  not_measured: 'border-warning/60 text-warning',
  human_review: 'border-destructive/60 bg-destructive/10 text-destructive',
  info: 'text-muted-foreground',
}

export function SafetyPanel({ result }: { result: QueryResult }) {
  const rows = safetyRows(result)
  return (
    <ul className="space-y-2" aria-label="Safety and verification" data-testid="safety-panel">
      {rows.map((row) => (
        <li key={row.id} className="space-y-0.5 text-sm" data-row={row.id} data-disposition={row.disposition}>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-muted-foreground">{row.label}</span>
            <span className={cn('rounded-full border px-2 py-0.5 text-xs font-medium', TONE[row.disposition])}>
              {row.badge ?? DISPOSITION_LABEL[row.disposition]}
            </span>
          </div>
          <p className="break-words">{row.id === 'final' ? statusWord(result.status) : plain(row.value)}</p>
          {row.detail && (
            <p className="text-xs break-words text-muted-foreground">
              {row.id === 'final'
                ? [plain(result.status_meaning), result.reason ? `Ended because: ${reasonText(result.reason)}` : null].filter(Boolean).join(' · ')
                : plain(row.detail)}
            </p>
          )}
        </li>
      ))}
      <li className="text-xs text-muted-foreground">
        Skipped or unavailable checks are not passes. This is not a safety guarantee.
      </li>
    </ul>
  )
}

const KIND_MARK: Record<string, string> = {
  plan: '◇', node: '●', escalation: '↻', recomposition: '⟳', human_review: '⚑', end: '■',
}

export function LifecycleTimeline({ result }: { result: QueryResult }) {
  const events = timeline(result)
  return (
    <ol className="space-y-2" aria-label="Execution lifecycle" data-testid="lifecycle">
      {events.map((ev) => (
        <li key={ev.key} data-event={ev.kind} data-status={ev.status ?? ''}
          className={cn('grid grid-cols-[1.25rem_1fr] gap-2 text-sm', ev.kind === 'human_review' && 'text-destructive')}>
          <span aria-hidden className="text-center text-muted-foreground">{KIND_MARK[ev.kind]}</span>
          <div>
            <p>
              <span className="font-medium">{ev.kind === 'end' ? `Ended: ${statusWord(result.status)}` : ev.title}</span>
              {ev.status && <span className={cn('ml-2 text-xs', ev.statusText ? 'text-warning' : ev.status === 'failed' ? 'text-destructive' : 'text-muted-foreground')}>{ev.statusText ?? ev.status}</span>}
              {ev.source && ev.source !== 'real' && <span className="ml-2 text-xs text-muted-foreground">{SOURCE_SHORT[ev.source as keyof typeof SOURCE_SHORT] ?? ev.source}</span>}
            </p>
            {ev.detail && <p className="text-xs break-words text-muted-foreground">{plain(ev.detail)}</p>}
            {ev.startMs !== null && (
              <p className="text-xs text-muted-foreground">+{fmtMs(ev.startMs)}{ev.durationMs !== null ? `, took ${fmtMs(ev.durationMs)}` : ''}</p>
            )}
          </div>
        </li>
      ))}
    </ol>
  )
}
