import { LoaderCircle } from 'lucide-react'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { isCheckKind, NO_EVIDENCE_MODEL, sourceOf, SOURCE_SHORT } from '@/lib/execution'
import { nodeName } from '@/lib/words'
import { chips, historyProblems, type ChipState, type Progress } from '@/lib/stream'

const SYMBOL: Record<ChipState, string> = { waiting: '·', running: '…', succeeded: '✓', failed: '✕', skipped: '↷' }
const LABEL: Record<ChipState, string> = {
  waiting: 'Pending', running: 'Running', succeeded: 'Passed', failed: 'Failed', skipped: 'Skipped',
}
// Only a check can pass; anything else that finished ran.
const labelOf = (state: ChipState, kind: string) =>
  state === 'succeeded' && !isCheckKind(kind) ? 'Completed' : LABEL[state]
const TONE: Record<ChipState, string> = {
  waiting: 'border-dashed text-muted-foreground',
  running: 'border-primary text-primary',
  succeeded: 'border-success/50 text-success',
  failed: 'border-destructive text-destructive',
  skipped: 'text-warning',
}

// The events of ONE request as they arrived over the stream. Drawn only
// from what the server sent; the answer is NOT here (it comes from the
// final result), and nothing is drawn for an event that did not arrive.
export function LiveProgress({ progress, running, noEvidenceModel = false }: {
  progress: Progress; running: boolean; noEvidenceModel?: boolean
}) {
  const items = chips(progress)
  const problems = running
    ? [...(progress.missing ? [`${progress.missing} event(s) never arrived so far`] : []),
       ...(progress.malformed ? [`${progress.malformed} frame(s) could not be read`] : [])]
    : historyProblems(progress)
  return (
    <section aria-label="Execution events" className="space-y-2 rounded-lg border bg-card p-3 text-xs">
      <p className="flex flex-wrap items-center gap-2 text-sm font-semibold">
        {running && <LoaderCircle className="size-3.5 animate-spin" aria-hidden />}
        {running ? 'Live execution: events as the server sent them' : 'Execution events received'}
      </p>
      {progress.graph
        ? <p>Graph: <span className="font-medium">{progress.graph}</span> · {progress.mode ?? 'composition mode not recorded'}</p>
        : <p className="text-muted-foreground">{running ? 'Waiting for the first event.' : 'No graph was announced.'}</p>}
      {items.length > 0 && (
        <ul className="flex flex-wrap gap-1.5">
          {items.map((chip) => noEvidenceModel && chip.id === 'nli_check' && chip.state === 'failed' ? (
            <li key={chip.id} className="rounded-md border border-warning/60 px-2 py-1 text-warning">
              {nodeName(chip.id)}: {NO_EVIDENCE_MODEL}
            </li>
          ) : (
            <li key={chip.id} className={`rounded-md border px-2 py-1 ${TONE[chip.state]}`}
              title={`${nodeName(chip.id)}: ${labelOf(chip.state, chip.kind)}${chip.added ? ' (added after the plan)' : ''}`}>
              <span aria-hidden>{SYMBOL[chip.state]}</span> {nodeName(chip.id)}
              <span className="sr-only"> {labelOf(chip.state, chip.kind)}</span>
              {chip.attempts > 1 && <span> ×{chip.attempts}</span>}
              {chip.earlier && <span> · earlier attempt: {labelOf(chip.earlier, chip.kind).toLowerCase()}</span>}
              {chip.added && <span> · added</span>}
              {chip.durationMs !== null && <span className="text-muted-foreground"> · {chip.durationMs} ms</span>}
              {chip.source && chip.source !== 'real' && <span className="text-muted-foreground"> · {SOURCE_SHORT[sourceOf(chip.source)]}</span>}
            </li>
          ))}
        </ul>
      )}
      {progress.terminated && (
        <p>Server reports: <span className="font-medium">{progress.terminated.status ?? 'status not recorded'}</span>
          {progress.terminated.reason ? ` (${progress.terminated.reason})` : ''}</p>
      )}
      {problems.length > 0 && (
        <p role="alert" className="rounded-md border border-warning/50 p-2 text-warning">
          {running ? 'Possible gap: ' : 'These events are not a complete record of the execution: '}
          {problems.join('; ')}.
        </p>
      )}
      {progress.log.length > 0 && (
        <Collapsible defaultOpen={running}>
          <CollapsibleTrigger className="text-primary outline-none focus-visible:ring-2 focus-visible:ring-ring">
            Event log ({progress.log.length})
          </CollapsibleTrigger>
          <CollapsibleContent>
            <ol className="mt-1 max-h-56 space-y-0.5 overflow-y-auto font-mono">
              {progress.log.map((line) => (
                <li key={line.seq} className="break-words">
                  <span className="text-muted-foreground">#{line.seq}{line.tMs !== null ? ` · ${line.tMs} ms` : ''} </span>
                  {line.text}
                </li>
              ))}
            </ol>
          </CollapsibleContent>
        </Collapsible>
      )}
      <p className="text-muted-foreground">
        {progress.events} event{progress.events === 1 ? '' : 's'} received · last #{progress.lastSeq}
        {' '}· keep-alive signals {progress.heartbeats} (not events)
        {progress.unknown > 0 && ` · ${progress.unknown} of a type this page does not draw`}
      </p>
    </section>
  )
}
