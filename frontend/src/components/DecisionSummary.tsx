// "How this answer was produced": closed by default, under each answer. It
// draws what lib/decision.ts and lib/execution.ts read from the response and
// decides nothing itself. A value that was not recorded reads "unavailable".
import type { ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'
import { cn } from 'cn'
import { Button } from '@/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import type { QueryResult } from '@/lib/api'
import { decisionSummary } from '@/lib/decision'
import {
  answerOrigin, evidenceUnavailable, fmtMs, SOURCE_SHORT, sourceOf, spanMs, stateLabel, stateOf, STATE_SYMBOL, usageRows,
} from '@/lib/execution'
import { safetyRows } from '@/lib/lifecycle'

const SOURCE_TONE = { real: 'text-success', scripted: 'text-scripted', fake: 'text-scripted', unknown: 'text-muted-foreground' }

function Section({ title, hint, wide, children }: { title: string; hint: string; wide?: boolean; children: ReactNode }) {
  return (
    <section className={cn('min-w-0 space-y-1.5 border-t pt-3 text-sm break-words', wide && 'lg:col-span-2')} data-decision={title}>
      <h3 className="text-sm font-semibold text-primary">
        {title} <span className="ml-1 text-xs font-normal text-muted-foreground">{hint}</span>
      </h3>
      {children}
    </section>
  )
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[8.5rem_minmax(0,1fr)] gap-x-3 text-xs">
      <dt className="text-muted-foreground first-letter:uppercase">{name}</dt>
      <dd>{children}</dd>
    </div>
  )
}

// The recorded runs, in the order the backend wrote them.
function Pathway({ result }: { result: QueryResult }) {
  const runs = result.composition?.runs ?? []
  const noModel = evidenceUnavailable(result)
  if (!runs.length) return <p className="text-xs text-muted-foreground">No component run was recorded.</p>
  return (
    <ol className="flex flex-wrap items-center gap-y-2" aria-label="Execution order">
      {runs.map((run, i) => {
        const state = stateOf(run.status)
        const unavailable = noModel && run.kind === 'nli_check' && run.status === 'failed'
        const source = sourceOf(run.source)
        const newAttempt = i > 0 && (run.attempt ?? 1) !== (runs[i - 1].attempt ?? 1)
        return (
          <li key={i} className="flex items-center">
            {i > 0 && (
              <span aria-hidden={!newAttempt} className={cn('px-1.5 text-xs', newAttempt ? 'text-warning' : 'text-primary')}>
                {newAttempt ? `↻ attempt ${run.attempt}` : '→'}
              </span>
            )}
            <span className={cn('rounded-lg border px-2.5 py-1 text-xs',
              unavailable ? 'border-dashed border-warning/60'
                : state === 'failed' ? 'border-destructive/70'
                  : source === 'scripted' || source === 'fake' ? 'border-dashed border-scripted/60'
                    : state === 'succeeded' ? 'border-success/50' : 'border-dashed')}>
              <span className="font-semibold">{run.label || run.kind}</span>
              <span className={cn('block', unavailable ? 'text-warning' : state === 'failed' ? 'text-destructive' : 'text-muted-foreground')}>
                {unavailable ? 'Unavailable' : `${STATE_SYMBOL[state]} ${stateLabel(state, String(run.kind))}`}
                {!unavailable && <span className={SOURCE_TONE[source]}> {SOURCE_SHORT[source]}</span>}
              </span>
            </span>
          </li>
        )
      })}
    </ol>
  )
}

export function DecisionSummary({ result, question, events, onGraph, onTrace, onExplain }: {
  result: QueryResult; question: string; events?: ReactNode
  onGraph: () => void; onTrace: () => void; onExplain: () => void
}) {
  const d = decisionSummary(result, question, safetyRows(result))
  const runs = result.composition?.runs ?? []
  const usage = usageRows(result)
  const models = usage.filter((u) => u.category !== 'tool')
  const tools = usage.filter((u) => u.category === 'tool')
  const tokens = models.filter((u) => u.tokensIn !== null || u.tokensOut !== null)
  const origin = answerOrigin(result)
  const risk = result.route?.risk
  const span = runs.length ? spanMs(result) : null
  // The same facts as below, in one sentence.
  const failed = runs.filter((r) => r.status === 'failed' && !(r.kind === 'nli_check' && evidenceUnavailable(result))).length
  const retries = d.escalation.count
  const times = retries === 1 ? 'once' : `${retries} times`
  const path = result.graph?.final_name ?? 'No pathway'

  return (
    <Collapsible data-testid="decision-summary">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <CollapsibleTrigger className="group flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm text-muted-foreground outline-none transition-colors hover:border-primary/50 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        How this answer was produced
        <ChevronDown aria-hidden className="size-4 transition-transform group-data-[state=open]:rotate-180 motion-reduce:transition-none" />
      </CollapsibleTrigger>
        <p className="text-xs text-muted-foreground" data-testid="route-line">
          <span className="font-semibold text-primary">{path}</span>
          {retries > 0 && <span className="text-warning">, escalated {times}</span>}
        </p>
      </div>
      <CollapsibleContent className="overflow-hidden data-[state=closed]:animate-collapsible-up data-[state=open]:animate-collapsible-down">
        <div className="surface mt-3 space-y-4 p-5">
          <p className="text-sm" data-testid="plain-summary">
            <span className="font-semibold">{path}</span> handled this request: {runs.length} component run{runs.length === 1 ? '' : 's'} recorded
            {failed > 0 && `, ${failed} failed check${failed === 1 ? '' : 's'}`}
            {retries > 0 && `, escalated ${times}`}. {d.verification.headline}.
          </p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="outline" onClick={onGraph}>View full execution graph</Button>
            <Button size="sm" variant="outline" onClick={onTrace}>View technical trace</Button>
            <Button size="sm" variant="outline" onClick={onExplain}>View routing explanation</Button>
          </div>

          <div className="grid items-start gap-x-8 gap-y-4 lg:grid-cols-2">
            <Section title="Routing decision" hint="Why this path was chosen">
              <p className="font-semibold">{d.pathway.name}{d.pathway.finalName ? ` → ${d.pathway.finalName}` : ''}</p>
              {d.pathway.override && <p className="text-xs font-medium text-destructive">{d.pathway.override}</p>}
              {d.pathway.reasons.length
                ? <ul className="text-xs">{d.pathway.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
                : <p className="text-xs text-muted-foreground">No routing record for this request.</p>}
            </Section>

            <Section title="Safety" hint="Does a person need to check it?">
              <dl className="space-y-1">
                <Fact name="Risk gate">{risk ? `${risk.label}${risk.category ? `, ${risk.category.replaceAll('_', ' ')}` : ''}` : 'unavailable'}</Fact>
                {risk?.reason && <Fact name="Rule that applied">{risk.reason}</Fact>}
                <Fact name="Human review">{result.status === 'HUMAN_REVIEW' ? <span className="font-semibold text-destructive">Required</span> : 'Not required by this result'}</Fact>
                <Fact name="Outcome">{result.status.replaceAll('_', ' ')}. {result.status_meaning}</Fact>
                {result.reason && <Fact name="Ended because">{result.reason.replaceAll('_', ' ')}</Fact>}
              </dl>
            </Section>

            <Section title="Execution graph" hint="What ran, in order" wide>
              <Pathway result={result} />
              {d.notExecuted.length > 0 && <p className="text-xs text-muted-foreground">In the graph but not run: {d.notExecuted.join(', ')}.</p>}
              {d.simulated.length > 0 && (
                <p className="text-xs" data-testid="simulation-note">
                  <span className="font-semibold text-scripted">Simulated:</span> {d.simulated.join(', ')}.{' '}
                  {d.genuine.length > 0 && <><span className="font-semibold text-success">Really executed:</span> {d.genuine.join(', ')}.</>}
                </p>
              )}
            </Section>

            <Section title="Retrieval" hint="What was searched">
              <p className="text-xs"><span className="font-semibold">{d.retrieval.used ? 'Handbook searched.' : 'No search.'}</span> {d.retrieval.text}</p>
              {result.passages.length > 0 && (
                <ul className="space-y-1" aria-label="Passages found">
                  {result.passages.map((p, i) => (
                    <li key={p.id}>
                      <details className="fold text-xs">
                        <summary className="tabular-nums">{d.retrieval.sources[i]}</summary>
                        <p className="mt-1 whitespace-pre-wrap text-muted-foreground">{p.text || 'Passage text is not kept in history.'}</p>
                      </details>
                    </li>
                  ))}
                </ul>
              )}
              {d.retrieval.note && <p className="text-xs text-warning">{d.retrieval.note}</p>}
            </Section>

            <Section title="Model and tools" hint="Where the answer came from">
              <p className={cn('text-xs', origin.tone === 'scripted' && 'text-scripted')} data-origin={origin.tone}>
                {origin.tone === 'scripted' ? 'Response source: scripted demonstration. No model was called.' : origin.text}
              </p>
              <dl className="space-y-1">
                {models.map((u, i) => (
                  <Fact key={`m${i}`} name={u.label}>
                    {u.source === 'real' ? u.model ?? 'model name unavailable' : <span className="text-scripted">simulated, no model call</span>}
                    {u.attempt && u.attempt > 1 ? `, attempt ${u.attempt}` : ''}
                  </Fact>
                ))}
                {tools.map((u, i) => <Fact key={`t${i}`} name={u.label}>local tool, no language model</Fact>)}
                <Fact name="Escalation">{d.escalation.count ? `Escalated ${d.escalation.count} time${d.escalation.count === 1 ? '' : 's'}` : 'Not needed'}</Fact>
              </dl>
              {d.escalation.items.map((x, i) => <p key={`${i}-${x}`} className="text-xs">{x}</p>)}
            </Section>

            <Section title="Verification" hint="What was checked">
              <p className={cn('text-xs font-semibold', d.verification.verified ? 'text-success' : 'text-warning')}>{d.verification.headline}</p>
              <dl className="space-y-1">
                {d.verification.rows.map((x) => <Fact key={x.label} name={x.label}>{x.value}</Fact>)}
              </dl>
              <details className="fold text-xs">
                <summary>{d.limitations.length} limitation{d.limitations.length === 1 ? '' : 's'} of this result</summary>
                <ul className="mt-1 list-disc pl-4">{d.limitations.map((x) => <li key={x}>{x}</li>)}</ul>
              </details>
            </Section>

            <Section title="Technical specifications" hint="Recorded figures">
              <dl className="space-y-1">
                <Fact name="Recorded duration">
                  {span === null ? 'unavailable' : `${fmtMs(span)} across the recorded steps`}
                  {span !== null && d.simulated.length > 0 && ' (not model latency)'}
                </Fact>
                <Fact name="Token usage">
                  {tokens.length
                    ? tokens.map((u) => `${u.label}: ${u.tokensIn ?? 'unavailable'} in, ${u.tokensOut ?? 'unavailable'} out`).join('; ')
                    : 'unavailable: no real model call was recorded'}
                </Fact>
                <Fact name="Resource use">not measured</Fact>
                <Fact name="Graph">
                  {result.graph ? `${result.graph.id}, ${result.composition?.mode ?? 'composition not recorded'}, ${result.composition?.final_nodes.length ?? '?'} nodes, ${runs.length} runs` : 'unavailable'}
                </Fact>
                <Fact name="Input">{d.input.chars} characters, type: {d.input.modality}</Fact>
                <Fact name="Request id"><span translate="no">{result.request_id}</span></Fact>
              </dl>
              {events && (
                <details className="fold text-xs">
                  <summary>Execution events received from the server</summary>
                  <div className="mt-2">{events}</div>
                </details>
              )}
            </Section>
          </div>
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
