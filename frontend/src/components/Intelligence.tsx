import type { ReactNode } from 'react'
import { ChevronRight, Info, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { SafetyPanel } from '@/components/Safety'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { QueryResult, ServerStatus } from '@/lib/api'
import {
  complexityView, evidenceUnavailable, fmtMs, fmtScore, NO_EVIDENCE_MODEL, passageViews, retrievalRun, SOURCE_LABEL, SOURCE_SHORT, spanMs, usageRows,
  type NeedView,
} from '@/lib/execution'

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <Card className="gap-3 py-4">
      <CardHeader className="px-4">
        <CardTitle className="flex items-center gap-1.5 text-sm font-semibold">
          {title}
          {hint && (
            <Tooltip>
              <TooltipTrigger aria-label={hint}><Info className="size-3.5" /></TooltipTrigger>
              <TooltipContent className="max-w-60">{hint}</TooltipContent>
            </Tooltip>
          )}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-2.5 px-4 text-sm leading-relaxed break-words">{children}</CardContent>
    </Card>
  )
}

function Row({ name, value }: { name: string; value: ReactNode }) {
  return (
    <div className="flex justify-between gap-3">
      <span className="text-muted-foreground">{name}</span>
      <span className="text-right">{value}</span>
    </div>
  )
}

const Empty = ({ children }: { children: ReactNode }) => (
  <p className="text-xs leading-relaxed text-muted-foreground">{children}</p>
)

// Backend wording, unchanged. Long explanations start folded.
function Explain({ title, text }: { title: string; text: string }) {
  return text.length <= 60 ? <Empty>{text}</Empty> : <Fold title={title}><Empty>{text}</Empty></Fold>
}

const count = (value: number | null) => value ?? 'not recorded'

function Fold({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Collapsible>
      <CollapsibleTrigger className="group flex w-full items-center gap-1 rounded text-left text-xs text-primary outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <ChevronRight aria-hidden className="size-3.5 transition-transform group-data-[state=open]:rotate-90" />
        {title}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 space-y-2">{children}</CollapsibleContent>
    </Collapsible>
  )
}

const needText = (n: NeedView) => (
  <span>
    {n.label}
    {n.uncertain && <span className="text-warning"> · uncertain</span>}
  </span>
)

// The estimator's own record of why it chose a level. Heuristic and not
// calibrated: the backend's own words for confidence and accuracy are shown.
export function ComplexityPanel({ result }: { result: QueryResult }) {
  const view = complexityView(result)
  if (!view) return <Empty>No complexity estimate was recorded for this request (an older backend does not send one).</Empty>
  const cues = [...view.reasoning.cues, ...view.retrieval.cues]
  return (
    <div className="space-y-2.5">
      {result.route?.risk?.label.toLowerCase().startsWith('high') && result.graph?.id === 'safe' ? (
        <>
          <p className="rounded-md border border-destructive/50 bg-destructive/10 p-2 text-destructive">
            Safety gate override: rated high risk, so the safety path was taken instead of the path its complexity would suggest.
            {retrievalRun(result) && ' The safety path runs its configured handbook search whatever the Documents label says.'}
          </p>
          <Row name="Complexity (overridden by the safety gate)" value={view.levelText} />
        </>
      ) : <Row name="Complexity" value={view.levelText} />}
      <Row name="Reasoning" value={needText(view.reasoning)} />
      <Row name="Documents" value={needText(view.retrieval)} />
      <Row name="Calculator tool" value={view.tool === null ? 'not recorded' : view.tool ? 'needed' : 'not needed'} />
      {cues.length > 0 && <Empty>Cues that matched: {cues.join(', ')}</Empty>}
      {view.uncertain.length > 0 && (
        <Empty>Uncertain about: {view.uncertain.join(', ')}. This is a flag, not a probability, and it does not change the route.</Empty>
      )}
      {view.truncated && <Empty>The question was long, so only the start was analysed.</Empty>}
      <Row name="Estimator" value={view.statusText} />
      <Row name="Calibrated confidence" value={<span className="text-warning">{view.confidence}</span>} />
      <Row name="Classification accuracy" value={<span className="text-warning">{view.accuracy}</span>} />
      {view.features.length > 0 && (
        <Fold title={`Features counted (${view.features.length})`}>
          <dl className="grid grid-cols-[1fr_auto] gap-x-3 text-xs">
            {view.features.map((f) => (
              <div key={f.name} className="contents"><dt className="text-muted-foreground">{f.name}</dt><dd>{f.count}</dd></div>
            ))}
          </dl>
        </Fold>
      )}
    </div>
  )
}

// One line per model or tool that actually ran. Tokens appear only for a
// real component: a scripted reply's 0 is not a measurement.
export function UsagePanel({ result }: { result: QueryResult }) {
  const rows = usageRows(result)
  if (!rows.length) return null
  return (
    <div className="space-y-2 border-t pt-2.5">
      <p className="text-xs font-semibold text-muted-foreground">Components that ran</p>
      {rows.map((row, index) => (
        <div key={`${row.node}#${index}`} className="rounded-md border bg-muted p-2 text-xs">
          <p className="font-medium">
            {row.label}{row.attempt !== null && rows.some((o) => o.node === row.node && o !== row) ? ` (attempt ${row.attempt})` : ''}
            <span className={row.source === 'real' ? 'text-success' : 'text-warning'}> · {SOURCE_SHORT[row.source]}</span>
          </p>
          <p className="text-muted-foreground">{SOURCE_LABEL[row.source]}</p>
          {row.category !== 'tool' && <p>Model: {row.model ?? 'not recorded'}{row.source !== 'real' && row.model ? ' (a label, no model ran)' : ''}</p>}
          <p>Tokens: {row.tokensIn !== null || row.tokensOut !== null
            ? `${row.tokensIn ?? 'not recorded'} in · ${row.tokensOut ?? 'not recorded'} out` : row.tokensNote}</p>
          <p>Time: {fmtMs(row.durationMs)} <span className="text-muted-foreground">({row.latencyNote})</span></p>
          {row.cached !== null && <p>{row.cached ? 'Replayed from the local cache' : 'Not from the cache'}</p>}
        </div>
      ))}
      <Row name="Recorded span" value={fmtMs(spanMs(result))} />
    </div>
  )
}

interface Props { result: QueryResult | null; status: ServerStatus | null; checking: boolean; onRetry: () => void }

export function Intelligence({ result, status, checking, onRetry }: Props) {
  const none = <Empty>Nothing yet. Ask a question.</Empty>
  const risk = result?.route?.risk
  return (
    <div className="space-y-4 p-4">
      <Section title="Routing" hint="Classification uses keyword rules. It is not a trained classifier.">
        {result?.graph ? (
          <>
            <Row name="Graph" value={result.graph.final_id === result.graph.id
              ? result.graph.name : `${result.graph.name} → ${result.graph.final_name}`} />
            <Row name="Composition" value={result.composition?.mode ?? 'not recorded'} />
            <ComplexityPanel result={result} />
          </>
        ) : result ? <Empty>This request was not routed.</Empty> : none}
        <Empty>Keyword-rule based classification, not a trained classifier.</Empty>
      </Section>

      <Section title="Safety and verification" hint="What the backend recorded about risk, evidence and verification. Unavailable is never a pass.">
        {result ? <SafetyPanel result={result} /> : none}
      </Section>

      <Section title="Risk">
        {risk ? (
          <>
            <Row name="Rating" value={<span className={risk.label.toLowerCase().startsWith('high') ? 'font-semibold text-destructive' : ''}>{risk.label}</span>} />
            {risk.category && <Row name="Category" value={risk.category} />}
            {risk.reason && <Explain title="Why this rating" text={risk.reason} />}
          </>
        ) : result ? <Empty>No risk rating was recorded.</Empty> : none}
      </Section>

      <Section title="Model">
        <Row name="Backend" value={status ? 'Connected'
          : checking ? 'Checking' : <span className="text-destructive">Disconnected</span>} />
        <Row name="Mode" value={status ? status.mode : 'Unknown'} />
        <Row name="Configuration" value={!status ? 'Unavailable'
          : status.mode === 'live' ? status.model : 'none (scripted)'} />
        {!status && !checking && (
          <Button size="sm" variant="outline" onClick={onRetry}><RefreshCw aria-hidden /> Retry connection</Button>
        )}
        {status?.limits && (
          <Row name="Attempts today" value={`${status.limits.attempts_today ?? 'unknown'} of ${status.limits.daily_cap}`} />
        )}
        {result?.usage ? (
          <>
            <Row name="New API replies" value={count(result.usage.new_replies)} />
            <Row name="Cache hits" value={count(result.usage.cache_hits)} />
            <Row name="Attempts (retries)" value={`${count(result.usage.attempts)} (${count(result.usage.retries)})`} />
          </>
        ) : result?.mode === 'offline' && <Empty>No API usage: offline mode calls nothing.</Empty>}
        {result && <UsagePanel result={result} />}
      </Section>

      <Section title="Checks">
        {result?.checks.length ? (
          result.checks.map((check) => {
            const noModel = check.name === 'nli' && evidenceUnavailable(result)
            const noStep = check.name === 'verifier' && check.status === 'n/a' && !!result.composition &&
              !(result.composition.final_nodes ?? result.composition.nodes).some((n) => n.kind === 'verify')
            return (
              <div key={check.name}>
                <Row name={check.name} value={<span className={!noModel && check.status === 'fail' ? 'text-destructive' : check.status === 'pass' ? '' : 'text-warning'}>
                  {noModel ? NO_EVIDENCE_MODEL : noStep ? 'Not part of this route.'
                    : check.status === 'pass' ? 'passed' : check.status === 'fail' ? 'FAILED' : check.status}
                </span>} />
                {check.reason && !noStep && <Explain title="Reason" text={check.reason} />}
              </div>
            )
          })
        ) : result ? <Empty>No checks ran.</Empty> : none}
        {result?.reliability_text && <Explain title="Reliability data" text={result.reliability_text} />}
      </Section>

      <Section title="Execution">
        {result ? (
          <>
            {result.reason && <Row name="Ended because" value={result.reason} />}
            <Row name="Escalations" value={result.escalations.length} />
            <Row name="Trace saved" value={result.trace_saved ? 'yes' : 'no'} />
            <Fold title={`Steps (${result.steps.length})`}>
              {result.steps.map((step) => (
                <div key={step.n} className="text-xs">
                  <span className="text-muted-foreground">{step.n}. </span>{step.node}
                  {step.model && <span className="text-muted-foreground"> · {step.model}</span>}
                  {step.cached && <span className="text-muted-foreground"> · cached</span>}
                  {step.note && <p className="text-muted-foreground">{step.note}</p>}
                </div>
              ))}
            </Fold>
          </>
        ) : none}
      </Section>

      <Section title="Retrieved passages (not verified citations)">
        {result?.passages.length ? (
          <>
            {retrievalRun(result) && (
              <Empty>
                Search: {retrievalRun(result)?.status} · {fmtMs(retrievalRun(result)?.ms)} · source{' '}
                {retrievalRun(result)?.source ?? 'unknown'}
              </Empty>
            )}
            <Fold title={`Show ${result.passages.length} passages`}>
              {passageViews(result).map((passage, index) => (
                <div key={passage.id} className="rounded-md border bg-muted p-2 text-xs">
                  <p className="font-medium">#{index + 1} · {passage.id} · {passage.title}</p>
                  <p className="text-muted-foreground">
                    Cosine similarity {fmtScore(passage.similarity)} · distance {fmtScore(passage.distance)}
                    {' '}(similarity = 1 − distance)
                  </p>
                  <p className="mt-1 whitespace-pre-wrap text-muted-foreground">{passage.text}</p>
                </div>
              ))}
              <Empty>These were found by search. A high similarity does not mean a passage answers the question, and nothing confirms the answer is based on them.</Empty>
            </Fold>
          </>
        ) : result ? <Empty>No passages were retrieved.</Empty> : none}
      </Section>
    </div>
  )
}
