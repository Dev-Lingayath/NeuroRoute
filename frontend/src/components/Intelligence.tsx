import type { ReactNode } from 'react'
import { ChevronRight, Info, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { QueryResult, ServerStatus } from '@/lib/api'

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <Card className="gap-3 py-4">
      <CardHeader className="px-4">
        <CardTitle className="flex items-center gap-1.5 text-xs font-semibold tracking-wider text-muted-foreground uppercase">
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
        <ChevronRight className="size-3.5 transition-transform group-data-[state=open]:rotate-90" />
        {title}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 space-y-2">{children}</CollapsibleContent>
    </Collapsible>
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
            <Row name="Reasoning" value={result.route?.reasoning?.label ?? 'not recorded'} />
            <Row name="Documents" value={result.route?.retrieval?.label ?? 'not recorded'} />
          </>
        ) : result ? <Empty>This request was not routed.</Empty> : none}
        <Empty>Keyword-rule based classification, not a trained classifier.</Empty>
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
          <Button size="sm" variant="outline" onClick={onRetry}><RefreshCw /> Retry connection</Button>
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
      </Section>

      <Section title="Checks">
        {result?.checks.length ? (
          result.checks.map((check) => (
            <div key={check.name}>
              <Row name={check.name} value={<span className={check.status === 'fail' ? 'text-destructive' : check.status === 'pass' ? '' : 'text-warning'}>
                {check.status === 'pass' ? 'passed' : check.status === 'fail' ? 'FAILED' : check.status}
              </span>} />
              {check.reason && <Explain title="Reason" text={check.reason} />}
            </div>
          ))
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
          <Fold title={`Show ${result.passages.length} passages`}>
            {result.passages.map((passage) => (
              <div key={passage.id} className="rounded-md border bg-muted p-2 text-xs">
                <p className="font-medium">{passage.id} · {passage.title}</p>
                <p className="mt-1 whitespace-pre-wrap text-muted-foreground">{passage.text}</p>
              </div>
            ))}
            <Empty>These were found by search. Nothing confirms the answer is based on them.</Empty>
          </Fold>
        ) : result ? <Empty>No passages were retrieved.</Empty> : none}
      </Section>
    </div>
  )
}
