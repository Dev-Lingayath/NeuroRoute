// Execution Traces: requests this API server ran and rows read from the
// trace database. Nothing is invented: if no trace exists the view says so.
import { useState } from 'react'
import { cn } from 'cn'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ExecutionView } from '@/components/ExecutionView'
import { LifecycleTimeline, SafetyPanel } from '@/components/Safety'
import { ComplexityPanel } from '@/components/Intelligence'
import { Chip, DataTable, LoadError, Loading, PageHeader, Panel, useLoad } from '@/components/Shared'
import { getTrace, getTraces, type TraceDetail, type TraceItem } from '@/lib/api'
import { fmtInt, fmtWall, fmtWhen, NOT_RECORDED, traceAsResult, traceOrigin } from '@/lib/dashboard'

function Detail({ id }: { id: string }) {
  const { data, error, loading, reload } = useLoad(() => getTrace(id), [id])
  if (error) return <LoadError title="This trace could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="the trace" />
  return <DetailBody detail={data} />
}

function DetailBody({ detail }: { detail: TraceDetail }) {
  const result = traceAsResult(detail)
  const origin = traceOrigin(detail)
  return (
    <div className="space-y-4" data-testid="trace-detail">
      <Panel title="Request">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <Badge variant="outline">{detail.status.replaceAll('_', ' ')}</Badge>
          <span className="text-muted-foreground">{detail.status_meaning}</span>
        </div>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
          <dt className="text-muted-foreground">Request id</dt><dd className="break-all">{detail.request_id}</dd>
          <dt className="text-muted-foreground">Origin</dt>
          <dd className={origin.real ? '' : 'text-warning'}>{origin.text}</dd>
          <dt className="text-muted-foreground">When</dt><dd>{fmtWhen(detail.at)}</dd>
          <dt className="text-muted-foreground">Input</dt>
          <dd>{detail.input_chars === null ? NOT_RECORDED : `${detail.input_chars} characters`}
            <span className="text-muted-foreground"> (the text is not shown here)</span></dd>
          <dt className="text-muted-foreground">Ended because</dt><dd>{detail.reason ?? NOT_RECORDED}</dd>
          <dt className="text-muted-foreground">Wall time</dt><dd>{fmtWall(detail.ms)}</dd>
          <dt className="text-muted-foreground">Model calls</dt><dd>{fmtInt(detail.model_calls)}</dd>
          {detail.high_risk_outcome && (<><dt className="text-muted-foreground">High-risk outcome</dt>
            <dd className="text-destructive">{detail.high_risk_outcome}</dd></>)}
        </dl>
      </Panel>

      <Panel title="Complexity and routing">
        {detail.route ? <ComplexityPanel result={result} />
          : <p className="text-sm text-muted-foreground">No routing decision was recorded for this trace.</p>}
        {detail.route?.risk && (
          <p className="text-xs text-muted-foreground">
            Risk: <span className={detail.route.risk.label.toLowerCase().startsWith('high') ? 'text-destructive' : ''}>
              {detail.route.risk.label}</span>{detail.route.risk.category ? ` (${detail.route.risk.category})` : ''}
          </p>
        )}
      </Panel>

      <Panel title="Graph and node records">
        {!detail.has_node_runs && (
          <p className="rounded-md border border-warning/40 p-2 text-xs text-warning">
            This trace was stored before per-node records existed, so no node timeline can be drawn.
            Only what it recorded is shown.
          </p>
        )}
        <ExecutionView result={result} />
      </Panel>

      <Panel title="Safety and verification"><SafetyPanel result={result} /></Panel>

      <Panel title="Execution lifecycle">
        {detail.has_node_runs ? <LifecycleTimeline result={result} />
          : <p className="text-xs text-muted-foreground">Unavailable: this trace has no per-node records, so no lifecycle can be shown.</p>}
      </Panel>

      <Panel title="Escalations">
        {detail.escalation_list.length ? (
          <DataTable caption="Recorded escalations"
            rows={detail.escalation_list.map((e) => ({ '#': e.n, reason: e.reason, action: e.action }))} />
        ) : <p className="text-xs text-muted-foreground">No escalation was recorded.</p>}
      </Panel>

      <Panel title="Recomposition decisions">
        {detail.recomposition.length ? (
          <>
            <DataTable caption="How the path was reconsidered after a failure" rows={detail.recomposition} />
            <p className="text-xs text-muted-foreground">
              Each row is one decision by the planner. Estimated latency played no part.
            </p>
          </>
        ) : <p className="text-xs text-muted-foreground">
          None recorded: the first path was kept, or this trace predates them.</p>}
      </Panel>

      <Panel title="Budget used">
        <ul className="space-y-1.5 text-sm">
          {detail.budget.map((b) => (
            <li key={b.limit}>
              <div className="flex justify-between text-xs">
                <span>{b.limit}</span>
                <span className="text-muted-foreground">
                  {b.used === null ? `${NOT_RECORDED} (allowed ${b.allowed})` : `${Number(b.used.toPrecision(4))} of ${b.allowed}`}
                </span>
              </div>
              {b.share !== null && (
                <div className="h-1.5 rounded bg-muted" role="progressbar" aria-label={b.limit}
                  aria-valuenow={Math.round(b.share * 100)} aria-valuemin={0} aria-valuemax={100}>
                  <div className={cn('h-1.5 rounded', b.share >= 1 ? 'bg-destructive' : 'bg-primary')}
                    style={{ width: `${Math.min(100, b.share * 100)}%` }} />
                </div>
              )}
            </li>
          ))}
        </ul>
      </Panel>

      <Panel title="Resources: estimate and measurement">
        {detail.resources.counts.length
          ? <DataTable caption="Planned counts against measured counts" rows={detail.resources.counts} />
          : <p className="text-xs text-muted-foreground">Planned counts: {NOT_RECORDED} (this trace has no estimate).</p>}
        <p className="text-sm">
          Latency estimate, first attempt:{' '}
          {detail.resources.latency.complete && typeof detail.resources.latency.total_ms === 'number'
            ? fmtWall(detail.resources.latency.total_ms)
            : <span className="text-warning">NOT MEASURED</span>}
        </p>
        {!detail.resources.latency.complete && (
          <p className="text-xs text-muted-foreground">
            Not enough real timings. At least {detail.resources.latency.min_samples ?? '?'} real samples of
            each node are needed, and scripted, fake and unlabelled timings are never used.
          </p>
        )}
        {detail.resources.latency_rows.length > 0 && (
          <DataTable caption="Estimated and measured time per node" rows={detail.resources.latency_rows} />
        )}
        <p className="text-xs text-muted-foreground">An estimate is not a measurement and does not change routing.</p>
      </Panel>
    </div>
  )
}

function Row({ item, selected, onPick }: { item: TraceItem; selected: boolean; onPick: () => void }) {
  const origin = traceOrigin(item)
  return (
    <tr tabIndex={0} aria-selected={selected} onClick={onPick} data-trace={item.id}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPick() } }}
      className={cn('cursor-pointer border-t align-top hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring', selected && 'bg-muted')}>
      <td className="py-1.5 pr-3 whitespace-nowrap">{fmtWhen(item.at)}</td>
      <td className={cn('pr-3', !origin.real && 'text-warning')}>{item.source === 'stored' ? 'stored' : item.mode ?? 'session'}</td>
      <td className="pr-3">{item.status.replaceAll('_', ' ')}</td>
      <td className="pr-3">{item.final_graph ?? item.graph ?? '—'}</td>
      <td className="pr-3">{item.level ?? '—'}</td>
      <td className="pr-3">{item.escalations}</td>
      <td className="pr-3">{item.has_node_runs ? item.node_runs : <span className="text-warning">none</span>}</td>
      <td className="pr-3">{fmtWall(item.ms)}</td>
    </tr>
  )
}

export function Traces() {
  const list = useLoad(getTraces)
  const [picked, setPicked] = useState<string | null>(null)
  if (list.error) return <LoadError title="Traces could not be loaded" message={list.error} onRetry={list.reload} />
  if (list.loading || !list.data) return <Loading what="traces" />
  const { persistence, stats, records } = list.data
  const chosen = records.find((r) => r.id === picked) ?? records[0]
  return (
    <div className="space-y-4">
      <PageHeader title="Execution Traces">
        What the backend recorded for each request: the composed graph, every node's status and timing,
        escalations and why it stopped. Question and answer text is never shown here.
      </PageHeader>

      <Panel title="What is stored">
        <p className="text-sm">
          {persistence.session_records} from this API session · {persistence.stored_records} read from the trace database
        </p>
        <p className="text-xs text-muted-foreground">{persistence.session_note}</p>
        <p className="text-xs text-muted-foreground">{persistence.stored_note}</p>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <Button size="sm" variant="outline" onClick={list.reload}>Refresh</Button>
          <Chip>{stats.requests} requests</Chip>
          {Object.entries(stats.by_status).map(([k, v]) => <Chip key={k}>{k.replaceAll('_', ' ')}: {v}</Chip>)}
          <Chip>{stats.escalated} escalated</Chip>
          {stats.without_node_runs > 0 && (
            <Chip tone="border-warning/60 text-warning">{stats.without_node_runs} without node records</Chip>
          )}
        </div>
      </Panel>

      {records.length === 0 ? (
        <Panel>
          <p className="text-sm text-muted-foreground">
            No trace is available. Nothing has run through this API server since it started, and the trace
            database holds no rows. Ask a question in Conversation, then refresh.
          </p>
        </Panel>
      ) : (
        <>
          <Panel title="Requests">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <caption className="sr-only">Recorded requests. Select one to inspect it.</caption>
                <thead className="text-muted-foreground">
                  <tr>{['When', 'Origin', 'Status', 'Graph', 'Complexity', 'Escalations', 'Node records', 'Wall time']
                    .map((h) => <th key={h} scope="col" className="pr-3 pb-1 font-medium">{h}</th>)}</tr>
                </thead>
                <tbody>
                  {records.map((r) => <Row key={r.id} item={r} selected={r.id === chosen.id} onPick={() => setPicked(r.id)} />)}
                </tbody>
              </table>
            </div>
          </Panel>
          <Detail id={chosen.id} />
        </>
      )}
    </div>
  )
}
