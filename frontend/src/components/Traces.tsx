// Execution Traces: requests this API server ran and rows read from the
// trace database. Nothing is invented: if no trace exists the view says so.
import { useEffect, useRef, useState } from 'react'
import { cn } from 'cn'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ExecutionView } from '@/components/ExecutionView'
import { LifecycleTimeline, SafetyPanel } from '@/components/Safety'
import { ComplexityPanel } from '@/components/Intelligence'
import { Chip, DataTable, Fold, StatusPill, LoadError, Loading, PageHeader, Panel, useLoad } from '@/components/Shared'
import { getTrace, getTraces, type TraceDetail, type TraceItem } from '@/lib/api'
import { fmtInt, fmtWall, fmtWhen, NOT_RECORDED, traceAsResult, traceOrigin } from '@/lib/dashboard'

function Detail({ id }: { id: string }) {
  const { data, error, loading, reload } = useLoad(() => getTrace(id), [id])
  if (error) return <LoadError title="This trace could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="the trace" />
  if (data.unreadable) return <Panel title="Unreadable record"><p className="text-sm text-warning">{data.message}</p></Panel>
  return <DetailBody detail={data} />
}

function DetailBody({ detail }: { detail: TraceDetail }) {
  const result = traceAsResult(detail)
  const origin = traceOrigin(detail)
  return (
    <div className="space-y-4" data-testid="trace-detail">
      {!!detail.damaged_parts?.length && (
        <p className="rounded-md border border-warning/40 p-2 text-xs text-warning">
          Damaged parts of this stored record were left out: {detail.damaged_parts.join(', ')}.
        </p>
      )}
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

      <div className="grid items-start gap-4 lg:grid-cols-2">
        <Panel title="Safety and verification"><SafetyPanel result={result} /></Panel>

        <Panel title="Execution lifecycle">
          {detail.has_node_runs ? <LifecycleTimeline result={result} />
            : <p className="text-xs text-muted-foreground">Unavailable: this trace has no per-node records, so no lifecycle can be shown.</p>}
        </Panel>
      </div>

      <Panel title="Answer attempts">
        {detail.answer_attempts?.recorded ? (
          <DataTable caption="What each answer attempt did"
            rows={detail.answer_attempts.attempts.map((a) => ({
              attempt: a.attempt, state: a.state.replaceAll('_', ' '), graph: a.graph ?? NOT_RECORDED,
              path: a.path.join(' > '),
              'ended by': a.ended_by ?? '—',
              'failed checks': a.failures.map((x) => `${x.check}: ${x.code}`).join(', ') || '—',
            }))} />
        ) : <p className="text-xs text-muted-foreground">Attempts: {NOT_RECORDED}.</p>}
        {!!detail.answer_attempts?.between_attempts.length && (
          <DataTable caption="Steps taken between answer attempts"
            rows={detail.answer_attempts.between_attempts.map((b) => ({
              'after attempt': b.after_attempt, step: b.kind, state: b.state.replaceAll('_', ' '),
            }))} />
        )}
      </Panel>

      <Fold title="Stored events">
        {detail.events?.recorded ? (
          <details>
            <summary className="cursor-pointer text-sm">{detail.events.items.length} events</summary>
            <DataTable caption="Execution events in order"
              rows={detail.events.items.map((e) => ({
                seq: e.seq ?? null, ms: e.t_ms ?? null, type: e.type ?? null, node: e.kind ?? '—',
              }))} />
          </details>
        ) : <p className="text-xs text-muted-foreground">Events: {NOT_RECORDED}.</p>}
      </Fold>

      <Fold title="Diagnostics">
        {detail.diagnostics
          ? <pre className="overflow-x-auto text-xs">{JSON.stringify(detail.diagnostics, null, 2)}</pre>
          : <p className="text-xs text-muted-foreground">Diagnostics: {NOT_RECORDED}.</p>}
      </Fold>

      <Panel title="Escalations">
        {detail.escalation_list.length ? (
          <DataTable caption="Recorded escalations"
            rows={detail.escalation_list.map((e, i) => ({
              '#': e.n, reason: e.reason, action: e.action,
              state: detail.answer_attempts?.escalations[i]?.state.replaceAll('_', ' ') ?? NOT_RECORDED,
            }))} />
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

      <Fold title="Budget used">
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
      </Fold>

      <Fold title="Resources: estimate and measurement">
        {detail.resources.counts.length
          ? <DataTable caption="Planned counts against measured counts" rows={detail.resources.counts} />
          : <p className="text-xs text-muted-foreground">Planned counts: {NOT_RECORDED} (this trace has no estimate).</p>}
        <p className="text-sm">
          Latency estimate, first attempt:{' '}
          {detail.resources.latency.complete && typeof detail.resources.latency.total_ms === 'number'
            ? fmtWall(detail.resources.latency.total_ms)
            : <span className="text-warning">Not measured</span>}
        </p>
        {!detail.resources.latency.complete && (
          <p className="text-xs text-muted-foreground">
            Not enough real timings. At least {detail.resources.latency.min_samples ?? '?'} real samples of
            each node are needed, and simulated and unlabelled timings are never used.
          </p>
        )}
        {detail.resources.latency_rows.length > 0 && (
          <DataTable caption="Estimated and measured time per node" rows={detail.resources.latency_rows} />
        )}
        <p className="text-xs text-muted-foreground">An estimate is not a measurement and does not change routing.</p>
      </Fold>
    </div>
  )
}

function Row({ item, selected, onPick }: { item: TraceItem; selected: boolean; onPick: () => void }) {
  const origin = traceOrigin(item)
  return (
    <tr tabIndex={0} aria-current={selected ? 'true' : undefined} onClick={onPick} data-trace={item.id}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPick() } }}
      className={cn('cursor-pointer border-t align-middle outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset', selected && 'bg-primary/10')}>
      <td className="py-2.5 pr-3 pl-2 whitespace-nowrap">{fmtWhen(item.at)}</td>
      <td className={cn('pr-3', !origin.real && 'text-scripted')}>{item.source === 'stored' ? 'stored' : item.mode === 'scripted demo' ? 'offline demo' : item.mode ?? 'session'}</td>
      <td className="pr-3"><StatusPill status={item.status} /></td>
      <td className="pr-3">{item.final_graph ?? item.graph ?? '—'}</td>
      <td className="pr-3">{item.level ?? '—'}</td>
      <td className="pr-3">{item.escalations}</td>
      <td className="pr-3">{item.has_node_runs ? item.node_runs : <span className="text-warning">none</span>}</td>
      <td className="pr-3">{fmtWall(item.ms)}</td>
    </tr>
  )
}

export function Traces({ requestId }: { requestId?: string }) {
  const detail = useRef<HTMLDivElement>(null)
  const [before, setBefore] = useState<number | null>(null)
  const list = useLoad(() => getTraces(before), [before])
  const [picked, setPicked] = useState<string | null>(null)
  const asked = requestId ? list.data?.records.find((r) => r.request_id === requestId) : undefined
  useEffect(() => { if (asked) detail.current?.scrollIntoView({ block: 'start' }) }, [asked?.id])
  if (list.error) return <LoadError title="Traces could not be loaded" message={list.error} onRetry={list.reload} />
  if (list.loading || !list.data) return <Loading what="traces" />
  const { persistence, stats, records, page, unreadable = [] } = list.data
  const chosen = records.find((r) => r.id === picked) ?? asked ?? records[0]
  return (
    <div className="space-y-4">
      <PageHeader title="Execution Traces">
        What the backend recorded for each request: the composed graph, every node's status and timing,
        escalations and why it stopped. Question and answer text is never shown here.
      </PageHeader>

      <Panel title="What is stored">
        <p className="text-sm tabular-nums">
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
        {(before !== null || page?.next_before) && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Button size="sm" variant="outline" disabled={before === null} onClick={() => setBefore(null)}>Newest</Button>
            <Button size="sm" variant="outline" disabled={!page?.next_before}
              onClick={() => setBefore(page?.next_before ?? null)}>Older</Button>
            <span className="text-muted-foreground">
              {before === null ? 'Showing the newest traces.' : 'Showing older stored traces.'}
            </span>
          </div>
        )}
      </Panel>

      {requestId && !asked && (
        <p className="rounded-lg border border-warning/40 px-3 py-2 text-sm text-warning">
          The trace for that request is not in this list (traces held in memory are lost when the API restarts).
        </p>
      )}

      {unreadable.length > 0 && (
        <Panel title="Unreadable records">
          <p className="text-sm text-warning">
            {unreadable.length} stored record(s) on this page are damaged and cannot be read:{' '}
            {unreadable.map((u) => u.id).join(', ')}.
          </p>
        </Panel>
      )}

      {records.length === 0 ? (
        <Panel>
          <p className="text-sm text-muted-foreground">
            {persistence.read_failed
              ? 'The trace database could not be read. Press Refresh to try again.'
              : before === null && unreadable.length === 0
              ? 'No trace is available. Nothing has run through this API server since it started, and the trace database holds no rows. Ask a question in the Inference Workspace, then refresh.'
              : 'No readable trace on this page.'}
          </p>
        </Panel>
      ) : (
        <>
          <Panel title="Requests">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[0.8125rem]">
                <caption className="sr-only">Recorded requests. Select one to inspect it.</caption>
                <thead className="text-muted-foreground">
                  <tr>{['When', 'Origin', 'Status', 'Graph', 'Complexity', 'Escalations', 'Node records', 'Wall time']
                    .map((h) => <th key={h} scope="col" className="pr-3 pb-2 font-medium first:pl-2">{h}</th>)}</tr>
                </thead>
                <tbody>
                  {records.map((r) => <Row key={r.id} item={r} selected={r.id === chosen.id} onPick={() => setPicked(r.id)} />)}
                </tbody>
              </table>
            </div>
          </Panel>
          <div ref={detail}><Detail id={chosen.id} /></div>
        </>
      )}
    </div>
  )
}
