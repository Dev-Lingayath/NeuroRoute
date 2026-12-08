// Command Center figures: what is ready and what has actually run. Every figure comes
// from /api/overview, which reuses the Streamlit Overview's functions. A
// zero is a count; a figure with nothing behind it reads "not measured".
import { Button } from '@/components/ui/button'
import { Chip, DataTable, Fold, LoadError, Loading, Panel, StatusPill, useLoad } from '@/components/Shared'
import { getOverview, getTraces, type OriginCounts } from '@/lib/api'
import { componentSource, COMPONENT_LABEL, fmtWall, fmtWhen, NOT_MEASURED } from '@/lib/dashboard'

function Metric({ label, value, note }: { label: string; value: string | number; note?: string }) {
  return (
    <div className="min-w-0 px-4 py-3" data-metric={label}>
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-[1.75rem] leading-tight font-semibold tabular-nums">{value}</p>
      {note && <p className="text-xs text-muted-foreground">{note}</p>}
    </div>
  )
}

// The newest traces the backend holds. Nothing is shown that it did not send.
function Recent() {
  const { data, error } = useLoad(() => getTraces(null))
  const rows = data?.records.slice(0, 5) ?? []
  if (error || !rows.length) return null
  return (
    <Panel title="Recent requests">
      <ul className="divide-y">
        {rows.map((r) => (
          <li key={r.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2 text-sm">
            <span className="w-40 text-muted-foreground tabular-nums">{fmtWhen(r.at)}</span>
            <span className="min-w-40 font-medium">{r.final_graph ?? r.graph ?? 'Graph not recorded'}</span>
            <StatusPill status={r.status} />
            <span className="ml-auto text-xs text-muted-foreground">
              {r.source === 'stored' ? 'stored' : r.mode ?? 'this session'}, {fmtWall(r.ms)}
            </span>
          </li>
        ))}
      </ul>
      <p className="text-xs text-muted-foreground">Open Traces for the full record of each one.</p>
    </Panel>
  )
}

// A horizontal bar per entry, scaled to the largest. No decoration: the
// number is printed on every bar.
function Bars({ counts, label }: { counts: Record<string, number>; label: string }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1])
  const top = Math.max(1, ...entries.map(([, n]) => n))
  if (!entries.length) return <p className="text-xs text-muted-foreground">No request to count.</p>
  return (
    <ul className="space-y-1.5" aria-label={label}>
      {entries.map(([name, n]) => (
        <li key={name} className="text-xs">
          <div className="flex justify-between gap-2"><span className="break-words">{name.replaceAll('_', ' ')}</span><span className="tabular-nums">{n}</span></div>
          <div className="h-1.5 rounded bg-muted"><div className="h-1.5 rounded bg-primary" style={{ width: `${(n / top) * 100}%` }} /></div>
        </li>
      ))}
    </ul>
  )
}

function OriginPanel({ title, note, counts }: { title: string; note: string; counts: OriginCounts }) {
  const key = title.startsWith('This') ? 'session' : 'stored'
  return (
    <Panel title={title}>
      <p className="text-xs text-muted-foreground" data-section={key}>
        {note}. {counts.requests} request{counts.requests === 1 ? '' : 's'}
        {counts.first ? `, ${fmtWhen(counts.first)} to ${fmtWhen(counts.last)}` : ''}.
      </p>
      {counts.requests === 0 ? <p className="text-xs text-muted-foreground">None from this source.</p> : (
        <>
          <div className="grid grid-cols-3 gap-2">
            <Metric label="Escalated" value={counts.escalated} />
            <Metric label="Sent to a person" value={counts.outcomes.HUMAN_REVIEW ?? 0} />
            <Metric label="Accepted" value={counts.outcomes.ACCEPTED ?? 0} />
          </div>
          <p className="text-xs font-medium">Outcomes</p>
          <Bars counts={counts.outcomes} label={`Outcomes, ${title}`} />
          <p className="text-xs font-medium">Routing (final graph)</p>
          <Bars counts={counts.routing} label={`Routing, ${title}`} />
          {counts.without_node_runs > 0 && (
            <p className="text-xs text-warning">{counts.without_node_runs} without per-node records (stored before they existed).</p>
          )}
        </>
      )}
    </Panel>
  )
}

export function OverviewView() {
  const { data, error, loading, reload } = useLoad(getOverview)
  if (error) return <LoadError title="The overview could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="the overview" />
  // An API started before per-source counts existed lacks them. Say so
  // rather than draw a page with mixed or missing numbers.
  if (!data.combined || !data.requests?.by_origin?.stored?.outcomes)
    return <LoadError title="This API is older than the Overview" message="The server did not send per-source outcome counts." onRetry={reload} />
  const { requests, readiness } = data
  const origins = requests.by_origin
  const timing = Object.entries(data.latency.by_origin)
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold">What has actually run</h2>
          <p className="text-sm text-muted-foreground">
            {data.mode === 'live' ? 'Live mode.' : 'Offline demonstration: model replies are scripted.'} Nothing here is an estimate.
          </p>
        </div>
        <Button size="sm" variant="outline" onClick={reload}>Refresh</Button>
      </div>

      <div className="surface grid divide-y sm:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-y-0" data-section="headline">
        <Metric label="Components real and available" value={`${readiness.real} of ${readiness.total}`} />
        <Metric label="Requests recorded" value={requests.total} note="this session and stored, together" />
        <Metric label="Escalated to a stronger step" value={data.combined.escalated} note="both sources" />
        <Metric label="Flagged for a person" value={data.combined.outcomes.HUMAN_REVIEW ?? 0} note="both sources" />
      </div>

      <Recent />

      <Fold title={`Component readiness: ${readiness.real} of ${readiness.total} real and available`}>
        <p className="text-xs text-muted-foreground">The rest are scripted, mocked, off, unavailable or not built. See Components for the detail.</p>
        <ul className="grid gap-1 sm:grid-cols-2">
          {readiness.rows.map((r) => {
            const s = componentSource(r.source)
            return (
              <li key={r.component} className="flex flex-wrap items-center gap-2 text-xs" data-readiness={s}>
                <Chip tone={s === 'real' ? 'border-success/50 text-success' : s === 'unavailable' ? 'border-destructive/50 text-destructive' : 'text-muted-foreground'}>{COMPONENT_LABEL[s]}</Chip>
                <span className="font-medium">{r.component}</span>
              </li>
            )
          })}
        </ul>
      </Fold>

      <Fold title="Detailed figures: sources, outcomes, routing and timing">
      <Panel title="Requests">
        <div className="grid gap-2 sm:grid-cols-3">
          <Metric label="This API session" value={origins['this session'].requests} note="in memory, lost on restart" />
          <Metric label="Stored in the trace database" value={origins.stored.requests} note="read-only, latest rows" />
          <Metric label="Combined total" value={requests.total} note="both sources together" />
        </div>
        <p className="text-xs text-muted-foreground">{requests.session_note} {requests.stored_note}</p>
        <p className="text-xs text-muted-foreground">
          Time window — session: {origins['this session'].first ? `${fmtWhen(origins['this session'].first)} to ${fmtWhen(origins['this session'].last)}` : 'no request yet'}
          {' · '}stored: {origins.stored.first ? `${fmtWhen(origins.stored.first)} to ${fmtWhen(origins.stored.last)}` : 'no stored rows'}.
          The two are different data sources and are not one history.
        </p>
      </Panel>

      {requests.total === 0 ? (
        <Panel><p className="text-sm text-muted-foreground">No request has run in this session and no trace is stored, so there are no outcomes, routing or latency to show. Ask a question in the Inference Workspace, then refresh.</p></Panel>
      ) : (
        <>
          <div className="grid gap-4 md:grid-cols-2">
            <OriginPanel title="This API session" note="in memory; lost when the API restarts" counts={origins['this session']} />
            <OriginPanel title="Stored in the trace database" note="read from the database, latest rows" counts={origins.stored} />
          </div>
          <Panel title="Combined (both sources together)">
            <p className="text-xs text-warning">{data.combined.label}</p>
            <div className="grid gap-2 sm:grid-cols-4" data-section="combined">
              <Metric label="Escalated (combined)" value={data.combined.escalated} />
              <Metric label="Ended unverified (combined)" value={data.combined.outcomes.RETURNED_UNVERIFIED ?? 0} />
              <Metric label="Sent to a person (combined)" value={data.combined.outcomes.HUMAN_REVIEW ?? 0} />
              <Metric label="Accepted (combined)" value={data.combined.outcomes.ACCEPTED ?? 0} note={(data.combined.outcomes.ACCEPTED ?? 0) === 0 ? 'none can be: no reliability data' : undefined} />
            </div>
          </Panel>
          <Panel title="Latency">
            {timing.length ? (
              <DataTable caption="Request wall time by data source" rows={timing.map(([src, t]) => ({
                source: src, 'requests timed': t.n, fastest: fmtWall(t.min), median: fmtWall(t.median), slowest: fmtWall(t.max) }))} />
            ) : <p className="text-sm text-warning">{NOT_MEASURED}: no trace recorded a wall time.</p>}
            <p className="text-xs text-muted-foreground">{data.latency.note}</p>
          </Panel>
          <Panel title="Node timing evidence">
            {data.node_timing.rows.length ? (
              <DataTable caption="Node timings by kind of component" rows={data.node_timing.rows} />
            ) : <p className="text-sm text-warning">{NOT_MEASURED}: no node record has a timing yet.</p>}
            <p className="text-xs text-muted-foreground">
              Only real components, and only once there are {data.node_timing.min_real_samples} timings, count toward a latency
              estimate. Scripted and fake timings are shown for transparency and are never model latency.
            </p>
          </Panel>
        </>
      )}

      </Fold>

      <Panel title="Measured and not measured">
        <DataTable caption="Which measurements exist" rows={data.measured} />
      </Panel>
    </div>
  )
}
