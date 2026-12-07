// The graph the backend composed and ran for the latest request, drawn from
// result.composition only. A node's colour is the status of a record the
// backend wrote. Nothing is inferred, animated or simulated here.
import { useState, type ReactNode } from 'react'
import { cn } from 'cn'
import { Badge } from '@/components/ui/badge'
import type { QueryResult } from '@/lib/api'
import {
  buildExecutionGraph, CATEGORY_LABEL, fmtMs, SOURCE_LABEL, SOURCE_NOTE, SOURCE_SHORT,
  sourceOf, spanMs, stateOf, STATE_LABEL, STATE_SYMBOL, stateCounts, summaryPairs, timeline,
  type ExecGraph, type ExecNode, type NodeState, type SourceKind,
} from '@/lib/execution'

const W = 156, H = 62, GAP_X = 52, GAP_Y = 22, PAD = 14

const STATE_STYLE: Record<NodeState, string> = {
  succeeded: 'stroke-emerald-500 fill-emerald-500/10',
  failed: 'stroke-destructive fill-destructive/15',
  skipped: 'stroke-muted-foreground fill-muted',
  not_reached: 'stroke-muted-foreground/50 fill-card opacity-70',
  no_record: 'stroke-warning/60 fill-card',
  unrecognised: 'stroke-warning fill-warning/10',
}
const STATE_TEXT: Record<NodeState, string> = {
  succeeded: 'text-emerald-400', failed: 'text-destructive', skipped: 'text-muted-foreground',
  not_reached: 'text-muted-foreground', no_record: 'text-warning', unrecognised: 'text-warning',
}
const DASH: Partial<Record<NodeState, string>> = { skipped: '6 3', not_reached: '2 4', no_record: '5 3' }
const BAR: Record<NodeState, string> = {
  succeeded: 'bg-emerald-500', failed: 'bg-destructive', skipped: 'bg-muted-foreground/60',
  not_reached: 'bg-muted-foreground/30', no_record: 'bg-warning/60', unrecognised: 'bg-warning',
}
const SOURCE_TEXT: Record<SourceKind, string> = {
  real: 'fill-emerald-400', scripted: 'fill-warning', fake: 'fill-warning', unknown: 'fill-muted-foreground',
}

const at = (node: ExecNode) => ({
  x: PAD + node.layer * (W + GAP_X),
  y: PAD + node.row * (H + GAP_Y),
})

function Diagram({ graph, selected, onSelect }: { graph: ExecGraph; selected: string | null; onSelect: (id: string) => void }) {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]))
  const width = PAD * 2 + graph.layers * W + (graph.layers - 1) * GAP_X
  const height = PAD * 2 + graph.rows * H + (graph.rows - 1) * GAP_Y
  return (
    <div className="overflow-x-auto rounded-lg border bg-sidebar p-2">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ minWidth: Math.min(width, 720) }} className="mx-auto h-auto w-full"
        role="group" aria-label="Execution graph. The node list below says the same in text.">
        <defs>
          <marker id="exec-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7"
            markerUnits="userSpaceOnUse" orient="auto-start-reverse">
            <path d="M0 0L8 4L0 8z" fill="context-stroke" />
          </marker>
        </defs>
        {graph.edges.map(({ from, to }) => {
          const a = byId.get(from), b = byId.get(to)
          if (!a || !b) return null
          const p = at(a), q = at(b)
          const x1 = p.x + W, y1 = p.y + H / 2, x2 = q.x, y2 = q.y + H / 2
          const mid = (x1 + x2) / 2
          // A dependency that skips layers still ends at the left edge of its node.
          const live = a.state === 'succeeded' && b.state !== 'not_reached' && b.state !== 'no_record'
          const chosen = selected === from || selected === to
          return (
            <path key={`${from}>${to}`} d={`M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2 - 2} ${y2}`} fill="none"
              markerEnd="url(#exec-arrow)" data-edge={`${from}>${to}`}
              strokeWidth={chosen ? 2.5 : live ? 2 : 1}
              className={chosen ? 'stroke-foreground' : live ? 'stroke-primary' : 'stroke-muted-foreground/50'} />
          )
        })}
        {graph.nodes.map((node) => {
          const { x, y } = at(node)
          const source = node.source
          return (
            <g key={node.id} role="button" tabIndex={0} aria-pressed={selected === node.id} data-node={node.id}
              data-state={node.state}
              aria-label={`${node.label}. ${STATE_LABEL[node.state]}.${source ? ` ${SOURCE_LABEL[source]}.` : ''}${node.runs.at(-1)?.ms != null ? ` ${fmtMs(node.runs.at(-1)?.ms)}.` : ''}`}
              onClick={() => onSelect(node.id)}
              onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(node.id) } }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-foreground">
              <rect x={x} y={y} width={W} height={H} rx={8} className="fill-card stroke-none" />
              <rect x={x} y={y} width={W} height={H} rx={8} strokeWidth={selected === node.id ? 2.5 : 1.5}
                strokeDasharray={DASH[node.state]} className={cn('transition-colors motion-reduce:transition-none', STATE_STYLE[node.state])} />
              <text x={x + 10} y={y + 20} fontSize="12" fontWeight="600" className="fill-foreground">
                {node.label.length > 19 ? `${node.label.slice(0, 18)}…` : node.label}
              </text>
              <text x={x + 10} y={y + 37} fontSize="11" className={cn('fill-current', STATE_TEXT[node.state])}>
                {STATE_SYMBOL[node.state]} {STATE_LABEL[node.state]}
                {node.earlierFailed > 0 ? ` (+${node.earlierFailed} earlier failed)` : ''}
              </text>
              <text x={x + 10} y={y + 53} fontSize="9.5" className={source ? SOURCE_TEXT[source] : 'fill-muted-foreground'}>
                {source ? SOURCE_SHORT[source] : 'NO RECORD'} · {fmtMs(node.runs.at(-1)?.ms)}
              </text>
              {!node.planned && (
                <text x={x + W - 8} y={y + 14} textAnchor="end" fontSize="8.5" className="fill-warning">ESCALATION</text>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function Legend() {
  const items: NodeState[] = ['succeeded', 'failed', 'skipped', 'not_reached', 'no_record']
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {items.map((s) => (
        <li key={s} className="flex items-center gap-1.5">
          <svg width="16" height="12" aria-hidden="true">
            <rect x="1" y="1" width="14" height="10" rx="3" strokeWidth="1.5" strokeDasharray={DASH[s]} className={STATE_STYLE[s]} />
          </svg>
          <span className={STATE_TEXT[s]}>{STATE_SYMBOL[s]}</span> {STATE_LABEL[s]}
        </li>
      ))}
      <li>Thick line: the predecessor passed and this node was reached</li>
    </ul>
  )
}

function SourceBadge({ source }: { source: SourceKind }) {
  return (
    <Badge variant="outline" title={SOURCE_NOTE[source]}
      className={source === 'real' ? 'border-emerald-500/50 text-emerald-400' : source === 'unknown' ? 'text-muted-foreground' : 'border-warning/60 text-warning'}>
      {SOURCE_LABEL[source]}
    </Badge>
  )
}

function Pairs({ title, data, source }: { title: string; data: unknown; source: SourceKind }) {
  const pairs = summaryPairs(data, source)
  if (!pairs.length) return null
  return (
    <div>
      <p className="text-xs font-semibold text-muted-foreground">{title}</p>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
        {pairs.map((p) => (
          <div key={p.key} className="contents">
            <dt className="text-muted-foreground">{p.key}</dt>
            <dd className="break-words">{p.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function Inspector({ node }: { node: ExecNode | undefined }) {
  if (!node) return <p className="text-sm text-muted-foreground">Select a node to see what was recorded for it.</p>
  return (
    <div className="space-y-3 text-sm">
      <p className="font-semibold">
        {node.label} <span className="font-normal text-muted-foreground">· kind: {node.kind} · {CATEGORY_LABEL[node.category]}</span>
      </p>
      {node.category === 'other' && (
        <p className="text-warning">This build does not recognise the kind "{node.kind}". It is shown as recorded and nothing is assumed about it.</p>
      )}
      <p className="text-xs text-muted-foreground">
        Needs: {node.needs.length ? node.needs.join(', ') : 'nothing (a starting node)'}
        {node.missingNeeds.length > 0 && <span className="text-warning"> · also names {node.missingNeeds.join(', ')}, which is not in this graph</span>}
        {' · '}{node.planned ? 'part of the composed plan' : 'added by an escalation'}
        {' · '}{node.inFinalPath ? 'in the final path' : 'not in the final path'}
      </p>
      {node.runs.length === 0 && (
        <p className="text-warning">No execution record exists for this node. It was composed but the backend recorded nothing for it.</p>
      )}
      {node.runs.map((run, index) => {
        const source = sourceOf(run.source)
        return (
          <div key={index} className="space-y-2 rounded-md border bg-muted p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline" className={STATE_TEXT[stateOf(run.status)]}>
                {run.status}
              </Badge>
              <SourceBadge source={source} />
              <span className="text-xs text-muted-foreground">
                attempt {run.attempt ?? '?'} · escalation {run.escalation ?? '?'} · starts at {fmtMs(run.started_ms)} · took {fmtMs(run.ms)}
              </span>
            </div>
            {run.reason && <p className="text-xs">Reason: {run.reason}</p>}
            {run.error && <p className="text-xs text-destructive">Error: {run.error}</p>}
            <Pairs title="Input (counts and ids only)" data={run.input} source={source} />
            <Pairs title="Output (counts and ids only)" data={run.output} source={source} />
            {source !== 'real' && <p className="text-xs text-muted-foreground">{SOURCE_NOTE[source]}</p>}
          </div>
        )
      })}
    </div>
  )
}

function Timeline({ result }: { result: QueryResult }) {
  const { bars, totalMs } = timeline(result)
  if (!bars.length) return null
  return (
    <section className="rounded-lg border bg-card p-3">
      <h3 className="mb-1 text-sm font-semibold">Timeline</h3>
      <p className="mb-2 text-xs text-muted-foreground">
        Start offset and duration of each recorded run. Span covered: {fmtMs(spanMs(result))}. A scripted node's
        time is the time to read a stored reply, not model latency.
      </p>
      <ul className="space-y-1">
        {bars.map((bar) => (
          <li key={bar.id} className="grid grid-cols-[9rem_1fr_6rem] items-center gap-2 text-xs">
            <span className="truncate">{bar.label}</span>
            <span className="relative block h-3 rounded bg-muted">
              <span className={cn('absolute top-0 block h-3 min-w-[2px] rounded', BAR[bar.state])}
                style={{
                  left: `${totalMs ? (bar.startMs / totalMs) * 100 : 0}%`,
                  width: `${totalMs ? Math.max((bar.ms / totalMs) * 100, 0.5) : 100}%`,
                }} />
            </span>
            <span className="text-right text-muted-foreground">{fmtMs(bar.ms)}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

function Chip({ children, tone }: { children: ReactNode; tone?: string }) {
  return <span className={cn('rounded-full border px-2 py-0.5 text-xs', tone)}>{children}</span>
}

export function ExecutionView({ result }: { result: QueryResult | null }) {
  const [selected, setSelected] = useState<string | null>(null)
  const graph = buildExecutionGraph(result)

  if (!result)
    return <p className="text-sm text-muted-foreground">No request yet. Ask one in Conversation. The graph that the backend composes and runs for it appears here.</p>
  if (!graph)
    return (
      <p className="text-sm text-muted-foreground">
        This response carries no composed graph
        {result.status === 'UNSUPPORTED_INPUT' || !result.graph ? ': the input was not routed.' : ', which an older backend may not send.'}
        {' '}Nothing is drawn, because nothing was recorded.
      </p>
    )

  const counts = stateCounts(graph)
  const node = graph.nodes.find((n) => n.id === selected)
  const sourcesSeen = [...new Set(graph.nodes.map((n) => n.source).filter((s): s is SourceKind => s !== null))]
  return (
    <div className="space-y-4" data-testid="execution-view">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <Badge variant="outline">{result.status.replaceAll('_', ' ')}</Badge>
        <span className="font-semibold">{result.graph?.final_name ?? 'Graph'}</span>
        <Chip>{graph.mode === 'dynamic' ? 'composed dynamically' : graph.mode === 'preset' ? 'preset graph' : `mode: ${graph.mode}`}</Chip>
        <Chip>{graph.nodes.length} nodes</Chip>
        <Chip>{graph.runCount} recorded runs</Chip>
        {graph.attempts > 1 && <Chip tone="border-warning/60 text-warning">{graph.attempts} attempts (escalated)</Chip>}
        {result.mode === 'offline' && <Chip tone="border-warning/60 text-warning">offline demonstration</Chip>}
      </div>

      <ul className="flex flex-wrap gap-2 text-xs" aria-label="Node state counts">
        {(['succeeded', 'failed', 'skipped', 'not_reached', 'no_record'] as NodeState[]).map((s) => counts[s] > 0 && (
          <li key={s}><Chip tone={STATE_TEXT[s]}>{STATE_SYMBOL[s]} {counts[s]} {STATE_LABEL[s].toLowerCase()}</Chip></li>
        ))}
      </ul>

      <Legend />
      <Diagram graph={graph} selected={selected} onSelect={(id) => setSelected(id === selected ? null : id)} />

      {sourcesSeen.some((s) => s !== 'real') && (
        <p className="rounded-lg border border-warning/40 p-2 text-xs">
          <span className="font-semibold text-warning">Not everything here is real.</span>{' '}
          Nodes marked SCRIPTED, FAKE or UNKNOWN did not run as a real component in this request. A passing format or
          calculator check is real code. A scripted reply is text from a demonstration script.
        </p>
      )}

      <section aria-live="polite" className="rounded-lg border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold">Node detail</h3>
        <Inspector node={node} />
      </section>

      <section className="rounded-lg border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold">Nodes in canonical order</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-muted-foreground">
              <tr><th className="pr-3 pb-1">#</th><th className="pr-3">Node</th><th className="pr-3">State</th><th className="pr-3">Source</th><th className="pr-3">Duration</th><th>Needs</th></tr>
            </thead>
            <tbody>
              {graph.nodes.map((n, i) => (
                <tr key={n.id} className="cursor-pointer border-t hover:bg-muted" onClick={() => setSelected(n.id === selected ? null : n.id)}>
                  <td className="py-1 pr-3 text-muted-foreground">{i + 1}</td>
                  <td className="pr-3">{n.label} <span className="text-muted-foreground">({n.kind})</span></td>
                  <td className={cn('pr-3', STATE_TEXT[n.state])}>{STATE_SYMBOL[n.state]} {STATE_LABEL[n.state]}</td>
                  <td className="pr-3">{n.source ? SOURCE_SHORT[n.source] : '—'}</td>
                  <td className="pr-3">{fmtMs(n.runs.at(-1)?.ms)}</td>
                  <td className="text-muted-foreground">{n.needs.join(', ') || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <Timeline result={result} />
    </div>
  )
}
