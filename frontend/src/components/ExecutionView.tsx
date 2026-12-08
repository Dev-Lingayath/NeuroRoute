// The graph the backend composed and ran for the latest request, drawn from
// result.composition only. A node's colour is the status of a record the
// backend wrote. Nothing is inferred or simulated. The only motion is the
// finished paths drawing once, and a replay the user starts: a reconstruction
// that steps through the recorded runs in order and says that it is not live.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Pause, Play, RotateCcw, SkipBack, SkipForward, X } from 'lucide-react'
import { cn } from 'cn'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { QueryResult } from '@/lib/api'
import {
  buildExecutionGraph, CATEGORY_LABEL, fmtMs, NO_EVIDENCE_MODEL, SOURCE_LABEL, SOURCE_NOTE, SOURCE_SHORT,
  isCheckKind, liveFailure, sourceOf, spanMs, stateLabel, stateOf, STATE_LABEL, STATE_SYMBOL, stateCounts, summaryPairs, timeline,
  type ExecGraph, type ExecNode, type NodeState, type SourceKind,
} from '@/lib/execution'
import { nodeName, plain, statusWord } from '@/lib/words'

const W = 184, H = 78, GAP_X = 48, GAP_Y = 20, PAD = 14

const STATE_STYLE: Record<NodeState, string> = {
  succeeded: 'stroke-success fill-success/10',
  failed: 'stroke-destructive fill-destructive/15',
  skipped: 'stroke-muted-foreground fill-muted',
  not_reached: 'stroke-muted-foreground/50 fill-card opacity-70',
  no_record: 'stroke-warning/60 fill-card',
  unrecognised: 'stroke-warning fill-warning/10',
}
const STATE_TEXT: Record<NodeState, string> = {
  succeeded: 'text-success', failed: 'text-destructive', skipped: 'text-muted-foreground',
  not_reached: 'text-muted-foreground', no_record: 'text-warning', unrecognised: 'text-warning',
}
const DASH: Partial<Record<NodeState, string>> = { skipped: '6 3', not_reached: '2 4', no_record: '5 3' }
const BAR: Record<NodeState, string> = {
  succeeded: 'bg-success', failed: 'bg-destructive', skipped: 'bg-muted-foreground/60',
  not_reached: 'bg-muted-foreground/30', no_record: 'bg-warning/60', unrecognised: 'bg-warning',
}
const SOURCE_TEXT: Record<SourceKind, string> = {
  real: 'fill-success', scripted: 'fill-scripted', fake: 'fill-scripted', unknown: 'fill-muted-foreground',
}

const stateText = (node: ExecNode) =>
  node.unavailable ? NO_EVIDENCE_MODEL : `${STATE_SYMBOL[node.state]} ${stateLabel(node.state, node.kind)}`

const at = (node: ExecNode) => ({
  x: PAD + node.layer * (W + GAP_X),
  y: PAD + node.row * (H + GAP_Y),
})

// `states` holds each node's latest status AS OF the replay step.
interface Replay { states: Map<string, NodeState>; current: string }

function Diagram({ graph, selected, onSelect, replay }: {
  graph: ExecGraph; selected: string | null; onSelect: (id: string) => void; replay: Replay | null
}) {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]))
  const width = PAD * 2 + graph.layers * W + (graph.layers - 1) * GAP_X
  const height = PAD * 2 + graph.rows * H + (graph.rows - 1) * GAP_Y
  return (
    <div className="overflow-x-auto rounded-lg border bg-sidebar p-2">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ minWidth: Math.min(width, 720), maxWidth: width * 1.15 }} className="mx-auto h-auto w-full"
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
          const chosen = selected === from || selected === to || (replay?.current === to && replay.states.has(from))
          const passed = replay ? replay.states.has(from) && replay.states.has(to) : true
          return (
            <path key={`${from}>${to}`} d={`M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2 - 2} ${y2}`} fill="none"
              markerEnd="url(#exec-arrow)" data-edge={`${from}>${to}`} opacity={passed ? 1 : 0.2}
              pathLength={live ? 1 : undefined} style={live ? { animationDelay: `${a.layer * 0.18}s` } : undefined}
              strokeWidth={chosen ? 3 : live ? 2.5 : 1.25}
              className={cn(live && 'route-draw',
                chosen ? 'stroke-foreground' : live ? 'stroke-primary' : 'stroke-muted-foreground/50')} />
          )
        })}
        {graph.nodes.map((recorded) => {
          // While replaying, a node reads as it did at that step, never ahead of it.
          const then = replay?.states.get(recorded.id)
          const node = !replay ? recorded
            : { ...recorded, state: then ?? 'not_reached' as NodeState, earlierFailed: 0, unavailable: recorded.unavailable && !!then }
          const { x, y } = at(node)
          const source = replay && !then ? null : node.source
          return (
            <g key={node.id} role="button" tabIndex={0} aria-pressed={selected === node.id} data-node={node.id}
              data-state={node.state} opacity={replay && !then ? 0.3 : 1}
              aria-label={`${node.label}. ${node.unavailable ? NO_EVIDENCE_MODEL : `${stateLabel(node.state, node.kind)}.`}${source && !node.unavailable ? ` ${SOURCE_LABEL[source]}.` : ''}${node.runs.at(-1)?.ms != null ? ` ${fmtMs(node.runs.at(-1)?.ms)}.` : ''}`}
              onClick={() => onSelect(node.id)}
              onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(node.id) } }}
              className="cursor-pointer outline-none transition-opacity [&:focus-visible>rect]:stroke-foreground">
              {replay?.current === node.id && (
                <rect x={x - 5} y={y - 5} width={W + 10} height={H + 10} rx={14} fill="none" strokeWidth="2.5" className="stroke-foreground" />
              )}
              <rect x={x} y={y} width={W} height={H} rx={10} className="fill-card stroke-none" />
              <rect x={x} y={y} width={W} height={H} rx={10} strokeWidth={selected === node.id ? 2.5 : 1.5}
                strokeDasharray={node.unavailable ? DASH.no_record : DASH[node.state]}
                className={cn('transition-colors motion-reduce:transition-none', STATE_STYLE[node.unavailable ? 'no_record' : node.state])} />
              <text x={x + 12} y={y + 24} fontSize="14" fontWeight="600" className="fill-foreground">
                {node.label.length > 22 ? `${node.label.slice(0, 21)}…` : node.label}
              </text>
              <text x={x + 12} y={y + 45} fontSize="12.5" className={cn('fill-current', STATE_TEXT[node.unavailable ? 'no_record' : node.state])}>
                {node.unavailable ? 'Unavailable' : `${STATE_SYMBOL[node.state]} ${liveFailure(node.state, node.kind, source) ? 'Request failed' : stateLabel(node.state, node.kind)}`}
                {node.earlierFailed > 0 && !node.unavailable ? ` (+${node.earlierFailed} earlier failed)` : ''}
              </text>
              <text x={x + 12} y={y + 64} fontSize="12" className={source && !node.unavailable ? SOURCE_TEXT[source] : 'fill-muted-foreground'}>
                {node.unavailable ? 'no evidence model connected'
                  : replay ? (source ? SOURCE_SHORT[source] : '')
                    : node.state === 'not_reached' ? 'Did not run' : [source ? (liveFailure(node.state, node.kind, source) ? 'Live model' : SOURCE_SHORT[source]) : 'No record', fmtMs(node.runs.at(-1)?.ms)]
                      .filter(Boolean).join(' · ')}
              </text>
              {!node.planned && (
                <text x={x + W - 10} y={y + 64} textAnchor="end" fontSize="12" className="fill-warning">escalation</text>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function SourceBadge({ source }: { source: SourceKind }) {
  return (
    <Badge variant="outline" title={SOURCE_NOTE[source]}
      className={source === 'real' ? 'border-success/50 text-success' : source === 'unknown' ? 'text-muted-foreground' : 'border-scripted/60 text-scripted'}>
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
        {node.label} <span className="font-normal text-muted-foreground">· {CATEGORY_LABEL[node.category]}</span>
      </p>
      {node.category === 'other' && (
        <p className="text-warning">This build does not recognise the kind "{node.kind}". It is shown as recorded and nothing is assumed about it.</p>
      )}
      <p className="text-xs text-muted-foreground">
        Needs: {node.needs.length ? node.needs.map(nodeName).join(', ') : 'nothing (a starting step)'}
        {node.missingNeeds.length > 0 && <span className="text-warning"> · also names {node.missingNeeds.join(', ')}, which is not in this graph</span>}
        {' · '}{node.planned ? 'part of the composed plan' : 'added by an escalation'}
        {' · '}{node.inFinalPath ? 'in the final path' : 'not in the final path'}
      </p>
      {node.unavailable && (
        <p className="text-warning">{NO_EVIDENCE_MODEL} The backend record below says "failed"; it is not a pass and not a verdict on the answer.</p>
      )}
      {node.runs.length === 0 && (
        <p className="text-warning">No execution record exists for this node. It was composed but the backend recorded nothing for it.</p>
      )}
      {node.runs.map((run, index) => {
        const source = sourceOf(run.source)
        return (
          <div key={index} className="space-y-2 rounded-md border bg-muted p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline" className={STATE_TEXT[node.unavailable ? 'no_record' : stateOf(run.status)]}>
                {node.unavailable ? `recorded: ${run.status}` : run.status}
              </Badge>
              <SourceBadge source={source} />
              <span className="text-xs text-muted-foreground">
                attempt {run.attempt ?? '?'} · escalation {run.escalation ?? '?'} · starts at {fmtMs(run.started_ms)} · took {fmtMs(run.ms)}
              </span>
            </div>
            {run.reason && <p className="text-xs">Reason: {plain(run.reason)}</p>}
            {run.error && <p className="text-xs text-destructive">Error: {run.error}</p>}
            <Pairs title="Input summary" data={run.input} source={source} />
            <Pairs title="Output summary" data={run.output} source={source} />
            {source !== 'real' && <p className="text-xs text-muted-foreground">{SOURCE_NOTE[source]}</p>}
          </div>
        )
      })}
    </div>
  )
}

function Timeline({ result, unavailable }: { result: QueryResult; unavailable: string[] }) {
  const { bars, totalMs } = timeline(result)
  if (!bars.length) return null
  return (
    <section className="rounded-lg border bg-card p-3">
      <h3 className="mb-1 text-sm font-semibold">Timeline</h3>
      <p className="mb-2 text-xs text-muted-foreground">
        Start offset and duration of each recorded run. Span covered: {fmtMs(spanMs(result))}. Simulated
        components do not reflect model latency.
      </p>
      <ul className="space-y-1">
        {bars.map((bar) => (
          <li key={bar.id} className="grid grid-cols-[9rem_1fr_6rem] items-center gap-2 text-xs">
            <span className="truncate">{bar.label}</span>
            <span className="relative block h-3 rounded bg-muted">
              <span className={cn('absolute top-0 block h-3 min-w-[2px] rounded',
                BAR[unavailable.includes(bar.id.split('#')[0]) ? 'no_record' : bar.state])}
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
  const [step, setStep] = useState<number | null>(null)   // replay position
  const [playing, setPlaying] = useState(false)
  const panel = useRef<HTMLElement>(null)
  // With reduced motion nothing advances by itself: the user steps through.
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const graph = buildExecutionGraph(result)
  const runs = result?.composition?.runs ?? []
  useEffect(() => { setStep(null); setPlaying(false); setSelected(null) }, [result?.request_id])
  useEffect(() => {
    if (step === null || !playing) return
    // The last step stays on screen; the replay stops there.
    if (step + 1 >= runs.length) { setPlaying(false); return }
    const timer = window.setTimeout(() => setStep(step + 1), 1100)
    return () => window.clearTimeout(timer)
  }, [step, playing, runs.length])
  const start = () => {
    setSelected(null); setStep(0); setPlaying(!still)
    panel.current?.scrollIntoView({ block: 'start' })   // controls and graph in view together
  }
  const move = (to: number) => { setPlaying(false); setStep(Math.min(runs.length - 1, Math.max(0, to))) }

  if (!result)
    return <p className="text-sm text-muted-foreground">No request yet. Ask one in Chat. The graph that the backend composes and runs for it appears here.</p>
  if (!graph)
    return (
      <p className="text-sm text-muted-foreground">
        This response carries no composed graph
        {result.status === 'UNSUPPORTED_INPUT' || !result.graph ? ': the input was not routed.' : ', which an older backend may not send.'}
        {' '}Nothing is drawn, because nothing was recorded.
      </p>
    )

  const counts = stateCounts(graph)
  const unavailable = graph.nodes.filter((n) => n.unavailable)
  counts.failed -= unavailable.length      // shown separately, not as a failure
  const ran = graph.nodes.filter((n) => n.state === 'succeeded' && !isCheckKind(n.kind)).length
  counts.succeeded -= ran                  // what is left are checks that passed
  const node = graph.nodes.find((n) => n.id === selected)
  const now = step === null ? undefined : runs[step]
  const replay = now
    ? { states: new Map(runs.slice(0, step! + 1).map((r) => [r.node, stateOf(r.status)])), current: now.node }
    : null
  const sourcesSeen = [...new Set(graph.nodes.map((n) => n.source).filter((s): s is SourceKind => s !== null))]
  return (
    <div className="space-y-3" data-testid="execution-view">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <Badge variant="outline">{statusWord(result.status)}</Badge>
        <span className="font-semibold">{result.graph?.final_name ?? 'Graph'}</span>
        <Chip>{graph.mode === 'dynamic' ? 'composed dynamically' : graph.mode === 'preset' ? 'preset graph' : `mode: ${graph.mode}`}</Chip>
        <Chip>{graph.nodes.length} nodes</Chip>
        <Chip>{graph.runCount} recorded runs</Chip>
        {graph.attempts > 1 && <Chip tone="border-warning/60 text-warning">{graph.attempts} attempts (escalated)</Chip>}
        {result.mode === 'offline' && <Chip tone="border-warning/60 text-warning">Offline demonstration mode</Chip>}
      </div>

      <ul className="flex flex-wrap gap-2 text-xs" aria-label="Node state counts">
        {ran > 0 && <li><Chip tone={STATE_TEXT.succeeded}>{STATE_SYMBOL.succeeded} {ran} ran</Chip></li>}
        {(['succeeded', 'failed', 'skipped', 'not_reached', 'no_record'] as NodeState[]).map((s) => counts[s] > 0 && (
          <li key={s}><Chip tone={STATE_TEXT[s]}>{STATE_SYMBOL[s]} {counts[s]} {STATE_LABEL[s].toLowerCase()}</Chip></li>
        ))}
        {unavailable.map((n) => (
          <li key={n.id}><Chip tone="border-warning/60 text-warning">{n.label}: {NO_EVIDENCE_MODEL}</Chip></li>
        ))}
      </ul>

      {runs.length > 1 && (
        <section ref={panel} aria-label="Pathway replay" className="surface scroll-mt-2 space-y-2 p-3" data-testid="replay">
          <div className="flex flex-wrap items-center gap-2">
            {step === null ? (
              <Button size="sm" onClick={start}><Play aria-hidden /> Replay recorded order</Button>
            ) : (
              <>
                {!still && (
                  <Button size="sm" onClick={() => { if (!playing && step + 1 >= runs.length) setStep(0); setPlaying(!playing) }}>
                    {playing ? <><Pause aria-hidden /> Pause</> : <><Play aria-hidden /> Play</>}
                  </Button>
                )}
                <Button size="sm" variant="outline" disabled={step === 0} onClick={() => move(step - 1)}><SkipBack aria-hidden /> Previous</Button>
                <Button size="sm" variant="outline" disabled={step + 1 >= runs.length} onClick={() => move(step + 1)}><SkipForward aria-hidden /> Next</Button>
                <Button size="sm" variant="outline" onClick={start}><RotateCcw aria-hidden /> Restart</Button>
                <Button size="sm" variant="ghost" onClick={() => { setStep(null); setPlaying(false) }}><X aria-hidden /> Close replay</Button>
              </>
            )}
            <p className="text-xs text-muted-foreground">Replayed from the execution record. Not live.</p>
          </div>
          <ol className="flex flex-wrap items-center gap-x-1.5 gap-y-1.5" aria-label="Recorded runs in order">
            {runs.map((run, i) => {
              const state = stateOf(run.status)
              const off = unavailable.some((n) => n.id === run.node)
              const ahead = step !== null && i > step
              const retry = i > 0 && state !== 'not_reached' && (run.attempt ?? 1) > (runs[i - 1].attempt ?? 1)
              return (
                <li key={i} className="flex items-center gap-1.5">
                  {retry && <span className="text-xs font-semibold text-warning">↻ retry, attempt {run.attempt}</span>}
                  <button type="button" onClick={() => move(i)} aria-current={step === i ? 'step' : undefined}
                    className={cn('rounded-full border px-2.5 py-0.5 text-xs outline-none transition-opacity focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none',
                      step === i && 'ring-2 ring-primary', ahead && 'opacity-35',
                      !ahead && (off ? 'border-warning/60 text-warning' : STATE_TEXT[state]))}>
                    {i + 1}. {run.label || run.kind}
                    {!ahead && ` ${off ? 'unavailable' : stateLabel(state, String(run.kind)).toLowerCase()}`}
                  </button>
                </li>
              )
            })}
          </ol>
          <p className="text-xs" aria-live="polite">
            {now
              ? `Step ${step! + 1} of ${runs.length}, attempt ${now.attempt ?? '?'}: ${now.label || now.kind}, ${unavailable.some((n) => n.id === now.node) ? 'unavailable' : stateLabel(stateOf(now.status), String(now.kind)).toLowerCase()}.${now.reason ? ` Recorded reason: ${plain(now.reason)}` : ''}`
              : <span className="text-muted-foreground">Press replay, or pick a step.</span>}
          </p>
        </section>
      )}

      <Diagram key={result.request_id} graph={graph} selected={selected} replay={replay}
        onSelect={(id) => setSelected(id === selected ? null : id)} />

      <p className="text-xs text-muted-foreground">Select a node for its record. A thick line means the step before it succeeded and this one was reached.</p>

      {sourcesSeen.some((s) => s !== 'real') && (
        <p className="rounded-lg border border-warning/40 p-2 text-xs">
          <span className="font-semibold text-warning">Includes simulated components.</span>{' '}
          Steps marked Simulated or Simulator did not call a model. Format, arithmetic and search steps run locally.
        </p>
      )}

      <section aria-live="polite" className="rounded-lg border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold">Node detail</h3>
        <Inspector node={node} />
      </section>

      <details className="fold rounded-lg border bg-card p-3">
        <summary className="text-sm font-semibold">All components</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-muted-foreground">
              <tr><th className="pr-3 pb-1">#</th><th className="pr-3">Node</th><th className="pr-3">State</th><th className="pr-3">Source</th><th className="pr-3">Duration</th><th>Needs</th></tr>
            </thead>
            <tbody>
              {graph.nodes.map((n, i) => (
                <tr key={n.id} className="cursor-pointer border-t hover:bg-muted" onClick={() => setSelected(n.id === selected ? null : n.id)}>
                  <td className="py-1 pr-3 text-muted-foreground">{i + 1}</td>
                  <td className="pr-3">
                    <button type="button" aria-pressed={n.id === selected}
                      className="rounded text-left underline-offset-2 outline-none hover:underline focus-visible:ring-2 focus-visible:ring-ring"
                      onClick={(event) => { event.stopPropagation(); setSelected(n.id === selected ? null : n.id) }}>{n.label}</button>
                  </td>
                  <td className={cn('pr-3', STATE_TEXT[n.unavailable ? 'no_record' : n.state])}>{stateText(n)}</td>
                  <td className="pr-3">{n.source && !n.unavailable ? SOURCE_LABEL[n.source] : '—'}</td>
                  <td className="pr-3">{fmtMs(n.runs.at(-1)?.ms)}</td>
                  <td className="text-muted-foreground">{n.needs.map(nodeName).join(', ') || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>

      <Timeline result={result} unavailable={unavailable.map((n) => n.id)} />
    </div>
  )
}
