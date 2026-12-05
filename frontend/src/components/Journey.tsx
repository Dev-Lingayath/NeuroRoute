// "See the route": the five graph configurations from GET /api/graphs,
// with what the latest response RECORDED highlighted on top. Nothing here
// decides, simulates or animates execution.
import { useCallback, useEffect, useState } from 'react'
import { cn } from 'cn'
import { RefreshCw } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  getGraphs, highlight, pathOf, type Availability, type GraphCatalogue, type GraphDefinition,
  type GraphEdge, type GraphNode, type Highlight, type Mark, type QueryResult,
} from '@/lib/api'

// Drawing positions only, not part of the definition. The main column holds
// the steps a graph has, with no gaps; others sit beside a main step.
const MAIN = ['route', 'retrieve', 'llm', 'format', 'calc', 'nli', 'triage', 'decide', 'gate']
const BESIDE: Record<string, [column: number, ...anchors: string[]]> = {
  rewrite: [0, 'llm'], verify: [0, 'nli'], to_reason: [0, 'triage'], to_grounded: [0, 'decide'],
  to_grounded_reason: [0, 'decide'], ERROR: [2, 'llm'], RETURNED_UNVERIFIED: [2, 'calc'],
  HUMAN_REVIEW: [2, 'triage'], ACCEPTED: [2, 'gate', 'decide'],
}
const W = 168, H = 40, STEP = 60
const X = [96, 320, 544]
type Spot = { x: number; y: number; column: number; row: number }

function layout(graph: GraphDefinition): Map<string, Spot> {
  const ids = new Set(graph.nodes.map((node) => node.id))
  const main = MAIN.filter((id) => ids.has(id))
  const spots = new Map<string, Spot>()
  const place = (id: string, column: number, row: number) =>
    spots.set(id, { x: X[column], y: 28 + row * STEP, column, row })
  main.forEach((id, row) => place(id, 1, row))
  for (const id of ids) {
    if (spots.has(id)) continue
    const [column, ...anchors] = BESIDE[id] ?? [2]
    const anchor = anchors.find((a) => main.includes(a))
    place(id, column, anchor ? main.indexOf(anchor) : main.length)
  }
  return spots
}

const MARK_STYLE: Record<Mark, string> = {
  executed: 'stroke-primary fill-primary/15',
  passed: 'stroke-primary fill-primary/15',
  failed: 'stroke-destructive fill-destructive/15',
  blocked: 'stroke-destructive fill-destructive/15',
  completed: 'stroke-emerald-500 fill-emerald-500/15',
  caution: 'stroke-warning fill-warning/15',
  noted: 'stroke-muted-foreground fill-muted',
}
// So that no state depends on colour alone.
const SYMBOL: Record<Mark, string> = {
  executed: '✓', passed: '✓', failed: '✕', blocked: '✕', noted: '–', completed: '✓', caution: '●',
}
const TAG: Partial<Record<Mark, string>> = { failed: 'FAILED', blocked: 'BLOCKED', noted: 'N/A' }
type LineKind = 'taken' | 'possible' | 'nottaken' | 'needs' | 'dormant'
const LINE: Record<LineKind, { dash?: string; width: number; style: string; text: string }> = {
  taken: { width: 3, style: 'stroke-primary', text: 'Executed (thick line, ✓ on node)' },
  possible: { width: 1, style: 'stroke-muted-foreground/60', text: 'Possible, not recorded (thin line)' },
  nottaken: { width: 1.2, dash: '12 3 2 3', style: 'stroke-muted-foreground', text: 'Checked, not taken (dash-dot)' },
  needs: { width: 1, dash: '6 4', style: 'stroke-warning/60', text: 'Needs a component or data (dashed)' },
  dormant: { width: 2.5, dash: '0.1 7', style: 'stroke-violet-400', text: 'Dormant (dotted, labelled)' },
}

const availabilityText: Record<Availability, string> = {
  active: 'Possible today', needs_component: 'Needs a component or data', dormant: 'Dormant',
}

// Lines run only in the two gutters beside the main column and in the gaps
// between rows, so none passes through a node.
function edgeRoute(a: Spot, b: Spot, lane: number): { d: string; at: [number, number] } {
  if (a.column === b.column && b.row === a.row + 1)
    return { d: `M${a.x} ${a.y + H / 2}V${b.y - H / 2}`, at: [a.x, (a.y + b.y) / 2] }
  const offset = (lane % 6) * 7
  const gutter = (side: number) => (side < 0 ? 188 : 417) + offset
  if (a.row === b.row && Math.abs(a.column - b.column) === 1) {
    const side = b.column > a.column ? 1 : -1
    return { d: `M${a.x + side * W / 2} ${a.y}H${b.x - side * W / 2}`, at: [(a.x + b.x) / 2, a.y - 5] }
  }
  if (a.column + b.column === 2 && a.column !== 1) {       // side to side
    const side = a.column === 0 ? -1 : 1
    const gap = a.y + (b.row > a.row ? STEP / 2 : -STEP / 2)
    return {
      d: `M${a.x - side * W / 2} ${a.y}H${gutter(side)}V${gap}H${gutter(-side)}V${b.y}H${b.x + side * W / 2}`,
      at: [320, gap],
    }
  }
  // Main to main goes up on the left and down on the right.
  const side = a.column === 1 && b.column === 1 ? (b.row < a.row ? -1 : 1)
    : (a.column === 1 ? b.column : a.column) - 1
  const x = gutter(side)
  const from = a.x + (a.column === 1 ? side : -side) * W / 2
  const to = b.x + (b.column === 1 ? side : -side) * W / 2
  return { d: `M${from} ${a.y}H${x}V${b.y}H${to}`, at: [x, (a.y + b.y) / 2] }
}

interface DiagramProps {
  graph: GraphDefinition
  marks: Highlight
  selected: string | null
  onSelect: (id: string) => void
}

function Diagram({ graph, marks, selected, onSelect }: DiagramProps) {
  const spots = layout(graph)
  // Several transitions between the same two nodes are drawn once.
  const lines = new Map<string, GraphEdge[]>()
  for (const edge of graph.edges) {
    const key = `${edge.source_node}>${edge.target_node}`
    lines.set(key, [...(lines.get(key) ?? []), edge])
  }
  const rows = Math.max(...[...spots.values()].map((spot) => spot.row))
  const ordered = [...lines.values()].map((group, lane) => {
    const kind: LineKind = group.some((e) => marks.taken.includes(e.id)) ? 'taken'
      : group.some((e) => marks.notTaken.includes(e.id)) ? 'nottaken'
        : group.some((e) => e.availability === 'active') ? 'possible'
          : group.every((e) => e.availability === 'dormant') ? 'dormant' : 'needs'
    const chosen = group.some((e) => e.source_node === selected || e.target_node === selected)
    const route = edgeRoute(spots.get(group[0].source_node)!, spots.get(group[0].target_node)!, lane)
    // A dormant transition keeps its own line even beside other ones.
    const dormant = group.some((e) => e.availability === 'dormant')
    return { group, kind, chosen, route, dormant }
  }).sort((a, b) => Number(a.kind === 'taken' || a.chosen) - Number(b.kind === 'taken' || b.chosen))

  return (
    <div className="overflow-x-auto rounded-lg border bg-sidebar p-2">
      <svg viewBox={`0 0 640 ${rows * STEP + 56}`} className="mx-auto h-auto w-full max-w-2xl min-w-[36rem]"
        role="group" aria-label={`Diagram of ${graph.name}. The transition list below says the same in text.`}>
        <defs>
          <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
            <path d="M0 0L8 4L0 8z" fill="context-stroke" />
          </marker>
        </defs>
        {ordered.map(({ group, kind, chosen, route, dormant }) => (
          <g key={group[0].id}>
            <path d={route.d} fill="none" markerEnd="url(#arrow)" data-edge={`${group[0].source_node}>${group[0].target_node}`}
              data-kind={kind} strokeDasharray={LINE[kind].dash} strokeLinecap={kind === 'dormant' ? 'round' : 'butt'}
              strokeWidth={chosen && kind !== 'taken' ? 2.5 : LINE[kind].width}
              className={cn('transition-colors motion-reduce:transition-none',
                chosen && kind !== 'taken' ? 'stroke-foreground' : LINE[kind].style)} />
            {dormant && (
              <text x={route.at[0]} y={route.at[1]} textAnchor="middle" fontSize="10" className="fill-violet-300">dormant</text>
            )}
          </g>
        ))}
        {graph.nodes.map((node) => {
          const { x, y } = spots.get(node.id)!
          const mark = marks.nodes[node.id]
          const tag = node.id === 'gate' && mark ? 'APPLIED' : mark && TAG[mark.mark]
          return (
            <g key={node.id} role="button" tabIndex={0} aria-pressed={selected === node.id}
              aria-label={`${node.label}. ${availabilityText[node.availability]}. ${mark ? `${mark.mark}: ${mark.text}` : 'Not recorded for this request'}`}
              onClick={() => onSelect(node.id)}
              onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(node.id) } }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-foreground">
              <rect x={x - W / 2} y={y - H / 2} width={W} height={H} rx={node.kind === 'outcome' ? 20 : 8}
                strokeWidth={selected === node.id ? 2.5 : mark ? 1.8 : 1}
                strokeDasharray={mark || node.availability === 'active' ? undefined : '5 3'}
                className={cn('transition-colors motion-reduce:transition-none',
                  mark ? MARK_STYLE[mark.mark] : node.availability === 'needs_component'
                    ? 'fill-card stroke-warning/70' : 'fill-card stroke-muted-foreground/50')} />
              <text x={x} y={y + 4} textAnchor="middle" fontSize="12"
                className={mark || node.availability === 'active' ? 'fill-foreground' : 'fill-muted-foreground'}>
                {mark ? `${SYMBOL[mark.mark]} ` : ''}{node.label}
              </text>
              {tag && (
                <text x={x + W / 2 - 4} y={y - H / 2 + 9} textAnchor="end" fontSize="8" className="fill-foreground font-semibold">{tag}</text>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function Key() {
  return (
    <ul className="grid gap-x-4 gap-y-1 text-xs text-muted-foreground sm:grid-cols-2 lg:grid-cols-3">
      {(Object.keys(LINE) as LineKind[]).map((kind) => (
        <li key={kind} className="flex items-center gap-2">
          <svg width="30" height="8" aria-hidden="true" className="shrink-0">
            <path d="M2 4H28" strokeWidth={LINE[kind].width} strokeDasharray={LINE[kind].dash}
              strokeLinecap={kind === 'dormant' ? 'round' : 'butt'} className={LINE[kind].style} />
          </svg>
          {LINE[kind].text}
        </li>
      ))}
      <li><span className="text-destructive">✕ FAILED / BLOCKED</span> on the node</li>
      <li>– N/A: ran, nothing to check</li>
      <li>● Final outcome. Green only for ACCEPTED</li>
    </ul>
  )
}

function Recorded({ result, path, names }: { result: QueryResult | null; path: string[]; names: Map<string, string> }) {
  if (!result)
    return <p className="text-sm text-muted-foreground">No request yet. Ask one in Conversation to see what it recorded here.</p>
  return (
    <div className="space-y-2 text-sm">
      <p className="flex flex-wrap items-center gap-2">
        <Badge variant="outline">{result.status.replaceAll('_', ' ')}</Badge>
        <span className="text-muted-foreground">Reason: {result.reason ?? 'not recorded'}</span>
      </p>
      {result.status === 'UNSUPPORTED_INPUT' || !result.graph
        ? <p>No graph was chosen for this input.</p>
        : <p>Path: {path.map((id) => names.get(id) ?? id).join(' → ')}</p>}
      {result.stopped_early && (
        <p className="text-destructive">
          A step failed or a limit was reached. A blocked or failed call may have no step, and the
          checks listed may belong to an earlier attempt, so they are not drawn on the diagram.
        </p>
      )}
      <p className="text-muted-foreground">
        Recorded steps, in order: {result.steps.map((s) => s.node + (s.model ? ` (${s.model})` : '')).join(', ') || 'none'}
      </p>
      <p className="text-muted-foreground">
        Escalations: {result.escalations.map((e) => `${e.reason} → ${e.action}`).join('; ') || 'none'}
      </p>
      <p className="text-muted-foreground">
        Final checks (not timed steps): {result.checks.map((c) => `${c.name} ${c.status}`).join(', ') || 'none'}
      </p>
      {path.length > 1 && (
        <p className="text-xs text-muted-foreground">
          Steps are not tagged with a configuration, so a node can be highlighted in more than one view of this path.
        </p>
      )}
    </div>
  )
}

export function Journey({ result }: { result: QueryResult | null }) {
  const [catalogue, setCatalogue] = useState<GraphCatalogue | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [picked, setPicked] = useState<string | null>(null)
  const [selected, setSelected] = useState<string | null>(null)

  // Once on opening, and on retry. Never on a timer.
  const load = useCallback(() => {
    setError(null)
    getGraphs().then(setCatalogue).catch((problem: Error) => setError(problem.message))
  }, [])
  useEffect(load, [load])

  if (error)
    return (
      <Alert variant="destructive">
        <AlertTitle>Graph definitions could not be loaded</AlertTitle>
        <AlertDescription>
          <p>{error}</p>
          <p>If the API was started before this feature was added, restart it.</p>
          <Button size="sm" variant="outline" onClick={load}><RefreshCw /> Retry</Button>
        </AlertDescription>
      </Alert>
    )
  if (!catalogue) return <p role="status" className="text-sm text-muted-foreground">Loading graph definitions.</p>

  const path = pathOf(result)
  const id = picked ?? path[0] ?? catalogue.graphs[0].id
  const graph = catalogue.graphs.find((g) => g.id === id) ?? catalogue.graphs[0]
  const marks = highlight(graph, result)
  const names = new Map(catalogue.graphs.map((g) => [g.id, g.name]))
  const label = (nodeId: string) => graph.nodes.find((n) => n.id === nodeId)?.label ?? nodeId
  const node: GraphNode | undefined = graph.nodes.find((n) => n.id === selected)
  const edges = node ? graph.edges.filter((e) => e.source_node === node.id || e.target_node === node.id) : graph.edges
  const { limits } = catalogue

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold">See the route</h2>
        <p className="text-sm text-muted-foreground">
          Five configurations of one execution engine, as described for this {catalogue.mode} server.
          A request can move to another configuration while it runs.
        </p>
      </div>

      <div role="group" aria-label="Graph configuration" className="flex flex-wrap gap-2">
        {catalogue.graphs.map((g) => (
          <Button key={g.id} size="sm" variant={g.id === graph.id ? 'default' : 'outline'}
            aria-pressed={g.id === graph.id} onClick={() => { setPicked(g.id); setSelected(null) }}>
            {g.name.replace('NeuroRoute ', '')}
            {path[0] === g.id && <span className="text-[10px] opacity-80">· started</span>}
            {path.length > 1 && path.at(-1) === g.id && <span className="text-[10px] opacity-80">· ended</span>}
          </Button>
        ))}
      </div>

      <div className="rounded-lg border bg-card p-3">
        <p className="text-sm"><span className="font-semibold">{graph.name}.</span> {graph.description}</p>
        <p className="mt-1 text-xs text-muted-foreground">
          Limits: {limits.max_escalations} escalations, {limits.max_calls} model calls, {limits.max_seconds} s,
          top {limits.top_k} passages.
        </p>
        {result && !path.includes(graph.id) && (
          <p className="mt-1 text-xs text-warning">The latest request did not use this configuration, so nothing is highlighted.</p>
        )}
      </div>

      <Key />
      <Diagram graph={graph} marks={marks} selected={selected} onSelect={(n) => setSelected(n === selected ? null : n)} />

      {graph.id === 'safe' && (
        <p className="rounded-lg border border-primary/40 p-2 text-xs">
          <span className="font-semibold">High-risk gate:</span> it is applied after execution stops, whichever way it
          stopped. It can be marked APPLIED with no arrow into it, because no transition into it is recorded.
        </p>
      )}

      <section aria-live="polite" className="rounded-lg border bg-card p-3">
        {node ? (
          <div className="space-y-1 text-sm">
            <p className="font-semibold">{node.label} <span className="font-normal text-muted-foreground">· {node.kind}</span></p>
            <p>{node.description}</p>
            <p className={node.availability === 'active' ? 'text-muted-foreground' : 'text-warning'}>
              {availabilityText[node.availability]}{node.note ? `. ${node.note}` : ''}
            </p>
            <p className="text-muted-foreground">This request: {marks.nodes[node.id]?.text ?? 'not recorded'}</p>
            <p className="text-xs break-words text-muted-foreground">Code: {node.source}</p>
          </div>
        ) : <p className="text-sm text-muted-foreground">Select a node to see what it does.</p>}
      </section>

      <section className="rounded-lg border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold">
          {node ? `Transitions to and from "${node.label}"` : 'All transitions'}
        </h3>
        <ul className="space-y-1.5 text-sm">
          {edges.map((edge) => (
            <li key={edge.id} className={cn('border-l-2 pl-2',
              marks.taken.includes(edge.id) ? 'border-primary' : edge.availability === 'active'
                ? 'border-muted-foreground/40' : 'border-dashed border-warning/70')}>
              <span className="font-medium">{label(edge.source_node)} → {label(edge.target_node)}</span>
              <span className="text-muted-foreground">: {edge.condition}</span>
              {edge.availability !== 'active' && <span className="text-warning"> ({availabilityText[edge.availability]})</span>}
              {marks.taken.includes(edge.id) && <span className="text-primary"> · recorded path</span>}
              {marks.notTaken.includes(edge.id) && <span> · checked, not taken</span>}
            </li>
          ))}
        </ul>
      </section>

      <section className="rounded-lg border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold">Latest request</h3>
        <Recorded result={result} path={path} names={names} />
      </section>

      <section className="rounded-lg border border-warning/40 p-3">
        <h3 className="mb-1 text-sm font-semibold text-warning">Known limitations</h3>
        <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
          {catalogue.limitations.map((text) => <li key={text}>{text}</li>)}
        </ul>
      </section>
    </div>
  )
}
