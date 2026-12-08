// The pathway map: the preset configurations from GET /api/graphs drawn as
// routes through shared stations. It describes what each configuration CAN do.
// It is not a trace of a request and nothing on it is running. A station is
// hollow when the backend says it needs a component or data it does not have.
import { useState } from 'react'
import { cn } from 'cn'
import { Artwork } from '@/components/Brand'
import { LoadError, Loading, useLoad } from '@/components/Shared'
import { getGraphs, type GraphDefinition, type GraphNode } from '@/lib/api'

const STATIONS = [
  { id: 'retrieve', title: 'Search', x: 262 },
  { id: 'llm', title: 'Model', x: 362 },
  { id: 'format', title: 'Format', x: 462 },
  { id: 'calc', title: 'Calculator', x: 562 },
  { id: 'nli', title: 'Evidence', x: 662 },
  { id: 'verify', title: 'Verifier', x: 762 },
]
const ROUTER_X = 108, FIRST = 56, GAP = 46
const short = (g: GraphDefinition) => g.name.replace('NeuroRoute ', '')
const node = (g: GraphDefinition, id: string): GraphNode | undefined => g.nodes.find((n) => n.id === id)
const stationCount = (g: GraphDefinition) => STATIONS.filter((s) => node(g, s.id)).length

function ending(g: GraphDefinition): string {
  if (node(g, 'HUMAN_REVIEW')?.availability === 'active') return 'ends with a person'
  if (node(g, 'RETURNED_UNVERIFIED')?.availability === 'active') return 'ends unverified'
  return 'ending not stated'
}

export function PathwayMap({ lastGraph }: { lastGraph: string | null }) {
  const { data, error, loading, reload } = useLoad(getGraphs)
  const [picked, setPicked] = useState<string | null>(null)
  if (error) return <LoadError title="The pathway map could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <div className="surface p-5"><Loading what="the pathway map" /></div>

  const graphs = [...data.graphs].sort((a, b) =>
    Number(a.id === 'safe') - Number(b.id === 'safe') || stationCount(a) - stationCount(b))
  if (!graphs.length) return null
  const chosen = graphs.find((g) => g.id === (picked ?? lastGraph)) ?? graphs[0]
  const height = FIRST + (graphs.length - 1) * GAP + 34
  const mid = FIRST + ((graphs.length - 1) * GAP) / 2
  const noneAccepted = graphs.every((g) => node(g, 'ACCEPTED')?.availability !== 'active')

  const lane = (i: number) => {
    const y = FIRST + i * GAP
    return `M${ROUTER_X} ${mid}C${ROUTER_X + 55} ${mid} ${ROUTER_X + 55} ${y} ${ROUTER_X + 112} ${y}H806`
  }
  // The chosen route is drawn last, so it sits on top.
  const order = graphs.map((g, i) => ({ g, i })).sort((a, b) => Number(a.g === chosen) - Number(b.g === chosen))

  return (
    <section aria-label="Pathway map" className="surface overflow-hidden" data-testid="pathway-map">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b px-5 py-3">
        <div className="flex items-center gap-2">
          <Artwork art="cube" className="w-12" />
          <h3 className="text-base font-semibold">Where a request can go</h3>
        </div>
        <div role="group" aria-label="Highlight a pathway" className="flex flex-wrap gap-1.5">
          {graphs.map((g) => (
            <button key={g.id} type="button" aria-pressed={g === chosen} onClick={() => setPicked(g.id)}
              className={cn('rounded-full border px-3 py-1 text-xs font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring',
                g === chosen ? 'border-primary bg-primary/15 text-primary' : 'text-muted-foreground hover:border-primary/50 hover:text-foreground')}>
              {short(g)}
            </button>
          ))}
        </div>
      </header>

      <div className="overflow-x-auto px-3 pt-2">
        <svg viewBox={`0 0 960 ${height}`} className="h-auto w-full min-w-[44rem]" role="img"
          aria-label={`${chosen.name} is highlighted: ${STATIONS.filter((s) => node(chosen, s.id)).map((s) => s.title).join(', then ') || 'no stations'}; ${ending(chosen)}.`}>
          {STATIONS.map((s) => (
            <text key={s.id} x={s.x} y={20} textAnchor="middle" fontSize="13"
              className={node(chosen, s.id) ? 'fill-foreground' : 'fill-muted-foreground'}>{s.title}</text>
          ))}
          {order.map(({ g, i }) => {
            const on = g === chosen
            const y = FIRST + i * GAP
            return (
              <g key={g.id} onClick={() => setPicked(g.id)} className="cursor-pointer">
                <path d={lane(i)} fill="none" stroke="transparent" strokeWidth="18" />
                <path d={lane(i)} fill="none" strokeWidth="2" className="stroke-border" />
                {on && <path key={g.id} d={lane(i)} fill="none" strokeWidth="4" strokeLinecap="round" pathLength={1}
                  className="route-draw stroke-primary" />}
                {STATIONS.map((s) => {
                  const here = node(g, s.id)
                  if (!here) return null
                  const ready = here.availability === 'active'
                  return (
                    <circle key={s.id} cx={s.x} cy={y} r={on ? 8 : 6} strokeWidth="2"
                      strokeDasharray={ready ? undefined : '3 3'}
                      className={cn(ready ? (on ? 'fill-primary stroke-primary' : 'fill-muted-foreground stroke-muted-foreground')
                        : (on ? 'fill-card stroke-primary' : 'fill-card stroke-muted-foreground'))}>
                      <title>{here.label}{ready ? '' : ': needs a component or data'}</title>
                    </circle>
                  )
                })}
                <text x={822} y={y - 1} fontSize="14" fontWeight="600" className={on ? 'fill-primary' : 'fill-foreground'}>{short(g)}</text>
                <text x={822} y={y + 15} fontSize="12" className="fill-muted-foreground">{ending(g)}</text>
              </g>
            )
          })}
          <circle cx={ROUTER_X} cy={mid} r="13" strokeWidth="3" className="fill-card stroke-primary" />
          <text x={ROUTER_X - 24} y={mid - 4} textAnchor="end" fontSize="13" fontWeight="600" className="fill-foreground">Routing</text>
          <text x={ROUTER_X - 24} y={mid + 13} textAnchor="end" fontSize="12" className="fill-muted-foreground">and risk gate</text>
        </svg>
      </div>

      <div className="space-y-1.5 px-5 pb-4 text-sm">
        <p>
          <span className="font-semibold">{chosen.name}.</span> {chosen.description}
          {chosen.id === lastGraph && <span className="text-primary"> Your last request took this pathway.</span>}
        </p>
        <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-full bg-muted-foreground" /> Possible today</span>
          <span className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-full border border-dashed border-muted-foreground" /> Needs a component or data</span>
          <span>A description of the five presets, not a live request.{noneAccepted ? ' None can end as Accepted yet.' : ''}</span>
        </p>
      </div>
    </section>
  )
}
