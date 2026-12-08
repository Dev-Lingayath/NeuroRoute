// The top of the Command Center: the brand, what NeuroRoute does, and the
// pathway map.
// It reports no measurement; those come below, from the backend.
import { Artwork } from '@/components/Brand'
import { Button } from '@/components/ui/button'
import { PathwayMap } from '@/components/PathwayMap'
import type { Mode } from '@/lib/api'

export function CommandHero({ mode, lastGraph, onStart }: {
  mode: Mode | null; lastGraph: string | null; onStart: () => void
}) {
  return (
    <section className="mb-8 space-y-5">
      <div className="grid items-center gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="min-w-0">
          <Artwork art="lockup" alt="NeuroRoute, adaptive inference engine" className="w-full max-w-md" />
          <h2 className="mt-3 text-[1.75rem] leading-tight font-semibold tracking-tight">
            Every request gets its own pathway, and you can see why.
          </h2>
          <p className="mt-1.5 text-[0.9375rem] text-muted-foreground">
            A prototype.{' '}
            {mode === 'offline' ? 'In this offline demonstration model replies are scripted; routing, checks and search are real code.'
              : mode === 'live' ? 'Live mode is on: questions are sent to Google. Use fictional data only.'
                : 'The backend mode is not known.'}
          </p>
          <Button size="lg" className="mt-3" onClick={onStart}>Send a request</Button>
        </div>
        <figure className="hidden lg:block">
          <Artwork art="routing" alt="Illustration of one request branching into different kinds of handling" className="w-full" />
          <figcaption className="text-center text-xs text-muted-foreground">Concept illustration. The map below shows the real pathways.</figcaption>
        </figure>
      </div>
      <PathwayMap lastGraph={lastGraph} />
    </section>
  )
}
