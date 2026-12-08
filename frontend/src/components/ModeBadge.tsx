// Always in the header: how replies are being produced.
import { Badge } from '@/components/ui/badge'
import type { Mode } from '@/lib/api'

export function ModeBadge({ mode, checking }: { mode: Mode | null; checking: boolean }) {
  if (mode === null && checking)
    return <Badge variant="outline" className="text-muted-foreground">Checking backend…</Badge>
  if (mode === 'live')
    return <Badge className="bg-warning text-black">Live mode: Gemini API</Badge>
  if (mode === 'offline')
    return (
      <Badge variant="outline" className="border-scripted/60 px-3 py-1 text-scripted"
        title="Responses are prepared in advance and no language model is called.">
        Offline demonstration mode
      </Badge>
    )
  return <Badge variant="outline" className="border-destructive/60 text-destructive">Backend disconnected</Badge>
}
