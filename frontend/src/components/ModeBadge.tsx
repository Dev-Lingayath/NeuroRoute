import { Badge } from '@/components/ui/badge'
import type { Mode } from '@/lib/api'

export function ModeBadge({ mode, checking }: { mode: Mode | null; checking: boolean }) {
  if (mode === null && checking)
    return <Badge variant="outline" className="text-muted-foreground">CHECKING BACKEND</Badge>
  if (mode === 'live')
    return <Badge className="bg-warning text-black">LIVE MODE · real Gemini calls</Badge>
  if (mode === 'offline')
    return <Badge variant="outline" className="border-primary/50 text-primary">OFFLINE DEMONSTRATION · scripted replies</Badge>
  return <Badge variant="outline" className="border-destructive/60 text-destructive">BACKEND DISCONNECTED · mode unknown</Badge>
}
