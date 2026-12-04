import { CircleAlert, ShieldAlert, TriangleAlert } from 'lucide-react'
import { cn } from 'cn'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent } from '@/components/ui/card'
import type { QueryResult } from '@/lib/api'

export const isHighRisk = (r: QueryResult) => r.route?.risk?.label?.toLowerCase().startsWith('high') ?? false

export function statusTone(result: QueryResult): string {
  if (result.status === 'ERROR' || isHighRisk(result)) return 'border-destructive/60 text-destructive'
  // Only the backend's ACCEPTED means the answer passed every check.
  if (result.status === 'ACCEPTED' && !result.stopped_early) return 'border-emerald-500/60 text-emerald-400'
  return 'border-warning/60 text-warning'
}

export function AnswerCard({ result }: { result: QueryResult }) {
  const { answer } = result
  const Icon = isHighRisk(result) ? ShieldAlert : result.status === 'ERROR' ? CircleAlert : TriangleAlert
  return (
    <Card className={cn('gap-0 py-0', isHighRisk(result) && 'border-destructive/50')}>
      <CardContent className="space-y-3 p-4">
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="outline" className={cn('px-3 py-1 text-sm font-semibold tracking-wide', statusTone(result))}>
            <Icon /> {result.status.replaceAll('_', ' ')}
          </Badge>
          {isHighRisk(result) && <Badge variant="destructive">HIGH RISK</Badge>}
          <span className="text-xs text-muted-foreground">{result.status_meaning}</span>
        </div>

        {answer ? (
          <div className="space-y-2">
            <p className="text-xs font-medium tracking-wide text-primary">{answer.label}</p>
            <p className="text-sm leading-relaxed break-words whitespace-pre-wrap">{answer.text}</p>
            <p className="text-xs text-muted-foreground">
              {answer.source === 'scripted'
                ? 'Source: a script written for this demonstration. No model was called.'
                : `Requested model: ${answer.requested_model ?? 'not recorded'} · Served model: ${answer.served_model ?? 'not recorded'}`}
            </p>
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">No answer was produced.</p>
        )}

        {result.warnings.length > 0 && (
          <Alert className={cn(isHighRisk(result) || result.status === 'ERROR'
            ? 'border-destructive/50 text-destructive' : 'border-warning/40 text-warning')}>
            <Icon />
            <AlertTitle>Read before using this</AlertTitle>
            <AlertDescription className="text-current/90">
              {result.warnings.map((warning) => <p key={warning}>{warning}</p>)}
            </AlertDescription>
          </Alert>
        )}
      </CardContent>
    </Card>
  )
}
