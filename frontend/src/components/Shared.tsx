// Small pieces shared by the dashboard views.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'
import { cn } from 'cn'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { tableColumns } from '@/lib/dashboard'

// Loads once when the view opens, and again only when the user asks. Never
// on a timer, and never while a response is still being drawn.
export function useLoad<T>(fetcher: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const run = useRef(0)
  const load = useCallback(() => {
    const mine = ++run.current
    setLoading(true)
    setError(null)
    fetcher()
      .then((value) => { if (mine === run.current) setData(value) })
      .catch((problem: Error) => { if (mine === run.current) { setData(null); setError(problem.message) } })
      .finally(() => { if (mine === run.current) setLoading(false) })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  useEffect(load, [load])
  return { data, error, loading, reload: load }
}

export function Loading({ what }: { what: string }) {
  return <p role="status" className="text-sm text-muted-foreground">Loading {what}.</p>
}

export function LoadError({ title, message, onRetry }: { title: string; message: string; onRetry: () => void }) {
  return (
    <Alert variant="destructive">
      <AlertTitle>{title}</AlertTitle>
      <AlertDescription>
        <p>{message}</p>
        <p>If the API was started before this feature was added, restart it.</p>
        <Button size="sm" variant="outline" onClick={onRetry}><RefreshCw /> Retry</Button>
      </AlertDescription>
    </Alert>
  )
}

export function PageHeader({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="text-sm text-muted-foreground">{children}</p>
    </div>
  )
}

export function Panel({ title, children, tone }: { title?: string; children: ReactNode; tone?: 'warning' }) {
  return (
    <section className={cn('space-y-2 rounded-lg border bg-card p-3', tone === 'warning' && 'border-warning/40')}>
      {title && <h3 className={cn('text-sm font-semibold', tone === 'warning' && 'text-warning')}>{title}</h3>}
      {children}
    </section>
  )
}

export function Chip({ children, tone }: { children: ReactNode; tone?: string }) {
  return <span className={cn('rounded-full border px-2 py-0.5 text-xs', tone)}>{children}</span>
}

// Rows of strings. Columns are the union of the keys, so an odd row never
// hides a column; a missing cell shows a dash, never a number.
export function DataTable({ rows, caption }: { rows: Record<string, unknown>[]; caption: string }) {
  if (!rows.length) return <p className="text-xs text-muted-foreground">None recorded.</p>
  const columns = tableColumns(rows)
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <caption className="sr-only">{caption}</caption>
        <thead className="text-muted-foreground">
          <tr>{columns.map((c) => <th key={c} scope="col" className="pr-3 pb-1 font-medium">{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t align-top">
              {columns.map((c) => (
                <td key={c} className="py-1 pr-3 break-words">
                  {row[c] === undefined || row[c] === null ? '—'
                    : typeof row[c] === 'object' ? JSON.stringify(row[c]) : String(row[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
