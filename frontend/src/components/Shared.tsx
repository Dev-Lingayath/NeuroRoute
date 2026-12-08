// Small pieces shared by the dashboard views.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'
import { plain, statusWord } from '@/lib/words'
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
  return <p role="status" className="text-sm text-muted-foreground">Loading {what}…</p>
}

export function LoadError({ title, message, onRetry }: { title: string; message: string; onRetry: () => void }) {
  return (
    <Alert variant="destructive">
      <AlertTitle>{title}</AlertTitle>
      <AlertDescription>
        <p>{message}</p>
        <p>If the API was started before this feature was added, restart it.</p>
        <Button size="sm" variant="outline" onClick={onRetry}><RefreshCw aria-hidden /> Retry</Button>
      </AlertDescription>
    </Alert>
  )
}

// The view's name is the page heading in the top bar, so only the
// explanation is shown here; the title stays for screen readers.
export function PageHeader({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <h2 className="sr-only">{title}</h2>
      <p className="max-w-3xl text-[0.9375rem] text-muted-foreground">{children}</p>
    </div>
  )
}

export function Panel({ title, children, tone }: { title?: string; children: ReactNode; tone?: 'warning' }) {
  return (
    <section className={cn('surface space-y-3 p-5', tone === 'warning' && 'border-warning/40')}>
      {title && <h3 className={cn('text-base font-semibold', tone === 'warning' && 'text-warning')}>{title}</h3>}
      {children}
    </section>
  )
}

// Detail that is kept but starts closed.
export function Fold({ title, children, open }: { title: string; children: ReactNode; open?: boolean }) {
  return (
    <details className="fold surface px-5 py-3" open={open}>
      <summary className="text-base font-semibold">{title}</summary>
      <div className="mt-3 space-y-3">{children}</div>
    </details>
  )
}

const STATUS_TONE: Record<string, string> = {
  ACCEPTED: 'border-success/60 text-success',
  RETURNED_UNVERIFIED: 'border-warning/60 text-warning',
  HUMAN_REVIEW: 'border-destructive/60 text-destructive',
  ERROR: 'border-destructive/60 text-destructive',
}

export function StatusPill({ status }: { status: string }) {
  return (
    <span className={cn('rounded-full border px-2.5 py-0.5 text-xs font-medium whitespace-nowrap', STATUS_TONE[status] ?? 'text-muted-foreground')}>
      {statusWord(status)}
    </span>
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
    // `relative` keeps the screen-reader caption inside this box; without it
    // the hidden caption stretches the whole page.
    <div className="relative overflow-x-auto">
      <table className="w-full text-left text-[0.8125rem]">
        <caption className="sr-only">{caption}</caption>
        <thead className="text-muted-foreground">
          <tr>{columns.map((c) => <th key={c} scope="col" className="pr-4 pb-2 font-medium">{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t align-top hover:bg-muted/50">
              {columns.map((c) => (
                <td key={c} className="py-2 pr-4 break-words">
                  {row[c] === undefined || row[c] === null ? '—'
                    : typeof row[c] === 'object' ? JSON.stringify(row[c]) : plain(String(row[c]))}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
