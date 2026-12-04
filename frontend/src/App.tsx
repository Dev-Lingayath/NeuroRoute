import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { LoaderCircle, Plus, RefreshCw, Route, SendHorizontal } from 'lucide-react'
import { AnswerCard } from '@/components/AnswerCard'
import { Intelligence } from '@/components/Intelligence'
import { Journey } from '@/components/Journey'
import { ModeBadge } from '@/components/ModeBadge'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Textarea } from '@/components/ui/textarea'
import { TooltipProvider } from '@/components/ui/tooltip'
import { getStatus, postQuery, type Example, type QueryResult, type ServerStatus } from '@/lib/api'

interface Turn { id: number; question: string; result?: QueryResult; error?: string }

export default function App() {
  const [status, setStatus] = useState<ServerStatus | null>(null)
  const [statusError, setStatusError] = useState<string | null>(null)
  const [checking, setChecking] = useState(true)
  const [turns, setTurns] = useState<Turn[]>([])
  const [history, setHistory] = useState<Turn[]>([])
  const [question, setQuestion] = useState('')
  const [example, setExample] = useState<Example | null>(null)
  const [running, setRunning] = useState(false)
  const [view, setView] = useState<'chat' | 'explorer'>('chat')
  const nextId = useRef(1)
  const inFlight = useRef(false)   // blocks a double submit immediately
  const end = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)

  // Asked once on load, after a request, and when the user presses retry.
  // Never on a timer.
  const refresh = useCallback(() => {
    setChecking(true)
    getStatus()
      .then((value) => { setStatus(value); setStatusError(null) })
      .catch(() => {
        setStatus(null)
        setStatusError('The status check failed, so the mode and configuration are unknown. Start the API, then retry.')
      })
      .finally(() => setChecking(false))
  }, [])
  const asked = useRef(false)   // development mode runs effects twice
  useEffect(() => {
    if (!asked.current) { asked.current = true; refresh() }
  }, [refresh])
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [turns])

  async function submit(event?: FormEvent) {
    event?.preventDefault()
    const text = question.trim()
    if (!text || !status || inFlight.current) return
    inFlight.current = true
    setRunning(true)
    const turn: Turn = { id: nextId.current++, question: text }
    setTurns((all) => [...all, turn])
    setQuestion('')
    let done: Turn
    try {
      // A script is requested only for its own unchanged question.
      done = { ...turn, result: await postQuery(text, example?.question === text ? example.id : undefined) }
    } catch (error) {
      done = { ...turn, error: (error as Error).message }
    }
    setTurns((all) => all.map((item) => (item.id === done.id ? done : item)))
    setHistory((all) => [done, ...all].slice(0, 20))
    inFlight.current = false
    setRunning(false)
    refresh()
  }

  function onKey(event: KeyboardEvent) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void submit()
    }
  }

  const latest = turns.at(-1)?.result ?? null
  const exploring = view === 'explorer'

  return (
    <TooltipProvider>
      <div className={exploring
        ? 'grid h-full grid-cols-1 md:grid-cols-[15rem_minmax(0,1fr)]'
        : 'grid h-full grid-cols-[15rem_minmax(0,1fr)] lg:grid-cols-[15rem_minmax(0,1fr)_21rem]'}>
        <aside className={`min-h-0 flex-col gap-4 border-r bg-sidebar p-3 ${exploring ? 'hidden md:flex' : 'flex'}`}>
          <div className="flex items-center gap-2 px-1 pt-1">
            <Route className="size-5 text-primary" />
            <div>
              <p className="font-semibold tracking-tight">NeuroRoute</p>
              <p className="text-xs text-muted-foreground">Enterprise AI workspace</p>
            </div>
          </div>
          <Button variant="outline" className="justify-start" disabled={running}
            onClick={() => { setTurns([]); setQuestion(''); setExample(null); setView('chat') }}>
            <Plus /> New conversation
          </Button>
          <p className="px-1 text-xs font-semibold tracking-wider text-muted-foreground uppercase">Recent requests</p>
          <ScrollArea className="min-h-0 flex-1">
            {history.length === 0 && <p className="px-1 text-xs text-muted-foreground">None yet. Kept only until the page is closed.</p>}
            {history.map((item) => (
              <button key={item.id} type="button" disabled={running}
                onClick={() => setTurns([item])}
                className="block w-52 rounded-md px-2 py-1.5 text-left text-sm hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50">
                <span className="block truncate">{item.question}</span>
                <span className="text-xs text-muted-foreground">{item.result?.status.replaceAll('_', ' ') ?? 'Not completed'}</span>
              </button>
            ))}
          </ScrollArea>
          <p className="px-1 text-xs text-muted-foreground">Each question is handled on its own. Earlier messages are not remembered.</p>
        </aside>

        <main className="flex min-h-0 flex-col">
          <header className="flex flex-wrap items-center justify-between gap-2 border-b px-5 py-3">
            <h1 className="sr-only">NeuroRoute</h1>
            <div role="group" aria-label="View" className="flex gap-1">
              <Button size="sm" variant={exploring ? 'ghost' : 'secondary'} aria-pressed={!exploring}
                onClick={() => setView('chat')}>Conversation</Button>
              <Button size="sm" variant={exploring ? 'secondary' : 'ghost'} aria-pressed={exploring}
                onClick={() => setView('explorer')}>Graph Explorer</Button>
            </div>
            <ModeBadge mode={status?.mode ?? null} checking={checking} />
          </header>

          {exploring && (
            <div className="min-h-0 flex-1 overflow-y-auto">
              <div className="mx-auto max-w-4xl p-4 sm:p-5">
                <Journey result={latest} />
              </div>
            </div>
          )}

          {!exploring && <>

          <div className="min-h-0 flex-1 overflow-y-auto">
            <div className="mx-auto max-w-3xl space-y-4 p-5">
              {statusError && (
                <Alert variant="destructive">
                  <AlertTitle>Backend: Disconnected</AlertTitle>
                  <AlertDescription>
                    <p>Mode: Unknown · Configuration: Unavailable</p>
                    <p>{statusError}</p>
                    <Button size="sm" variant="outline" onClick={refresh} disabled={checking}>
                      <RefreshCw /> {checking ? 'Checking' : 'Retry connection'}
                    </Button>
                  </AlertDescription>
                </Alert>
              )}
              {status && !status.retrieval.available && (
                <Alert className="border-warning/40 text-warning">
                  <AlertTitle>Handbook search is unavailable</AlertTitle>
                  <AlertDescription>{status.retrieval.message}</AlertDescription>
                </Alert>
              )}

              {turns.length === 0 && (
                <div className="space-y-6 pt-10">
                  <div className="text-center">
                    <Route className="mx-auto size-9 text-primary" />
                    <h2 className="mt-3 text-3xl font-semibold tracking-tight">Welcome to NeuroRoute</h2>
                    <p className="mt-2 text-base">Ask about the handbook, or try an example.</p>
                    <p className="mt-1 text-sm text-muted-foreground">
                      {status?.mode === 'live'
                        ? 'Live mode sends your question, and any retrieved passages, to Google. Use fictional data only.'
                        : status?.mode === 'offline'
                          ? 'Offline demonstration: replies are scripted. No language model is called.'
                          : checking ? 'Checking the backend.' : 'Examples appear when the backend is connected.'}
                    </p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    {status?.examples.map((item) => (
                      <button key={item.id} type="button"
                        onClick={() => { setQuestion(item.question); setExample(item); input.current?.focus() }}
                        className="rounded-lg border bg-card p-3 text-left hover:border-primary/50 focus-visible:ring-2 focus-visible:ring-ring">
                        <span className="text-xs font-medium text-primary">{item.id.replace(/^\d+\.\s*/, '')}</span>
                        <span className="mt-1 block text-sm">{item.question}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {turns.map((turn) => (
                <div key={turn.id} className="space-y-3">
                  <div className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-secondary px-4 py-2 text-sm break-words whitespace-pre-wrap">
                    {turn.question}
                  </div>
                  {turn.result && <AnswerCard result={turn.result} />}
                  {turn.error && (
                    <Alert variant="destructive">
                      <AlertTitle>The request did not complete</AlertTitle>
                      <AlertDescription>{turn.error}</AlertDescription>
                    </Alert>
                  )}
                  {!turn.result && !turn.error && (
                    <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                      <LoaderCircle className="size-4 animate-spin" /> Running. The result appears when the server finishes.
                    </p>
                  )}
                </div>
              ))}
              <div ref={end} />
            </div>
          </div>

          <form onSubmit={submit} className="border-t p-4">
            <div className="mx-auto max-w-3xl rounded-xl border border-primary/40 bg-card p-2 shadow-lg shadow-black/40 focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/30">
              <Textarea ref={input} aria-label="Your question" aria-describedby="keys" value={question} rows={2}
                maxLength={status?.max_question_chars}
                placeholder="Ask a question"
                onChange={(event) => setQuestion(event.target.value)} onKeyDown={onKey}
                className="max-h-40 resize-none border-0 bg-transparent text-base shadow-none focus-visible:ring-0 md:text-base dark:bg-transparent" />
              <div className="flex items-center justify-between gap-3 px-1 pt-1">
                <p id="keys" className="text-xs text-muted-foreground">
                  <kbd className="rounded border bg-muted px-1.5 py-0.5">Enter</kbd> to send ·{' '}
                  <kbd className="rounded border bg-muted px-1.5 py-0.5">Shift</kbd> +{' '}
                  <kbd className="rounded border bg-muted px-1.5 py-0.5">Enter</kbd> for a new line
                </p>
                <Button type="submit" size="lg" disabled={!status || running || !question.trim()}>
                  <SendHorizontal /> Send
                </Button>
              </div>
            </div>
          </form>
          </>}
        </main>

        {!exploring && (
          <aside aria-label="Intelligence panel" className="hidden min-h-0 overflow-y-auto border-l bg-sidebar lg:block">
            <Intelligence result={latest} status={status} checking={checking} onRetry={refresh} />
          </aside>
        )}
      </div>
    </TooltipProvider>
  )
}
