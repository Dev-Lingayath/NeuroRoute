import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  Activity, ArrowUp, ChartColumn, Cpu, LayoutDashboard, MessageSquare, Plus, RefreshCw, type Route,
  Settings2, Waypoints,
} from 'lucide-react'
import { AnswerCard, Avatar } from '@/components/AnswerCard'
import { Artwork, SidebarBrand } from '@/components/Brand'
import { CommandHero } from '@/components/CommandHero'
import { DecisionSummary } from '@/components/DecisionSummary'
import { Intelligence } from '@/components/Intelligence'
import { ComponentsView, ConfigurationView, EvaluationView } from '@/components/Dashboards'
import { Journey } from '@/components/Journey'
import { OverviewView } from '@/components/Overview'
import { ModeBadge } from '@/components/ModeBadge'
import { Traces } from '@/components/Traces'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Textarea } from '@/components/ui/textarea'
import { TooltipProvider } from '@/components/ui/tooltip'
import { getStatus, type Example, type QueryResult, type ServerStatus } from '@/lib/api'
import { chips, emptyProgress, streamQuery, type Progress, type Verdict } from '@/lib/stream'
import { LiveProgress } from '@/components/LiveProgress'
import { evidenceUnavailable } from '@/lib/execution'
import { statusWord } from '@/lib/words'
import {
  browserStorage, clearHistory, loadHistory, saveConversation, titleOf, type StoredConversation,
} from '@/lib/history'

// One product. Chat is the front door; the rest is for looking underneath.
type View = 'chat' | 'overview' | 'explorer' | 'traces' | 'components' | 'evaluation' | 'configuration'
const VIEWS: { id: View; label: string; icon: typeof Route }[] = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'overview', label: 'System overview', icon: LayoutDashboard },
  { id: 'explorer', label: 'Graph Explorer', icon: Waypoints },
  { id: 'traces', label: 'Execution Traces', icon: Activity },
  { id: 'evaluation', label: 'Evaluation', icon: ChartColumn },
  { id: 'components', label: 'Components', icon: Cpu },
  { id: 'configuration', label: 'Configuration', icon: Settings2 },
]

// What the server says is happening now, in plain words. Read from the live
// events only; nothing is guessed ahead of them.
const DOING: Record<string, string> = {
  retrieve: 'Searching the handbook', llm_small: 'Preparing the reply', llm_large: 'Preparing the reply',
  calculator: 'Calculating', format_check: 'Checking the format', calc_check: 'Checking the arithmetic',
  nli_check: 'Checking the evidence', verify: 'Verifying',
}
function working(progress: Progress | undefined): string {
  const all = progress ? chips(progress) : []
  const now = all.find((c) => c.state === 'running') ?? all.filter((c) => c.state !== 'waiting').at(-1)
  return (now && DOING[now.kind]) || 'Choosing a pathway'
}

const viewFromHash = (): View | null =>
  VIEWS.find((item) => `#${item.id}` === window.location.hash)?.id ?? null

interface Turn {
  id: number; question: string; result?: QueryResult; error?: string; restored?: boolean
  // Live-stream state. Never saved to history: only question, result and error are.
  progress?: Progress; verdict?: Verdict; streamNote?: string | null
}

const ERROR_TITLE: Partial<Record<Verdict, string>> = {
  conflict: 'Another request is already running',
  invalid: 'The question was not accepted',
  stream_error: 'The server reported an error while streaming',
  no_result: 'The stream ended without a confirmed result',
  interrupted: 'The connection broke before a result arrived',
  left: 'Stopped watching before a result arrived',
  connection_failed: 'The connection failed',
}

export default function App() {
  const [status, setStatus] = useState<ServerStatus | null>(null)
  const [statusError, setStatusError] = useState<string | null>(null)
  const [checking, setChecking] = useState(true)
  const [turns, setTurns] = useState<Turn[]>([])
  // Saved in this browser only (localStorage). Loaded once; never sent anywhere.
  const [saved, setSaved] = useState<StoredConversation[]>(() => loadHistory(browserStorage()).conversations)
  const [historyProblem, setHistoryProblem] = useState<string | null>(() => loadHistory(browserStorage()).problem)
  const conversationId = useRef(`c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`)
  const restoring = useRef(false)   // reopening a conversation must not re-save it as new
  const [question, setQuestion] = useState('')
  const [example, setExample] = useState<Example | null>(null)
  const [running, setRunning] = useState(false)
  // The view is kept in the address (#traces), so a screen can be linked.
  const [view, setView] = useState<View>(() => viewFromHash() ?? 'chat')
  // Looking underneath one particular request, not just the latest one.
  const [focus, setFocus] = useState<{ result: QueryResult; question: string } | null>(null)
  const [traceFor, setTraceFor] = useState<string | null>(null)
  const [explain, setExplain] = useState<QueryResult | null>(null)
  const opener = useRef<HTMLElement | null>(null)   // focus returns here on close
  useEffect(() => { if (!explain) opener.current?.focus() }, [explain])
  useEffect(() => {
    const close = (event: globalThis.KeyboardEvent) => { if (event.key === 'Escape') setExplain(null) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])
  const nextId = useRef(1)
  const inFlight = useRef(false)   // blocks a double submit immediately
  const watching = useRef<AbortController | null>(null)   // stops READING when the page goes away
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
        setStatusError('The status check failed, so the mode and configuration are unavailable. Start the API, then retry.')
      })
      .finally(() => setChecking(false))
  }, [])
  const asked = useRef(false)   // development mode runs effects twice
  useEffect(() => {
    if (!asked.current) { asked.current = true; refresh() }
  }, [refresh])
  // While a request runs, follow its progress. Once it has a result, show the
  // TOP of that turn: the question and answer, with the summary below.
  useEffect(() => {
    const last = turns.at(-1)
    const done = last?.result && document.querySelector(`[data-turn="${last.id}"]`)
    if (done) done.scrollIntoView({ block: 'start' })
    else end.current?.scrollIntoView({ block: 'end' })
  }, [turns, view])
  useEffect(() => { window.history.replaceState(null, '', `#${view}`) }, [view])
  useEffect(() => {
    const follow = () => { const next = viewFromHash(); if (next) setView(next) }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])
  // Leaving the page only stops this browser from reading. It does not
  // cancel the server's work: the backend finishes and keeps its trace.
  useEffect(() => () => watching.current?.abort(), [])

  // Save after every finished turn. Not while a request is still running,
  // and not when a saved conversation was only reopened.
  useEffect(() => {
    if (restoring.current) { restoring.current = false; return }
    if (!turns.length || turns.some((turn) => !turn.result && !turn.error)) return
    const next = saveConversation(browserStorage(), saved, {
      id: conversationId.current, savedAt: new Date().toISOString(),
      turns: turns.map(({ question, result, error }) => ({ question, result, error })),
    })
    setSaved(next.conversations)
    setHistoryProblem(next.problem)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [turns])

  function reopen(conversation: StoredConversation) {
    restoring.current = true
    conversationId.current = conversation.id
    setTurns(conversation.turns.map((turn) => ({ ...turn, id: nextId.current++, restored: true })))
    setQuestion(''); setExample(null); setView('chat')
  }

  function startNew() {
    conversationId.current = `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
    setTurns([]); setQuestion(''); setExample(null); setView('chat')
  }

  function clearAll() {
    if (!window.confirm('Delete all conversation history saved in this browser? This cannot be undone.')) return
    setHistoryProblem(clearHistory(browserStorage()))
    setSaved([])
  }

  // `again` repeats an earlier question (Retry); otherwise the box is sent.
  async function submit(event?: FormEvent, again?: string) {
    event?.preventDefault()
    const text = (again ?? question).trim()
    if (!text || !status || inFlight.current) return
    inFlight.current = true
    setRunning(true)
    const turn: Turn = { id: nextId.current++, question: text }
    setTurns((all) => [...all, turn])
    if (again === undefined) setQuestion('')   // Retry keeps a half-typed draft
    // The home composer is replaced by the conversation one: keep the cursor in it.
    window.setTimeout(() => input.current?.focus(), 0)
    const controller = new AbortController()
    watching.current = controller
    let done: Turn
    try {
      // A script is requested only for its own unchanged question. The
      // request is sent once: no retry, and no fallback after streaming began.
      const outcome = await streamQuery(
        text, example?.question === text ? example.id : status.examples.find((item) => item.question === text)?.id,
        (progress) => setTurns((all) => all.map((item) => (item.id === turn.id ? { ...item, progress } : item))),
        { signal: controller.signal })
      done = outcome.result
        ? { ...turn, result: outcome.result, progress: outcome.progress, verdict: outcome.verdict, streamNote: outcome.message }
        : { ...turn, error: outcome.message ?? 'The request did not complete.', progress: outcome.progress, verdict: outcome.verdict }
    } catch (error) {
      done = { ...turn, error: (error as Error).message }
    }
    watching.current = null
    setTurns((all) => all.map((item) => (item.id === done.id ? done : item)))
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
  const label = VIEWS.find((item) => item.id === view)?.label

  function go(next: View) {
    setFocus(null); setTraceFor(null); setView(next)
  }

  const composer = (large: boolean) => (
    <form onSubmit={submit} className={large ? 'w-full' : 'w-full border-t bg-sidebar/60 px-4 py-3'}>
      <div className={`mx-auto flex items-end gap-2 rounded-2xl border bg-card p-2 shadow-lg shadow-black/30 focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/30 ${large ? 'max-w-2xl' : 'max-w-3xl'}`}>
        <Textarea ref={input} name="question" autoComplete="off" aria-label="Your question" aria-describedby="keys" value={question}
          rows={large ? 2 : 1} maxLength={status?.max_question_chars} placeholder={large ? 'Ask a question…' : 'Ask another question…'}
          onChange={(event) => setQuestion(event.target.value)} onKeyDown={onKey}
          className="max-h-40 min-h-11 flex-1 resize-none border-0 bg-transparent text-base shadow-none focus-visible:ring-0 md:text-base dark:bg-transparent" />
        <Button type="submit" size="icon" className="size-11 rounded-xl" aria-label="Send" disabled={!status || running || !question.trim()}>
          <ArrowUp aria-hidden className="size-5" />
        </Button>
      </div>
      <p id="keys" className={large ? 'sr-only' : 'mx-auto mt-1.5 max-w-3xl px-2 text-xs text-muted-foreground'}>
        {large ? 'Press Enter to send, or Shift and Enter for a new line.'
          : 'Each question is answered on its own: earlier messages are not remembered. Enter sends.'}
      </p>
    </form>
  )

  const notices = (
    <>
      {statusError && (
        <Alert variant="destructive">
          <AlertTitle>Backend: Disconnected</AlertTitle>
          <AlertDescription>
            <p>{statusError}</p>
            <Button size="sm" variant="outline" onClick={refresh} disabled={checking}>
              <RefreshCw aria-hidden /> {checking ? 'Checking…' : 'Retry connection'}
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
    </>
  )

  return (
    <TooltipProvider>
      <a href="#main-content" onClick={(event) => { event.preventDefault(); document.getElementById('main-content')?.focus() }}
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-primary-foreground">
        Skip to content
      </a>
      <div className="grid h-full grid-cols-1 md:grid-cols-[15.5rem_minmax(0,1fr)]">
        <aside className="hidden min-h-0 flex-col gap-3 border-r bg-sidebar p-3 md:flex">
          <SidebarBrand />
          <Button variant="outline" className="justify-start rounded-lg" disabled={running} onClick={startNew}>
            <Plus aria-hidden /> New conversation
          </Button>

          <div className="flex min-h-0 flex-1 flex-col gap-1">
            <p className="px-2 text-xs font-semibold text-muted-foreground">Conversations</p>
            {historyProblem && <p role="status" className="px-2 text-xs text-warning">{historyProblem}</p>}
            <ScrollArea className="min-h-0 flex-1">
              {saved.length === 0 && <p className="px-2 py-1 text-xs text-muted-foreground">Nothing yet.</p>}
              {saved.map((item) => (
                <button key={item.id} type="button" disabled={running} data-conversation={item.id}
                  onClick={() => { setFocus(null); reopen(item) }}
                  title={`${item.turns.length} question${item.turns.length === 1 ? '' : 's'}`}
                  aria-current={turns.length > 0 && item.id === conversationId.current ? 'true' : undefined}
                  className="block w-52 truncate rounded-md px-2 py-1.5 text-left text-sm outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 aria-[current=true]:bg-secondary aria-[current=true]:font-semibold">
                  {titleOf(item)}
                </button>
              ))}
            </ScrollArea>
            {saved.length > 0 && (
              <button type="button" disabled={running} onClick={clearAll}
                className="rounded-md px-2 py-1 text-left text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
                Clear history
              </button>
            )}
            <p className="px-2 text-xs text-muted-foreground">Saved in this browser only, not synced to other devices.</p>
          </div>

          <nav aria-label="View" className="flex flex-col border-t pt-2">
            {VIEWS.map((item) => (
              <a key={item.id} href={`#${item.id}`} aria-current={view === item.id ? 'page' : undefined}
                onClick={() => go(item.id)}
                className={view === item.id
                  ? 'flex items-center gap-2.5 rounded-md bg-secondary px-2.5 py-1.5 text-sm font-semibold outline-none focus-visible:ring-2 focus-visible:ring-ring'
                  : 'flex items-center gap-2.5 rounded-md px-2.5 py-1.5 text-sm text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring'}>
                <item.icon aria-hidden className={view === item.id ? 'size-4 text-primary' : 'size-4'} /> {item.label}
              </a>
            ))}
          </nav>
        </aside>

        <main id="main-content" tabIndex={-1} className="flex min-h-0 min-w-0 flex-col outline-none">
          <header className={`flex flex-wrap items-center justify-between gap-2 px-5 py-2.5 ${view === 'chat' ? '' : 'border-b'}`}>
            <nav aria-label="View (small screens)" className="flex w-full gap-1 overflow-x-auto [scrollbar-width:none] md:hidden">
              {VIEWS.map((item) => (
                <Button key={item.id} size="sm" variant={view === item.id ? 'secondary' : 'ghost'} className="shrink-0"
                  aria-current={view === item.id ? 'page' : undefined} onClick={() => go(item.id)}>{item.label}</Button>
              ))}
            </nav>
            <h1 className={view === 'chat' ? 'sr-only' : 'text-lg font-semibold'}>{label}</h1>
            <div className="ml-auto flex items-center gap-2">
              {saved.length > 0 && (
                <select aria-label="Open a saved conversation" value="" disabled={running}
                  onChange={(event) => { const item = saved.find((c) => c.id === event.target.value); if (item) { setFocus(null); reopen(item) } }}
                  className="h-8 w-24 rounded-md border bg-card px-1 text-xs text-foreground md:hidden">
                  <option value="">History</option>
                  {saved.map((item) => <option key={item.id} value={item.id}>{titleOf(item)}</option>)}
                </select>
              )}
              <Button size="sm" variant="outline" className="md:hidden" disabled={running} onClick={startNew}>
                <Plus aria-hidden /> New
              </Button>
              <ModeBadge mode={status?.mode ?? null} checking={checking} />
            </div>
          </header>

          {view !== 'chat' && (
            <div className="relative min-h-0 flex-1 overflow-y-auto">
              <div className="mx-auto max-w-6xl p-4 sm:p-6">
                {focus && view === 'explorer' && (
                  <p className="mb-4 flex flex-wrap items-center gap-3 rounded-lg border bg-card px-3 py-2 text-sm">
                    <span className="min-w-0 truncate">Showing the request: {focus.question}</span>
                    <Button size="sm" variant="outline" onClick={() => setView('chat')}>Back to the conversation</Button>
                  </p>
                )}
                {view === 'overview' && <CommandHero mode={status?.mode ?? null} lastGraph={latest?.graph?.id ?? null} onStart={startNew} />}
                {view === 'overview' && <OverviewView />}
                {view === 'explorer' && <Journey result={focus?.result ?? latest} />}
                {view === 'traces' && (traceFor ? <Traces requestId={traceFor} /> : <Traces />)}
                {view === 'components' && <ComponentsView />}
                {view === 'evaluation' && <EvaluationView />}
                {view === 'configuration' && <ConfigurationView />}
              </div>
            </div>
          )}

          {view === 'chat' && turns.length === 0 && (
            <div className="home-glow relative min-h-0 flex-1 overflow-y-auto">
              <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center gap-5 px-4 py-6">
                {notices}
                <Artwork art="lockup" alt="NeuroRoute, adaptive inference engine" className="w-full max-w-sm" />
                <div className="text-center">
                  <h2 className="text-[1.875rem] leading-tight font-semibold tracking-tight text-balance">What would you like to figure out today?</h2>
                  <p className="mt-1.5 text-base text-muted-foreground">Every request finds its own path.</p>
                </div>
                {composer(true)}
                <ul className="grid w-full gap-2 sm:grid-cols-2" aria-label="Suggested questions">
                  {status?.examples.map((item) => (
                    <li key={item.id}>
                      <button type="button"
                        onClick={() => { setQuestion(item.question); setExample(item); input.current?.focus() }}
                        className="h-full w-full rounded-xl border bg-card/60 px-3.5 py-2.5 text-left outline-none transition-colors hover:border-primary/50 hover:bg-card focus-visible:ring-2 focus-visible:ring-ring">
                        <span className="block text-sm font-semibold">{item.id.replace(/^\d+\.\s*/, '')}</span>
                        <span className="line-clamp-2 text-xs text-muted-foreground">{item.question}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="text-center text-xs text-muted-foreground">
                  {status?.mode === 'live' ? 'Live mode sends your question to Google. Use fictional data only.'
                    : status?.mode === 'offline' ? 'Offline demonstration mode: suggested requests and arithmetic return responses.'
                      : checking ? 'Checking the backend…' : 'Suggestions appear when the backend is connected.'}
                </p>
              </div>
            </div>
          )}

          {view === 'chat' && turns.length > 0 && <>
          <div className="relative min-h-0 flex-1 overflow-y-auto">
            <div className="mx-auto max-w-3xl space-y-8 px-4 py-4">
              {notices}
              {turns.map((turn) => (
                <div key={turn.id} data-turn={turn.id} className="space-y-4">
                  <h2 className="sr-only">Request and answer</h2>
                  <p className="sr-only" role="status">
                    {turn.result ? `Result received: ${statusWord(turn.result.status)}` : ''}
                  </p>
                  <div className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-secondary px-4 py-2.5 text-base break-words whitespace-pre-wrap">
                    {turn.question}
                  </div>
                  {turn.restored && (
                    <p className="text-xs text-muted-foreground">
                      Restored from this browser's history. Passage text and node inputs and outputs were not kept.
                    </p>
                  )}
                  <div className="flex gap-3">
                    <Avatar />
                    <div className="min-w-0 flex-1 space-y-3">
                      {turn.result && <AnswerCard result={turn.result} busy={running || !status} onRetry={() => void submit(undefined, turn.question)} />}
                      {turn.result && (
                        <DecisionSummary result={turn.result} question={turn.question}
                          events={turn.progress && turn.progress.log.length > 0
                            ? <LiveProgress progress={turn.progress} running={false} noEvidenceModel={evidenceUnavailable(turn.result)} />
                            : undefined}
                          onGraph={() => { setFocus({ result: turn.result!, question: turn.question }); setView('explorer') }}
                          onTrace={() => { setTraceFor(turn.result!.request_id); setView('traces') }}
                          onExplain={() => { opener.current = document.activeElement as HTMLElement; setExplain(turn.result!) }} />
                      )}
                      {turn.streamNote && (
                        <Alert className="border-warning/40 text-warning">
                          <AlertTitle>Execution events are incomplete</AlertTitle>
                          <AlertDescription>{turn.streamNote}</AlertDescription>
                        </Alert>
                      )}
                      {turn.error && (
                        <Alert variant="destructive">
                          <AlertTitle>{(turn.verdict && ERROR_TITLE[turn.verdict]) ?? 'The request did not complete'}</AlertTitle>
                          <AlertDescription>{turn.error}</AlertDescription>
                        </Alert>
                      )}
                      {!turn.result && !turn.error && (
                        <>
                          <p role="status" className="flex items-center gap-2.5 text-base text-muted-foreground">
                            <span aria-hidden className="size-2.5 animate-pulse rounded-full bg-primary motion-reduce:animate-none" />
                            {working(turn.progress)}…
                          </p>
                          <details className="fold text-xs">
                            <summary className="text-muted-foreground">Show execution steps</summary>
                            <div className="mt-2"><LiveProgress progress={turn.progress ?? emptyProgress()} running /></div>
                          </details>
                        </>
                      )}
                      {turn.error && turn.progress && turn.progress.log.length > 0 && (
                        <LiveProgress progress={turn.progress} running={false} />
                      )}
                    </div>
                  </div>
                </div>
              ))}
              <div ref={end} />
            </div>
          </div>
          {composer(false)}
          </>}
        </main>
      </div>

      {explain && (
        <div role="dialog" aria-label="Routing explanation"
          className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col border-l bg-sidebar shadow-2xl shadow-black/60">
          <div className="flex items-center justify-between border-b px-4 py-2.5">
            <h2 className="text-base font-semibold">Routing explanation</h2>
            <Button size="sm" variant="outline" autoFocus onClick={() => setExplain(null)}>Close</Button>
          </div>
          <aside aria-label="Intelligence panel" className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            <Intelligence result={explain} status={status} checking={checking} onRetry={refresh} />
          </aside>
        </div>
      )}
    </TooltipProvider>
  )
}
