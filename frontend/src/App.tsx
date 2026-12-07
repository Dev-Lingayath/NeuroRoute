import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { LoaderCircle, Plus, RefreshCw, Route, SendHorizontal } from 'lucide-react'
import { AnswerCard } from '@/components/AnswerCard'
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
import { emptyProgress, streamQuery, type Progress, type Verdict } from '@/lib/stream'
import { LiveProgress } from '@/components/LiveProgress'
import {
  browserStorage, clearHistory, loadHistory, saveConversation, titleOf, type StoredConversation,
} from '@/lib/history'

// One product, six views. Conversation and Graph Explorer show the latest
// request. The other four read the backend's own reports.
type View = 'overview' | 'chat' | 'explorer' | 'traces' | 'components' | 'evaluation' | 'configuration'
const VIEWS: { id: View; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'chat', label: 'Conversation' }, { id: 'explorer', label: 'Graph Explorer' },
  { id: 'traces', label: 'Traces' }, { id: 'components', label: 'Components' },
  { id: 'evaluation', label: 'Evaluation' }, { id: 'configuration', label: 'Configuration' },
]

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
  const [view, setView] = useState<View>('chat')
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
        setStatusError('The status check failed, so the mode and configuration are unknown. Start the API, then retry.')
      })
      .finally(() => setChecking(false))
  }, [])
  const asked = useRef(false)   // development mode runs effects twice
  useEffect(() => {
    if (!asked.current) { asked.current = true; refresh() }
  }, [refresh])
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [turns])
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

  function clearAll() {
    if (!window.confirm('Delete all conversation history saved in this browser? This cannot be undone.')) return
    setHistoryProblem(clearHistory(browserStorage()))
    setSaved([])
  }

  async function submit(event?: FormEvent) {
    event?.preventDefault()
    const text = question.trim()
    if (!text || !status || inFlight.current) return
    inFlight.current = true
    setRunning(true)
    const turn: Turn = { id: nextId.current++, question: text }
    setTurns((all) => [...all, turn])
    setQuestion('')
    const controller = new AbortController()
    watching.current = controller
    let done: Turn
    try {
      // A script is requested only for its own unchanged question. The
      // request is sent once: no retry, and no fallback after streaming began.
      const outcome = await streamQuery(
        text, example?.question === text ? example.id : undefined,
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
  const exploring = view !== 'chat'   // every view except Conversation uses the full width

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
            onClick={() => {
              conversationId.current = `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
              setTurns([]); setQuestion(''); setExample(null); setView('chat')
            }}>
            <Plus /> New conversation
          </Button>
          <p className="px-1 text-xs font-semibold tracking-wider text-muted-foreground uppercase">History</p>
          <p className="px-1 text-xs text-muted-foreground">
            Saved in this browser only. It is not synced to other devices or browsers and is not sent anywhere.
          </p>
          {historyProblem && <p role="status" className="px-1 text-xs text-warning">{historyProblem}</p>}
          <ScrollArea className="min-h-0 flex-1">
            {saved.length === 0 && <p className="px-1 text-xs text-muted-foreground">No saved conversation yet.</p>}
            {saved.map((item) => {
              const last = item.turns.at(-1)
              return (
                <button key={item.id} type="button" disabled={running} data-conversation={item.id}
                  onClick={() => reopen(item)}
                  className="block w-52 rounded-md px-2 py-1.5 text-left text-sm hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50">
                  <span className="block truncate">{titleOf(item)}</span>
                  <span className="text-xs text-muted-foreground">
                    {item.turns.length} question{item.turns.length === 1 ? '' : 's'} · {last?.result?.status.replaceAll('_', ' ') ?? 'not completed'}
                  </span>
                </button>
              )
            })}
          </ScrollArea>
          {saved.length > 0 && (
            <Button variant="outline" size="sm" className="justify-start" disabled={running} onClick={clearAll}>
              Clear history
            </Button>
          )}
          <p className="px-1 text-xs text-muted-foreground">Each question is handled on its own. Earlier messages are not remembered.</p>
        </aside>

        <main className="flex min-h-0 flex-col">
          <header className="flex flex-wrap items-center justify-between gap-2 border-b px-5 py-3">
            <h1 className="sr-only">NeuroRoute</h1>
            <nav aria-label="View" className="flex flex-wrap gap-1">
              {VIEWS.map((item) => (
                <Button key={item.id} size="sm" variant={view === item.id ? 'secondary' : 'ghost'}
                  aria-pressed={view === item.id} onClick={() => setView(item.id)}>{item.label}</Button>
              ))}
            </nav>
            <ModeBadge mode={status?.mode ?? null} checking={checking} />
          </header>

          {view !== 'chat' && (
            <div className="min-h-0 flex-1 overflow-y-auto">
              <div className="mx-auto max-w-4xl p-4 sm:p-5">
                {view === 'overview' && <OverviewView />}
                {view === 'explorer' && <Journey result={latest} />}
                {view === 'traces' && <Traces />}
                {view === 'components' && <ComponentsView />}
                {view === 'evaluation' && <EvaluationView />}
                {view === 'configuration' && <ConfigurationView />}
              </div>
            </div>
          )}

          {view === 'chat' && <>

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
                  {turn.restored && (
                    <p className="text-xs text-muted-foreground">
                      Restored from this browser's history. Passage text and node inputs and outputs were not kept.
                    </p>
                  )}
                  {turn.result && <AnswerCard result={turn.result} />}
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
                      <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                        <LoaderCircle className="size-4 animate-spin" /> Running. The answer appears when the server sends its final result.
                      </p>
                      <LiveProgress progress={turn.progress ?? emptyProgress()} running />
                    </>
                  )}
                  {(turn.result || turn.error) && turn.progress && turn.progress.log.length > 0 && (
                    <LiveProgress progress={turn.progress} running={false} />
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
