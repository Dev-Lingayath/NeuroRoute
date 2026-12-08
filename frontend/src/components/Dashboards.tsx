// Models & Components, Evaluation, and Configuration & Budgets. All three
// are read-only views of backend reports. A value the backend did not
// supply is shown as "not recorded"; a measurement it marks NOT MEASURED
// is never turned into a number.
import { cn } from 'cn'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Chip, DataTable, LoadError, Loading, PageHeader, Panel, useLoad } from '@/components/Shared'
import {
  getComponents, getConfiguration, getEvaluation, type ComponentRow, type EvaluationReport,
} from '@/lib/api'
import {
  COMPONENT_LABEL, COMPONENT_NOTE, componentSource, configText, fmtRate, fmtWhen, isActive, measured,
  NOT_MEASURED, NOT_RECORDED, screenSafe,
} from '@/lib/dashboard'

// ------------------------------------------------------------ components
const SOURCE_TONE: Record<string, string> = {
  real: 'border-emerald-500/50 text-emerald-400',
  scripted: 'border-warning/60 text-warning', fake: 'border-warning/60 text-warning',
  untested: 'border-warning/60 text-warning',
  off: 'text-muted-foreground', unavailable: 'border-destructive/50 text-destructive',
  not_built: 'text-muted-foreground', unknown: 'text-muted-foreground',
}

function ComponentCard({ row }: { row: ComponentRow }) {
  const source = componentSource(row.source)
  const active = isActive(row)
  return (
    <li className="space-y-1.5 rounded-lg border bg-card p-3 text-sm" data-component={row.component} data-source={source}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">{row.component}</span>
        <Badge variant="outline" className={SOURCE_TONE[source]} title={COMPONENT_NOTE[source]}>{COMPONENT_LABEL[source]}</Badge>
        <Chip tone={active ? 'border-emerald-500/50 text-emerald-400' : 'text-muted-foreground'}>
          {active ? 'active' : 'inactive'}
        </Chip>
      </div>
      <p className="text-xs text-muted-foreground">{row.role}</p>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
        <dt className="text-muted-foreground">Local / offline</dt><dd>{row['local / offline'] ?? NOT_RECORDED}</dd>
        <dt className="text-muted-foreground">Available</dt><dd>{row.available ?? NOT_RECORDED}</dd>
        <dt className="text-muted-foreground">Load status</dt><dd>{row['load status'] ?? NOT_RECORDED}</dd>
      </dl>
      <p className="text-xs">{row.notes}</p>
    </li>
  )
}

export function ComponentsView() {
  const { data, error, loading, reload } = useLoad(getComponents)
  if (error) return <LoadError title="Components could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="components" />
  const counts = data.rows.reduce<Record<string, number>>((all, r) => {
    const s = componentSource(r.source)
    return { ...all, [s]: (all[s] ?? 0) + 1 }
  }, {})
  return (
    <div className="space-y-4">
      <PageHeader title="Models & Components">
        What this {data.mode} server has. Files on disk are reported as files on disk: a component is
        called loaded only when this process loaded it. A catalogue entry is not proof that it works.
      </PageHeader>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <Button size="sm" variant="outline" onClick={reload}>Refresh</Button>
        {Object.entries(counts).map(([s, n]) => (
          <Chip key={s} tone={SOURCE_TONE[s]}>{n} {COMPONENT_LABEL[componentSource(s)].toLowerCase()}</Chip>
        ))}
      </div>
      {data.rows.length === 0
        ? <Panel><p className="text-sm text-muted-foreground">The backend reported no components.</p></Panel>
        : <ul className="grid gap-3 md:grid-cols-2">{data.rows.map((r) => <ComponentCard key={r.component} row={r} />)}</ul>}
    </div>
  )
}

// ------------------------------------------------------------ evaluation
function Rate({ label, value }: { label: string; value: unknown }) {
  return (
    <div className="rounded-md border bg-muted p-2 text-xs">
      <p className="text-muted-foreground">{label}</p>
      <p className="mt-0.5 font-medium">{fmtRate(value)}</p>
    </div>
  )
}

function Development({ report }: { report: EvaluationReport }) {
  const dev = report.development
  if (!dev)
    return (
      <Panel title="Development measurements">
        <p className="text-sm text-warning">{report.development_problem ?? 'No development measurements exist.'}</p>
      </Panel>
    )
  const gate = dev.risk_gate ?? {}
  return (
    <Panel title="Development measurements" tone="warning">
      <p className="text-sm">{dev.label ?? 'Development measurements'}</p>
      <ul className="list-disc space-y-0.5 pl-5 text-xs text-muted-foreground">
        {(dev.caveats ?? []).map((c) => <li key={c}>{c}</li>)}
      </ul>
      <p className="pt-1 text-sm font-semibold">Risk gate (rules only)</p>
      <div className="grid gap-2 sm:grid-cols-2">
        <Rate label={`Recall: high-risk items caught (n = ${gate.n ?? NOT_RECORDED})`} value={gate.recall} />
        <Rate label="Precision" value={gate.precision} />
      </div>
      <p className="text-xs text-muted-foreground">
        Missed (false negatives): {gate.fn ?? NOT_RECORDED} · wrongly flagged: {gate.fp ?? NOT_RECORDED}.
        These are rates on a small development set, not a validation.
      </p>
      {gate.confusion_matrix && (
        <DataTable caption="Risk gate confusion matrix"
          rows={Object.entries(gate.confusion_matrix).map(([actual, row]) => ({ actual, ...row }))} />
      )}
    </Panel>
  )
}

export function EvaluationView() {
  const { data, error, loading, reload } = useLoad(getEvaluation)
  if (error) return <LoadError title="Evaluation could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="evaluation reports" />
  const paired = data.paired.view
  const nli = data.nli_diagnostic
  return (
    <div className="space-y-4">
      <PageHeader title="Evaluation">
        Results that exist in <code>results/</code>. Anything else is marked NOT MEASURED. Nothing on this page
        shows that NeuroRoute beats a fixed pipeline.
      </PageHeader>

      <Panel title="Available reports">
        <DataTable caption="Evaluation report files"
          rows={data.files.map((f) => ({ file: f.file, present: f.present ? 'yes' : 'NO',
            modified: f.present ? fmtWhen(f.modified) : '—' }))} />
      </Panel>

      <Panel title="Not measured" tone="warning">
        <ul className="space-y-1.5 text-sm">
          {data.gaps.map((g) => (
            <li key={g.measurement}>
              <span className={cn('mr-2 rounded border px-1.5 py-0.5 text-xs', measured(g.status) ? 'text-emerald-400' : 'border-warning/60 text-warning')}>
                {g.status}
              </span>
              {g.measurement}
              <span className="block text-xs text-muted-foreground">{g.why}</span>
            </li>
          ))}
        </ul>
      </Panel>

      <Panel title="Complexity estimator">
        <DataTable caption="Complexity estimator status" rows={data.estimator} />
        <p className="text-xs text-muted-foreground">
          Heuristic routing behaviour is not accuracy, and an uncertainty flag is not a calibrated confidence.
        </p>
      </Panel>

      <Panel title="Paired structural comparison">
        {!paired ? (
          <p className="text-sm text-muted-foreground">
            {data.paired.problem ?? 'No paired report.'} No paired run has been recorded. Run{' '}
            <code>python evaluate.py paired-demo</code> (offline, scripted replies) to make one.
          </p>
        ) : (
          <div className="space-y-3">
            <p className="rounded-md border border-warning/40 p-2 text-xs text-warning">
              STRUCTURAL comparison only. Components: {paired.components}.{' '}
              {paired.scripted_or_fake && 'Timings here are NOT real model latency. '}
              Answer quality is NOT MEASURED, so a difference below says nothing about better or worse answers.
            </p>
            <div className="flex flex-wrap gap-2 text-xs">
              <Chip>{fmtN(paired.pairs.eligible)} eligible inputs</Chip>
              <Chip>{fmtN(paired.pairs.completed)} complete pairs</Chip>
              <Chip tone={paired.pairs.incomplete ? 'border-warning/60 text-warning' : ''}>{fmtN(paired.pairs.incomplete)} incomplete</Chip>
            </div>
            {paired.incomplete_ids.length > 0 && (
              <p className="text-xs text-muted-foreground">Incomplete pairs are kept, not dropped: {paired.incomplete_ids.join(', ')}</p>
            )}
            <p className="text-xs font-semibold">Structure (counts and routes)</p>
            <DataTable caption="Structural measures per arm" rows={paired.structural} />
            <p className="text-xs font-semibold">Latency (measured and estimated, kept apart)</p>
            <DataTable caption="Measured and estimated latency per arm" rows={paired.latency} />
            <p className="text-xs font-semibold">Answer quality</p>
            <DataTable caption="Answer quality per arm" rows={paired.quality} />
            {paired.difference.length > 0 && (<>
              <p className="text-xs font-semibold">Structural difference on complete pairs</p>
              <DataTable caption="Structural difference from the adaptive arm" rows={paired.difference} />
            </>)}
            <p className="text-xs">Improvement over a fixed pipeline: <span className="text-warning">{paired.improvement}</span></p>
            <details className="text-xs">
              <summary className="cursor-pointer text-primary">What each arm is, and how it was run</summary>
              <ul className="mt-1 list-disc space-y-1 pl-5 text-muted-foreground">
                {Object.entries(paired.definitions).map(([arm, text]) => <li key={arm}><b>{arm}</b>: {text}</li>)}
                {paired.conditions.map((c) => <li key={c}>{c}</li>)}
              </ul>
            </details>
          </div>
        )}
      </Panel>

      <Development report={data} />

      <Panel title="Diagnostics">
        {nli ? (
          <div className="space-y-2">
            <p className="text-sm font-semibold">Local evidence model (NLI) on 30 hand-made pairs</p>
            <div className="flex flex-wrap gap-2 text-xs">
              <Chip>agrees with the expected label: {nli.agreement?.agree ?? '?'} of {nli.agreement?.of ?? '?'}</Chip>
              <Chip tone="border-warning/60 text-warning">
                unrelated-passage vetoes: {nli.unrelated_passage_probe?.vetoes ?? '?'} of {nli.unrelated_passage_probe?.trials ?? '?'}
              </Chip>
              <Chip>median time: {nli.inference_ms?.median ?? '?'} ms</Chip>
            </div>
            <p className="text-xs text-muted-foreground">
              A diagnostic, not a benchmark. It reports false contradictions, which is why the evidence
              check stays OFF by default.
            </p>
          </div>
        ) : <p className="text-xs text-muted-foreground">{data.nli_problem ?? 'No NLI diagnostic exists.'}</p>}
        <details className="text-xs">
          <summary className="cursor-pointer text-primary">Why the risk gate missed items</summary>
          {data.risk_diagnostic
            ? <pre className="mt-1 max-h-96 overflow-auto rounded bg-muted p-2 text-[11px] whitespace-pre-wrap">{screenSafe(data.risk_diagnostic)}</pre>
            : <p className="mt-1 text-muted-foreground">{data.risk_problem ?? 'No diagnostic exists.'}</p>}
        </details>
        <p className="text-xs text-muted-foreground">
          Final evaluation: {data.final_present ? 'a results/final/metrics.json exists' : `${NOT_MEASURED}. It has not been run.`}
        </p>
      </Panel>
    </div>
  )
}

const fmtN = (v: number | null | undefined) => (typeof v === 'number' ? String(v) : NOT_RECORDED)

// --------------------------------------------------------- configuration
export function ConfigurationView() {
  const { data, error, loading, reload } = useLoad(getConfiguration)
  if (error) return <LoadError title="Configuration could not be loaded" message={error} onRetry={reload} />
  if (loading || !data) return <Loading what="configuration" />
  return (
    <div className="space-y-4">
      <PageHeader title="Configuration & Budgets">
        Read-only. These are the values this {data.mode} server is running with, taken from <code>config.py</code>.
        Nothing here can be edited from the browser, and no key or secret is read or shown.
      </PageHeader>
      <div className="flex flex-wrap gap-2 text-xs">
        <Chip tone="border-emerald-500/50 text-emerald-400">read only</Chip>
        <Button size="sm" variant="outline" onClick={reload}>Refresh</Button>
      </div>
      {data.sections.length === 0 && <Panel><p className="text-sm text-muted-foreground">The backend reported no settings.</p></Panel>}
      {data.sections.map((section) => (
        <Panel key={section.title} title={section.title}>
          <dl className="divide-y text-sm">
            {section.rows.map((row) => (
              <div key={row.setting} className="grid gap-x-4 py-1.5 sm:grid-cols-[14rem_1fr]">
                <dt className="text-muted-foreground">{row.setting}</dt>
                <dd>
                  <span className="font-medium">{screenSafe(configText(row.value))}</span>
                  {row.note && <span className="block text-xs text-muted-foreground">{screenSafe(row.note)}</span>}
                </dd>
              </div>
            ))}
          </dl>
        </Panel>
      ))}
    </div>
  )
}
