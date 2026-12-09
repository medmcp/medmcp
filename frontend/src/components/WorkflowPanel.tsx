import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { useConfirm } from '../confirm'
import { usePathCompletions } from '../pathCompletion'
import type { Completion, CompletionKind } from '../pathCompletion'
import { CompletionList } from './PathCompletion'
import type { ReactNode } from 'react'
import {
  batchFromPlan,
  deleteWorkflow,
  distillSession,
  downloadRunExport,
  exportWorkflow,
  fetchRuns,
  fetchWorkflowDetail,
  fetchWorkflows,
  fetchWorkspaceRoot,
  importWorkflow,
  renameWorkflow,
  replayPreview,
} from '../api'
import { getDraggedFilePath } from '../dragState'
import { formatDuration } from '../format'
import { groupByItem } from '../runLog'
import type {
  BatchPlanSkip,
  ReplayFrame,
  ReplayPreviewResult,
  RunSummary,
  RunStatus,
  SelectionConfirmation,
    StackRequirement,
  WorkflowDetail,
  WorkflowListEntry,
} from '../types'
import { DRAG_PATH_MIME } from '../types'
import {
  AlertIcon,
  BookmarkPlusIcon,
  CheckIcon,
  ChevronRightIcon,
  FileIcon,
  PlayIcon,
  RefreshIcon,
  StopSquareIcon,
  TableIcon,
  FileImportIcon,
  XIcon,
} from './icons'

type ReplayStepFrame = Extract<ReplayFrame, { type: 'step' }>

/** localStorage key holding the run the page is following (reattached on reload). */
const ACTIVE_RUN_KEY = 'medmcp.activeRun'

/** Outcome of one batch item; `steps` counts its logged step frames. */
type ItemResult = { ok: boolean; error?: string | null; outputs: string[]; steps: number }

/** One row of the run editor: one value per required input, and — when the row
 *  came from a manifest — who it is (subject/session). */
type Row = { values: Record<string, string>; label?: string }

/** What the expanded workflow's detail area is currently showing. */
type Mode =
  | { kind: 'view' }
  | { kind: 'rename'; value: string }
  | {
      kind: 'run'
      source: RunSource
      rows: Row[]
      resultsDir: string
      /** The manifest the rows were loaded from ('' for hand-picked files). */
      manifest: string
      /** The folder a manifest's results go under, as the server resolved it. */
      outputRoot: string
    }

/** Where a run's inputs come from: files picked by hand (the default, prefilled
 *  from the explorer selection), or a table a cohort tool wrote. Which kind of
 *  table it is (a batch plan or a selection of scans) the server reads from the
 *  file, so the person never has to say. */
type RunSource = 'files' | 'table'

/** The two kinds of cohort table, as the server reports them on loading one. */
type TableKind = 'plan' | 'selection'

/** What the table source says before a table is loaded. */
const TABLE_TEXT = {
  placeholder: '…/batch_plan.csv or …_confirmed.csv',
  point:
    'Point at the table a cohort tool wrote (a batch plan, or a selection of scans): click the field, then the file in the explorer, or drag it in.',
  load: 'Load table',
  other: 'Load a different table',
}

/** What the table source says once a table is loaded, by its kind. */
const TABLE_KIND_TEXT: Record<TableKind, { loaded: string; ask: string; fix: string }> = {
  plan: {
    loaded: 'One row per subject, files found by the batch plan. Fix a path here if one is wrong.',
    ask: 'Say which column of the plan each input is:',
    fix: 'plan',
  },
  selection: {
    loaded:
      'One row per selected scan, or per subject and session when the workflow reads several scans.',
    ask: 'This workflow reads several scans. Say which selected series each one is:',
    fix: 'selection',
  },
}

/** One line about a confirmed selection: when, under which rules, what was decided by hand. */
function confirmationLine(c: SelectionConfirmation): string {
  const when = c.confirmed_at ? new Date(c.confirmed_at).toLocaleString() : 'at an unknown time'
  const parts = [
    `Confirmed selection (${when})`,
    `review rules v${c.rule_version ?? '?'}`,
    `${c.overrides} override${c.overrides === 1 ? '' : 's'}`,
  ]
  if (c.excluded > 0) {
    parts.push(`${c.excluded} subject-session${c.excluded === 1 ? '' : 's'} left out`)
  }
  return `${parts.join(' · ')}. The run records it with its SHA-256.`
}

const SOURCES: { value: RunSource; icon: ReactNode; title: string; hint: string }[] = [
  { value: 'files', icon: <FileIcon />, title: 'Files', hint: 'Pick scans by hand' },
  {
    value: 'table',
    icon: <TableIcon />,
    title: 'From a table',
    hint: 'A plan or selection',
  },
]

/** The run the panel is following: live, or finished and still on screen. */
type RunState = {
  runId: string
  workflow: string
  runs: Record<string, string>[]
  /** Subject/session per item when the rows came from a plan or selection. */
  labels: string[]
  total: number
  stepsPerItem: number
  startedAt: number
  lastStepAt: number
  /** Each item's result once it has one, at the item's own index: items finish out
   *  of order when the server runs several at once. */
  items: (ItemResult | undefined)[]
  log: ReplayStepFrame[]
  /** The steps in flight right now, with when each started: several when the server
   *  runs items side by side (a GPU step beside CPU steps of other items). */
  running: RunningStep[]
  status: RunStatus
  error?: string | null
  finishedAt?: number
  /** False while the socket is down and the panel is trying to get back on. */
  attached: boolean
}

type RunningStep = { item: number; index: number; server: string; tool: string; since: number }

/** How many items have a result. */
function finishedCount(r: RunState): number {
  return r.items.filter((it) => it !== undefined).length
}

/** Fraction complete: finished items, plus each unfinished item's share of its steps. */
function runProgress(r: RunState): number {
  if (r.total === 0) return 0
  let partial = 0
  if (r.stepsPerItem > 0) {
    for (const s of r.log) {
      if (r.items[s.item ?? 0] === undefined) partial += 1 / r.stepsPerItem
    }
  }
  return Math.min((finishedCount(r) + partial) / r.total, 1)
}

function basename(p: string): string {
  const i = p.lastIndexOf('/')
  return i >= 0 ? p.slice(i + 1) : p
}

/** A tool's absolute output path as a workspace path (what the viewer opens),
 *  or null when it lies outside the workspace. */
function workspacePath(p: string, root: string): string | null {
  if (!root) return null
  const prefix = root.endsWith('/') ? root : `${root}/`
  return p.startsWith(prefix) ? p.slice(prefix.length) : null
}

/** Shorten a value for display: absolute workspace paths become relative. */
function display(v: unknown, root: string): string {
  if (typeof v === 'string') return workspacePath(v, root) ?? v
  return JSON.stringify(v)
}

/** The first line of a tool error — the rest is stack/validation detail. */
function firstLine(err: string): string {
  const line = err.split('\n').find((l) => l.trim() !== '') ?? err
  return line.length > 160 ? `${line.slice(0, 157)}…` : line
}

/** How long a finished step took, from the timestamps on its frame. */
function stepDuration(s: ReplayStepFrame): number | null {
  if (!s.started_at || !s.finished_at) return null
  const a = Date.parse(s.started_at)
  const b = Date.parse(s.finished_at)
  return Number.isNaN(a) || Number.isNaN(b) ? null : Math.max(0, b - a)
}

type Input = { name: string; example: string; description: string; default?: string }

/** A readable column title for an input: the argument it feeds (from the
 *  distilled "the X for server:tool" description), a short description the user
 *  wrote, else the bare placeholder name. */
function inputTitle(i: Input): string {
  const m = /^the (\S+) for /.exec(i.description)
  if (m) return m[1]
  const d = i.description.trim()
  return d && d.length <= 32 ? d : i.name
}

/** The directory prefix every path in *paths* shares (with trailing slash), or ''. */
function commonDir(paths: string[]): string {
  if (paths.length === 0) return ''
  let prefix = paths[0].slice(0, paths[0].lastIndexOf('/') + 1)
  for (const p of paths) {
    while (prefix && !p.startsWith(prefix)) {
      prefix = prefix.slice(0, prefix.lastIndexOf('/', prefix.length - 2) + 1)
    }
  }
  return prefix
}

/** Labels that tell the items of a batch apart: each item's input paths,
 *  workspace-relative, minus whatever directory every item shares. A cohort of
 *  `patient_NN/visit_01/t1n_3d.nii.gz` reads as `patient_01/visit_01/t1n_3d.nii.gz`,
 *  and files that all sit in one folder read as bare names. */
function itemLabels(runs: Record<string, string>[], root: string): string[] {
  const rel = runs.map((run) =>
    Object.values(run)
      .filter((v) => v.trim() !== '')
      .map((v) => workspacePath(v, root) ?? v),
  )
  const shared = commonDir(rel.flat())
  return rel.map((paths, i) =>
    paths.length > 0
      ? paths.map((p) => (p.startsWith(shared) ? p.slice(shared.length) : p)).join(' + ')
      : `Item ${i + 1}`,
  )
}

/** Elapsed time, plus a counting-down ETA extrapolated from finished steps. */
function runTiming(r: RunState, now: number): string {
  const elapsed = now - r.startedAt
  let label = `elapsed ${formatDuration(elapsed)}`
  const totalSteps = r.total * r.stepsPerItem
  const doneSteps = r.log.length
  // Average over *finished* step time only (lastStepAt), not total elapsed —
  // otherwise a long in-flight step inflates the average and the ETA climbs.
  if (doneSteps > 0 && doneSteps < totalSteps) {
    const avgPerStep = (r.lastStepAt - r.startedAt) / doneSteps
    const remaining = avgPerStep * totalSteps - elapsed
    if (remaining > 0) label += ` · ~${formatDuration(remaining)} left`
  }
  return label
}

/** A tool error: its first line, with the rest behind a toggle. */
function ErrorText({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const head = firstLine(text)
  const more = text.trim() !== head.replace(/…$/, '') && text.includes('\n')
  return (
    <span className="wf-step-error">
      {head}
      {(more || head.endsWith('…')) && (
        <>
          {' '}
          <button type="button" className="btn-text wf-more" onClick={() => setOpen((v) => !v)}>
            {open ? 'less' : 'more'}
          </button>
          {open && <pre className="wf-error-full">{text}</pre>}
        </>
      )}
    </span>
  )
}

/** A path input that also accepts a file drag from the explorer. */
function PathCell({
  value,
  placeholder,
  onChange,
  onFocus,
  onCommit,
  complete = 'any',
  className = 'wf-batch-cell',
}: {
  value: string
  placeholder: string
  onChange: (v: string) => void
  onFocus?: () => void
  /** Called with the value once it is settled: on blur, on Enter, on a drop. */
  onCommit?: (v: string) => void
  /** What the completion list offers: any entry, folders, or cohort tables. */
  complete?: CompletionKind
  className?: string
}) {
  const [dropReady, setDropReady] = useState(false)
  // The field's rectangle while the completion list may show (null = closed).
  const [anchor, setAnchor] = useState<DOMRect | null>(null)
  const [highlight, setHighlight] = useState(-1)
  const listId = useId()
  const items = usePathCompletions(value, complete, anchor !== null)
  const shown = anchor !== null && items.length > 0
  const active = highlight < items.length ? highlight : -1

  const open = (el: HTMLInputElement) => setAnchor(el.getBoundingClientRect())
  const close = () => {
    setAnchor(null)
    setHighlight(-1)
  }
  /** Take a completion: a folder is entered (its entries come next), a file ends it. */
  const pick = (c: Completion) => {
    setHighlight(-1)
    if (c.dir) {
      onChange(`${c.path}/`)
      return
    }
    onChange(c.path)
    close()
    onCommit?.(c.path)
  }

  return (
    <>
      <input
        className={dropReady ? `${className} drop-ready` : className}
        value={value}
        placeholder={placeholder}
        autoComplete="off"
        spellCheck={false}
        role="combobox"
        aria-autocomplete="list"
        aria-expanded={shown}
        aria-controls={shown ? listId : undefined}
        aria-activedescendant={shown && active >= 0 ? `${listId}-${active}` : undefined}
        onFocus={(e) => {
          open(e.currentTarget)
          onFocus?.()
        }}
        onChange={(e) => {
          open(e.currentTarget)
          setHighlight(-1)
          onChange(e.target.value)
        }}
        onBlur={(e) => {
          close()
          onCommit?.(e.target.value)
        }}
        onKeyDown={(e) => {
          if (shown) {
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
              e.preventDefault()
              // Down from the field goes to the first entry; up from the first, back to the field.
              setHighlight(
                e.key === 'ArrowDown'
                  ? Math.min(active + 1, items.length - 1)
                  : Math.max(active - 1, -1),
              )
              return
            }
            if ((e.key === 'Enter' || e.key === 'Tab') && active >= 0) {
              // Enter takes the highlighted entry; it must not submit the form and start a run.
              e.preventDefault()
              pick(items[active])
              return
            }
            if (e.key === 'Escape') {
              // Close the list only, not the window or panel around the field.
              e.preventDefault()
              e.stopPropagation()
              close()
              return
            }
          }
          if (onCommit && e.key === 'Enter') {
            // Enter settles the field; it must not submit the form and start a run.
            e.preventDefault()
            close()
            onCommit(e.currentTarget.value)
          }
        }}
        onDragOver={(e) => {
          if (e.dataTransfer.types.includes(DRAG_PATH_MIME) || getDraggedFilePath() !== null) {
            e.preventDefault()
            setDropReady(true)
          }
        }}
        onDragLeave={() => setDropReady(false)}
        onDrop={(e) => {
          const path = e.dataTransfer.getData(DRAG_PATH_MIME) || getDraggedFilePath()
          if (path) {
            e.preventDefault()
            onChange(path)
            onCommit?.(path)
          }
          setDropReady(false)
        }}
      />
      {shown && (
        <CompletionList
          id={listId}
          anchor={anchor}
          items={items}
          active={active}
          onPick={pick}
          onHover={setHighlight}
        />
      )}
    </>
  )
}

/** The stacks a workflow needs, pinned by image(+digest) or version. */
const REQ_STATUS: Record<
  NonNullable<StackRequirement['status']>,
  { icon: ReactNode; cls: string }
> = {
  ok: { icon: <CheckIcon size={12} />, cls: 'ok' },
  missing: { icon: <XIcon size={12} />, cls: 'missing' },
  mismatch: { icon: <AlertIcon size={12} />, cls: 'mismatch' },
}

function Requirements({ requires }: { requires: StackRequirement[] }) {
  if (requires.length === 0) return null
  const mismatched = requires.filter((r) => r.status === 'mismatch')
  return (
    <div className="wf-requires">
      <span className="wf-requires-title">Requires</span>
      <ul className="wf-requires-list">
        {requires.map((r) => {
          const pin = r.image
            ? `${r.image}${r.digest ? ` @ ${r.digest.slice(0, 19)}…` : ''}`
            : r.version
              ? `v${r.version}`
              : ''
          const s = r.status ? REQ_STATUS[r.status] : null
          return (
            <li key={r.stack}>
              {s && <span className={`wf-req-status ${s.cls}`}>{s.icon}</span>}
              <code>{r.stack}</code>
              {pin && <span className="wf-req-pin">{pin}</span>}
            </li>
          )
        })}
      </ul>
      {mismatched.length > 0 && (
        <div className="wf-req-warn">
          A different version of {mismatched.map((r) => r.stack).join(', ')} is installed than this
          workflow was built with. Results may not reproduce exactly.
        </div>
      )}
    </div>
  )
}

function StepList({ steps }: { steps: { server: string; tool: string }[] }) {
  return (
    <ol className="wf-steps">
      {steps.map((s, i) => (
        <li key={i}>
          <code>{s.tool}</code>
        </li>
      ))}
    </ol>
  )
}

/** Where a run's results are saved: one line, the same for every source; until
 *  a folder is given, the placeholder says where they go by default. */
function ResultsRow({
  value,
  placeholder,
  onChange,
  onCommit,
}: {
  value: string
  placeholder: string
  onChange: (v: string) => void
  onCommit?: (v: string) => void
}) {
  return (
    <label className="wf-input-row">
      <span className="wf-input-label">
        <span className="wf-input-desc">Save results to</span>
      </span>
      <PathCell
        className="wf-input"
        value={value}
        placeholder={placeholder}
        onChange={onChange}
        onCommit={onCommit}
        complete="folder"
      />
    </label>
  )
}

/** The steps of one item, one line each: tick, tool, how long. */
function StepRows({
  steps,
  current,
  now,
  stepsPerItem,
}: {
  steps: ReplayStepFrame[]
  current?: RunningStep | null
  now?: number
  stepsPerItem?: number
}) {
  const rows = steps.map((s) => {
    const dur = stepDuration(s)
    return (
      <div key={s.index} className={s.ok ? 'wf-steprow' : 'wf-steprow fail'}>
        <span className={`status-dot ${s.ok ? 'ok' : 'fail'}`} />
        <code>{s.tool}</code>
        <span className="wf-recent-muted">
          {dur !== null ? formatDuration(dur) : ''}
        </span>
        {!s.ok && s.error && <ErrorText text={s.error} />}
      </div>
    )
  })
  if (current) {
    rows.push(
      <div key={`live-${current.index}`} className="wf-steprow live">
        <span className="status-dot busy" />
        <code>{current.tool}</code>
        <span className="wf-recent-muted">
          {now !== undefined ? formatDuration(now - current.since) : 'running'}
        </span>
      </div>,
    )
  }
  const remaining = (stepsPerItem ?? 0) - steps.length - (current ? 1 : 0)
  if (remaining > 0 && current) {
    rows.push(
      <div key="queued" className="wf-steprow queued">
        <span className="status-dot" />
        <span className="wf-recent-muted">
          {remaining} more step{remaining === 1 ? '' : 's'}
        </span>
      </div>,
    )
  }
  return <div className="wf-steprows">{rows}</div>
}

/** Shared empty bucket for items with no logged step yet, so the lookup below
 *  allocates nothing for the queued majority of a cohort. */
const NO_STEPS: ReplayStepFrame[] = []

/** One line per batch item — finished ones with their file count, the current
 *  one with its step, the rest folded into a count. Click a line for its steps. */
function ItemRows({ r, now, root }: { r: RunState; now: number; root: string }) {
  const [open, setOpen] = useState<number | null>(null)
  // The panel re-renders once a second while a run is live to move the
  // elapsed/ETA readout, and neither of these depends on that clock. The labels
  // walk every input of every item and take their common prefix; grouping the
  // log is one pass instead of a filter per item, which was O(items × log) and
  // ran for queued items that are never drawn.
  const labels = useMemo(() => {
    const paths = itemLabels(r.runs, root)
    return paths.map((p, i) => r.labels[i] || p)
  }, [r.runs, r.labels, root])
  const stepsByItem = useMemo(() => groupByItem(r.log), [r.log])
  const rows: ReactNode[] = []
  let queued = 0
  for (let i = 0; i < r.total; i++) {
    const it = r.items[i]
    // Needed before the skip below, not after: `isCurrent` reads its length.
    const steps = stepsByItem.get(i) ?? NO_STEPS
    const inFlight = it ? undefined : r.running.find((x) => x.item === i)
    const isCurrent =
      !it && (inFlight !== undefined || (steps.length > 0 && r.status === 'running'))
    if (!it && !isCurrent) {
      queued += 1
      continue
    }
    const dot = it ? (it.ok ? 'ok' : 'fail') : 'busy'
    const expanded = open === i
    rows.push(
      <div key={i} className="wf-itemrow-wrap">
        <button
          type="button"
          className={`wf-itemrow ${dot}`}
          onClick={() => setOpen(expanded ? null : i)}
        >
          <span className={`status-dot ${dot}`} />
          <span className="wf-itemrow-label">{labels[i]}</span>
          <span className="wf-recent-muted wf-itemrow-note">
            {it
              ? it.ok
                ? it.outputs.length > 0
                  ? `${it.outputs.length} file${it.outputs.length === 1 ? '' : 's'}`
                  : ''
                : expanded
                  ? ''
                  : firstLine(it.error ?? 'failed')
              : inFlight
                ? `step ${inFlight.index} of ${r.stepsPerItem} · ${inFlight.tool}`
                : 'starting'}
          </span>
        </button>
        {expanded && (
          <StepRows
            steps={steps}
            current={inFlight ?? null}
            now={now}
            stepsPerItem={r.stepsPerItem}
          />
        )}
      </div>,
    )
  }
  if (queued > 0) {
    rows.push(
      <div key="queued" className="wf-itemrow queued">
        <span className="status-dot" />
        <span className="wf-recent-muted">
          {queued} more item{queued === 1 ? '' : 's'} {r.status === 'running' ? 'queued' : 'not run'}
        </span>
      </div>,
    )
  }
  return <div className="wf-itemrows">{rows}</div>
}

/** "13 Nov, 14:02" from an ISO timestamp. */
function shortDate(iso: string): string {
  const t = Date.parse(iso)
  if (Number.isNaN(t)) return iso
  return new Date(t).toLocaleString(undefined, {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  })
}

/** The workflow's past runs, newest first, one line each: open one to see its
 *  items again (and, there, to download its report and record). */
function RunHistory({
  name,
  refresh,
  onOpen,
}: {
  name: string
  /** Changes whenever a followed run starts or ends, to refetch the list. */
  refresh: string
  onOpen: (runId: string) => void
}) {
  const [runs, setRuns] = useState<RunSummary[]>([])
  useEffect(() => {
    let stale = false
    fetchRuns(name, 8)
      .then((r) => {
        if (!stale) setRuns(r.runs)
      })
      .catch(() => undefined)
    return () => {
      stale = true
    }
  }, [name, refresh])
  if (runs.length === 0) return null
  return (
    <div className="wf-history">
      <span className="wf-requires-title">Past runs</span>
      <div className="wf-itemrows">
        {runs.map((r) => {
          const dot = r.status === 'done' ? 'ok' : r.status === 'running' ? 'busy' : 'fail'
          return (
            <button
              key={r.id}
              type="button"
              className={`wf-itemrow ${dot}`}
              onClick={() => onOpen(r.id)}
            >
              <span className={`status-dot ${dot}`} />
              <span className="wf-itemrow-label">{shortDate(r.started_at)}</span>
              <span className="wf-recent-muted wf-itemrow-note">
                {r.succeeded} of {r.total} done
                {r.failed > 0 ? ` · ${r.failed} failed` : ''}
                {r.status === 'cancelled' ? ' · stopped' : ''}
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

function ProgressBar({ frac, label, active }: { frac: number; label: string; active?: boolean }) {
  const pct = Math.round(Math.min(Math.max(frac, 0), 1) * 100)
  return (
    <div
      className="wf-progress"
      role="progressbar"
      aria-valuenow={pct}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <span className={active ? 'wf-progress-bar active' : 'wf-progress-bar'}>
        <span className="wf-progress-fill" style={{ width: `${pct}%` }} />
      </span>
      <span className="wf-progress-label">{label}</span>
    </div>
  )
}

function emptyRow(names: string[]): Row {
  return { values: Object.fromEntries(names.map((n) => [n, ''])) }
}

/** Put newly selected files into the editor: the first one into the cell the
 *  user last focused (if it is still there), the rest into the empty cells in
 *  row order, appending rows when none are left. Rows are never removed or
 *  reordered by a selection — "add a row, then click the file" must land the
 *  file in that row. */
function placeFiles(
  rows: Row[],
  names: string[],
  files: string[],
  focused: { row: number; name: string } | null,
): Row[] {
  if (names.length === 0 || files.length === 0) return rows
  const next = rows.map((r) => ({ values: { ...r.values } }))
  const queue = [...files]
  if (focused && next[focused.row] && names.includes(focused.name)) {
    next[focused.row].values[focused.name] = queue.shift() ?? ''
  }
  for (const row of next) {
    for (const n of names) {
      if (queue.length === 0) return next
      if (!(row.values[n] ?? '').trim()) row.values[n] = queue.shift() ?? ''
    }
  }
  while (queue.length > 0) {
    const row = emptyRow(names)
    for (const n of names) {
      if (queue.length === 0) break
      row.values[n] = queue.shift() ?? ''
    }
    next.push(row)
  }
  return next
}

/**
 * Personal-workflows panel: save the current chat as a reusable workflow,
 * rename/share it, and run its recipe deterministically (no LLM) on new
 * inputs. A run is a server-side job: it keeps going if this page goes
 * away, and the page reattaches to it on reload.
 */
// Memoized: App bumps `fsVersion` on every completed tool call / turn end to
// refresh the explorer and viewer, but this panel doesn't read it — memo keeps
// those bumps (frequent during an agent turn) from re-rendering it, and keeps
// it from re-rendering each frame while a separator is dragged. Its props from
// App are stable refs.
export const WorkflowPanel = memo(function WorkflowPanel({
  distillSessionId,
  onWorkspaceChanged,
  selectedPaths = [],
}: {
  distillSessionId: string | null
  /** Called when a replay step may have written files into the workspace. */
  onWorkspaceChanged?: () => void
  /** Files multi-selected in the explorer — offered to the run editor. */
  selectedPaths?: string[]
}) {
  const [workflows, setWorkflows] = useState<WorkflowListEntry[] | null>(null)
  const [expanded, setExpanded] = useState<string | null>(null)
  const [detail, setDetail] = useState<WorkflowDetail | null>(null)
  const [mode, setMode] = useState<Mode>({ kind: 'view' })
  const [run, setRun] = useState<RunState | null>(null)
  const [preview, setPreview] = useState<{ key: string; result: ReplayPreviewResult } | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [planCsv, setPlanCsv] = useState('')
  const [planSkipped, setPlanSkipped] = useState<BatchPlanSkip[] | null>(null)
  // Which kind of table the server found in the file, once it has read it.
  const [planKind, setPlanKind] = useState<TableKind | null>(null)
  // A selection's confirmation record once loaded, or why the manifest was refused.
  const [planConfirmation, setPlanConfirmation] = useState<SelectionConfirmation | null>(null)
  const [planRefused, setPlanRefused] = useState<string | null>(null)
  // Loading a manifest: where results go (blank = the server's default), and —
  // when the server could not tell which column or series feeds an input — the
  // question it asked and the answers so far.
  const [outputRoot, setOutputRoot] = useState('')
  // The results folder the loaded table was bound with: the server places each
  // row's results when it reads the table, so another folder means reading it again.
  // Set only once that reading succeeded: while the field says something else, the
  // rows are still bound to this folder and must not run.
  const [loadedRoot, setLoadedRoot] = useState('')
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [ask, setAsk] = useState<{ unmapped: string[]; options: string[] } | null>(null)
  // Bumped shortly before a preview's token expires, so the editor asks again.
  const [previewRound, setPreviewRound] = useState(0)
  // The preview's resolved arguments, behind a disclosure: the steps are the confirmation.
  const [showArgs, setShowArgs] = useState(false)
  // Absolute workspace root: tool outputs come back absolute, the viewer wants
  // workspace-relative, and nobody wants to read the host prefix on every chip.
  const [root, setRoot] = useState('')
  // The editor cell the user focused last: a file clicked in the explorer goes
  // there first. State rather than a ref because it is read while adjusting
  // state during render (below), where refs are off limits.
  const [focusedCell, setFocusedCell] = useState<{ row: number; name: string } | null>(null)
  const runWs = useRef<WebSocket | null>(null)
  // The panel's scrolling body: a run card opens at its top.
  const bodyRef = useRef<HTMLDivElement | null>(null)
  // A dropped socket on a live run: the id to get back on, and a counter so a
  // second drop re-arms the timer even for the same id.
  const [reattach, setReattach] = useState<{ id: string; attempt: number } | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const reload = useCallback(
    () =>
      fetchWorkflows()
        .then((list) => {
          setWorkflows(list)
          setError(null)
        })
        .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e))),
    [],
  )

  // ── The run socket ──
  //
  // One socket per followed run. `first` is either a start request or an attach;
  // the server answers both with the same frame stream. Closing the socket never
  // stops the run — Stop is an explicit cancel message — so a drop while the run
  // is live is followed by a reattach.
  const followRun = useCallback(
    (first: Record<string, unknown>) => {
      runWs.current?.close()
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${proto}://${location.host}/ws/replay`)
      runWs.current = ws
      let finished = false
      let runId = typeof first.attach === 'string' ? first.attach : ''
      ws.onopen = () => ws.send(JSON.stringify(first))
      ws.onmessage = (ev: MessageEvent<string>) => {
        let frame: ReplayFrame
        try {
          frame = JSON.parse(ev.data) as ReplayFrame
        } catch {
          return
        }
        if (frame.type === 'started') {
          runId = frame.run_id
          localStorage.setItem(ACTIVE_RUN_KEY, frame.run_id)
          const startedAt = Date.parse(frame.started_at) || Date.now()
          setNow(Date.now())
          setReattach(null)
          setRun({
            runId: frame.run_id,
            workflow: frame.workflow,
            runs: frame.runs,
            labels: frame.labels ?? [],
            total: frame.total,
            stepsPerItem: frame.steps_per_item,
            startedAt,
            lastStepAt: startedAt,
            items: [],
            log: [],
            running: [],
            status: 'running',
            attached: true,
          })
          return
        }
        if (frame.type === 'step_started') {
          const f = frame
          const since = (f.started_at && Date.parse(f.started_at)) || Date.now()
          const started: RunningStep = {
            item: f.item ?? 0,
            index: f.index,
            server: f.server,
            tool: f.tool,
            since,
          }
          setRun((r) =>
            r
              ? {
                  ...r,
                  running: [
                    ...r.running.filter(
                      (x) => x.item !== started.item || x.index !== started.index,
                    ),
                    started,
                  ],
                  attached: true,
                }
              : r,
          )
          return
        }
        onWorkspaceChanged?.()
        if (frame.type === 'step') {
          const step = frame
          setRun((r) =>
            r
              ? {
                  ...r,
                  log: [...r.log, step],
                  running: r.running.filter(
                    (x) => x.item !== (step.item ?? 0) || x.index !== step.index,
                  ),
                  lastStepAt: Date.now(),
                  attached: true,
                }
              : r,
          )
        } else if (frame.type === 'item_result') {
          const res = frame
          setRun((r) => {
            if (!r) return r
            const at = res.item ?? 0
            const item: ItemResult = {
              ok: res.ok,
              error: res.error,
              outputs: res.outputs,
              steps: r.log.filter((s) => (s.item ?? 0) === at).length,
            }
            const items = [...r.items]
            items[at] = item
            return { ...r, items }
          })
        } else {
          finished = true
          const result = frame
          localStorage.removeItem(ACTIVE_RUN_KEY)
          setRun((r) => {
            if (!r) {
              // An attach that failed outright (unknown run): nothing to show.
              if (!result.ok && result.error) setError(result.error)
              return r
            }
            return {
              ...r,
              running: [],
              status: result.status ?? (result.ok ? 'done' : 'failed'),
              error: result.error,
              finishedAt: (result.finished_at && Date.parse(result.finished_at)) || Date.now(),
              attached: true,
            }
          })
        }
      }
      ws.onclose = () => {
        if (finished || runWs.current !== ws) return
        // The run is still going on the server; get back on it (see the
        // reattach effect below).
        setRun((r) => (r && r.status === 'running' ? { ...r, attached: false } : r))
        if (runId) setReattach((prev) => ({ id: runId, attempt: (prev?.attempt ?? 0) + 1 }))
      }
    },
    [onWorkspaceChanged],
  )

  useEffect(() => {
    if (!reattach) return
    const id = window.setTimeout(() => followRun({ attach: reattach.id }), 2000)
    return () => clearTimeout(id)
  }, [reattach, followRun])

  useEffect(() => {
    void reload()
    fetchWorkspaceRoot()
      .then(setRoot)
      .catch(() => undefined)
    // Pick the run up again after a reload: the one this page was following,
    // else whatever is live on the server (started from another tab).
    const remembered = localStorage.getItem(ACTIVE_RUN_KEY)
    if (remembered) {
      followRun({ attach: remembered })
    } else {
      fetchRuns(undefined, 1)
        .then((r) => {
          if (r.live[0]) followRun({ attach: r.live[0] })
        })
        .catch(() => undefined)
    }
    return () => runWs.current?.close()
    // Mount only: reattaching is a one-time decision, not something to redo
    // whenever a callback identity changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Tick once a second while a run is live so the elapsed/ETA readout updates;
  // slower otherwise so "5 min ago" labels stay honest.
  useEffect(() => {
    const live = run?.status === 'running'
    const id = setInterval(() => setNow(Date.now()), live ? 1000 : 30000)
    return () => clearInterval(id)
  }, [run?.status])

  // ── Explorer selection feeds the run editor ──
  // Adjusting state during render on a prop change (tracked via prevSel), the
  // React-recommended pattern for "derive state from a changed prop". Only the
  // files that were *added* to the selection are placed (see placeFiles), so a
  // deselect or a re-click changes nothing and no row is ever taken away.
  const [prevSel, setPrevSel] = useState<string[]>(selectedPaths)
  if (selectedPaths !== prevSel) {
    setPrevSel(selectedPaths)
    const added = selectedPaths.filter((p) => !prevSel.includes(p))
    if (mode.kind === 'run' && detail && added.length > 0) {
      if (mode.source === 'files') {
        const names = detail.inputs.filter((i) => !i.default).map((i) => i.name)
        setMode({ ...mode, rows: placeFiles(mode.rows, names, added, focusedCell) })
        setFocusedCell(null)
      } else if (mode.rows.length === 0) {
        setPlanCsv(added[0])
      }
    }
  }

  // ── Pre-flight preview, debounced on every edit ──
  // The run button is only enabled once the preview for exactly these rows has
  // come back: the resolved steps and per-row checks are the confirmation the
  // engine's no-permission-prompt design requires. The server starts a run only
  // with the token that preview returned, for exactly these rows.
  const requiredNames = detail ? detail.inputs.filter((i) => !i.default).map((i) => i.name) : []
  const derivedNames = detail ? detail.inputs.filter((i) => i.default).map((i) => i.name) : []
  const completeRows =
    mode.kind === 'run'
      ? mode.rows.filter((r) => requiredNames.every((n) => (r.values[n] ?? '').trim() !== ''))
      : []
  const runBindings: Record<string, string>[] =
    mode.kind === 'run'
      ? completeRows.map((r) => {
          const values: Record<string, string> = {}
          requiredNames.forEach((n) => {
            values[n] = r.values[n].trim()
          })
          derivedNames.forEach((n) => {
            // A manifest places each item's results folder itself; by hand, one
            // folder for every row can be given, else the workflow's default.
            const placed = (r.values[n] ?? '').trim()
            if (mode.resultsDir.trim()) values[n] = mode.resultsDir.trim()
            else if (placed) values[n] = placed
          })
          return values
        })
      : []
  const runLabels = completeRows.map((r) => r.label ?? '')
  const previewKey =
    mode.kind === 'run' && detail
      ? JSON.stringify([detail.name, runBindings])
      : ''
  useEffect(() => {
    if (!previewKey || !detail) return
    if (runBindings.length === 0) return
    const name = detail.name
    const bindings = runBindings
    const id = window.setTimeout(() => {
      replayPreview(name, bindings)
        .then((result) => setPreview({ key: previewKey, result }))
        .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
    }, 350)
    return () => clearTimeout(id)
    // previewKey encodes everything the request depends on; previewRound renews it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [previewKey, previewRound])

  // A token is short-lived: preview again half a minute before it runs out.
  useEffect(() => {
    const ttl = preview?.result.expires_in
    if (!ttl) return
    const id = window.setTimeout(
      () => setPreviewRound((n) => n + 1),
      Math.max(ttl - 30, 5) * 1000,
    )
    return () => clearTimeout(id)
  }, [preview])

  // The workflow whose detail the panel currently wants. Guards against a
  // slow response for a previously clicked row overwriting the current one —
  // the detail's action buttons act on detail.name, so a stale detail under
  // another row's header would target the wrong workflow.
  const detailForRef = useRef<string | null>(null)

  const openDetail = async (name: string) => {
    setMode({ kind: 'view' })
    if (expanded === name) {
      detailForRef.current = null
      setExpanded(null)
      setDetail(null)
      return
    }
    detailForRef.current = name
    setExpanded(name)
    setDetail(null)
    try {
      const d = await fetchWorkflowDetail(name)
      if (detailForRef.current === name) setDetail(d)
    } catch (e) {
      if (detailForRef.current === name) {
        setError(e instanceof Error ? e.message : String(e))
        setExpanded(null)
      }
    }
  }

  const withBusy = async (label: string, fn: () => Promise<void>) => {
    setBusy(label)
    setError(null)
    try {
      await fn()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const showWorkflow = (wf: WorkflowDetail) => {
    detailForRef.current = wf.name
    setExpanded(wf.name)
    setDetail(wf)
    setMode({ kind: 'view' })
  }

  const saveChat = () =>
    withBusy('Saving the chat as a workflow…', async () => {
      if (!distillSessionId) return
      const wf = await distillSession(distillSessionId)
      await reload()
      showWorkflow(wf)
    })

  const exportFile = (name: string) => withBusy('Exporting…', () => exportWorkflow(name))

  const importFile = (file: File) =>
    withBusy('Importing workflow…', async () => {
      const wf = await importWorkflow(await file.text())
      await reload()
      showWorkflow(wf)
    })

  const confirmDialog = useConfirm()
  const remove = (name: string) =>
    void confirmDialog(`Delete workflow "${name}"?`, { body: 'This cannot be undone.' }).then(
      (ok) => ok && doRemove(name),
    )
  const doRemove = (name: string) => {
    void withBusy('Deleting…', async () => {
      await deleteWorkflow(name)
      detailForRef.current = null
      setExpanded(null)
      setDetail(null)
      await reload()
    })
  }

  const rename = (name: string, newName: string) =>
    withBusy('Renaming…', async () => {
      const slug = await renameWorkflow(name, newName)
      await reload()
      detailForRef.current = slug
      setExpanded(slug)
      setDetail(await fetchWorkflowDetail(slug))
      setMode({ kind: 'view' })
    })

  // Fill the editor from a manifest — a batch plan or a selection of
  // scans — so the roll-out is a review-and-run. Flagged (missing/ambiguous)
  // items are surfaced, never silently run; when the server cannot tell which
  // column or series feeds an input it asks, and the answer is sent back.
  const fillFromPlan = (name: string, resultsRoot: string = outputRoot) =>
    withBusy('Building the list of runs…', async () => {
      const res = await batchFromPlan(name, planCsv.trim(), mapping, resultsRoot.trim())
      setPlanKind(res.kind ?? null)
      setPlanConfirmation(res.confirmation ?? null)
      setPlanRefused(res.refused ? (res.error ?? 'this manifest cannot be rolled out') : null)
      if (res.refused) {
        setPlanSkipped(null)
        setAsk(null)
        return
      }
      if (!res.ok) {
        setPlanSkipped(null)
        const options = res.kind === 'selection' ? res.roles?.map((r) => r.role) : res.columns
        if (res.unmapped && res.unmapped.length > 0 && options && options.length > 0) {
          setMapping({ ...(res.kind === 'selection' ? res.role_map : res.column_map), ...mapping })
          setAsk({ unmapped: res.unmapped, options })
          return
        }
        setError(res.error ?? 'could not read the manifest')
        return
      }
      setAsk(null)
      setPlanSkipped(res.skipped)
      if (res.runs.length === 0) {
        setError('No ready items. Resolve the flagged rows first.')
        return
      }
      setLoadedRoot(resultsRoot.trim())
      setMode((m) =>
        m.kind === 'run'
          ? {
              ...m,
              rows: res.runs.map((values, i) => ({ values, label: res.labels?.[i] })),
              manifest: planCsv.trim(),
              outputRoot: res.output_root ?? '',
            }
          : m,
      )
    })

  /** Forget a manifest that was being loaded (its file, mapping and flags). */
  const resetManifest = () => {
    setPlanSkipped(null)
    setPlanKind(null)
    setPlanConfirmation(null)
    setPlanRefused(null)
    setPlanCsv('')
    setOutputRoot('')
    setLoadedRoot('')
    setMapping({})
    setAsk(null)
  }

  const beginRun = (d: WorkflowDetail) => {
    setPreview(null)
    resetManifest()
    setShowArgs(false)
    setFocusedCell(null)
    // Files is the default, prefilled from whatever is selected in the explorer.
    const names = d.inputs.filter((i) => !i.default).map((i) => i.name)
    setMode({
      kind: 'run',
      source: 'files',
      rows: placeFiles([emptyRow(names)], names, selectedPaths, null),
      resultsDir: '',
      manifest: '',
      outputRoot: '',
    })
  }

  /** Pick (or switch) where the inputs come from; switching starts over. */
  const chooseSource = (
    d: WorkflowDetail,
    m: Extract<Mode, { kind: 'run' }>,
    source: RunSource,
  ) => {
    if (source === m.source) return
    const names = d.inputs.filter((i) => !i.default).map((i) => i.name)
    setPreview(null)
    resetManifest()
    setFocusedCell(null)
    setMode({
      ...m,
      source,
      rows: source === 'files' ? placeFiles([emptyRow(names)], names, selectedPaths, null) : [],
      resultsDir: '',
      manifest: '',
      outputRoot: '',
    })
  }

  /** Start a previewed run: `token` is what the preview of exactly these rows
   *  returned. `labels` name the items; `manifest` and `outputRoot` say where
   *  the rows came from and where results go, for the run's record. */
  const startRun = (
    name: string,
    runs: Record<string, string>[],
    token: string,
    labels: string[] = [],
    manifest = '',
    outputRootUsed = '',
  ) => {
    setError(null)
    setPreview(null) // the token is spent
    followRun({ name, runs, labels, manifest, output_root: outputRootUsed, preview_token: token })
    showRunCard()
  }

  /** A run card opens (a run started, or a past one opened): the workflow it came
   *  from folds away and the panel scrolls up to the card, which sits on top. */
  const showRunCard = () => {
    detailForRef.current = null
    setExpanded(null)
    setDetail(null)
    setMode({ kind: 'view' })
    bodyRef.current?.scrollTo({ top: 0 })
  }

  const download = (runId: string) =>
    downloadRunExport(runId).catch((e: unknown) =>
      setError(`Download failed: ${e instanceof Error ? e.message : String(e)}`),
    )

  /** Put a finished run's unfinished items back in the editor, to check and run. */
  const reviewAgain = (r: RunState) =>
    withBusy('Loading…', async () => {
      const rows = r.runs
        .map((run, i) => {
          const values: Record<string, string> = {}
          for (const [k, v] of Object.entries(run)) values[k] = workspacePath(v, root) ?? v
          return { values, label: r.labels[i] || undefined }
        })
        .filter((_, i) => !r.items[i]?.ok)
      const d =
        detail && detail.name === r.workflow ? detail : await fetchWorkflowDetail(r.workflow)
      closeRun()
      detailForRef.current = d.name
      setExpanded(d.name)
      setDetail(d)
      setPreview(null)
      resetManifest()
      setShowArgs(false)
      setFocusedCell(null)
      setMode({ kind: 'run', source: 'files', rows, resultsDir: '', manifest: '', outputRoot: '' })
    })

  const stopRun = () => {
    runWs.current?.send(JSON.stringify({ type: 'cancel' }))
  }

  const closeRun = () => {
    runWs.current?.close()
    runWs.current = null
    localStorage.removeItem(ACTIVE_RUN_KEY)
    setRun(null)
  }

  const renderRun = (r: RunState) => {
    const live = r.status === 'running'
    const succeeded = r.items.filter((it) => it?.ok === true).length
    const failedRan = r.items.filter((it) => it?.ok === false).length
    const notRun = r.total - finishedCount(r)
    const retryRuns = r.runs.filter((_, i) => !r.items[i]?.ok)
    const duration = (r.finishedAt ?? now) - r.startedAt
    const single = r.total === 1
    const failedStep = single ? r.log.find((s) => !s.ok) : undefined
    return (
      <div className="wf-form">
        {live ? (
          <>
            <ProgressBar
              frac={runProgress(r)}
              active
              label={
                single
                  ? `step ${Math.min(r.log.length + 1, r.stepsPerItem)} of ${r.stepsPerItem}`
                  : `${finishedCount(r)} of ${r.total}`
              }
            />
            <div className="wf-timing">
              {!r.attached
                ? 'Connection lost — reconnecting. The run continues on the server.'
                : runTiming(r, now)}
            </div>
          </>
        ) : (
          <div className="wf-run-summary">
            {single ? (
              <span className={r.status === 'done' ? 'tally-ok' : 'tally-fail'}>
                {r.status === 'done'
                  ? 'Done'
                  : r.status === 'cancelled'
                    ? 'Stopped'
                    : failedStep
                      ? `Failed at step ${failedStep.index}`
                      : 'Failed'}
              </span>
            ) : (
              <>
                <span className="tally-ok">{succeeded} done</span>
                {failedRan > 0 && <span className="tally-fail">{failedRan} failed</span>}
                {notRun > 0 && <span className="tally-muted">{notRun} not run</span>}
              </>
            )}
            <span className="tally-muted">{formatDuration(duration)}</span>
          </div>
        )}
        {single ? (
          <>
            <StepRows
              steps={r.log}
              current={live ? (r.running[0] ?? null) : null}
              now={now}
              stepsPerItem={r.stepsPerItem}
            />
          </>
        ) : (
          <ItemRows r={r} now={now} root={root} />
        )}
        {!live && !single && r.error && r.status === 'failed' && failedRan === 0 && (
          <div className="wf-step-error">{firstLine(r.error)}</div>
        )}
        <div className="wf-actions">
          {live ? (
            <button className="btn-danger" onClick={stopRun} disabled={!r.attached}>
              <StopSquareIcon size={12} /> Stop
            </button>
          ) : (
            <>
              {retryRuns.length > 0 && (
                <button
                  className="btn-primary"
                  aria-label={
                    r.status === 'cancelled'
                      ? 'Check the items that did not finish, then run them.'
                      : 'Check what failed, then run it again.'
                  }
                  onClick={() => void reviewAgain(r)}
                >
                  {r.status === 'cancelled' ? <PlayIcon size={12} /> : <RefreshIcon size={12} />}{' '}
                  {r.status === 'cancelled' ? 'Resume' : 'Retry'}
                  {single ? '' : ` ${retryRuns.length}`}
                </button>
              )}
              <button className="btn-quiet" onClick={closeRun}>
                Close
              </button>
              <span className="wf-actions-secondary">
                <button
                  className="btn-quiet"
                  aria-description="A zip with the run's report to read (Markdown) and its full record (JSON)"
                  onClick={() => void download(r.runId)}
                >
                  Get documentation
                </button>
              </span>
            </>
          )}
        </div>
      </div>
    )
  }

  const renderEditor = (d: WorkflowDetail, m: Extract<Mode, { kind: 'run' }>) => {
    const required = d.inputs.filter((i) => !i.default)
    const derived = d.inputs.filter((i) => i.default)
    const ready = preview && preview.key === previewKey ? preview.result : null
    const readyItems = ready ? ready.items.filter((it) => it.ok) : []
    const complete = runBindings.length
    // Row i of the editor maps to binding j only when it is complete; keep the
    // preview verdicts aligned with the rows they were computed for.
    let bindingIdx = -1
    const rowVerdict = m.rows.map((r) => {
      const isComplete = requiredNames.every((n) => (r.values[n] ?? '').trim() !== '')
      if (!isComplete) return null
      bindingIdx += 1
      return ready?.items[bindingIdx] ?? null
    })
    // A loaded table's rows carry the results folder they were read with: while the
    // field names another one (being typed, being read again, or refused), a run
    // would write somewhere the field does not say.
    const rootPending =
      m.source === 'table' && m.rows.length > 0 && outputRoot.trim() !== loadedRoot
    const canRun =
      !!ready &&
      ready.ok &&
      !!ready.token &&
      readyItems.length > 0 &&
      run?.status !== 'running' &&
      !rootPending
    // The run controls appear once there is something to run: right away for
    // hand-picked files, after the plan has been loaded for a cohort.
    const showControls = m.source === 'files' || m.rows.length > 0
    const runnable = ready ? runBindings.filter((_, i) => ready.items[i]?.ok) : []
    const runnableLabels = ready ? runLabels.filter((_, i) => ready.items[i]?.ok) : []
    const text = m.source === 'files' ? null : TABLE_TEXT
    const kindText = planKind ? TABLE_KIND_TEXT[planKind] : null
    return (
      <form
        className="wf-form"
        onSubmit={(e) => {
          e.preventDefault()
          const token = ready?.token
          if (canRun && token) {
            startRun(d.name, runnable, token, runnableLabels, m.manifest, m.outputRoot)
          }
        }}
      >
        {required.length > 0 && (
          <div className="wf-source-cards" role="radiogroup">
            {SOURCES.map((o) => (
              <button
                key={o.value}
                type="button"
                role="radio"
                aria-checked={m.source === o.value}
                className={m.source === o.value ? 'wf-source-card active' : 'wf-source-card'}
                onClick={() => chooseSource(d, m, o.value)}
              >
                <span className="wf-source-icon">{o.icon}</span>
                <span className="wf-source-text">
                  <span className="wf-source-title">{o.title}</span>
                  <span className="wf-source-hint">{o.hint}</span>
                </span>
              </button>
            ))}
          </div>
        )}
        <div className="wf-hint">
          {required.length === 0
            ? 'This workflow takes no inputs.'
            : !text
              ? 'One row per run. Click a cell, then a file in the explorer, or drag a file into it.'
              : m.rows.length === 0
                ? text.point
                : (kindText?.loaded ?? '')}
        </div>
        {text && m.rows.length === 0 && (
          <>
            <div className="wf-batch-tools">
              <PathCell
                value={planCsv}
                placeholder={text.placeholder}
                onChange={setPlanCsv}
                complete="table"
              />
              <button
                type="button"
                className="btn-primary"
                disabled={
                  !planCsv.trim() || (ask !== null && ask.unmapped.some((n) => !mapping[n]))
                }
                onClick={() => void fillFromPlan(d.name)}
              >
                {text.load}
              </button>
            </div>
            {planRefused && <div className="wf-step-error">Not rolled out: {planRefused}</div>}
            {ask && (
              <>
                <div className="wf-hint">{TABLE_KIND_TEXT[planKind ?? 'plan'].ask}</div>
                {ask.unmapped.map((n) => {
                  const input = d.inputs.find((i) => i.name === n)
                  return (
                    <label key={n} className="wf-input-row">
                      <span className="wf-input-label">
                        <span className="wf-input-desc">
                          {input ? inputTitle(input) : n}
                          {input?.example ? ` (was ${basename(input.example)})` : ''}
                        </span>
                      </span>
                      <select
                        className="wf-input"
                        value={mapping[n] ?? ''}
                        onChange={(e) => setMapping({ ...mapping, [n]: e.target.value })}
                      >
                        <option value="">choose…</option>
                        {ask.options.map((o) => (
                          <option key={o} value={o}>
                            {o}
                          </option>
                        ))}
                      </select>
                    </label>
                  )
                })}
              </>
            )}
          </>
        )}
        {required.length > 0 && m.rows.length > 0 && (
          <div className="wf-batch-table">
            <div className="wf-batch-row wf-batch-head">
              <span className="wf-batch-idx">#</span>
              {required.map((i) => (
                <span key={i.name} className="wf-batch-col">
                  {inputTitle(i)}
                </span>
              ))}
              <span className="wf-batch-status" />
              <span className="wf-batch-rm" />
            </div>
            {m.rows.map((row, ri) => {
              const verdict = rowVerdict[ri]
              const warn = verdict?.findings.find((f) => f.severity === 'warning')
              return (
                <div key={ri} className="wf-batch-row">
                  <span className="wf-batch-idx">
                    {ri + 1}
                  </span>
                  {required.map((i) => (
                    <PathCell
                      key={i.name}
                      value={row.values[i.name] ?? ''}
                      placeholder={i.example ? `e.g. ${basename(i.example)}` : 'path'}
                      onFocus={() => setFocusedCell({ row: ri, name: i.name })}
                      onChange={(v) =>
                        setMode({
                          ...m,
                          rows: m.rows.map((r, j) =>
                            j === ri ? { ...r, values: { ...r.values, [i.name]: v } } : r,
                          ),
                        })
                      }
                    />
                  ))}
                  <span
                    className={`wf-batch-status ${verdict ? (verdict.ok ? (warn ? 'warn' : 'ok') : 'fail') : ''}`}
                  >
                    {verdict &&
                      (verdict.ok ? (
                        warn ? (
                          <AlertIcon size={12} />
                        ) : (
                          <CheckIcon size={12} />
                        )
                      ) : (
                        <XIcon size={12} />
                      ))}
                  </span>
                  <button
                    type="button"
                    className="btn-icon wf-batch-rm"
                    aria-label="Remove row"
                    onClick={() => setMode({ ...m, rows: m.rows.filter((_, j) => j !== ri) })}
                  >
                    <XIcon size={12} />
                  </button>
                </div>
              )
            })}
            {m.rows.some((_, ri) => rowVerdict[ri] && !rowVerdict[ri].ok) && (
              <div className="wf-row-problems">
                {m.rows.map((_, ri) => {
                  const v = rowVerdict[ri]
                  if (!v || v.ok) return null
                  const f = v.findings.find((x) => x.severity === 'error')
                  return (
                    <div key={ri} className="wf-step-error">
                      Row {ri + 1}
                      {m.rows[ri].label ? ` (${m.rows[ri].label})` : ''}: {v.error ?? 'cannot run'}
                      {f && f.entries.length > 0 && (
                        <span className="wf-nearest">
                          {' '}
                          — in <code>{f.nearest}</code>: {f.entries.slice(0, 4).join(', ')}
                          {f.entry_total > 4 ? ', …' : ''}
                        </span>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
            <div className="wf-batch-tools">
              {m.source === 'files' ? (
                <button
                  type="button"
                  className="btn-plain"
                  onClick={() => setMode({ ...m, rows: [...m.rows, emptyRow(requiredNames)] })}
                >
                  + Add row
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-text"
                  onClick={() => {
                    resetManifest()
                    setPreview(null)
                    setMode({ ...m, rows: [], manifest: '', outputRoot: '' })
                  }}
                >
                  {text?.other}
                </button>
              )}
            </div>
          </div>
        )}
        {planConfirmation && m.rows.length > 0 && (
          <div
            className="wf-hint"
          >
            {confirmationLine(planConfirmation)}
          </div>
        )}
        {planSkipped && planSkipped.length > 0 && (
          <div className="wf-hint wf-plan-skipped">
            {planSkipped.length} item(s) flagged and left out. Resolve them in the{' '}
            {kindText?.fix ?? 'table'}, then load it again:
            <ul className="wf-manual-list">
              {planSkipped.map((s, i) => (
                <li key={i}>
                  <code>
                    {s.subject}
                    {s.session ? `/${s.session}` : ''}
                  </code>{' '}
                  · {s.status}: {s.reason}
                </li>
              ))}
            </ul>
          </div>
        )}
        {required.length > 0 && (m.source === 'table' || derived.length > 0) && (
          <ResultsRow
            value={m.source === 'files' ? m.resultsDir : outputRoot}
            placeholder={
              m.source === 'files'
                ? 'the folder of each input file'
                : `${m.outputRoot ? display(m.outputRoot, root) : `results/medmcp/workflows/${d.name}`}/<subject>`
            }
            onChange={(v) =>
              m.source === 'files' ? setMode({ ...m, resultsDir: v }) : setOutputRoot(v)
            }
            onCommit={
              m.source === 'table' && m.rows.length > 0
                ? (v) => {
                    if (v.trim() !== loadedRoot) void fillFromPlan(d.name, v)
                  }
                : undefined
            }
          />
        )}
        {complete > 0 && ready && ready.steps.length > 0 && (
          <div className="wf-preview">
            <div className="wf-preview-head">
              <span className="wf-hint">
                {readyItems.length > 1
                  ? `Each of the ${readyItems.length} rows runs:`
                  : 'This runs:'}
              </span>
              <button
                type="button"
                className="wf-args-toggle"
                aria-expanded={showArgs}
                onClick={() => setShowArgs((v) => !v)}
              >
                Arguments
                <ChevronRightIcon
                  size={12}
                  className={showArgs ? 'wf-chevron open' : 'wf-chevron'}
                />
              </button>
            </div>
            <ol className="wf-steps">
              {ready.steps.map((s) => (
                <li key={s.index}>
                  <code>{s.tool}</code>
                  {showArgs && (
                    <div className="wf-args">
                      {Object.entries(s.arguments).map(([k, v]) => (
                        <div key={k}>
                          {k}: {display(v, root)}
                        </div>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ol>
            {showArgs && readyItems.length > 1 && (
              <div className="wf-hint">
                Arguments of row 1; the other rows differ only in their files.
              </div>
            )}
          </div>
        )}
        <div className="wf-actions">
          {showControls && (
            <button
              className="btn-primary"
              type="submit"
              disabled={!canRun}
            aria-description={
              canRun
                ? 'Run these exact steps. No LLM, no permission prompts.'
                : rootPending
                  ? 'The results folder changed: the table is read again for it first'
                  : complete === 0
                  ? 'Fill in at least one row'
                  : ready
                    ? (ready.error ?? 'nothing to run')
                    : 'Checking…'
            }
          >
            <PlayIcon size={12} />{' '}
            {ready && complete > readyItems.length && readyItems.length > 0
              ? `Run ${readyItems.length} of ${complete} rows`
              : readyItems.length > 1
                  ? `Run ${readyItems.length} rows`
                  : 'Run'}
            </button>
          )}
          <button className="btn-quiet" type="button" onClick={() => setMode({ kind: 'view' })}>
            Cancel
          </button>
          {complete > 0 && !ready && <span className="wf-recent-muted">Checking inputs…</span>}
        </div>
      </form>
    )
  }

  const renderDetail = (d: WorkflowDetail) => (
    <div className="wf-detail">
      {d.description && <div className="wf-desc">{d.description}</div>}
      {mode.kind === 'view' && (
        <>
          {d.steps.length > 0 ? (
            <StepList steps={d.steps} />
          ) : (
            <div className="wf-notice">
              This chat produced no replayable tool steps, so the workflow is empty.
            </div>
          )}
          {!d.replayable && d.replay_error && d.steps.length > 0 && (
            <div className="wf-notice">Can't run: {d.replay_error}</div>
          )}
          <Requirements requires={d.requires} />
          {d.manual_steps.length > 0 && (
            <div className="wf-notice">
              Includes manual step(s) a run can't do. Do these by hand:
              <ul className="wf-manual-list">
                {d.manual_steps.map((m, i) => (
                  <li key={i}>
                    <code>{m}</code>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="wf-actions">
            <button
              className="btn-primary wf-run-btn"
              disabled={!d.replayable}
              aria-description={
                d.replayable
                  ? 'Run these exact steps on new inputs. No LLM involved.'
                  : (d.replay_error ?? '')
              }
              onClick={() => beginRun(d)}
            >
              <PlayIcon size={12} /> Run
            </button>
            <span className="wf-actions-secondary">
              <button
                className="btn-quiet"
                onClick={() => setMode({ kind: 'rename', value: d.name })}
              >
                Rename
              </button>
              <button
                className="btn-quiet"
                aria-description="Saves a shareable .workflow.yaml file"
                onClick={() => void exportFile(d.name)}
              >
                Export
              </button>
              <button className="btn-quiet wf-delete" onClick={() => remove(d.name)}>
                Delete
              </button>
            </span>
          </div>
          <RunHistory
            name={d.name}
            refresh={`${run?.runId ?? ''}:${run?.status ?? ''}`}
            onOpen={(id) => {
              followRun({ attach: id })
              showRunCard()
            }}
          />
        </>
      )}

      {mode.kind === 'rename' && (
        <form
          className="wf-form"
          onSubmit={(e) => {
            e.preventDefault()
            if (mode.value.trim()) void rename(d.name, mode.value.trim())
          }}
        >
          <input
            className="wf-input"
            autoFocus
            value={mode.value}
            onChange={(e) => setMode({ kind: 'rename', value: e.target.value })}
          />
          <div className="wf-actions">
            <button className="btn-primary" type="submit">
              Rename
            </button>
            <button className="btn-quiet" type="button" onClick={() => setMode({ kind: 'view' })}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {mode.kind === 'run' && renderEditor(d, mode)}
    </div>
  )

  return (
    <div className="panel">
      <div className="panel-header">
        <span>Workflows</span>
        <span className="panel-actions">
          <button
            className="btn-icon"
            aria-label={
              distillSessionId
                ? 'Save chat as workflow'
                : 'Send a message in the chat first'
            }
            disabled={!distillSessionId || busy !== null}
            onClick={() => void saveChat()}
          >
            <BookmarkPlusIcon />
          </button>
          <button
            className="btn-icon"
            aria-label="Import workflow"
            disabled={busy !== null}
            onClick={() => fileInputRef.current?.click()}
          >
            <FileImportIcon />
          </button>
          <button className="btn-icon" aria-label="Refresh" onClick={() => void reload()}>
            <RefreshIcon />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".yaml,.yml"
            style={{ display: 'none' }}
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = '' // allow re-importing the same file
              if (file) void importFile(file)
            }}
          />
        </span>
      </div>
      <div ref={bodyRef} className="panel-body wf-body">
        {error && <div className="panel-error">{error}</div>}
        {busy && (
          <div className="wf-busy">
            <span className="status-dot busy" /> {busy}
          </div>
        )}
        {run && (
          <div className="wf-run-card">
            <div className="wf-run-card-head">
              <PlayIcon size={12} /> {run.workflow}
              <span className="wf-recent-muted wf-run-card-id">
                {run.total > 1 ? `${run.total} items` : 'single run'}
              </span>
            </div>
            {renderRun(run)}
          </div>
        )}
        {workflows !== null && workflows.length === 0 && !busy && (
          <div className="viewer-message">
            No saved workflows yet. Run an analysis in the chat, then click{' '}
            <BookmarkPlusIcon size={12} /> to turn it into a reusable, replayable workflow.
          </div>
        )}
        {workflows?.map((w) => (
          <div key={w.name} className="wf-item">
            <button className="wf-row" onClick={() => void openDetail(w.name)}>
              <ChevronRightIcon
                size={12}
                className={expanded === w.name ? 'wf-chevron open' : 'wf-chevron'}
              />
              <span className="wf-name">{w.name}</span>
            </button>
            {expanded === w.name &&
              (detail ? (
                renderDetail(detail)
              ) : (
                <div className="wf-busy">
                  <span className="status-dot busy" /> Loading…
                </div>
              ))}
          </div>
        ))}
      </div>
    </div>
  )
})
