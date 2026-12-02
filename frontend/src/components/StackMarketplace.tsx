import { useEffect, useMemo, useState } from 'react'
import {
  ApiError,
  fetchCatalog,
  fetchInstalledStacks,
  fetchJobs,
  fetchSettings,
  saveSettings,
  stopJob,
  uninstallStack,
} from '../api'
import type { CatalogEntry, JobInfo, SettingsState, StackTool, ToolEffect } from '../types'
import { XIcon } from './icons'
import { Toggle } from './SettingsControls'
import { modalLayer } from '../modalLayer'

interface StackMarketplaceProps {
  open: boolean
  onClose: () => void
}

type Filter = 'all' | 'installed' | 'available' | 'gpu'

/** The approval card's chip for each declared effect: label and colour class. */
const EFFECT_CHIPS: Record<ToolEffect, { label: string; tone: string }> = {
  read_only: { label: 'Read-only', tone: 'risk-low' },
  writes_new: { label: 'Writes new files', tone: 'risk-info' },
  destructive: { label: 'Destructive', tone: 'risk-high' },
}

/** An installed stack's tools, one line each. Opened from the card's footer. */
function StackTools({ tools }: { tools: StackTool[] }) {
  return (
    <ul className="market-tools-list">
      {tools.map((t) => (
        <li key={t.name}>
          <code>{t.name}</code>
          {t.effect && EFFECT_CHIPS[t.effect] && (
            <span className={`risk-chip ${EFFECT_CHIPS[t.effect].tone}`}>
              {EFFECT_CHIPS[t.effect].label}
            </span>
          )}
        </li>
      ))}
    </ul>
  )
}

/** Add or remove one name from a set, returning a new set (for React state). */
function toggled(set: Set<string>, name: string): Set<string> {
  const next = new Set(set)
  if (!next.delete(name)) next.add(name)
  return next
}

/** One row of the merged view: what is installable, what is installed, and its state. */
interface StackItem {
  name: string
  image: string
  description: string
  gpu: boolean
  /** Runs with network egress. The workspace is mounted into every stack, so
   *  this separates a stack that can read your data from one that can send it. */
  network: boolean
  installed: boolean
  /** Enabled for the agent. Only meaningful once installed. */
  active: boolean
  /** Version string for a uv-tool stack; container stacks have none. */
  version?: string | null
  /** Installed but absent from the catalog — a hand-installed image or a local
   *  uv-tool stack. Shown so the list is the whole truth, not just the catalogue. */
  offCatalog: boolean
  /** Other stacks this stack requires to be installed and enabled alongside it. */
  dependencies: string[]
}

/**
 * Browse, install and enable imaging tool stacks.
 *
 * A window of its own rather than a section of the settings drawer: installing is
 * a browsing task — you scan descriptions, compare, search — and a narrow column
 * of switches is the wrong shape for it. Settings keeps what is genuinely a
 * setting; everything about *which tools exist* lives here.
 */
export function StackMarketplace({ open, onClose }: StackMarketplaceProps) {
  const [state, setState] = useState<SettingsState | null>(null)
  const [catalog, setCatalog] = useState<CatalogEntry[]>([])
  const [containerNames, setContainerNames] = useState<Set<string>>(new Set())
  // Installed stacks that run with egress, so the badge is right for stacks
  // installed before this was surfaced (and for off-catalogue ones).
  const [networkNames, setNetworkNames] = useState<Set<string>>(new Set())
  // Each installed stack's tools with their declared effects (empty until listed).
  const [toolsByStack, setToolsByStack] = useState<Map<string, StackTool[]>>(new Map())
  // Each installed stack's declared dependencies (stack names).
  const [depsByStack, setDepsByStack] = useState<Map<string, string[]>>(new Map())
  // Cards whose full description / tool list the reader opened.
  const [openDescs, setOpenDescs] = useState<Set<string>>(new Set())
  const [openTools, setOpenTools] = useState<Set<string>>(new Set())
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [busy, setBusy] = useState(false)
  const [installingImage, setInstallingImage] = useState<string | null>(null)
  const [progress, setProgress] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  // Set when an install stopped to ask about network access.
  const [consent, setConsent] = useState<{
    image: string
    name: string
    after?: () => void
  } | null>(null)
  // Set when disabling a stack would also disable active stacks that depend on it.
  const [disableConfirm, setDisableConfirm] = useState<{
    name: string
    dependents: string[]
  } | null>(null)
  // Set when uninstalling a stack is blocked because other installed stacks depend on it.
  const [uninstallBlocked, setUninstallBlocked] = useState<{
    name: string
    message: string
  } | null>(null)
  const [manualImage, setManualImage] = useState('')
  // Background jobs (a training, say) that are running right now. They outlive
  // the chat that started them, so this is where they can be seen and stopped.
  const [jobs, setJobs] = useState<JobInfo[]>([])

  useEffect(() => {
    if (!open) return
    let cancelled = false
    const load = () => {
      fetchJobs()
        .then((all) => {
          if (!cancelled) setJobs(all.filter((j) => j.status === 'running'))
        })
        .catch(() => {
          /* the list is a convenience; the window works without it */
        })
    }
    load()
    const timer = window.setInterval(load, 10000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [open])

  const onStopJob = async (job: JobInfo) => {
    try {
      await stopJob(job.id)
      setJobs((current) => current.filter((j) => j.id !== job.id))
      setNotice(`Stopped the background job of ${job.stack}.`)
    } catch (e) {
      setError(String(e))
    }
  }

  const mergeDeps = (inst: { name: string; dependencies?: string[] }[], cat: CatalogEntry[]) => {
    const map = new Map<string, string[]>()
    for (const c of cat) {
      if (c.dependencies && c.dependencies.length > 0) map.set(c.name, c.dependencies)
    }
    for (const i of inst) {
      if (i.dependencies && i.dependencies.length > 0) map.set(i.name, i.dependencies)
    }
    return map
  }

  const reload = async () => {
    const [s, inst, cat] = await Promise.all([
      fetchSettings(),
      fetchInstalledStacks(),
      fetchCatalog(),
    ])
    setState(s)
    setContainerNames(new Set(inst.map((i) => i.name)))
    setNetworkNames(new Set(inst.filter((i) => i.network).map((i) => i.name)))
    setToolsByStack(new Map(inst.map((i) => [i.name, i.tools ?? []])))
    setDepsByStack(mergeDeps(inst, cat))
    setCatalog(cat)
  }

  useEffect(() => {
    if (!open) return
    let cancelled = false
    Promise.all([fetchSettings(), fetchInstalledStacks(), fetchCatalog()])
      .then(([s, inst, cat]) => {
        if (cancelled) return
        setState(s)
        setContainerNames(new Set(inst.map((i) => i.name)))
        setNetworkNames(new Set(inst.filter((i) => i.network).map((i) => i.name)))
        setToolsByStack(new Map(inst.map((i) => [i.name, i.tools ?? []])))
        setDepsByStack(mergeDeps(inst, cat))
        setCatalog(cat)
        setError(null)
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(String(e))
      })
    return () => {
      cancelled = true
    }
  }, [open])

  // Confirmations clear themselves; they report something already done.
  useEffect(() => {
    if (!notice) return
    const t = window.setTimeout(() => setNotice(null), 4000)
    return () => window.clearTimeout(t)
  }, [notice])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  // Catalogue entries and installed stacks are two partial views of the same
  // thing, so merge them by name: a stack can be in the catalogue, installed, or
  // both, and an installed one that no catalogue lists must still be manageable.
  const items = useMemo<StackItem[]>(() => {
    const byName = new Map<string, StackItem>()
    for (const c of catalog) {
      const installedDeps = depsByStack.get(c.name)
      byName.set(c.name, {
        name: c.name,
        image: c.image,
        description: c.description,
        gpu: c.gpu,
        network: c.network || networkNames.has(c.name),
        installed: c.installed,
        active: false,
        offCatalog: false,
        dependencies: installedDeps && installedDeps.length > 0 ? installedDeps : (c.dependencies ?? []),
      })
    }
    for (const s of state?.stacks ?? []) {
      const existing = byName.get(s.name)
      if (existing) {
        existing.installed = true
        existing.active = s.active
        existing.version = s.version
        const installedDeps = depsByStack.get(s.name)
        if (installedDeps && installedDeps.length > 0) existing.dependencies = installedDeps
      } else {
        byName.set(s.name, {
          name: s.name,
          image: containerNames.has(s.name) ? 'container image' : '',
          description: '',
          gpu: false,
          network: networkNames.has(s.name),
          installed: true,
          active: s.active,
          version: s.version,
          offCatalog: true,
          dependencies: depsByStack.get(s.name) ?? [],
        })
      }
    }
    return [...byName.values()].sort((a, b) => a.name.localeCompare(b.name))
  }, [catalog, state, containerNames, networkNames, depsByStack])

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()
    return items.filter((i) => {
      if (filter === 'installed' && !i.installed) return false
      if (filter === 'available' && i.installed) return false
      if (filter === 'gpu' && !i.gpu) return false
      if (!q) return true
      return (
        i.name.toLowerCase().includes(q) ||
        i.description.toLowerCase().includes(q) ||
        i.image.toLowerCase().includes(q)
      )
    })
  }, [items, query, filter])

  const install = (image: string, after?: () => void, acceptNetwork = false) => {
    if (!image || busy) return
    setBusy(true)
    setInstallingImage(image)
    setError(null)
    setProgress('Starting…')
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/ws/stacks/install`)
    let finished = false
    const finish = () => {
      finished = true
      ws.close()
      setBusy(false)
      setInstallingImage(null)
      setProgress(null)
    }
    ws.onopen = () => ws.send(JSON.stringify({ image, accept_network: acceptNetwork }))
    ws.onmessage = (ev: MessageEvent<string>) => {
      const m = JSON.parse(ev.data) as {
        type: 'progress' | 'done' | 'error' | 'needs_network_consent'
        line?: string
        name?: string
        image?: string
        installed_dependencies?: string[]
        message?: string
      }
      if (m.type === 'progress') {
        setProgress(m.line ?? null)
        return
      }
      finish()
      if (m.type === 'needs_network_consent') {
        // The image asked for egress. Nothing is installed until the operator
        // has seen what that means and said yes.
        setConsent({ image, name: m.name ?? image, after })
        return
      }
      if (m.type === 'done') {
        after?.()
        const deps = m.installed_dependencies ?? []
        const extra = deps.length > 0 ? ` (and ${deps.join(', ')})` : ''
        reload()
          .then(() => setNotice(`Installed ${m.name}${extra}. The agent restarted.`))
          .catch((e: unknown) => setError(String(e)))
      } else {
        setError(m.message ?? 'install failed')
      }
    }
    ws.onerror = () => {
      if (finished) return
      finish()
      setError('install connection failed')
    }
    ws.onclose = () => {
      if (finished) return
      // Closed without a final frame: the server went away mid-install. The
      // install may still have completed there, so refetch rather than guess.
      finish()
      setError('The connection closed before the install finished.')
      reload().catch(() => undefined)
    }
  }

  const remove = (name: string) => {
    if (busy) return
    setBusy(true)
    setError(null)
    uninstallStack(name)
      .then(async () => {
        await reload()
        setNotice(`Uninstalled ${name}. The agent restarted.`)
      })
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 409) {
          setUninstallBlocked({ name, message: e.message })
        } else {
          setError(e instanceof Error ? e.message : String(e))
        }
      })
      .finally(() => setBusy(false))
  }

  /** All currently active stacks that (directly or transitively) depend on *name*. */
  const activeDependentsOf = (name: string): string[] => {
    if (!state) return []
    const activeSet = new Set(state.stacks.filter((x) => x.active).map((x) => x.name))
    const found = new Set<string>()
    const queue = [name]
    while (queue.length > 0) {
      const current = queue.shift()!
      for (const [stackName, deps] of depsByStack.entries()) {
        if (stackName === name || found.has(stackName) || !activeSet.has(stackName)) continue
        if (deps.includes(current)) {
          found.add(stackName)
          queue.push(stackName)
        }
      }
    }
    return [...found].sort()
  }

  /** All currently inactive installed stacks that *name* (directly or transitively) depends on. */
  const inactiveDependenciesOf = (name: string): string[] => {
    if (!state) return []
    const inactiveSet = new Set(state.stacks.filter((x) => !x.active).map((x) => x.name))
    const found = new Set<string>()
    const queue = [name]
    while (queue.length > 0) {
      const current = queue.shift()!
      for (const dep of depsByStack.get(current) ?? []) {
        if (dep === name || found.has(dep)) continue
        if (inactiveSet.has(dep)) found.add(dep)
        queue.push(dep)
      }
    }
    return [...found].sort()
  }

  const applyActiveChanges = (names: Set<string>, value: boolean) => {
    if (!state) return
    const next = {
      ...state,
      stacks: state.stacks.map((x) => (names.has(x.name) ? { ...x, active: value } : x)),
    }
    setState(next)
    saveSettings(next)
      .then((restarted) => {
        setError(null)
        if (restarted) setNotice('Agent restarted. The chat starts a fresh session.')
      })
      .catch((e: unknown) => setError(String(e)))
  }

  const setActive = (name: string, value: boolean) => {
    if (!state) return
    if (!value) {
      const dependents = activeDependentsOf(name)
      if (dependents.length > 0) {
        setDisableConfirm({ name, dependents })
        return
      }
      applyActiveChanges(new Set([name]), false)
      return
    }
    const deps = inactiveDependenciesOf(name)
    applyActiveChanges(new Set([name, ...deps]), true)
  }

  if (!open) return null

  const counts = {
    all: items.length,
    installed: items.filter((i) => i.installed).length,
    available: items.filter((i) => !i.installed).length,
    gpu: items.filter((i) => i.gpu).length,
  }

  return (
    <>
      <div className="modal-backdrop" onClick={onClose} />
      <div ref={modalLayer} className="market" role="dialog" aria-modal="true" aria-label="Tool stacks">
        <div className="panel-header">
          <span>Tool stacks</span>
          <span className="panel-actions">
            <button className="btn-icon" aria-label="Close" onClick={onClose}>
              <XIcon />
            </button>
          </span>
        </div>

        <div className="market-toolbar">
          <input
            className="market-search"
            placeholder="Search stacks…"
            value={query}
            autoFocus
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="market-filters">
            {(['all', 'installed', 'available', 'gpu'] as Filter[]).map((f) => (
              <button
                key={f}
                className={`market-chip${filter === f ? ' on' : ''}`}
                onClick={() => setFilter(f)}
              >
                {f === 'all' ? 'All' : f === 'gpu' ? 'GPU' : f[0].toUpperCase() + f.slice(1)}
                <span className="market-count">{counts[f]}</span>
              </button>
            ))}
          </div>
        </div>

        {error && <div className="panel-error market-msg">{error}</div>}

        {jobs.map((job) => (
          <div className="panel-status market-msg market-job" key={job.id}>
            <span>
              Running in the background: <strong>{job.stack}</strong> {job.name || job.tool}
              {job.started_at ? ` · since ${new Date(job.started_at).toLocaleString()}` : ''}
            </span>
            <button className="btn-text" onClick={() => void onStopJob(job)}>
              Stop
            </button>
          </div>
        ))}

        <div className="market-body">
          {!state ? (
            <div className="viewer-message">Loading…</div>
          ) : visible.length === 0 ? (
            <div className="viewer-message">
              {query ? `Nothing matches “${query}”.` : 'No stacks to show.'}
            </div>
          ) : (
            <div className="market-grid">
              {visible.map((i) => {
                const tools = i.installed ? (toolsByStack.get(i.name) ?? []) : []
                const toolsOpen = tools.length > 0 && openTools.has(i.name)
                return (
                  <div className={`market-card${i.installed ? ' installed' : ''}`} key={i.name}>
                    <div className="market-card-head">
                      <span className="market-name">{i.name}</span>
                      {i.gpu && <span className="stack-badge">GPU</span>}
                      {/* Not a feature badge: this is the one stack capability
                        the sandbox around it cannot take back. */}
                      {i.network && <span className="stack-badge egress">internet</span>}
                      {i.installed && (
                        <span className={`market-state${i.active ? ' on' : ''}`}>
                          {i.active ? 'enabled' : 'disabled'}
                        </span>
                      )}
                    </div>
                    {/* Clamped to three lines so the cards line up; a click shows it all. */}
                    <button
                      className={`market-desc${openDescs.has(i.name) ? ' open' : ''}`}
                      aria-expanded={openDescs.has(i.name)}
                      onClick={() => setOpenDescs((s) => toggled(s, i.name))}
                    >
                      <span className="market-desc-text">
                        {i.description ||
                          (i.offCatalog
                            ? 'Installed outside the catalogue.'
                            : 'No description provided.')}
                      </span>
                    </button>
                    <div className="market-deps">
                      {i.dependencies.length > 0 ? `Requires: ${i.dependencies.join(', ')}` : ''}
                    </div>
                    <div className="market-image">{i.version ? `v${i.version}` : i.image}</div>
                    <div className="market-card-foot">
                      {installingImage === i.image ? (
                        <div className="install-inline">
                          <div className="install-bar">
                            <span className="install-bar-fill" />
                          </div>
                          <div className="install-line">{progress ?? 'Starting…'}</div>
                        </div>
                      ) : i.installed ? (
                        <>
                          <Toggle
                            checked={i.active}
                            disabled={busy}
                            onChange={(v) => setActive(i.name, v)}
                          />
                          {containerNames.has(i.name) && (
                            <button
                              className="btn-plain stack-uninstall"
                              disabled={busy}
                              onClick={() => remove(i.name)}
                            >
                              Uninstall
                            </button>
                          )}
                        </>
                      ) : (
                        <button
                          className="btn-primary btn-sm"
                          disabled={busy}
                          onClick={() => install(i.image)}
                        >
                          Install
                        </button>
                      )}
                      {tools.length > 0 && (
                        <button
                          className={`market-tools-toggle${toolsOpen ? ' open' : ''}`}
                          aria-expanded={toolsOpen}
                          onClick={() => setOpenTools((s) => toggled(s, i.name))}
                        >
                          {tools.length} {tools.length === 1 ? 'tool' : 'tools'}
                        </button>
                      )}
                    </div>
                    {toolsOpen && <StackTools tools={tools} />}
                  </div>
                )
              })}
            </div>
          )}
        </div>

        <div className="market-foot">
          <input
            className="wf-input"
            placeholder="Install from an image, e.g. ghcr.io/medmcp/neuro:dev"
            value={manualImage}
            disabled={busy}
            onChange={(e) => setManualImage(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') install(manualImage.trim(), () => setManualImage(''))
            }}
          />
          <button
            className="btn-primary btn-sm"
            disabled={busy || !manualImage.trim()}
            onClick={() => install(manualImage.trim(), () => setManualImage(''))}
          >
            Install
          </button>
        </div>

        {notice && (
          <div className="drawer-toast" role="status">
            {notice}
          </div>
        )}
        {/* The image asked for network access. It has been pulled and inspected
            by now, never run, and nothing is registered until this is accepted. */}
        {consent && (
          <div className="modal-backdrop" onClick={() => setConsent(null)}>
            <div
              ref={modalLayer}
              className="modal ext-mcp-consent"
              role="dialog"
              aria-modal="true"
              aria-labelledby="stack-egress-title"
              onClick={(e) => e.stopPropagation()}
            >
              <h3 id="stack-egress-title">Let {consent.name} reach the internet?</h3>
              <p>
                Most stacks run with networking switched off: they see the files you point them at
                and nothing else. This one asks for network access, and your workspace is available
                to it, so it can send what it reads to whoever runs the service it talks to.
              </p>
              <p>
                Install it only if you know why it needs that. You can remove it at any time, and
                it will be marked <strong>internet</strong> in this list for as long as it is
                installed.
              </p>
              <div className="modal-actions">
                <button className="btn-text" onClick={() => setConsent(null)}>
                  Cancel
                </button>
                <button
                  className="btn"
                  onClick={() => {
                    const pending = consent
                    setConsent(null)
                    install(pending.image, pending.after, true)
                  }}
                >
                  Install with network access
                </button>
              </div>
            </div>
          </div>
        )}
        {disableConfirm && (
          <div className="modal-backdrop" onClick={() => setDisableConfirm(null)}>
            <div
              ref={modalLayer}
              className="modal ext-mcp-consent"
              role="dialog"
              aria-modal="true"
              aria-labelledby="stack-disable-title"
              onClick={(e) => e.stopPropagation()}
            >
              <h3 id="stack-disable-title">Disable {disableConfirm.name}?</h3>
              <p>
                This will also toggle off <strong>{disableConfirm.dependents.join(', ')}</strong>.
                Do you want to continue?
              </p>
              <div className="modal-actions">
                <button className="btn-text" onClick={() => setDisableConfirm(null)}>
                  Cancel
                </button>
                <button
                  className="btn"
                  onClick={() => {
                    const pending = disableConfirm
                    setDisableConfirm(null)
                    applyActiveChanges(new Set([pending.name, ...pending.dependents]), false)
                  }}
                >
                  Continue
                </button>
              </div>
            </div>
          </div>
        )}
        {uninstallBlocked && (
          <div className="modal-backdrop" onClick={() => setUninstallBlocked(null)}>
            <div
              ref={modalLayer}
              className="modal ext-mcp-consent"
              role="dialog"
              aria-modal="true"
              aria-labelledby="stack-uninstall-blocked-title"
              onClick={(e) => e.stopPropagation()}
            >
              <h3 id="stack-uninstall-blocked-title">Cannot uninstall {uninstallBlocked.name}</h3>
              <p>{uninstallBlocked.message}</p>
              <div className="modal-actions">
                <button className="btn" onClick={() => setUninstallBlocked(null)}>
                  OK
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </>
  )
}
