import type {
  BatchFromPlanResult,
  CatalogEntry,
  ChatAutoApproveState,
  CloudModelState,
  ExternalMcpState,
  GpuInfo,
  InstalledStack,
  JobInfo,
  TaskInfo,
  LocalModelsState,
  ReplayPreviewResult,
  RunSummary,
  RewindResult,
  SessionInfo,
  SettingsState,
  TreeNode,
  UpdateState,
  WorkflowDetail,
  WorkflowListEntry,
} from './types'

/** Thin client for the workspace filesystem API. */

/** A request the server answered with an error; `status` is the HTTP status. */
export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function check(res: Response): Promise<Response> {
  // The login cookie is gone or the password changed: the reload lands on the
  // login screen rather than leaving every panel failing on its own.
  if (res.status === 401) window.location.reload()
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail, res.status)
  }
  return res
}

async function sendJson(
  method: 'POST' | 'PUT' | 'PATCH',
  url: string,
  body: object,
): Promise<Response> {
  return check(
    await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  )
}

async function postJson(url: string, body: object): Promise<Response> {
  return sendJson('POST', url, body)
}

/** Trade the workspace password for this browser's login cookie. */
export async function login(password: string): Promise<void> {
  await postJson('/api/login', { password })
}

/** Whether this browser may use the API (no password set, or it is logged in). */
export async function canUseApi(): Promise<boolean> {
  return (await fetch('/api/access')).ok
}

/** The absolute on-disk workspace root, so absolute tool outputs can be shown
 *  and opened as workspace paths. */
export async function fetchWorkspaceRoot(): Promise<string> {
  const res = await check(await fetch('/api/workspace'))
  return ((await res.json()) as { root: string }).root
}

/** The whole workspace tree in one request; the explorer loads by folder instead. */
export async function fetchTree(): Promise<TreeNode[]> {
  const res = await check(await fetch('/api/tree'))
  const body = (await res.json()) as { tree: TreeNode[] }
  return body.tree
}

/** One entry of a folder listing as the server sends it (see /api/tree/dir). */
interface DirEntry {
  id: string
  name: string
  dir?: boolean
  size?: number
}

/** One level of the explorer tree: folder `path`'s entries, and how many it has in all. */
export interface DirListing {
  path: string
  children: TreeNode[]
  total: number
}

/** The entries of workspace folder `path` ("" = the root); subfolders come unloaded. */
export async function fetchDir(path: string): Promise<DirListing> {
  const res = await check(await fetch(`/api/tree/dir?path=${encodeURIComponent(path)}`))
  const body = (await res.json()) as { path: string; children: DirEntry[]; total: number }
  return {
    path: body.path,
    total: body.total,
    children: body.children.map((e) =>
      e.dir ? { id: e.id, name: e.name, children: [] } : { id: e.id, name: e.name, size: e.size },
    ),
  }
}

export function rawUrl(path: string): string {
  return `/api/raw/${path.split('/').map(encodeURIComponent).join('/')}`
}

export async function mkdir(path: string): Promise<void> {
  await postJson('/api/files/mkdir', { path })
}

export async function renamePath(path: string, newPath: string): Promise<void> {
  await postJson('/api/files/rename', { path, new_path: newPath })
}

export async function deletePath(path: string): Promise<void> {
  await check(await fetch(`/api/files?path=${encodeURIComponent(path)}`, { method: 'DELETE' }))
}

export async function uploadFile(file: File, dir: string): Promise<void> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`/api/files/upload?dir=${encodeURIComponent(dir)}`, {
    method: 'POST',
    body: form,
  })
  await check(res)
}

/** One file to upload and the workspace folder it goes into ("" = root). */
export interface UploadItem {
  file: File
  dir: string
}

/** A file that did not upload, and the server's (or the network's) reason. */
export interface UploadFailure {
  path: string
  reason: string
}

/**
 * Upload several files, a few requests at a time; `onProgress` reports files
 * done so far. Resolves to the files that failed, each with its reason. Each
 * item names its own target folder, so a dropped or picked folder tree is
 * recreated by the caller.
 */
export async function uploadFiles(
  items: UploadItem[],
  onProgress: (done: number, total: number) => void,
): Promise<UploadFailure[]> {
  let next = 0
  let done = 0
  const failures: UploadFailure[] = []
  const worker = async () => {
    while (next < items.length) {
      const item = items[next++]
      if (!item) continue
      try {
        await uploadFile(item.file, item.dir)
      } catch (e) {
        failures.push({
          path: item.dir ? `${item.dir}/${item.file.name}` : item.file.name,
          // A dropped connection rejects fetch with a TypeError ("Failed to fetch").
          reason:
            e instanceof TypeError
              ? 'the connection to the server failed'
              : e instanceof Error
                ? e.message
                : String(e),
        })
      }
      onProgress(++done, items.length)
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, items.length) }, worker))
  return failures
}

/** What the server unpacked from an uploaded zip. */
export interface ZipResult {
  path: string
  files: number
  dirs: number
  bytes: number
}

/** Upload a .zip that the server checks and unpacks into `dir` ("" = root). */
export async function uploadZip(file: File, dir: string): Promise<ZipResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`/api/files/upload-zip?dir=${encodeURIComponent(dir)}`, {
    method: 'POST',
    body: form,
  })
  return (await (await check(res)).json()) as ZipResult
}

/** Start a browser download of a file, or of a folder as a .zip. */
export function downloadPath(path: string): void {
  const a = document.createElement('a')
  a.href = `/api/files/download?path=${encodeURIComponent(path)}`
  a.download = ''
  document.body.appendChild(a)
  a.click()
  a.remove()
}

export async function fetchSettings(): Promise<SettingsState> {
  const res = await check(await fetch('/api/settings'))
  return (await res.json()) as SettingsState
}

/** Persist the full settings state; returns whether the agent was restarted. */
export async function saveSettings(state: SettingsState): Promise<boolean> {
  // Send the full known list (not just the active names) so the server can
  // preserve stacks this drawer never saw (installed after it fetched).
  const res = await sendJson('PUT', '/api/settings', {
    explain_tools: state.explain_tools,
    record_provenance: state.record_provenance,
    gpu: state.gpu,
    stacks: state.stacks.map((s) => ({ name: s.name, active: s.active })),
  })
  const body = (await res.json()) as { restarted: boolean }
  return body.restarted
}

/** Best-effort list of GPUs for the settings picker (may be empty). */
export async function fetchGpus(): Promise<GpuInfo[]> {
  const res = await check(await fetch('/api/gpus'))
  const body = (await res.json()) as { gpus: GpuInfo[] }
  return body.gpus
}

// ── Container stacks (install / uninstall) ───────────────────

/** List container-installed stacks (those with a stacks.d manifest). */
export async function fetchInstalledStacks(): Promise<InstalledStack[]> {
  const res = await check(await fetch('/api/stacks'))
  const body = (await res.json()) as { stacks: InstalledStack[] }
  return body.stacks
}

/** Background jobs of this workspace, newest first (empty when jobs are off). */
export async function fetchJobs(): Promise<JobInfo[]> {
  const res = await check(await fetch('/api/jobs'))
  const body = (await res.json()) as { jobs: JobInfo[] }
  return body.jobs
}

/** Stop a running background job. */
export async function stopJob(id: string): Promise<void> {
  await postJson(`/api/jobs/${encodeURIComponent(id)}/stop`, {})
}

/** Tasks of this workspace, newest first (empty when tasks are off). */
export async function fetchTasks(): Promise<TaskInfo[]> {
  const res = await check(await fetch('/api/tasks'))
  const body = (await res.json()) as { tasks: TaskInfo[] }
  return body.tasks
}

/** Stop a working task. */
export async function cancelTask(id: string): Promise<void> {
  await postJson(`/api/tasks/${encodeURIComponent(id)}/cancel`, {})
}

/** Fetch the curated install catalog (each entry flagged whether it's installed). */
export async function fetchCatalog(): Promise<CatalogEntry[]> {
  const res = await check(await fetch('/api/catalog'))
  const body = (await res.json()) as { catalog: CatalogEntry[] }
  return body.catalog
}

/** Uninstall a container stack by name. Restarts the agent. */
export async function uninstallStack(name: string): Promise<void> {
  await postJson('/api/stacks/uninstall', { name })
}

// ── Sessions ─────────────────────────────────────────────────

export async function fetchSessions(): Promise<SessionInfo[]> {
  const res = await check(await fetch('/api/sessions'))
  const body = (await res.json()) as { sessions: SessionInfo[] }
  return body.sessions
}

/** Set a session's display title (empty string clears the override). */
export async function renameSession(id: string, title: string): Promise<void> {
  await postJson(`/api/sessions/${encodeURIComponent(id)}/rename`, { title })
}

export async function archiveSession(id: string, archived: boolean): Promise<void> {
  await postJson(`/api/sessions/${encodeURIComponent(id)}/archive`, { archived })
}

/** Branch the live chat into a new session; returns the fork's id. */
export async function forkSession(id: string): Promise<string> {
  const res = await postJson(`/api/sessions/${encodeURIComponent(id)}/fork`, {})
  return ((await res.json()) as { id: string }).id
}

/** Preview a rewind: which workspace files would be restored. */
export async function previewRewind(id: string, messageId: string): Promise<RewindResult> {
  const res = await postJson(`/api/sessions/${encodeURIComponent(id)}/rewind`, {
    messageId,
    preview: true,
  })
  return (await res.json()) as RewindResult
}

/** Rewind the live chat to before a message (truncates + restores files). */
export async function rewindTo(id: string, messageId: string): Promise<RewindResult> {
  const res = await postJson(`/api/sessions/${encodeURIComponent(id)}/rewind`, { messageId })
  return (await res.json()) as RewindResult
}

/** Delete a session for good (transcript + provenance + UI metadata). */
export async function deleteSession(id: string): Promise<void> {
  await check(await fetch(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }))
}

// ── Workflows ────────────────────────────────────────────────

export async function fetchWorkflows(): Promise<WorkflowListEntry[]> {
  const res = await check(await fetch('/api/workflows'))
  return ((await res.json()) as { workflows: WorkflowListEntry[] }).workflows
}

export async function fetchWorkflowDetail(name: string): Promise<WorkflowDetail> {
  const res = await check(await fetch(`/api/workflows/${encodeURIComponent(name)}`))
  return (await res.json()) as WorkflowDetail
}

/** Distill a chat session into a workflow named after the chat; returns its detail. */
export async function distillSession(sessionId: string): Promise<WorkflowDetail> {
  const res = await postJson('/api/workflows/distill', { session_id: sessionId })
  return (await res.json()) as WorkflowDetail
}

/** Rename a workflow; returns the new (slugified) name. */
export async function renameWorkflow(name: string, newName: string): Promise<string> {
  const res = await postJson(`/api/workflows/${encodeURIComponent(name)}/rename`, {
    new_name: newName,
  })
  const body = (await res.json()) as { name: string }
  return body.name
}

export async function deleteWorkflow(name: string): Promise<void> {
  await check(await fetch(`/api/workflows/${encodeURIComponent(name)}`, { method: 'DELETE' }))
}

/** Download a finished run via the browser, under the file name the server gives
 *  it: `zip` holds both its report (Markdown) and its full record (JSON). */
export async function downloadRunExport(
  runId: string,
  format: 'zip' | 'md' | 'json' = 'zip',
): Promise<void> {
  const res = await check(
    await fetch(`/api/runs/${encodeURIComponent(runId)}/export?format=${format}`),
  )
  const named = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = named ? named[1] : `run-${runId}.${format}`
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

/** Download a workflow as a shareable <name>.workflow.yaml via the browser. */
export async function exportWorkflow(name: string): Promise<void> {
  const res = await check(await fetch(`/api/workflows/${encodeURIComponent(name)}/export`))
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${name}.workflow.yaml`
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

/** Import a shared workflow file (its YAML text); returns the new workflow's detail. */
export async function importWorkflow(content: string): Promise<WorkflowDetail> {
  const res = await postJson('/api/workflows/import', { content })
  return (await res.json()) as WorkflowDetail
}

/** Pre-flight every run item and resolve the first runnable one's steps. */
export async function replayPreview(
  name: string,
  runs: Record<string, string>[],
): Promise<ReplayPreviewResult> {
  const res = await postJson(`/api/workflows/${encodeURIComponent(name)}/replay-preview`, {
    runs,
  })
  return (await res.json()) as ReplayPreviewResult
}

/** Recent replay runs (newest first), plus the ids still in flight on the server. */
export async function fetchRuns(
  workflow?: string,
  limit = 10,
): Promise<{ runs: RunSummary[]; live: string[] }> {
  const q = new URLSearchParams({ limit: String(limit) })
  if (workflow) q.set('workflow', workflow)
  const res = await check(await fetch(`/api/runs?${q.toString()}`))
  return (await res.json()) as { runs: RunSummary[]; live: string[] }
}

/** Turn a manifest CSV — a batch plan or a selection of scans — into
 *  batch rows for this workflow. `mapping` assigns a column (plan) or a series
 *  role (selection) to inputs the server could not place by itself. */
export async function batchFromPlan(
  name: string,
  planCsv: string,
  mapping: Record<string, string> = {},
  outputRoot = '',
): Promise<BatchFromPlanResult> {
  const res = await postJson(`/api/workflows/${encodeURIComponent(name)}/batch-from-plan`, {
    plan_csv: planCsv,
    column_map: mapping,
    role_map: mapping,
    output_root: outputRoot,
  })
  return (await res.json()) as BatchFromPlanResult
}

// ── External MCP (advanced) ──────────────────────────────────
// Every mutation restarts the agent server-side, so callers should refetch
// rather than assume their optimistic view survived.

export async function fetchExternalMcp(): Promise<ExternalMcpState> {
  const res = await check(await fetch('/api/external-mcp'))
  return (await res.json()) as ExternalMcpState
}

/** Record that the operator accepted the risks. Required before enabling. */
export async function acknowledgeExternalMcp(): Promise<void> {
  await postJson('/api/external-mcp/acknowledge', {})
}

export async function setExternalMcpEnabled(enabled: boolean): Promise<void> {
  await sendJson('PUT', '/api/external-mcp', { enabled })
}

export async function addExternalServer(server: {
  name: string
  transport: string
  url: string
  /** The token itself — stored server-side, never returned by any endpoint. */
  token: string
  api_key_env: string
  api_key_header: string
  api_key_format: string
}): Promise<void> {
  await postJson('/api/external-mcp/servers', server)
}

/** Replace one server's stored token. The value is write-only across this API. */
export async function replaceExternalToken(name: string, token: string): Promise<void> {
  await sendJson('PATCH', `/api/external-mcp/servers/${encodeURIComponent(name)}`, { token })
}

export async function setExternalServerActive(name: string, active: boolean): Promise<void> {
  await sendJson('PATCH', `/api/external-mcp/servers/${encodeURIComponent(name)}`, { active })
}

export async function removeExternalServer(name: string): Promise<void> {
  await check(
    await fetch(`/api/external-mcp/servers/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  )
}

// ── Local models ─────────────────────────────────────────────
// Switching goes over /ws/models/select (streamed download progress); the
// window owns that socket.

export async function fetchLocalModels(): Promise<LocalModelsState> {
  const res = await check(await fetch('/api/models'))
  return (await res.json()) as LocalModelsState
}

/** Remove a downloaded model that is not in use. */
export async function deleteLocalModel(id: string): Promise<void> {
  await check(await fetch(`/api/models/${encodeURIComponent(id)}`, { method: 'DELETE' }))
}

// ── Cloud model (advanced) ───────────────────────────────────
// A change to the model in force restarts the agent server-side, so callers
// should refetch rather than assume their optimistic view survived.

export async function fetchChatAutoApprove(): Promise<ChatAutoApproveState> {
  const res = await check(await fetch('/api/chat-auto-approve'))
  return (await res.json()) as ChatAutoApproveState
}

/** Record that the operator accepted the risks. Required before enabling. */
export async function acknowledgeChatAutoApprove(): Promise<void> {
  await postJson('/api/chat-auto-approve/acknowledge', {})
}

export async function setChatAutoApproveEnabled(enabled: boolean): Promise<ChatAutoApproveState> {
  const res = await sendJson('PUT', '/api/chat-auto-approve', { enabled })
  return (await res.json()) as ChatAutoApproveState
}

export async function fetchCloudModel(): Promise<CloudModelState> {
  const res = await check(await fetch('/api/cloud-model'))
  return (await res.json()) as CloudModelState
}

/** Record that the operator accepted the risks. Required before enabling. */
export async function acknowledgeCloudModel(): Promise<void> {
  await postJson('/api/cloud-model/acknowledge', {})
}

export async function setCloudModelEnabled(enabled: boolean): Promise<void> {
  await sendJson('PUT', '/api/cloud-model', { enabled })
}

export async function saveCloudModelConfig(config: {
  provider: string
  model: string
  api_base: string
  /** The key itself — stored server-side, never returned by any endpoint.
   *  Empty (with no env var) keeps the stored one while the endpoint is unchanged. */
  api_key: string
  api_key_env: string
  compact_threshold: number | null
}): Promise<void> {
  await sendJson('PUT', '/api/cloud-model/config', config)
}

export async function removeCloudModelConfig(): Promise<void> {
  await check(await fetch('/api/cloud-model/config', { method: 'DELETE' }))
}

// ── Software update ──────────────────────────────────────────

export async function fetchUpdate(): Promise<UpdateState> {
  const res = await check(await fetch('/api/update'))
  return (await res.json()) as UpdateState
}

/** Look for a release now (the server rate-limits this). */
export async function checkForUpdate(): Promise<UpdateState> {
  const res = await postJson('/api/update/check', {})
  return (await res.json()) as UpdateState
}

/** Hide the header notice for one release; Settings keeps showing it. */
export async function dismissUpdate(version: string): Promise<UpdateState> {
  const res = await postJson('/api/update/dismiss', { version })
  return (await res.json()) as UpdateState
}

/** Switch the daily release check on or off. */
export async function setUpdateAutoCheck(enabled: boolean): Promise<UpdateState> {
  const res = await postJson('/api/update/auto-check', { enabled })
  return (await res.json()) as UpdateState
}

/** The outcome of the last update has been shown; stop reporting it. */
export async function ackUpdateResult(): Promise<UpdateState> {
  const res = await postJson('/api/update/ack-result', {})
  return (await res.json()) as UpdateState
}
