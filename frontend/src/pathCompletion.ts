/**
 * Completion for a workspace path typed into a field: the entries of the folder
 * the text so far names, narrowed to those starting with what follows its last
 * `/`. Folder listings come from the explorer's own endpoint (`/api/tree/dir`)
 * and are kept for a few seconds, so typing a name does not ask again per key;
 * kept no longer, because tools write new files while the run editor is open.
 * The list itself is `components/PathCompletion.tsx`.
 */

import { useEffect, useState } from 'react'
import { fetchDir } from './api'

/** What a field takes: any file or folder, a folder, or a cohort table (CSV/TSV). */
export type CompletionKind = 'any' | 'folder' | 'table'

export interface Completion {
  /** Workspace-relative path, what the field gets. */
  path: string
  name: string
  dir: boolean
}

const CACHE_MS = 5000
const MAX_ITEMS = 8

const cache = new Map<string, { at: number; entries: Completion[] }>()

async function listFolder(folder: string): Promise<Completion[]> {
  const hit = cache.get(folder)
  if (hit && Date.now() - hit.at < CACHE_MS) return hit.entries
  const listing = await fetchDir(folder)
  const entries = listing.children.map((c) => ({
    path: c.id,
    name: c.name,
    dir: c.children !== undefined,
  }))
  cache.set(folder, { at: Date.now(), entries })
  return entries
}

/** The folder a typed value lists and the name prefix after it; null when the
 *  value is not a workspace-relative path the explorer could list. */
function splitTyped(value: string): { folder: string; prefix: string } | null {
  if (value.startsWith('/') || value.split('/').includes('..')) return null
  const cut = value.lastIndexOf('/')
  return cut < 0
    ? { folder: '', prefix: value }
    : { folder: value.slice(0, cut), prefix: value.slice(cut + 1) }
}

function fits(entry: Completion, kind: CompletionKind): boolean {
  if (entry.dir) return true
  if (kind === 'folder') return false
  if (kind === 'table') return /\.(csv|tsv)$/i.test(entry.name)
  return true
}

/** The completions for `value` while `enabled`, else none. */
export function usePathCompletions(
  value: string,
  kind: CompletionKind,
  enabled: boolean,
): Completion[] {
  const [found, setFound] = useState<{ key: string; items: Completion[] }>({ key: '', items: [] })
  const key = `${kind}\0${value}`
  useEffect(() => {
    if (!enabled) return
    const typed = splitTyped(value)
    if (!typed) return
    let live = true
    const timer = setTimeout(() => {
      listFolder(typed.folder)
        .then((entries) => {
          if (!live) return
          const prefix = typed.prefix.toLowerCase()
          const items = entries
            .filter((e) => fits(e, kind) && e.name.toLowerCase().startsWith(prefix))
            // A file already typed in full has nothing left to complete.
            .filter((e) => e.dir || e.path !== value)
            .slice(0, MAX_ITEMS)
          setFound({ key: `${kind}\0${value}`, items })
        })
        .catch(() => {
          if (live) setFound({ key: `${kind}\0${value}`, items: [] })
        })
    }, 120)
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [enabled, value, kind])
  return enabled && found.key === key ? found.items : []
}
