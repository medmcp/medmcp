/**
 * The completion list under a path field (see `pathCompletion.ts` for what it
 * offers). Portalled to the document and placed from the field's rectangle:
 * the workflow panel clips its overflow and is a containment root, so a list
 * positioned inside it would be cut at the panel edge (see ChatsMenu).
 */

import { createPortal } from 'react-dom'
import type { Completion } from '../pathCompletion'
import { FileIcon, FolderIcon } from './icons'

const LIST_MAX_HEIGHT = 240
const LIST_MIN_WIDTH = 240
const GAP = 4
const MARGIN = 8

/** The list under (or, short of room, over) the field whose rectangle is `anchor`. */
export function CompletionList({
  id,
  anchor,
  items,
  active,
  onPick,
  onHover,
}: {
  id: string
  anchor: DOMRect
  items: Completion[]
  active: number
  onPick: (c: Completion) => void
  onHover: (index: number) => void
}) {
  const vh = window.innerHeight
  const below = vh - anchor.bottom - GAP - MARGIN
  const above = anchor.top - GAP - MARGIN
  const flip = below < 120 && above > below
  const width = Math.max(anchor.width, LIST_MIN_WIDTH)
  const left = Math.max(MARGIN, Math.min(anchor.left, window.innerWidth - width - MARGIN))
  const style = flip
    ? { bottom: vh - anchor.top + GAP, left, width, maxHeight: Math.min(LIST_MAX_HEIGHT, above) }
    : { top: anchor.bottom + GAP, left, width, maxHeight: Math.min(LIST_MAX_HEIGHT, below) }
  return createPortal(
    <ul id={id} role="listbox" className="path-complete" style={style}>
      {items.map((c, i) => (
        <li
          key={c.path}
          id={`${id}-${i}`}
          role="option"
          aria-selected={i === active}
          className={i === active ? 'path-complete-item active' : 'path-complete-item'}
          // Keep the field focused: a blur would close the list before the click lands.
          onMouseDown={(e) => {
            e.preventDefault()
            onPick(c)
          }}
          onMouseEnter={() => onHover(i)}
        >
          {c.dir ? <FolderIcon size={12} /> : <FileIcon size={12} />}
          <span className="path-complete-name">
            {c.name}
            {c.dir ? '/' : ''}
          </span>
        </li>
      ))}
    </ul>,
    document.body,
  )
}
