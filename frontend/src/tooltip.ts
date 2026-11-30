/**
 * Names for the icon-only buttons, shown on hover and on keyboard focus.
 *
 * An icon button says what it does only to someone who already knows the icon.
 * Its name is there for assistive technology (`aria-label`); this shows the
 * same text to everyone else, so the two can never disagree and no button
 * needs a second attribute.
 *
 * Not the browser's `title`: that one cannot be styled, appears wherever the
 * pointer rests (it popped up over the viewer constantly) and ignores the
 * keyboard. This one is limited to buttons that show no text, waits before it
 * appears, and goes the moment the button is used.
 */

/** A rest this long on a button means the question "what is this?". */
const DELAY_MS = 500
/** Once one has been shown, the next button answers at once: reading along a
 *  toolbar should not cost the delay per button. */
const WARM_MS = 300
const GAP_PX = 6
const EDGE_PX = 6

let tip: HTMLDivElement | null = null
let shownFor: HTMLElement | null = null
let timer = 0
let lastHidden = 0

/** The button under an event, if it is one that needs naming. */
function target(node: EventTarget | null): HTMLElement | null {
  if (!(node instanceof Element)) return null
  const button = node.closest<HTMLElement>('button[aria-label]')
  if (!button || (button.textContent ?? '').trim() !== '') return null
  return button
}

function hide() {
  window.clearTimeout(timer)
  if (shownFor) lastHidden = Date.now()
  shownFor = null
  tip?.remove()
}

function show(button: HTMLElement) {
  const text = button.getAttribute('aria-label')
  if (!text || !button.isConnected) return
  if (!tip) {
    tip = document.createElement('div')
    tip.className = 'tooltip'
    // The button already carries this text as its name.
    tip.setAttribute('aria-hidden', 'true')
  }
  tip.textContent = text
  document.body.append(tip)
  shownFor = button
  // Under the button, centred; above when there is no room below, and kept
  // inside the page at the sides.
  const b = button.getBoundingClientRect()
  const t = tip.getBoundingClientRect()
  const below = b.bottom + GAP_PX
  const top = below + t.height + EDGE_PX <= window.innerHeight ? below : b.top - GAP_PX - t.height
  const left = Math.min(
    Math.max(EDGE_PX, b.left + b.width / 2 - t.width / 2),
    window.innerWidth - EDGE_PX - t.width,
  )
  tip.style.top = `${Math.round(top)}px`
  tip.style.left = `${Math.round(left)}px`
}

function schedule(button: HTMLElement) {
  if (shownFor === button) return
  hide()
  const wait = Date.now() - lastHidden < WARM_MS ? 0 : DELAY_MS
  timer = window.setTimeout(() => show(button), wait)
}

/** Start showing tooltips. Called once, before the app renders. */
export function installTooltips() {
  document.addEventListener('pointerover', (e) => {
    // A touch has no hover: its "over" is the tap itself.
    if (e.pointerType === 'touch') return
    const button = target(e.target)
    if (button) schedule(button)
    else hide()
  })
  document.addEventListener('pointerdown', hide, true)
  document.addEventListener('keydown', hide, true)
  document.addEventListener('scroll', hide, true)
  window.addEventListener('blur', hide)
  // From the keyboard only: a click focuses the button too, and by then the
  // person has already used it.
  document.addEventListener('focusin', (e) => {
    const button = target(e.target)
    if (button?.matches(':focus-visible')) schedule(button)
  })
  document.addEventListener('focusout', hide)
}
