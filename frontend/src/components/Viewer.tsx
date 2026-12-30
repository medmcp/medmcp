import { memo, useCallback, useEffect, useRef, useState, useMemo } from 'react'
// The WebGL2-only build: the renderer 0.69 used, without the WebGPU backend's code.
import Niivue, { COLORMAP_TYPE, DRAG_MODE, SHOW_RENDER, SLICE_TYPE, getVoxelValue } from '@niivue/niivue/webgl2'
import type { ImageFromUrlOptions, NVImage, NiiVueLocation } from '@niivue/niivue/webgl2'
import { rawUrl } from '../api'
import { getDraggedFilePath } from '../dragState'
import { classify, isVolumePath } from '../fileKinds'
import { DRAG_PATH_MIME } from '../types'
import {
  CameraIcon,
  EyeIcon,
  EyeOffIcon,
  GearIcon,
  ListIcon,
  PauseIcon,
  PlayIcon,
  RecenterIcon,
  XIcon,
} from './icons'
import {
  CONTINUOUS_COLORMAPS,
  CT_WINDOW_PRESETS,
  EMPTY_OVERLAY,
  VOLUME_EXT_I,
  buildLabelColormap,
  classifyOverlayData,
  cssColor,
  formatIntensity,
  formatVolume,
  formatMm,
  labelColor,
  labelFileCandidates,
  labelStats,
  looksLikeCT,
  parseLabelNames,
  overlayFor,
  voxelsToMl,
  volumeUnit,
  type LabelStat,
  type OverlayKind,
  type OverlayState,
} from './viewerData'
import { DataFileView } from './DataFileView'
import { ViewerSettingsPanel } from './ViewerSettings'


const DT_RGB24 = 128
const DT_RGBA32 = 2304

// ── Volume cache ─────────────────────────────────────────────────
//
// Every file open, panel resize and overlay restore remounts the Niivue view,
// which would re-download and re-inflate the volume each time. What is kept per
// URL is therefore the volume as Niivue will read it — inflated, for a `.nii.gz`
// — so a remount is a Blob handoff rather than a quarter of a gigabyte of
// gzip. A Blob rather than an ArrayBuffer, because Niivue 1.0 takes bytes as a
// `File`: one made from a Blob shares its data, one made from a buffer copies
// it. Each entry is revalidated against the server, so a file the agent
// rewrote in place is fetched again rather than shown stale.

interface CachedVolume {
  /** The bytes to hand Niivue, inflated when `inflated` says so. */
  blob: Blob
  /** The server's ETag for the file these bytes came from. */
  etag: string
  /** True once the gzip stream has been inflated, which also means Niivue must
   *  be told the name without its `.gz`. */
  inflated: boolean
}

const volumeCache = new Map<string, CachedVolume>()
/** Hard byte bound on the cache. Entries are inflated volumes, so 1 GiB holds a
 *  large CT (~500 MB of int16) plus its label map; a volume that does not fit
 *  on its own is not cached. */
const VOLUME_CACHE_BYTES = 1024 * 1024 * 1024

function cachedBytes(): number {
  let n = 0
  for (const v of volumeCache.values()) n += v.blob.size
  return n
}

/** Inflate a gzip stream with the browser's own decompressor, or null when
 *  these bytes are not one.
 *
 *  Niivue inflates `.nii.gz` itself, with the same `DecompressionStream`, but it
 *  does so on every load — and the viewer reloads the same file on each resize
 *  and overlay change. Doing it here puts the result in the cache instead.
 *  Restricted to `.nii.gz` by the caller: Niivue picks its reader from the file
 *  name, so inflated bytes need a name to present them under, and `.mgz` or
 *  `.nrrd.gz` have none.
 *
 *  The chunks go into one buffer sized from gzip's own ISIZE footer rather than
 *  through `new Response(stream).arrayBuffer()`, which concatenates them: for
 *  the 515 MB test volume that measured 3.1 s against 4.0 s, same bytes out.
 *  ISIZE is only the true size modulo 4 GiB, so a mismatch falls back to the
 *  compressed bytes rather than to a half-filled buffer. */
async function inflateGzip(bytes: ArrayBuffer): Promise<ArrayBuffer | null> {
  if (typeof DecompressionStream === 'undefined' || bytes.byteLength < 18) return null
  try {
    const size = new DataView(bytes, bytes.byteLength - 4).getUint32(0, true)
    const out = new Uint8Array(size)
    const gz = new Response(bytes).body?.pipeThrough(new DecompressionStream('gzip'))
    if (!gz) return null
    const reader = gz.getReader()
    let at = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (!value || at + value.length > size) {
        await reader.cancel()
        return null
      }
      out.set(value, at)
      at += value.length
    }
    return at === size ? out.buffer : null
  } catch {
    // Truncated, or not gzip after all: leave the bytes alone and let Niivue
    // fail on them with its own message.
    return null
  }
}

/** A file the server does not have (HTTP 404): deleted by a tool since the
 *  explorer listed it, or the absent half of a header/image pair. */
class MissingFileError extends Error {}

/** A failure as the viewer words it: the reason, without the `Error:` prefix. */
function failureReason(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** The volume at *url*, from the cache when the server says it is still current.
 *  Throws an Error whose message is the reason, worded for the viewer.
 *
 *  One conditional GET does the revalidation and the download together: the
 *  server answers 304 while the ETag holds, where this used to cost a HEAD and
 *  then a second, full round trip. Without an entry of our own (a page reload)
 *  the request is `no-cache`, as every other fetch of a workspace file is: the
 *  browser revalidates whatever copy it kept, so that can be a 304 as well. */
async function fetchVolume(url: string, gzipped: boolean): Promise<CachedVolume> {
  const hit = volumeCache.get(url)
  const r = await fetch(
    url,
    hit?.etag
      ? { cache: 'no-store', headers: { 'If-None-Match': hit.etag } }
      : { cache: 'no-cache' },
  )
  if (hit && r.status === 304) {
    volumeCache.delete(url)
    volumeCache.set(url, hit)
    return hit
  }
  if (!r.ok) {
    volumeCache.delete(url)
    if (r.status === 404) throw new MissingFileError('the file no longer exists')
    throw new Error(`the server answered HTTP ${r.status}`)
  }
  const etag = r.headers.get('etag') ?? ''
  let entry: CachedVolume
  if (gzipped) {
    const raw = await r.arrayBuffer()
    if (raw.byteLength === 0) throw new Error('the file is empty')
    const plain = await inflateGzip(raw)
    entry = { blob: new Blob([plain ?? raw]), etag, inflated: plain !== null }
  } else {
    const blob = await r.blob()
    if (blob.size === 0) throw new Error('the file is empty')
    entry = { blob, etag, inflated: false }
  }
  // A stale entry for this URL goes either way; the new one is kept only if it
  // fits the budget on its own, evicting least recently used to make room.
  volumeCache.delete(url)
  if (entry.blob.size > VOLUME_CACHE_BYTES) return entry
  volumeCache.set(url, entry)
  while (volumeCache.size > 1 && cachedBytes() > VOLUME_CACHE_BYTES) {
    const oldest = volumeCache.keys().next().value
    if (oldest === undefined) break
    volumeCache.delete(oldest)
  }
  return entry
}

/** A header/image pair (`.hdr` + `.img`), in any letter case. */
const PAIR_EXT = /\.(hdr|img)$/i

/** Names the other half of the pair *name* may go by, likeliest first: the
 *  extension in the case this half is written in (`x.hdr` → `x.img`, `X.HDR` →
 *  `X.IMG`, `X.Hdr` → `X.Img`), then lower case, then upper case. */
function pairSiblingNames(name: string): string[] {
  const stem = name.slice(0, -3)
  const ext = name.slice(-3)
  const other = ext.toLowerCase() === 'hdr' ? 'img' : 'hdr'
  const sameCase = [...other]
    .map((c, i) => (ext[i] !== ext[i].toLowerCase() ? c.toUpperCase() : c))
    .join('')
  return [...new Set([sameCase, other, other.toUpperCase()])].map((e) => stem + e)
}

/** Both halves of the header/image pair that *path* is one half of.
 *
 *  Niivue looks for the image itself, beside the header's URL — which here is
 *  a `File`, with nothing beside it — and only when opened by its header. Both
 *  files are fetched here instead, through the volume cache, and the sibling is
 *  looked for under each case it may have. */
async function fetchPair(
  path: string,
): Promise<{ hdrName: string; imgName: string; hdr: CachedVolume; img: CachedVolume }> {
  const name = path.split('/').pop() ?? path
  const dir = path.slice(0, path.length - name.length)
  const own = await fetchVolume(rawUrl(path), false)
  const candidates = pairSiblingNames(name)
  for (const candidate of candidates) {
    try {
      const sibling = await fetchVolume(rawUrl(dir + candidate), false)
      return /\.hdr$/i.test(name)
        ? { hdrName: name, imgName: candidate, hdr: own, img: sibling }
        : { hdrName: candidate, imgName: name, hdr: sibling, img: own }
    } catch (e) {
      if (!(e instanceof MissingFileError)) throw e
    }
  }
  throw new Error(`${candidates[0]} is missing`)
}

/** Load *path* into `nv` as the base volume (replace = true) or as an added
 *  overlay, from the volume cache. Niivue takes the file type from `name`.
 *  Returns the file's ETag ('' when unknown), which changes when a tool
 *  rewrites the file; a header/image pair returns both files' ETags. Throws an Error whose message is the reason, worded for
 *  the viewer. */
async function loadVolume(
  nv: Niivue,
  path: string,
  opts: { opacity?: number; replace: boolean },
): Promise<string> {
  const name = path.split('/').pop() ?? path
  const before = opts.replace ? 0 : nv.volumes.length
  const etag = await addVolume(nv, path, name, opts)
  // Niivue reports some unreadable files by adding nothing rather than throwing.
  if (nv.volumes.length !== before + 1) throw new Error('not a readable volume')
  return etag
}

/** `loadVolumes` (replace) or `addVolume`, with Niivue's parser errors (a trace
 *  of its own internals, for a truncated or mislabelled file) replaced by one
 *  reason. */
async function addParsedVolume(nv: Niivue, options: ImageFromUrlOptions, replace: boolean): Promise<void> {
  try {
    if (replace) await nv.loadVolumes([options])
    else await nv.addVolume(options)
  } catch {
    throw new Error('not a readable volume')
  }
}

async function addVolume(
  nv: Niivue,
  path: string,
  name: string,
  opts: { opacity?: number; replace: boolean },
): Promise<string> {
  // The cached bytes are handed over as `File`s: Niivue reads a `File` in its
  // loader worker and takes the format from the file's name, with no fetch.
  if (PAIR_EXT.test(name)) {
    const { hdrName, imgName, hdr, img } = await fetchPair(path)
    await addParsedVolume(
      nv,
      {
        url: new File([hdr.blob], hdrName),
        urlImageData: new File([img.blob], imgName),
        name: hdrName,
        opacity: opts.opacity ?? 1,
      },
      opts.replace,
    )
    // Rewriting either file makes it another image.
    return hdr.etag && img.etag ? `${hdr.etag} ${img.etag}` : ''
  }
  const entry = await fetchVolume(rawUrl(path), /\.nii\.gz$/i.test(name))
  // An inflated entry must not be named `.gz`, or Niivue would inflate it again.
  const as = entry.inflated ? name.replace(/\.gz$/i, '') : name
  await addParsedVolume(
    nv,
    { url: new File([entry.blob], as), name: as, opacity: opts.opacity ?? 1 },
    opts.replace,
  )
  return entry.etag
}

/** What the loaded overlay turned out to be — derived from its data once. */
interface OverlayInfo {
  kind: OverlayKind
  maxLabel: number
  stats: LabelStat[]
  names: Map<number, string>
  dims: [number, number, number]
  pixDims: [number, number, number]
  min: number
  max: number
  robustMin: number
  robustMax: number
}

// Legacy standalone convention key — still read once to migrate the preference
// into the consolidated viewer settings below.
const RADIOLOGICAL_KEY = 'medmcp.radiologicalView'

export type SlicePlane = 'multiplanar' | 'axial' | 'coronal' | 'sagittal'

/** User-tunable viewer display options (the gear popover); persisted per browser. */
export type RenderScale = 'native' | '2x' | '4x'

export interface ViewerSettings {
  /** Slice sampling: nearest (faithful voxels, sharp label edges) or linear (smoothed). */
  interpolation: 'nearest' | 'linear'
  /** true = radiological (image-left is patient-right), false = neurological. */
  radiological: boolean
  /** Multiplanar (3 orthogonal + optional 3D) or a single plane. */
  slicePlane: SlicePlane
  /** Show the 3D volume render alongside the slices (multiplanar only). */
  showRender: boolean
  /** Draw the crosshair lines. */
  crosshair: boolean
  /** WebGL MSAA edge anti-aliasing (browser picks the sample count). */
  antialias: boolean
  /** Supersampling factor via Niivue's devicePixelRatio: 'native' matches the
   *  display, '2x'/'4x' render larger then downsample (smoother edges, more
   *  GPU). Both antialias and renderScale are set at
   *  canvas-attach time, so a change remounts the view rather than applying live. */
  renderScale: RenderScale
}

/** Map a RenderScale to Niivue's devicePixelRatio (0 = window.devicePixelRatio). */
const RENDER_SCALE_DPR: Record<RenderScale, number> = { native: 0, '2x': 2, '4x': 4 }

const VIEWER_SETTINGS_KEY = 'medmcp.viewerSettings'

const DEFAULT_VIEWER_SETTINGS: ViewerSettings = {
  interpolation: 'nearest',
  radiological: false,
  slicePlane: 'multiplanar',
  showRender: true,
  crosshair: true,
  antialias: true,
  renderScale: 'native',
}

const SLICE_TYPE_BY_PLANE: Record<SlicePlane, number> = {
  multiplanar: SLICE_TYPE.MULTIPLANAR,
  axial: SLICE_TYPE.AXIAL,
  coronal: SLICE_TYPE.CORONAL,
  sagittal: SLICE_TYPE.SAGITTAL,
}

function loadViewerSettings(): ViewerSettings {
  try {
    const raw = localStorage.getItem(VIEWER_SETTINGS_KEY)
    if (raw) {
      const merged = { ...DEFAULT_VIEWER_SETTINGS, ...(JSON.parse(raw) as Partial<ViewerSettings>) }
      // Drop a renderScale persisted under an older option set (e.g. '1x'/'3x').
      if (!(merged.renderScale in RENDER_SCALE_DPR)) merged.renderScale = 'native'
      return merged
    }
    // Legacy standalone preference, migrated into the settings object on save.
    return { ...DEFAULT_VIEWER_SETTINGS, radiological: localStorage.getItem(RADIOLOGICAL_KEY) === 'true' }
  } catch {
    // storage blocked or malformed — defaults for this session
    return { ...DEFAULT_VIEWER_SETTINGS }
  }
}

/** The crosshair's width on screen, in CSS pixels, at any window size, zoom
 *  or volume. Niivue sizes it in canvas pixels, so it is scaled by the
 *  render's pixel ratio. 2 draws it at the weight 0.69 showed: a 1.5 px line
 *  comes out anti-aliased at about half its colour. */
const CROSSHAIR_CSS_PX = 2

/** Apply the full settings set to a live Niivue instance (idempotent).
 *  Sampling is chosen per volume: the scene-wide switch would force nearest on
 *  every layer, and leaving a volume unset lets Niivue pick by its data. The
 *  base follows the setting; a label overlay is always nearest, as a label map
 *  sampled linearly blends ids into colours no label has. */
function applyViewerSettings(nv: Niivue, s: ViewerSettings): void {
  const nearest = s.interpolation === 'nearest'
  nv.volumeIsNearestInterpolation = false
  nv.volumes.forEach((vol, i) => {
    const want = i === 0 ? nearest : isLabelColormap(vol) || nearest
    if (vol.isNearestInterpolation !== want) void nv.setVolume(i, { isNearestInterpolation: want })
  })
  nv.isRadiological = s.radiological
  nv.sliceType = SLICE_TYPE_BY_PLANE[s.slicePlane]
  nv.crosshairWidth = s.crosshair ? CROSSHAIR_CSS_PX * nv.effectiveDevicePixelRatio : 0
  nv.showRender = s.showRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER
  nv.drawScene()
}

/** True for a volume drawn through a label colour table (see styleOverlay). */
function isLabelColormap(vol: NVImage): boolean {
  return vol.colormapLabel != null
}

/** Zoom limits, and the factor one key press applies. */
const ZOOM_MIN = 0.5
const ZOOM_MAX = 8
const ZOOM_KEY_FACTOR = 1.1

/** Wheel zoom follows `deltaY`: a trackpad pinch arrives as dozens of events of
 *  a few px each, a mouse notch as one of about 100, so a fixed step per event
 *  would throw a pinch straight to the limit. It is 1% per px, capped per
 *  event so that a notch is about one key press. */
const ZOOM_PER_WHEEL_PX = 0.01
const WHEEL_PX_PER_EVENT_MAX = 10
/** Pixels per unit of `deltaY` for WheelEvent.deltaMode 0 (pixel), 1 (line), 2 (page). */
const WHEEL_DELTA_PX = [1, 33, 800]

/** The zoom factor for one wheel event; 1 (no change) when it carries no
 *  vertical movement, as a ctrl + horizontal scroll does. */
function wheelZoomFactor(e: WheelEvent): number {
  const px = e.deltaY * (WHEEL_DELTA_PX[e.deltaMode] ?? 1)
  const bounded = Math.max(-WHEEL_PX_PER_EVENT_MAX, Math.min(WHEEL_PX_PER_EVENT_MAX, px))
  return Math.exp(-bounded * ZOOM_PER_WHEEL_PX)
}

/** Slices back to 1x with the pan centred. Leaves the crosshair and the 3D
 *  render alone; the caller redraws. */
function clearZoom(nv: Niivue): void {
  nv.pan2Dxyzmm = [0, 0, 0, 1]
}

/** The point the 2D windows are centred on: the background volume's centre
 *  when the slices follow its voxel grid, otherwise the scene's. */
function zoomCentreMM(nv: Niivue): [number, number, number] {
  const framed = nv.getScreenTiles().find((t) => t.frame)?.frame?.center
  if (framed) return [framed[0], framed[1], framed[2]]
  const { extentsMin: lo, extentsMax: hi } = nv.model
  return [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]
}

/** Zoom the slices about the crosshair. The 3D render keeps its own scale
 *  (`scaleMultiplier`, which a plain wheel over that tile changes).
 *
 * `pan2Dxyzmm[3]` is the 2D zoom factor. The pan is moved so that the
 * crosshair stays put instead of the volume growing out of a corner — the same
 * correction Niivue applies on its own wheel zoom, which offsets the pan by the
 * crosshair's position relative to the window centre. Returns the zoom in
 * force afterwards.
 */
function applyZoom(nv: Niivue, factor: number): number {
  const pan = nv.pan2Dxyzmm
  const current = pan[3]
  let next = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, current * factor))
  // Land on 1x exactly when a step comes within rounding of it, so zooming in
  // and back out clears the readout.
  if (Math.abs(next - 1) < 1e-6) next = 1
  if (next === current) return current
  const anchor = nv.getCrosshairPos()
  const centre = zoomCentreMM(nv)
  const scale = current / next
  const moved: [number, number, number, number] = [pan[0], pan[1], pan[2], next]
  for (let i = 0; i < 3; i++) {
    const offset = anchor[i] - centre[i]
    moved[i] = scale * (offset + pan[i]) - offset
  }
  nv.pan2Dxyzmm = moved
  nv.drawScene()
  return next
}

/** The zoom as the status bar shows it. */
function zoomPercent(zoom: number): number {
  return Math.round(zoom * 100)
}

/** Return pan, zoom, rotation, and slice position to their just-loaded state.
 *
 * Deliberately not Niivue's `resetSettings()`: that also returns every option
 * to its default, which would undo the settings applied by
 * `applyViewerSettings` and each volume's window and styling. Assigning the
 * view fields touches the view and nothing else. *camera* is the 3D render's
 * azimuth and elevation as the volume opened.
 */
function resetView(nv: Niivue, camera: { azimuth: number; elevation: number }): void {
  clearZoom(nv)
  nv.scaleMultiplier = 1
  nv.azimuth = camera.azimuth
  nv.elevation = camera.elevation
  // Also redraws and reports the new location.
  nv.crosshairPos = [0.5, 0.5, 0.5]
}

// ── Overlay styling ──────────────────────────────────────────────

/** Read what the loaded overlay is, once, from its data. */
async function describeOverlay(vol: NVImage, path: string, forcedKind: OverlayKind | null): Promise<OverlayInfo> {
  const hdr = vol.hdr
  const img = vol.img ?? new Uint8Array()
  const dims: [number, number, number] = [hdr?.dims[1] ?? 1, hdr?.dims[2] ?? 1, hdr?.dims[3] ?? 1]
  const pixDims: [number, number, number] = [
    hdr?.pixDims[1] ?? 1,
    hdr?.pixDims[2] ?? 1,
    hdr?.pixDims[3] ?? 1,
  ]
  const dt = hdr?.datatypeCode ?? 0
  const isColor = dt === DT_RGB24 || dt === DT_RGBA32
  const kind =
    forcedKind ??
    (isColor
      ? 'continuous'
      : classifyOverlayData(img, hdr?.scl_slope ?? 1, hdr?.scl_inter ?? 0, hdr?.intent_code ?? 0))
  let stats: LabelStat[] = []
  let names = new Map<number, string>()
  let maxLabel = 0
  if (kind === 'label') {
    stats = labelStats(img, dims)
    maxLabel = stats.length ? stats[stats.length - 1].id : Math.ceil(vol.globalMax ?? 1)
    // A 4D label map (a cine segmentation) is counted one frame at a time, but
    // the colour table must cover every id in every frame.
    if ((vol.nFrame4D ?? 1) > 1) {
      let m = 0
      for (let i = 0; i < img.length; i++) if (img[i] > m) m = img[i]
      maxLabel = Math.max(maxLabel, Math.ceil(m))
    }
    names = await fetchLabelNames(path)
  }
  return {
    kind,
    maxLabel,
    stats,
    names,
    dims,
    pixDims,
    min: vol.globalMin ?? 0,
    max: vol.globalMax ?? 1,
    robustMin: vol.robustMin ?? vol.calMin ?? 0,
    robustMax: vol.robustMax ?? vol.calMax ?? 1,
  }
}

/** The first label-name sidecar that exists next to the segmentation.
 *
 *  The file is optional, and asked for as such: the server then answers a
 *  missing one with 204 rather than 404, which the browser would log to the
 *  console as a failed request on every label overlay. */
async function fetchLabelNames(volumePath: string): Promise<Map<number, string>> {
  for (const candidate of labelFileCandidates(volumePath)) {
    try {
      const r = await fetch(`${rawUrl(candidate)}?optional=1`, { cache: 'no-cache' })
      if (r.status !== 200) continue
      const names = parseLabelNames(await r.text())
      if (names.size > 0) return names
    } catch {
      // unreachable sidecar — try the next candidate
    }
  }
  return new Map()
}

/** Default threshold for a continuous overlay: hide the zeros of a non-negative
 *  map (probabilities, lesion maps); for a signed map start at the 2nd
 *  percentile, as Niivue does. A constant map is shown whole. */
function defaultThreshold(info: OverlayInfo): number {
  if (info.max <= info.min) return info.min
  // Just above the minimum, scaled to the map so the field reads 0.001, not 1e-6.
  if (info.min >= 0) return Math.max(info.robustMin, info.min + (info.max - info.min) * 1e-3)
  return info.robustMin
}

/** Register the label colour table for ids 0..maxLabel with Niivue, once per
 *  size, and return the name to give a volume. A table with `labels` makes
 *  Niivue look each voxel's colour up by its integer id, with nearest sampling
 *  and no display window: exact colours whatever the file's data type. */
const labelColormapNames = new Map<number, string>()
function labelColormapFor(nv: Niivue, maxLabel: number): string {
  const n = Math.max(maxLabel, 1)
  let name = labelColormapNames.get(n)
  if (!name || !nv.hasColormap(name)) {
    name = nv.addColormap(`medmcp-labels-${n}`, { ...buildLabelColormap(n, labelColor), labels: [] })
    labelColormapNames.set(n, name)
  }
  return name
}

/** The label ids an isolation hides: every id up to *maxLabel* not in *keep*. */
function hiddenLabelsFor(keep: readonly number[] | null, maxLabel: number): number[] {
  if (!keep) return []
  const shown = new Set(keep)
  const hidden: number[] = []
  for (let id = 1; id <= maxLabel; id++) if (!shown.has(id)) hidden.push(id)
  return hidden
}

/** Apply the overlay's styling (kind, colormap, threshold, isolation, visibility)
 *  to the loaded overlay volume. Re-run on every state change. *nearest* is the
 *  viewer's sampling setting, which a continuous overlay follows. */
async function styleOverlay(
  nv: Niivue,
  ov: OverlayVol,
  state: OverlayState,
  nearest: boolean,
): Promise<void> {
  const { vol, info } = ov
  const index = nv.volumes.indexOf(vol)
  if (index < 0) return
  // The eye button hides by opacity rather than `visible`, so the readout keeps
  // reporting the hidden overlay's value.
  const opacity = state.hidden ? 0 : state.opacity
  if (info.kind === 'label') {
    // Isolation hides the other ids in Niivue's label lookup; the voxels and
    // so the readout and the legend's jump keep the file's values.
    await nv.setVolume(index, {
      colormap: labelColormapFor(nv, info.maxLabel),
      hiddenLabels: hiddenLabelsFor(state.isolate, info.maxLabel),
      isNearestInterpolation: true,
      opacity,
    })
    return
  }
  const calMin = state.threshold ?? defaultThreshold(info)
  await nv.setVolume(index, {
    // Changing the colormap re-histograms the whole volume; only on a change.
    ...(vol.colormap !== state.colormap ? { colormap: state.colormap } : {}),
    hiddenLabels: [],
    colormapType: COLORMAP_TYPE.ZERO_TO_MAX_TRANSPARENT_BELOW_MIN,
    calMin,
    // Top of the colour scale at the robust maximum, not the global one: a few
    // bright voxels would otherwise squeeze everything else into the dark end.
    calMax: Math.max(info.robustMax, calMin + 1e-6),
    isNearestInterpolation: nearest,
    opacity,
  })
}

// ── Readout ──────────────────────────────────────────────────────

interface Readout {
  vox: [number, number, number]
  mm: [number, number, number]
  baseValue: number
  overlayValue: number | null
}

/** Playback rate for a 4D volume. A fixed rate rather than the header's time
 *  step: converters write the sequence TR there (a few ms for a cine), not the
 *  frame interval, and 20 fps runs a 20–30 frame cine at about a cycle a second. */
const FRAME_INTERVAL_MS = 50

/** The frame last shown per 4D file, so the resize-rebuild (which remounts the
 *  view) and reopening a file resume where the reader was. */
const lastFrameByPath = new Map<string, number>()

/** The intensity window last set per file, for the same reason: a resize
 *  rebuilds the view from a fresh load, which would fall back to the header's
 *  window and lose the one chosen. Only an explicit choice (a preset, typed
 *  bounds, a right-drag) is remembered. */
const lastWindowByPath = new Map<string, { min: number; max: number }>()

/** The zoom and pan last left per file, for the same reason again: a reader who
 *  has zoomed into a vertebra and then nudges the panel separator should not
 *  have to find it twice. Saved when the view goes away, which is exactly when
 *  the remount happens, with the file's ETag: a pan is in the image's own
 *  millimetres, so it is dropped once a tool has rewritten the file. The
 *  crosshair (the slice shown in each pane) goes with it: the pan was shifted
 *  to keep that point still, so restoring one without the other shows another
 *  place at the same zoom. */
const lastViewByPath = new Map<
  string,
  { pan: [number, number, number, number]; crosshair: [number, number, number]; etag: string }
>()

type OverlayVol = {
  path: string
  vol: NVImage
  info: OverlayInfo
  /** The loaded voxels, in the file's own voxel order. */
  raw: NonNullable<NVImage['img']>
}

/**
 * Niivue-backed volume view: multiplanar slices + 3D render, wheel scrolls
 * slices. A second volume (a segmentation or a continuous map) is overlaid by
 * dragging it from the file explorer onto the image, or from a chat result.
 * A status bar reads out position, intensity and label under the crosshair
 * and holds the intensity window.
 */
function VolumeView({
  path,
  settings,
  isResizing,
  overlay,
  onOverlayChange,
  resetToken,
  snapshotToken,
}: {
  path: string
  settings: ViewerSettings
  isResizing?: boolean
  overlay: OverlayState
  onOverlayChange: (next: OverlayState) => void
  /** Bumped by the panel's reset button; each new value restores the view. */
  resetToken: number
  /** Bumped by the panel's snapshot button; each new value saves a PNG. */
  snapshotToken: number
}) {
  const url = rawUrl(path)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const sizerRef = useRef<HTMLDivElement>(null)
  const dropRef = useRef<HTMLDivElement>(null)
  const nvRef = useRef<Niivue | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  // Kept apart from the base image's error: a failed overlay puts the overlay
  // state back to "none", and the pass that follows must not wipe either message.
  const [overlayError, setOverlayError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [dragOver, setDragOver] = useState(false)
  const [readout, setReadout] = useState<Readout | null>(null)
  const [win, setWin] = useState<{ min: number; max: number } | null>(null)
  const [zoom, setZoom] = useState(1)
  const [baseInfo, setBaseInfo] = useState<{
    dims: [number, number, number]
    pixDims: [number, number, number]
    min: number
    max: number
    robustMin: number
    robustMax: number
    frames: number
    isCT: boolean
  } | null>(null)
  const [overlayVol, setOverlayVol] = useState<OverlayVol | null>(null)
  // 4D volumes (a cine, a time series): the frame on screen and whether it
  // plays. Niivue holds every frame and uploads one; a switch is a re-upload.
  const [frame, setFrame] = useState(() => lastFrameByPath.get(path) ?? 0)
  const [playing, setPlaying] = useState(false)
  const frameRef = useRef(lastFrameByPath.get(path) ?? 0)
  const [legendOpen, setLegendOpen] = useState(false)
  const [windowOpen, setWindowOpen] = useState(false)
  // Read inside the url-keyed load effect (constructor seeding + post-load) and
  // the live-settings effect without making settings a dependency of the load
  // effect — a setting change must not tear down and reload the volume.
  const settingsRef = useRef(settings)
  useEffect(() => {
    settingsRef.current = settings
  }, [settings])
  // Read inside the mount-once observer effect without re-subscribing.
  const isResizingRef = useRef(isResizing)
  useEffect(() => {
    isResizingRef.current = isResizing
  }, [isResizing])
  // The overlay state is owned by the parent so it survives the resize-rebuild
  // remount. Mirror it into a ref so the url-keyed load effect can restore the
  // overlay after the base volume loads without taking it as a dependency
  // (which would tear down and reload the base volume).
  const overlayRef = useRef(overlay)
  useEffect(() => {
    overlayRef.current = overlay
  }, [overlay])
  const onOverlayChangeRef = useRef(onOverlayChange)
  useEffect(() => {
    onOverlayChangeRef.current = onOverlayChange
  }, [onOverlayChange])
  // The pane the pointer was last over, for keyboard slice stepping.
  const paneRef = useRef(0)
  // True while a pan drag (middle button, or shift/ctrl + left) is held.
  const panDragRef = useRef(false)
  // The 3D render's camera as the volume opened, for the reset button.
  const cameraRef = useRef({ azimuth: 0, elevation: 0 })

  // Size the dropzone (Niivue's observed parent) to the panel. We NEVER do this
  // during a separator drag: Niivue leaks GPU resources each time its canvas
  // resizes, so resizing the live instance is what made the viewer degrade. The
  // sizer tracks the panel; the dropzone gets an explicit pixel size synced only
  // while NOT dragging. After a drag the Viewer remounts this view fresh at the
  // new size instead (see `resizeGen`). This observer therefore only matters for
  // the initial mount and non-drag resizes (window/drawer).
  const syncCanvasSize = () => {
    const sizer = sizerRef.current
    const drop = dropRef.current
    if (sizer && drop) {
      drop.style.width = `${sizer.clientWidth}px`
      drop.style.height = `${sizer.clientHeight}px`
    }
  }
  useEffect(() => {
    const sizer = sizerRef.current
    if (!sizer) return
    let timer: number | null = null
    syncCanvasSize()
    const obs = new ResizeObserver(() => {
      // Clear first so a sync scheduled in the frame before `isResizing` commits
      // can't fire mid-drag; then skip entirely while dragging.
      if (timer != null) window.clearTimeout(timer)
      if (isResizingRef.current) return // never resize the WebGL canvas mid-drag
      timer = window.setTimeout(() => {
        timer = null
        syncCanvasSize()
      }, 120)
    })
    obs.observe(sizer)
    return () => {
      obs.disconnect()
      if (timer != null) window.clearTimeout(timer)
    }
  }, [])

  // Ctrl/Cmd + wheel zooms the slices about the crosshair; a trackpad pinch
  // reaches the page as exactly that, so pinch-to-zoom comes with it. A plain
  // wheel is left for Niivue, which scrolls slices with it — what a reader
  // expects — except during a pan drag, where Niivue would zoom on its own
  // path, past the limits and behind the readout: there every wheel is
  // swallowed.
  //
  // Bound natively rather than as onWheelCapture because React attaches `wheel`
  // as a passive listener, where preventDefault() is ignored — and without it
  // the browser zooms the whole page. Capture phase for the same reason the drop
  // handlers use it: Niivue's own wheel listener stops propagation on the canvas
  // below, so a bubble-phase handler here would never run.
  useEffect(() => {
    const drop = dropRef.current
    if (!drop) return
    const onWheel = (e: WheelEvent) => {
      const nv = nvRef.current
      if (!nv || nv.volumes.length === 0) return
      const zooming = e.ctrlKey || e.metaKey
      const panning = panDragRef.current
      if (!zooming && !panning) return
      e.preventDefault()
      e.stopPropagation()
      // Not mid-drag either: the drag re-derives the pan from where it began,
      // which would undo the shift that keeps the crosshair in place.
      if (panning) return
      const factor = wheelZoomFactor(e)
      if (factor !== 1) setZoom(applyZoom(nv, factor))
    }
    drop.addEventListener('wheel', onWheel, { capture: true, passive: false })
    return () => drop.removeEventListener('wheel', onWheel, { capture: true })
  }, [])

  // Overlay operations are serialized on a promise chain, seeded with the
  // base-volume load: a switch while the previous add was still in flight
  // would otherwise skip the removal (volumes.length is still 1) and stack a
  // phantom overlay that the opacity slider and remove button can no longer
  // address.
  const overlayOpRef = useRef<Promise<void>>(Promise.resolve())
  const overlayVolRef = useRef<OverlayVol | null>(null)

  /** Read position, intensity and label under the pointer — what a reader
   *  expects from a status bar, where Niivue itself only reports the crosshair
   *  (set by clicking). Also remembers which pane the pointer is over, for the
   *  slice keys. Coalesced to one update per frame — the last sample wins.
   *  Re-run on a 4D frame change, so a still pointer reads the frame shown. */
  const hoverRaf = useRef(0)
  const hoverNext = useRef<Readout | null>(null)
  const pointerRef = useRef<{ x: number; y: number } | null>(null)
  const sampleAt = useCallback((clientX: number, clientY: number) => {
    const nv = nvRef.current
    const canvas = canvasRef.current
    if (!nv || !canvas || nv.volumes.length === 0) return
    const rect = canvas.getBoundingClientRect()
    const dpr = nv.effectiveDevicePixelRatio
    const x = (clientX - rect.left) * dpr
    const y = (clientY - rect.top) * dpr
    const hit = nv.hitTest(x, y)
    if (!hit || hit.isRender || hit.sliceType > 2) return
    paneRef.current = hit.sliceType
    // World mm, picked on the slice under the pointer as a click would be.
    const mm = nv.canvasToMM(x, y)
    if (!mm) return
    // Each volume read at its own voxel (RAS order), as Niivue's readout does.
    const voxOf = (i: number) => nv.mm2vox(mm, i)?.map(Math.round) as [number, number, number] | undefined
    // canvasToMM also answers off the image (anywhere in the tile); keep the
    // last readout there, as 0.69's canvasPos2frac (-1 outside) did.
    const vox0 = voxOf(0)
    const dims0 = (nv.volumes[0].dimsRAS ?? nv.volumes[0].dims).slice(1, 4) // [ndim, x, y, z]
    if (!vox0 || vox0.some((c, a) => !(c >= 0 && c < dims0[a]))) return
    const values = nv.volumes.map((v, i) => {
      const vx = voxOf(i)
      return vx ? getVoxelValue(v, vx[0], vx[1], vx[2], v.frame4D ?? 0) : NaN
    })
    hoverNext.current = {
      vox: vox0,
      mm: [mm[0], mm[1], mm[2]],
      baseValue: values[0] ?? NaN,
      overlayValue: values.length > 1 ? values[1] : null,
    }
    if (!hoverRaf.current) {
      hoverRaf.current = requestAnimationFrame(() => {
        hoverRaf.current = 0
        if (hoverNext.current) setReadout(hoverNext.current)
      })
    }
  }, [])

  /** Show frame `f` of a 4D base (wrapping), and the same frame of a 4D
   *  overlay so a cine segmentation stays on its image. */
  const applyFrame = useCallback((f: number) => {
    const nv = nvRef.current
    if (!nv || nv.volumes.length === 0) return
    const base = nv.volumes[0]
    const n = base.nFrame4D ?? 1
    const next = n > 1 ? ((f % n) + n) % n : 0
    const ov = overlayVolRef.current
    const ovFrames = ov?.vol.nFrame4D ?? 1
    const ovNext = Math.min(next, ovFrames - 1)
    const baseChanged = (base.frame4D ?? 0) !== next
    const ovIndex = ov ? nv.volumes.indexOf(ov.vol) : -1
    const ovChanged = ov != null && ovIndex > 0 && (ov.vol.frame4D ?? 0) !== ovNext
    const changed = baseChanged || ovChanged
    const switched = Promise.all([
      baseChanged ? nv.setVolume(0, { frame4D: next }) : undefined,
      ovChanged ? nv.setVolume(ovIndex, { frame4D: ovNext }) : undefined,
    ])
    if (ov && ovFrames > 1 && ov.info.kind === 'label' && changed) {
      // The legend counts the frame on screen.
      ov.info = { ...ov.info, stats: labelStats(ov.raw, ov.info.dims, ovNext) }
      setOverlayVol({ ...ov })
    }
    frameRef.current = next
    lastFrameByPath.set(path, next)
    setFrame(next)
    // Re-read a still pointer once the frame is switched: setVolume is async.
    const p = pointerRef.current
    if (p) void switched.then(() => sampleAt(p.x, p.y))
  }, [path, sampleAt])

  /** Bring the overlaid volume in line with the latest overlay state: load a
   *  new file (or remove the old one), re-read it when the kind was overridden,
   *  otherwise just restyle. Idempotent, so it can run after every change. */
  const applyOverlay = useCallback(async () => {
    const nv = nvRef.current
    // Without a base image (still loading, or it failed) there is nothing to
    // overlay; the base load restores a persisted overlay itself.
    if (!nv || nv.volumes.length === 0) return
    const state = overlayRef.current
    const current = overlayVolRef.current
    try {
      if (current && current.path === state.path && (!state.kind || state.kind === current.info.kind)) {
        await styleOverlay(nv, current, state, settingsRef.current.interpolation === 'nearest')
        return
      }
      // Drop every overlay, whatever got stacked (index 0 is the base image).
      while (nv.volumes.length > 1) await nv.removeVolume(nv.volumes.length - 1)
      overlayVolRef.current = null
      setOverlayVol(null)
      if (state.path) {
        // A new attempt replaces the message of the last one. Not cleared when
        // there is no path: that is also the pass a failure itself triggers.
        setOverlayError(null)
        await loadVolume(nv, state.path, { opacity: state.opacity, replace: false })
        const vol = nv.volumes[nv.volumes.length - 1]
        const info = await describeOverlay(vol, state.path, state.kind)
        // The instance may have been torn down, or the request superseded,
        // while the data was being read; a later chained call handles the rest.
        if (nvRef.current !== nv || overlayRef.current.path !== state.path) return
        const loaded: OverlayVol = {
          path: state.path,
          vol,
          info,
          raw: vol.img ?? new Uint8Array(),
        }
        await styleOverlay(nv, loaded, overlayRef.current, settingsRef.current.interpolation === 'nearest')
        overlayVolRef.current = loaded
        setOverlayVol(loaded)
        // A 4D overlay joins the base on its current frame.
        if ((vol.nFrame4D ?? 1) > 1) applyFrame(frameRef.current)
      }
    } catch (e) {
      // A torn-down instance must not clear the overlay a newer mount is restoring.
      if (nvRef.current !== nv) return
      // Leave the base image alone on screen: drop whatever the failed attempt
      // added before it broke, so no layer is drawn that no control addresses.
      try {
        while (nv.volumes.length > 1) await nv.removeVolume(nv.volumes.length - 1)
      } catch {
        // best-effort; the base volume is index 0 and was not touched
      }
      overlayVolRef.current = null
      setOverlayVol(null)
      // Superseded by a newer choice: that one's own pass reports its outcome.
      if (overlayRef.current.path !== state.path) return
      const name = state.path.split('/').pop() ?? state.path
      setOverlayError(`Could not load overlay ${name}: ${failureReason(e)}`)
      onOverlayChangeRef.current({ ...EMPTY_OVERLAY, base: path })
    }
  }, [path, applyFrame])

  // Base volume: one Niivue instance per mounted view (remounted via key on
  // path change, and on resize-settle), so overlay state always starts clean.
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const s0 = settingsRef.current
    const nv = new Niivue({
      // Seed the creation-time options from the current viewer settings (the
      // rest are applied after load / live). Sampling is set per volume once
      // loaded (applyViewerSettings); native DPR renders crisp slices; the 3D
      // render is part of the multiplanar layout. All are user-toggleable in
      // the viewer settings.
      devicePixelRatio: RENDER_SCALE_DPR[s0.renderScale],
      showRender: s0.showRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER,
      backgroundColor: [0, 0, 0, 1],
      // The label legend and its names are this viewer's own panel.
      isLegendVisible: false,
      // Suppress Niivue's own canvas text before a volume is shown — our
      // spinner overlay is the single loading affordance.
      placeholderText: '',
      // Niivue's own canvas drop handler loads a dropped file as a new base
      // image (and Cmd/Ctrl+C/V copy and paste scenes). We handle overlay drops
      // ourselves in the capture phase, so turn Niivue's off.
      isDragDropEnabled: false,
      // As 0.69 drew it: no orientation cube, and a crosshair without a gap
      // at its centre. (Unlike 0.69 it also shows in the 3D render:
      // is3DCrosshairVisible = false hides the 2D crosshair as well.)
      isOrientCubeVisible: false,
      crosshairGap: 0,
      // Left-drag moves the crosshair, right-drag sets the window from a box:
      // what the status bar's Window hint promises. Niivue pans on a
      // middle-button drag whatever these say.
      primaryDragMode: DRAG_MODE.crosshair,
      secondaryDragMode: DRAG_MODE.contrast,
    })
    nvRef.current = nv
    // Crosshair readout. Niivue fires this on every pointer move over the
    // canvas; coalesce to one React update per frame.
    let pending: Readout | null = null
    let raf = 0
    nv.addEventListener('locationChange', (e) => {
      const loc: NiiVueLocation = e.detail
      const base = loc.values[0]
      const ov = loc.values[1]
      pending = {
        vox: [loc.vox[0], loc.vox[1], loc.vox[2]],
        mm: [loc.mm[0], loc.mm[1], loc.mm[2]],
        baseValue: base?.value ?? NaN,
        overlayValue: ov ? ov.value : null,
      }
      if (!raf) {
        raf = requestAnimationFrame(() => {
          raf = 0
          if (pending) setReadout(pending)
        })
      }
    })
    // Right-drag (Niivue's contrast mode) changes the base window; mirror it.
    nv.addEventListener('volumeUpdated', (e) => {
      const { volumeIndex, volume, changes } = e.detail
      if (volumeIndex !== 0 || (changes.calMin === undefined && changes.calMax === undefined)) return
      const next = { min: volume.calMin, max: volume.calMax }
      lastWindowByPath.set(path, next)
      setWin(next)
    })
    // Zoomed in, the reader has to be able to pan. Niivue already pans on a
    // middle-button drag, which a trackpad or a two-button mouse cannot do, so
    // panning is also put on shift/ctrl + left: the left button's drag mode is
    // chosen as each press starts (capture phase, before Niivue's own
    // handler) and put back on release, since Niivue's plain wheel zooms
    // instead of scrolling while either drag mode is a pan. Shift as well as
    // ctrl because macOS turns a ctrl-click into a right-click.
    const drop = dropRef.current
    const onPanPress = (e: PointerEvent) => {
      const pan = e.button === 1 || (e.button === 0 && (e.shiftKey || e.ctrlKey))
      panDragRef.current = pan
      if (e.button === 0) nv.primaryDragMode = pan ? DRAG_MODE.pan : DRAG_MODE.crosshair
    }
    const onPanRelease = () => {
      if (!panDragRef.current) return
      panDragRef.current = false
      nv.primaryDragMode = DRAG_MODE.crosshair
    }
    drop?.addEventListener('pointerdown', onPanPress, { capture: true })
    window.addEventListener('pointerup', onPanRelease)
    window.addEventListener('pointercancel', onPanRelease)
    let cancelled = false
    // The base file's validator, for the zoom/pan memory (see lastViewByPath).
    let baseEtag = ''
    const load = async () => {
      setLoading(true)
      setLoadError(null)
      try {
        // MSAA (anti-aliasing) follows the antialias setting. AA smooths edges
        // (3D render, crosshair, slice boundaries) but multiplies the
        // framebuffer's GPU memory — the trigger for WebGL context loss on
        // memory-constrained GPUs — so it's toggleable. Independent of the
        // render scale (supersampling), which is set via devicePixelRatio.
        await nv.attachToCanvas(canvas, s0.antialias)
        // Niivue's own hotkey groups are off unless enabled, and none is. Keep
        // focus on the dropzone all the same, whose handler owns the keys;
        // wheel scrolling does not need focus.
        canvas.removeAttribute('tabindex')
        // Niivue parses the file in a worker, but the WebGL upload and first
        // 3D render run on the main thread — a big volume briefly freezes the
        // tab. Yield a frame here so the loading overlay actually paints
        // before that blocking work starts, instead of the viewer just
        // appearing hung.
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))
        if (cancelled) return
        baseEtag = await loadVolume(nv, path, { replace: true })
        if (cancelled) return
        applyViewerSettings(nv, settingsRef.current)
        // Where the reset button returns the 3D render to.
        cameraRef.current = { azimuth: nv.azimuth, elevation: nv.elevation }
        const base = nv.volumes[0]
        const hdr = base.hdr
        const gmin = base.globalMin ?? 0
        const gmax = base.globalMax ?? 1
        setBaseInfo({
          dims: [hdr?.dims[1] ?? 0, hdr?.dims[2] ?? 0, hdr?.dims[3] ?? 0],
          pixDims: [hdr?.pixDims[1] ?? 1, hdr?.pixDims[2] ?? 1, hdr?.pixDims[3] ?? 1],
          min: gmin,
          max: gmax,
          robustMin: base.robustMin ?? base.calMin ?? gmin,
          robustMax: base.robustMax ?? base.calMax ?? gmax,
          frames: base.nFrame4D ?? 1,
          isCT: looksLikeCT(gmin, gmax),
        })
        // A window chosen before the rebuild (or the last time this file was
        // open) takes precedence over the header's.
        const kept = lastWindowByPath.get(path)
        if (kept) await nv.setVolume(0, { calMin: kept.min, calMax: kept.max })
        if (cancelled) return
        setWin({ min: base.calMin ?? gmin, max: base.calMax ?? gmax })
        // Likewise the zoom and pan from before a rebuild, unless the file
        // has been rewritten since: they described the old image.
        const keptView = lastViewByPath.get(path)
        if (keptView && keptView.etag === baseEtag) {
          const [px, py, pz, pzoom] = keptView.pan
          nv.pan2Dxyzmm = [px, py, pz, pzoom]
          nv.crosshairPos = [...keptView.crosshair]
          setZoom(pzoom)
        } else {
          lastViewByPath.delete(path)
        }
        nv.createOnLocationChange()
        // Resume a 4D file on the frame it was last shown at.
        if (frameRef.current > 0) applyFrame(frameRef.current)
        // Restore a persisted overlay so it survives the resize-rebuild remount
        // (which rebuilds this view fresh — see the parent Viewer).
        if (overlayRef.current.path && !cancelled) {
          await applyOverlay()
        }
      } catch (e) {
        if (!cancelled) {
          setLoadError(`Could not load ${path.split('/').pop() ?? path}: ${failureReason(e)}`)
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    // Seed the overlay-op chain with the base load (which now also restores a
    // persisted overlay) so an overlay dropped before the base finished loading
    // can't race it.
    overlayOpRef.current = load()
    return () => {
      cancelled = true
      // Remember the zoom, pan and crosshair for the remount a resize or a
      // reopen brings. Read before destroy() below, while the scene is intact.
      if (nv.volumes.length > 0) {
        const [px, py, pz, pzoom] = nv.pan2Dxyzmm
        const [cx, cy, cz] = nv.crosshairPos
        const moved = pzoom !== 1 || px !== 0 || py !== 0 || pz !== 0
        if (moved || cx !== 0.5 || cy !== 0.5 || cz !== 0.5) {
          lastViewByPath.set(path, {
            pan: [px, py, pz, pzoom],
            crosshair: [cx, cy, cz],
            etag: baseEtag,
          })
        } else {
          lastViewByPath.delete(path)
        }
      }
      nvRef.current = null
      overlayVolRef.current = null
      if (raf) cancelAnimationFrame(raf)
      drop?.removeEventListener('pointerdown', onPanPress, { capture: true })
      window.removeEventListener('pointerup', onPanRelease)
      window.removeEventListener('pointercancel', onPanRelease)
      panDragRef.current = false
      // The hover frame (hoverRaf) is left to fire: a setState after unmount
      // is a no-op in React 19, and touching that ref here would make the
      // pointer handler's writes trip react-hooks/immutability.
      // Each opened file (and each resize-settle) remounts this view and builds
      // a fresh Niivue + WebGL context. destroy() removes Niivue's observers,
      // listeners and GPU resources but leaves the context alive, so we
      // force-release it: browsers cap live contexts (~16) and drop the oldest
      // once exceeded, which janks the whole tab — so a long session must not
      // leak them. Asking the canvas for its context returns the live one;
      // asked before destroy(), in case that detaches the canvas.
      try {
        const gl = canvas.getContext('webgl2')
        nv.destroy()
        gl?.getExtension('WEBGL_lose_context')?.loseContext()
      } catch {
        // best-effort teardown
      }
    }
  }, [url, path, applyOverlay, applyFrame])

  // Apply live setting changes to the open volume. `antialias` and
  // `renderScale` are excluded here — both are creation-time, so changing them
  // remounts this view via its key (see Viewer). The guard skips the initial
  // mount before the volume has loaded; the load effect applies settings then.
  useEffect(() => {
    const nv = nvRef.current
    if (nv && nv.volumes.length > 0) applyViewerSettings(nv, settings)
  }, [settings])

  // Restore the default view when the panel's reset button fires. Token 0 is the
  // initial mount, where the view is already at its defaults and there is nothing
  // to undo.
  useEffect(() => {
    if (resetToken === 0) return
    const nv = nvRef.current
    if (nv && nv.volumes.length > 0) {
      resetView(nv, cameraRef.current)
      lastViewByPath.delete(path)
      setZoom(1)
      applyFrame(0)
    }
  }, [resetToken, applyFrame, path])

  // Playback: advance the frame on a timer; the interval dies with the view.
  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => applyFrame(frameRef.current + 1), FRAME_INTERVAL_MS)
    return () => window.clearInterval(id)
  }, [playing, applyFrame])

  // Save the current canvas as a PNG named after the file.
  useEffect(() => {
    if (snapshotToken === 0) return
    const nv = nvRef.current
    if (!nv || nv.volumes.length === 0) return
    const stem = (path.split('/').pop() ?? 'volume').replace(VOLUME_EXT_I, '')
    const image = nv.getCanvasImage()
    if (image) saveImagePng(image, `${stem}.png`)
  }, [snapshotToken, path])

  // Every overlay change goes through the serialized chain; applyOverlay works
  // out whether that means a load, a re-read or only a restyle.
  useEffect(() => {
    // A rejected link must not end the chain, nor swallow this change with it:
    // every later change would be ignored.
    overlayOpRef.current = overlayOpRef.current.catch(() => undefined).then(applyOverlay)
  }, [overlay, applyOverlay])

  const patchOverlay = (patch: Partial<OverlayState>) =>
    onOverlayChange({ ...overlayRef.current, ...patch, base: path })

  const setOverlayPath = (newPath: string) => {
    onOverlayChange(newPath ? overlayFor(path, newPath) : { ...EMPTY_OVERLAY, base: path })
  }

  // A path is a valid overlay if it's a volume other than the base image.
  const isOverlayCandidate = (p: string | null): p is string => !!p && p !== path && isVolumePath(p)

  // These run in the CAPTURE phase (see the JSX): the wrapper is an ancestor of
  // Niivue's canvas, whose own bubble-phase drop listener stopPropagation()s, so
  // a bubble-phase handler here would never fire. Capture runs first.
  //
  // Resolve the dragged path from dataTransfer, falling back to the module-level
  // channel (react-dnd can strip dataTransfer for tree drags). dataTransfer data
  // is only readable on drop, not during dragover — hence the fallback there too.
  const onDragOver = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes(DRAG_PATH_MIME) || isOverlayCandidate(getDraggedFilePath())) {
      e.preventDefault()
      // Kept from the canvas: Niivue's own dragover handler runs even with its
      // drag and drop off and sets dropEffect to "copy", which a move-only
      // drag from the explorer does not allow, so the browser never fires drop.
      e.stopPropagation()
      setDragOver(true)
    }
  }

  const onDrop = (e: React.DragEvent) => {
    setDragOver(false)
    const fromData = e.dataTransfer.getData(DRAG_PATH_MIME)
    const p = isOverlayCandidate(fromData) ? fromData : getDraggedFilePath()
    if (isOverlayCandidate(p)) {
      e.preventDefault()
      e.stopPropagation()
      setOverlayPath(p)
    }
  }

  // Keyboard: step slices in the pane under the pointer (↑/↓, PageUp/PageDown;
  // Shift = 10 at a time), `o` hides/shows the overlay for a before/after look;
  // on a 4D volume ←/→ step frames (Shift = 10) and space plays/pauses.
  const onKeyDown = (e: React.KeyboardEvent) => {
    const nv = nvRef.current
    if (!nv || nv.volumes.length === 0) return
    if (e.ctrlKey || e.metaKey || e.altKey) return
    if (e.key === 'o' || e.key === 'O') {
      if (overlayRef.current.path) patchOverlay({ hidden: !overlayRef.current.hidden })
      e.preventDefault()
      return
    }
    // +/- zoom, 0 back to 1x. Bare keys: the modifier check above already
    // handed ctrl/cmd combinations back to the browser.
    if (e.key === '+' || e.key === '=' || e.key === '-') {
      setZoom(applyZoom(nv, e.key === '-' ? 1 / ZOOM_KEY_FACTOR : ZOOM_KEY_FACTOR))
      e.preventDefault()
      return
    }
    if (e.key === '0') {
      clearZoom(nv)
      nv.drawScene()
      setZoom(1)
      e.preventDefault()
      return
    }
    if ((nv.volumes[0].nFrame4D ?? 1) > 1) {
      if (e.key === ' ') {
        setPlaying((p) => !p)
        e.preventDefault()
        return
      }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        applyFrame(frameRef.current + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 10 : 1))
        e.preventDefault()
        return
      }
    }
    let dir = 0
    if (e.key === 'ArrowUp' || e.key === 'PageUp') dir = 1
    else if (e.key === 'ArrowDown' || e.key === 'PageDown') dir = -1
    if (dir === 0) return
    e.preventDefault()
    const step = dir * (e.shiftKey ? 10 : 1)
    const plane = settingsRef.current.slicePlane
    const pane =
      plane === 'axial' ? 0 : plane === 'coronal' ? 1 : plane === 'sagittal' ? 2 : paneRef.current
    // moveCrosshairInVox redraws and fires locationChange itself.
    if (pane === 0) nv.moveCrosshairInVox(0, 0, step)
    else if (pane === 1) nv.moveCrosshairInVox(0, step, 0)
    else nv.moveCrosshairInVox(step, 0, 0)
  }

  const onPointerMove = (e: React.PointerEvent) => {
    pointerRef.current = { x: e.clientX, y: e.clientY }
    sampleAt(e.clientX, e.clientY)
  }
  const onPointerLeave = () => {
    pointerRef.current = null
    // Back to the crosshair's values once the pointer is off the image.
    const nv = nvRef.current
    if (nv && nv.volumes.length > 0) nv.createOnLocationChange()
  }

  const applyWindow = (min: number, max: number) => {
    const nv = nvRef.current
    if (!nv || nv.volumes.length === 0) return
    const next = { min: Math.min(min, max), max: Math.max(min, max) }
    void nv.setVolume(0, { calMin: next.min, calMax: next.max })
    lastWindowByPath.set(path, next)
    setWin(next)
  }

  /** Move the crosshair into a label: its centroid, or — for a curved or
   *  hollow structure whose centroid lies outside it — the nearest voxel that
   *  carries the id (native voxel → world mm). */
  const jumpToLabel = (stat: LabelStat) => {
    const nv = nvRef.current
    const ov = overlayVolRef.current
    if (!nv || !ov) return
    const affine = ov.vol.hdr?.affine
    const img = ov.raw
    if (!affine) return
    const [nx, ny, nz] = ov.info.dims
    const at = (i: number, j: number, k: number) => Math.round(img[i + j * nx + k * nx * ny])
    let [i, j, k] = stat.centroid.map(Math.round)
    if (at(i, j, k) !== stat.id) {
      // Grow a cube around the centroid until a voxel of the label turns up.
      let best: [number, number, number] | null = null
      let bestD = Infinity
      for (let r = 1; r <= 64 && !best; r++) {
        for (let dk = -r; dk <= r; dk++) {
          for (let dj = -r; dj <= r; dj++) {
            for (let di = -r; di <= r; di++) {
              if (Math.max(Math.abs(di), Math.abs(dj), Math.abs(dk)) !== r) continue
              const x = i + di
              const y = j + dj
              const z = k + dk
              if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue
              if (at(x, y, z) !== stat.id) continue
              const d = di * di + dj * dj + dk * dk
              if (d < bestD) {
                bestD = d
                best = [x, y, z]
              }
            }
          }
        }
      }
      if (best) [i, j, k] = best
    }
    const mm: [number, number, number] = [0, 0, 0]
    for (let r = 0; r < 3; r++) {
      mm[r] = affine[r][0] * i + affine[r][1] * j + affine[r][2] * k + affine[r][3]
    }
    // Redraws and reports the new location.
    nv.setCrosshairPos(mm)
  }

  const toggleIsolate = (id: number) => {
    const cur = overlayRef.current.isolate
    if (!cur) {
      patchOverlay({ isolate: [id] })
      return
    }
    const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]
    patchOverlay({ isolate: next.length ? next : null })
  }

  const overlayName = overlay.path.split('/').pop() ?? ''
  const info = overlayVol?.info ?? null
  const isCT = baseInfo?.isCT ?? false
  const overlayLabel =
    info && info.kind === 'label' && readout?.overlayValue != null && readout.overlayValue > 0
      ? `${Math.round(readout.overlayValue)} ${info.names.get(Math.round(readout.overlayValue)) ?? ''}`.trimEnd()
      : null

  return (
    <div className="volume-view">
      {/* Only rendered once something is actually overlaid: an always-present
          bar would be a permanent strip of controls for a state the viewer is
          usually not in. A drop, or the explorer's menu, is the way in. */}
      {overlay.path && (
        <div className="overlay-bar">
          <span className="overlay-label">
            {overlayName}
          </span>
          {info && (
            <select
              className="vs-select overlay-kind"
              aria-label="How the overlay is drawn: a label map (one colour per id) or a continuous map"
              value={info.kind}
              onChange={(e) => patchOverlay({ kind: e.target.value as OverlayKind, isolate: null })}
            >
              <option value="label">Labels</option>
              <option value="continuous">Continuous</option>
            </select>
          )}
          {info?.kind === 'continuous' && (
            <>
              <select
                className="vs-select overlay-cmap"
                aria-label="Colormap"
                value={overlay.colormap}
                onChange={(e) => patchOverlay({ colormap: e.target.value })}
              >
                {CONTINUOUS_COLORMAPS.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              <ThresholdInput
                value={overlay.threshold ?? defaultThreshold(info)}
                onCommit={(v) => patchOverlay({ threshold: v })}
              />
            </>
          )}
          {info?.kind === 'label' && (
            <button
              className={legendOpen ? 'btn-icon active' : 'btn-icon'}
              aria-label="Labels"
              onClick={() => setLegendOpen((v) => !v)}
            >
              <ListIcon />
            </button>
          )}
          <span className="overlay-opacity-label">Opacity</span>
          <input
            className="overlay-opacity"
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={overlay.opacity}
            aria-label={`Opacity ${Math.round(overlay.opacity * 100)}%`}
            onChange={(e) => patchOverlay({ opacity: Number(e.target.value) })}
          />
          <button
            className={overlay.hidden ? 'btn-icon active' : 'btn-icon'}
            aria-label={overlay.hidden ? 'Show overlay (o)' : 'Hide overlay (o)'}
            onClick={() => patchOverlay({ hidden: !overlay.hidden })}
          >
            {overlay.hidden ? <EyeOffIcon /> : <EyeIcon />}
          </button>
          <button className="btn-icon" aria-label="Remove overlay" onClick={() => setOverlayPath('')}>
            <XIcon />
          </button>
        </div>
      )}
      <div className="niivue-sizer" ref={sizerRef}>
        {/* Laid over the canvas rather than above it: a strip that took its own
            row would resize the WebGL canvas and reflow the panes of the image
            the failed overlay was meant to leave alone. */}
        {(loadError || overlayError) && (
          <div className="volume-errors">
            {loadError && <div className="panel-error">{loadError}</div>}
            {overlayError && (
              <div className="panel-error">
                <span>{overlayError}</span>
                <button
                  className="btn-icon"
                  aria-label="Dismiss"
                  onClick={() => setOverlayError(null)}
                >
                  <XIcon size={12} />
                </button>
              </div>
            )}
          </div>
        )}
        <div
          ref={dropRef}
          className={`niivue-dropzone${dragOver ? ' drag-over' : ''}`}
          tabIndex={0}
          onDragOverCapture={onDragOver}
          onDragLeave={() => setDragOver(false)}
          onDropCapture={onDrop}
          onKeyDown={onKeyDown}
          onPointerDownCapture={() => dropRef.current?.focus({ preventScroll: true })}
          onPointerMove={onPointerMove}
          onPointerLeave={onPointerLeave}
        >
          <canvas ref={canvasRef} className="niivue-canvas" />
          {dragOver && <div className="dropzone-hint">Drop to overlay</div>}
        </div>
        {legendOpen && info?.kind === 'label' && (
          <LabelLegend
            info={info}
            path={overlay.path}
            isolate={overlay.isolate}
            onJump={jumpToLabel}
            onToggle={toggleIsolate}
            onShowAll={() => patchOverlay({ isolate: null })}
            onClose={() => setLegendOpen(false)}
          />
        )}
      </div>
      {baseInfo && (
        <div className="viewer-status">
          <span
            className="st-item"
          >
            <span className="st-key">Voxel</span>
            <span className="st-val">{readout ? readout.vox.join(' ') : '–'}</span>
          </span>
          <span className="st-item">
            <span className="st-key">mm</span>
            <span className="st-val">{readout ? readout.mm.map(formatMm).join(' ') : '–'}</span>
          </span>
          <span className="st-item">
            <span className="st-key">Value</span>
            <span className="st-val st-strong">
              {readout ? formatIntensity(readout.baseValue, isCT) : '–'}
            </span>
          </span>
          {info && (
            <span className="st-item st-label">
              <span className="st-key">{info.kind === 'label' ? 'Label' : 'Overlay'}</span>
              <span className="st-val st-strong">
                {!readout
                  ? '–'
                  : info.kind === 'label'
                    ? (overlayLabel ?? 'background')
                    : readout.overlayValue == null
                      ? '–'
                      : formatIntensity(readout.overlayValue, false)}
              </span>
            </span>
          )}
          {zoomPercent(zoom) !== 100 && (
            <span className="st-item">
              <span className="st-key">Zoom</span>
              <span className="st-val st-strong">{zoomPercent(zoom)}%</span>
            </span>
          )}
          <span className="status-spacer" />
          {baseInfo.frames > 1 && (
            <span className="st-item status-frame">
              <span className="st-key">Frame</span>
              <button
                className="btn-icon"
                aria-label={playing ? 'Pause (space)' : 'Play (space)'}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <PauseIcon size={12} /> : <PlayIcon size={12} />}
              </button>
              <input
                className="frame-slider"
                type="range"
                min={0}
                max={baseInfo.frames - 1}
                step={1}
                value={frame}
                aria-label={`Frame ${frame + 1} of ${baseInfo.frames}`}
                onChange={(e) => applyFrame(Number(e.target.value))}
              />
              {/* Sized for the widest value, so the slider does not move
                  when the number gains a digit. */}
              <span
                className="st-val st-strong frame-count"
                style={{ minWidth: `${2 * String(baseInfo.frames).length + 1}ch` }}
              >
                {frame + 1}/{baseInfo.frames}
              </span>
            </span>
          )}
          <span className="st-item status-window-anchor">
            <span className="st-key">Window</span>
            <button
              className={windowOpen ? 'status-window active' : 'status-window'}
              onClick={() => setWindowOpen((v) => !v)}
            >
              {win ? `${formatNumber(win.min)} – ${formatNumber(win.max)}` : '–'}
              {isCT ? ' HU' : ''}
            </button>
            {windowOpen && win && (
              <WindowPopover
                window={win}
                isCT={isCT}
                robust={[baseInfo.robustMin, baseInfo.robustMax]}
                full={[baseInfo.min, baseInfo.max]}
                onApply={applyWindow}
                onClose={() => setWindowOpen(false)}
              />
            )}
          </span>
        </div>
      )}
      {/* Covers the whole volume view (overlay bar + canvas) so it centers in
          the same box as the Viewer's rebuild spinner — otherwise the wheel
          jumps when one hands off to the other across a resize-rebuild. */}
      {loading && (
        <div className="volume-loading">
          <span className="volume-spinner" />
          <span>Loading volume…</span>
        </div>
      )}
    </div>
  )
}


/** Download a frame Niivue drew (`getCanvasImage`) as an opaque PNG. The frame
 *  keeps partial alpha where the crosshair and anti-aliased edges were blended;
 *  on screen the browser composites that over the dark page, but an exported
 *  file would show it washed out over white in any image viewer — so flatten
 *  onto the viewer's black first. */
function saveImagePng(image: ImageData, filename: string): void {
  const frame = document.createElement('canvas')
  frame.width = image.width
  frame.height = image.height
  frame.getContext('2d')?.putImageData(image, 0, 0)
  const flat = document.createElement('canvas')
  flat.width = image.width
  flat.height = image.height
  const ctx = flat.getContext('2d')
  if (!ctx) return
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, flat.width, flat.height)
  ctx.drawImage(frame, 0, 0)
  flat.toBlob((blob) => {
    if (!blob) return
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = filename
    a.click()
    URL.revokeObjectURL(a.href)
  })
}

/** A number as text for an input field: enough precision to round-trip what
 *  the user typed, no trailing zeros. */
function editNumber(v: number): string {
  if (!Number.isFinite(v)) return ''
  return String(Number(v.toPrecision(6)))
}

/** The continuous overlay's lower bound. Local text while typing, committed on
 *  blur or Enter so a partial entry ("0.1" on the way to "0.125") is never
 *  applied or rewritten; cleared = back to the automatic threshold. */
function ThresholdInput({ value, onCommit }: { value: number; onCommit: (v: number | null) => void }) {
  const [seen, setSeen] = useState(value)
  const [text, setText] = useState(editNumber(value))
  if (seen !== value) {
    setSeen(value)
    setText(editNumber(value))
  }
  const commit = () => {
    const t = text.trim()
    if (t === '') {
      onCommit(null)
      return
    }
    const v = Number(t)
    if (Number.isFinite(v) && Math.abs(v - value) > 1e-9) onCommit(v)
  }
  return (
    <label className="overlay-threshold">
      <span className="overlay-opacity-label">≥</span>
      <input
        type="number"
        step="any"
        aria-label="Threshold"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === 'Enter' && commit()}
      />
    </label>
  )
}

function formatNumber(v: number): string {
  if (!Number.isFinite(v)) return '–'
  if (Number.isInteger(v)) return String(v)
  return Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2)
}

/** The labels present in the overlay: colour, id, name, volume. A row jumps the
 *  crosshair to the structure; its eye isolates it (several can be combined). */
function LabelLegend({
  info,
  path,
  isolate,
  onJump,
  onToggle,
  onShowAll,
  onClose,
}: {
  info: OverlayInfo
  path: string
  isolate: number[] | null
  onJump: (s: LabelStat) => void
  onToggle: (id: number) => void
  onShowAll: () => void
  onClose: () => void
}) {
  const [query, setQuery] = useState('')
  const q = query.trim().toLowerCase()
  const unit = volumeUnit(Math.max(0, ...info.stats.map((s) => voxelsToMl(s.voxels, info.pixDims))))
  const rows = info.stats.filter((s) => {
    if (!q) return true
    const name = info.names.get(s.id) ?? ''
    return name.toLowerCase().includes(q) || String(s.id) === q
  })
  return (
    <div className="label-legend">
      <div className="label-legend-head">
        <span>
          {info.stats.length} label{info.stats.length === 1 ? '' : 's'}
        </span>
        {isolate && (
          <button className="btn-text" onClick={onShowAll}>
            Show all
          </button>
        )}
        <button className="btn-icon" aria-label="Close" onClick={onClose}>
          <XIcon size={12} />
        </button>
      </div>
      {info.stats.length > 12 && (
        <input
          className="label-legend-search"
          placeholder="Find a structure…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      )}
      <div className="label-legend-list">
        {rows.map((s) => {
          const shown = !isolate || isolate.includes(s.id)
          return (
            <div
              key={s.id}
              className={`label-row${shown ? '' : ' dim'}`}
              onClick={() => onJump(s)}
            >
              <span className="label-swatch" style={{ background: cssColor(labelColor(s.id)) }} />
              <span className="label-id">{s.id}</span>
              <span className="label-name">{info.names.get(s.id) ?? ''}</span>
              <span className="label-ml">
                {formatVolume(voxelsToMl(s.voxels, info.pixDims), unit)}
              </span>
              <button
                className="btn-icon"
                aria-label={
                  shown && isolate
                    ? isolate.length === 1
                      ? 'Show all'
                      : 'Hide'
                    : 'Show only this (add others with further clicks)'
                }
                onClick={(e) => {
                  e.stopPropagation()
                  onToggle(s.id)
                }}
              >
                {shown ? <EyeIcon size={12} /> : <EyeOffIcon size={12} />}
              </button>
            </div>
          )
        })}
        {rows.length === 0 && <div className="label-row empty">No match</div>}
      </div>
      {info.names.size === 0 && (
        <div className="label-legend-foot">
          No names. Add <code>{labelFileCandidates(path)[0].split('/').pop()}</code> beside the
          file.
        </div>
      )}
    </div>
  )
}


/** Intensity window: presets plus editable bounds. Opens above the status bar. */
function WindowPopover({
  window: win,
  isCT,
  robust,
  full,
  onApply,
  onClose,
}: {
  window: { min: number; max: number }
  isCT: boolean
  robust: [number, number]
  full: [number, number]
  onApply: (min: number, max: number) => void
  onClose: () => void
}) {
  // The fields follow the window when it changes from outside (a preset, a
  // right-drag) — derived state compared during render, rather than a keyed
  // remount, so a field being edited keeps its focus when the other commits.
  const [seen, setSeen] = useState(win)
  const [min, setMin] = useState(editNumber(win.min))
  const [max, setMax] = useState(editNumber(win.max))
  if (seen !== win) {
    setSeen(win)
    setMin(editNumber(win.min))
    setMax(editNumber(win.max))
  }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  const commit = () => {
    const a = Number(min)
    const b = Number(max)
    if (!Number.isFinite(a) || !Number.isFinite(b) || a >= b) return
    // Leaving a field untouched must not re-apply its rounded display value.
    if (Math.abs(a - win.min) < 1e-6 && Math.abs(b - win.max) < 1e-6) return
    onApply(a, b)
  }
  const presets = [
    { name: 'Auto', min: robust[0], max: robust[1] },
    { name: 'Full range', min: full[0], max: full[1] },
    ...(isCT ? CT_WINDOW_PRESETS : []),
  ]
  return (
    <>
      <div className="vs-backdrop" onClick={onClose} />
      <div className="wl-popover" role="dialog">
        <div className="wl-presets">
          {presets.map((p) => (
            <button
              key={p.name}
              type="button"
              className={
                Math.abs(p.min - win.min) < 1e-6 && Math.abs(p.max - win.max) < 1e-6
                  ? 'vs-seg active'
                  : 'vs-seg'
              }
              onClick={() => onApply(p.min, p.max)}
            >
              {p.name}
            </button>
          ))}
        </div>
        <div className="wl-bounds">
          <label>
            Min
            <input
              type="number"
              step="any"
              value={min}
              onChange={(e) => setMin(e.target.value)}
              onBlur={commit}
              onKeyDown={(e) => e.key === 'Enter' && commit()}
            />
          </label>
          <label>
            Max
            <input
              type="number"
              step="any"
              value={max}
              onChange={(e) => setMax(e.target.value)}
              onBlur={commit}
              onKeyDown={(e) => e.key === 'Enter' && commit()}
            />
          </label>
        </div>
        <div className="wl-hint">Right-drag on the image adjusts the window too.</div>
      </div>
    </>
  )
}

/** A ref for the element that holds a volume, or the empty viewer: Ctrl/Cmd +
 *  wheel over it never zooms the browser page. The volume view's own handler
 *  only covers the canvas once an image is on it — not the loading cover, a
 *  failed load or the empty panel, where the same gesture zoomed the whole app.
 *  Native and non-passive for the reason given there; it does not stop
 *  propagation, so that handler still does the zooming. */
function keepPageZoomOut(el: HTMLElement | null): (() => void) | undefined {
  if (!el) return
  const onWheel = (e: WheelEvent) => {
    if (e.ctrlKey || e.metaKey) e.preventDefault()
  }
  el.addEventListener('wheel', onWheel, { capture: true, passive: false })
  return () => el.removeEventListener('wheel', onWheel, { capture: true })
}

/** Routes the selected file to the right renderer (volume / PDF / image / text). */
// Memoized so a separator drag doesn't re-render the viewer (and its WebGL/React
// subtree) every frame; props from App are stable except when the open file
// actually changes.
export const Viewer = memo(function Viewer({
  path,
  isResizing,
  overlay,
  onOverlayChange,
}: {
  path: string | null
  /** True while a separator is being dragged; freezes the volume canvas size. */
  isResizing?: boolean
  /** The overlay on the open volume (App-owned; see OverlayState). */
  overlay: OverlayState
  onOverlayChange: (next: OverlayState) => void
}) {
  // Niivue leaks GPU memory each time its canvas is resized, so we never resize
  // the live instance — we rebuild it fresh at the new size once a separator
  // drag settles. `resizeGen` is part of the VolumeView key; bumping it remounts
  // the volume (same mechanism that resets it when you open a file). Debounced so
  // a burst of adjustments collapses into one rebuild; gated by `didResize` so
  // mount / non-resize renders don't trigger a spurious reload.
  const [resizeGen, setResizeGen] = useState(0)
  // True from the moment a resize drag ends until the fresh view has remounted,
  // so we hide the stale (wrong-size) canvas and show the spinner instead of
  // letting the old image flash at the wrong size during the debounce window.
  const [rebuilding, setRebuilding] = useState(false)
  const didResizeRef = useRef(false)
  const [settings, setSettings] = useState<ViewerSettings>(loadViewerSettings)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [resetToken, setResetToken] = useState(0)
  const [snapshotToken, setSnapshotToken] = useState(0)
  // The overlay is tagged with the base file it belongs to, so it's transparently
  // ignored once a different file is opened — no state reset needed.
  const overlayForThisFile = useMemo(
    () => (overlay.base === path ? overlay : { ...EMPTY_OVERLAY, base: path ?? '' }),
    [overlay, path],
  )
  const updateSettings = useCallback((patch: Partial<ViewerSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch }
      try {
        localStorage.setItem(VIEWER_SETTINGS_KEY, JSON.stringify(next))
      } catch {
        // ignore storage failure — settings still apply for this session
      }
      return next
    })
  }, [])
  useEffect(() => {
    if (isResizing) {
      didResizeRef.current = true
      return
    }
    if (!didResizeRef.current) return
    didResizeRef.current = false
    setRebuilding(true)
    const t = window.setTimeout(() => {
      setResizeGen((g) => g + 1)
      setRebuilding(false)
    }, 250)
    return () => window.clearTimeout(t)
  }, [isResizing])

  if (!path) {
    return (
      <div className="panel">
        <div className="panel-header">
          <span>Viewer</span>
        </div>
        {/* Black is the right ground for an image and the wrong one for an
            empty panel, where it reads as a hole in the app. The layout stays,
            only the colour changes. */}
        <div className="panel-body viewer-body is-empty" ref={keepPageZoomOut}>
          <div className="viewer-message">Select a file in the explorer to view it here.</div>
        </div>
      </div>
    )
  }
  const url = rawUrl(path)
  const kind = classify(path)
  return (
    <div className="panel">
      <div className="panel-header">
        <span className="viewer-title">
          {path}
        </span>
        <span className="panel-actions">
          {kind === 'volume' && (
            <button
              className="btn-icon"
              aria-label="Save snapshot"
              onClick={() => setSnapshotToken((t) => t + 1)}
            >
              <CameraIcon />
            </button>
          )}
          {kind === 'volume' && (
            <button
              className="btn-icon"
              aria-label="Reset view"
              onClick={() => setResetToken((t) => t + 1)}
            >
              <RecenterIcon />
            </button>
          )}
          {kind === 'volume' && (
            <span className="viewer-settings-anchor">
              <button
                className={settingsOpen ? 'btn-icon active' : 'btn-icon'}
                aria-label="Viewer settings"
                onClick={() => setSettingsOpen((v) => !v)}
              >
                <GearIcon />
              </button>
              {settingsOpen && (
                <ViewerSettingsPanel
                  settings={settings}
                  onChange={updateSettings}
                  onClose={() => setSettingsOpen(false)}
                />
              )}
            </span>
          )}
        </span>
      </div>
      <div className="panel-body viewer-body">
        {kind === 'volume' && (
          <div className={`volume-slot${rebuilding ? ' rebuilding' : ''}`} ref={keepPageZoomOut}>
            <VolumeView
              key={`${path}#${resizeGen}#${settings.antialias ? 'aa' : 'noaa'}#${settings.renderScale}`}
              path={path}
              settings={settings}
              isResizing={isResizing}
              resetToken={resetToken}
              snapshotToken={snapshotToken}
              overlay={overlayForThisFile}
              onOverlayChange={onOverlayChange}
            />
            {rebuilding && (
              <div className="volume-loading">
                <span className="volume-spinner" />
                <span>Loading volume…</span>
              </div>
            )}
          </div>
        )}
        {kind === 'dicom' && (
          <div className="viewer-message">
            DICOM files are not displayed directly. Ask the agent to convert the series to NIfTI
            with the DICOM stack, then open the result here.
          </div>
        )}
        {kind === 'pdf' && <iframe className="pdf-frame" src={url} title={path} />}
        {kind === 'html' && (
          // Render reports (e.g. the QC report.html) instead of showing source.
          // sandbox="allow-scripts" runs self-contained inline JS (the QC flicker
          // toggle) while isolating the frame: no same-origin access, no navigation.
          <iframe className="html-frame" src={url} title={path} sandbox="allow-scripts" />
        )}
        {kind === 'image' && <img className="image-view" src={url} alt={path} />}
        {(kind === 'table' ||
          kind === 'sheet' ||
          kind === 'markdown' ||
          kind === 'json' ||
          kind === 'text' ||
          kind === 'other') && <DataFileView key={url} url={url} path={path} kind={kind} />}
      </div>
    </div>
  )
})
