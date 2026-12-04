import { memo, useCallback, useEffect, useRef, useState, useMemo } from 'react'
import { DRAG_MODE, Niivue, NVImage, SHOW_RENDER, SLICE_TYPE } from '@niivue/niivue'
import type { NiiVueLocation } from '@niivue/niivue'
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
  NII_INTENT_LABEL,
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


// Niivue COLORMAP_TYPE.ZERO_TO_MAX_TRANSPARENT_BELOW_MIN — voxels below cal_min
// are fully transparent. The enum isn't exported, so we use its numeric value.
const COLORMAP_TYPE_TRANSPARENT_BELOW_MIN = 1

// NIfTI intent code for label images. Niivue draws a volume carrying it with
// its atlas shader: an exact per-id lookup into the label colour table whose
// alpha it honours. Its generic shader instead samples the table as a
// linearly filtered gradient and clamps small ids to one texel — measured on a
// FreeSurfer map, ids 2–13 all came out the same colour and a hidden id showed
// whenever its neighbour was visible.
const DT_UINT8 = 2
const DT_INT16 = 4
const DT_RGB24 = 128
const DT_UINT16 = 512
const DT_RGBA32 = 2304

/** Mark *vol* as a label image so Niivue's atlas shader draws it. That shader
 *  reads integer textures only, so the voxels are converted to the narrowest
 *  integer type that holds the ids (as Niivue itself does for FreeSurfer
 *  files it recognises by name). Returns false — leaving the generic shader in
 *  charge — when the data cannot be expressed that way. */
function routeThroughAtlasShader(vol: NVImage, maxId: number): boolean {
  const hdr = vol.hdr
  const img = vol.img
  if (!hdr || !img) return false
  const dt = hdr.datatypeCode
  // Colour volumes interleave channels; their bytes are not ids.
  if (dt === DT_RGB24 || dt === DT_RGBA32) return false
  // The atlas shader reads raw voxel values; a scaled file would mislabel.
  if ((hdr.scl_slope !== 0 && hdr.scl_slope !== 1) || hdr.scl_inter !== 0) return false
  if (maxId > 65535) return false
  const target = maxId <= 255 ? DT_UINT8 : DT_UINT16
  const alreadyFits = dt === target || dt === DT_UINT16 || (dt === DT_INT16 && maxId <= 32767)
  if (!alreadyFits) {
    const out = target === DT_UINT8 ? new Uint8Array(img.length) : new Uint16Array(img.length)
    // Negative values (a sign-flipped background) read as id 0.
    for (let i = 0; i < img.length; i++) out[i] = Math.max(0, Math.round(img[i]))
    vol.img = out
    hdr.datatypeCode = target
    hdr.numBitsPerVoxel = target === DT_UINT8 ? 8 : 16
  }
  hdr.intent_code = NII_INTENT_LABEL
  return true
}

// ── Volume cache ─────────────────────────────────────────────────
//
// Every file open, panel resize and overlay restore remounts the Niivue view,
// which would re-download and re-inflate the volume each time. What is kept per
// URL is therefore the volume as Niivue will read it — inflated, for a `.nii.gz`
// — so a remount is a buffer handoff rather than a quarter of a gigabyte of
// gzip. Each entry is revalidated against the server, so a file the agent
// rewrote in place is fetched again rather than shown stale.
//
// Downloads still running are shared the same way: a view remounted in the
// middle of one (a panel resize) waits for it instead of starting it again,
// which over a VPN would restart a wait of many seconds. A download nobody
// waits for any more is stopped, so files clicked through do not go on
// sharing the link with the one on screen.

interface CachedVolume {
  /** The bytes to hand Niivue, inflated when `inflated` says so. */
  buffer: ArrayBuffer
  /** The server's ETag for the file these bytes came from. */
  etag: string
  /** True when a `.nii.gz` was inflated here, which also means Niivue must be
   *  told the name without its `.gz`. A file that only travelled compressed
   *  (`?gzip=1`, see compressInTransit) is kept as the file itself, and this
   *  stays false. */
  inflated: boolean
}

const volumeCache = new Map<string, CachedVolume>()
/** Hard byte bound on the cache. Entries are inflated volumes, so 1 GiB holds a
 *  large CT (~500 MB of int16) plus its label map; a volume that does not fit
 *  on its own is not cached. */
const VOLUME_CACHE_BYTES = 1024 * 1024 * 1024

function cachedBytes(): number {
  let n = 0
  for (const v of volumeCache.values()) n += v.buffer.byteLength
  return n
}

/** How far a download has got: `done` bytes of `total`, which is null when
 *  the size is not known in advance. */
interface LoadProgress {
  done: number
  total: number | null
}

interface FetchOptions {
  /** Stop waiting. The download itself goes on while another view waits for
   *  it, and for a grace period after the last one left (see joinDownload). */
  signal?: AbortSignal
  onProgress?: (p: LoadProgress) => void
  /** The base file of the view that wants these bytes (see abandonDownloads). */
  owner?: string
}

interface Download {
  url: string
  promise: Promise<CachedVolume>
  abort: AbortController
  waiters: number
  /** The base file of every view that waited for this download. */
  owners: Set<string>
  listeners: Set<(p: LoadProgress) => void>
  progress: LoadProgress
  /** The pending progress report: at most one per animation frame. */
  raf: number
  /** Stops the download once nobody has waited for it for DOWNLOAD_GRACE_MS. */
  grace: number | null
  settled: boolean
}

/** Running downloads by plain URL, the cache's key. */
const downloads = new Map<string, Download>()

/** How long a download nobody waits for keeps running. A remounted view
 *  rejoins in the same commit; this is for a view that comes back later (a
 *  PDF opened in between), and otherwise only a backstop: opening another
 *  volume stops such downloads at once (abandonDownloads). */
const DOWNLOAD_GRACE_MS = 10_000

/** A file the server does not have (HTTP 404): deleted by a tool since the
 *  explorer listed it, or the absent half of a header/image pair. */
class MissingFileError extends Error {}

/** A failure as the viewer words it: the reason, without the `Error:` prefix. */
function failureReason(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** The volume at *url*, from the cache when the server says it is still
 *  current, and from a download of it that is already running if there is one.
 *  Throws an Error whose message is the reason, worded for the viewer, or the
 *  signal's reason once `opts.signal` aborts. */
function fetchVolume(url: string, gzipped: boolean, opts: FetchOptions = {}): Promise<CachedVolume> {
  return joinDownload(downloads.get(url) ?? startDownload(url, gzipped), opts)
}

function startDownload(url: string, gzipped: boolean): Download {
  const d = {
    url,
    abort: new AbortController(),
    waiters: 0,
    owners: new Set<string>(),
    listeners: new Set<(p: LoadProgress) => void>(),
    progress: { done: 0, total: null },
    raf: 0,
    grace: null,
    settled: false,
  } as Omit<Download, 'promise'> as Download
  d.promise = download(d, gzipped).finally(() => {
    d.settled = true
    if (downloads.get(url) === d) downloads.delete(url)
    if (d.grace !== null) window.clearTimeout(d.grace)
    if (d.raf) cancelAnimationFrame(d.raf)
    if (downloads.size === 0) stopHeartbeat()
  })
  // It may fail after everyone left (it was stopped): not an unhandled rejection.
  d.promise.catch(() => {})
  downloads.set(url, d)
  startHeartbeat()
  return d
}

/** Wait for *d* on behalf of one view. Leaving, when it settles or
 *  `opts.signal` aborts, ends this waiter's progress reports; when the last
 *  waiter leaves a download that is still running, its grace timer starts. */
function joinDownload(d: Download, opts: FetchOptions): Promise<CachedVolume> {
  const { signal, onProgress, owner } = opts
  if (signal?.aborted) return Promise.reject(signal.reason)
  d.waiters++
  if (owner) d.owners.add(owner)
  if (d.grace !== null) {
    window.clearTimeout(d.grace)
    d.grace = null
  }
  if (onProgress) {
    d.listeners.add(onProgress)
    onProgress(d.progress)
  }
  return new Promise<CachedVolume>((resolve, reject) => {
    const leave = () => {
      signal?.removeEventListener('abort', onAbort)
      if (onProgress) d.listeners.delete(onProgress)
      d.waiters--
      if (d.waiters === 0 && !d.settled) {
        d.grace = window.setTimeout(() => cancelDownload(d), DOWNLOAD_GRACE_MS)
      }
    }
    const onAbort = () => {
      leave()
      reject(signal?.reason)
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    d.promise.then(
      (v) => {
        if (signal?.aborted) return
        leave()
        resolve(v)
      },
      (e: unknown) => {
        if (signal?.aborted) return
        leave()
        reject(e)
      },
    )
  })
}

function cancelDownload(d: Download): void {
  if (downloads.get(d.url) === d) downloads.delete(d.url)
  d.abort.abort()
}

/** Stop every download nobody waits for that no view of *owner* asked for.
 *  Called as a view starts loading: opening another file frees the link for
 *  it, while the view a resize remounts finds its own downloads still running. */
function abandonDownloads(owner: string): void {
  for (const d of [...downloads.values()]) {
    if (d.waiters === 0 && !d.owners.has(owner)) cancelDownload(d)
  }
}

function reportProgress(d: Download, done: number, total: number | null): void {
  d.progress = { done, total }
  if (d.raf || d.listeners.size === 0) return
  d.raf = requestAnimationFrame(() => {
    d.raf = 0
    for (const listener of d.listeners) listener(d.progress)
  })
}

/** The download itself: one conditional GET does the revalidation and the
 *  transfer together. The server answers 304 while the ETag holds. Without an
 *  entry of our own (a page reload) the request is `no-cache`, as every other
 *  fetch of a workspace file is: the browser revalidates whatever copy it
 *  kept, so that can be a 304 as well. A compressed transfer is not stored by
 *  the browser: the next page asks for the plain file until it has measured
 *  the link again. */
async function download(d: Download, gzipped: boolean): Promise<CachedVolume> {
  const hit = volumeCache.get(d.url)
  const compress = compressInTransit(d.url)
  const init: RequestInit = hit?.etag
    ? { cache: 'no-store', headers: { 'If-None-Match': hit.etag } }
    : { cache: compress ? 'no-store' : 'no-cache' }
  const r = await fetch(compress ? `${d.url}?gzip=1` : d.url, { ...init, signal: d.abort.signal })
  if (hit && r.status === 304) {
    volumeCache.delete(d.url)
    volumeCache.set(d.url, hit)
    return hit
  }
  if (!r.ok) {
    volumeCache.delete(d.url)
    if (r.status === 404) throw new MissingFileError('the file no longer exists')
    throw new Error(`the server answered HTTP ${r.status}`)
  }
  const body = await readVolumeBody(r, gzipped, d)
  // Niivue reads the bytes from the buffer only while it has some; an empty one
  // would send it back to the network for a name that is not a URL.
  if (body.buffer.byteLength === 0) throw new Error('the file is empty')
  const entry: CachedVolume = { ...body, etag: r.headers.get('etag') ?? '' }
  // A stale entry for this URL goes either way; the new one is kept only if it
  // fits the budget on its own, evicting least recently used to make room.
  volumeCache.delete(d.url)
  if (entry.buffer.byteLength > VOLUME_CACHE_BYTES) return entry
  volumeCache.set(d.url, entry)
  while (volumeCache.size > 1 && cachedBytes() > VOLUME_CACHE_BYTES) {
    const oldest = volumeCache.keys().next().value
    if (oldest === undefined) break
    volumeCache.delete(oldest)
  }
  return entry
}

/** A byte count from a response header, or null when there is none. */
function sizeHeader(r: Response, name: string): number | null {
  const v = r.headers.get(name)?.trim()
  return v && /^\d+$/.test(v) ? Number(v) : null
}

/** Bytes appended into one buffer: sized up front when the size is known,
 *  doubled when it was not (or was wrong), trimmed at the end. Collecting the
 *  chunks with `Response.arrayBuffer()` instead concatenates them into a second
 *  copy: for the 515 MB test volume that measured 4.0 s against 3.1 s. */
class ByteSink {
  private buf: Uint8Array<ArrayBuffer>
  length = 0

  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity)
  }

  push(chunk: Uint8Array): void {
    if (this.length + chunk.length > this.buf.length) {
      this.resize(Math.max(this.buf.length * 2, this.length + chunk.length))
    }
    this.buf.set(chunk, this.length)
    this.length += chunk.length
  }

  reserve(capacity: number): void {
    if (capacity > this.buf.length) this.resize(capacity)
  }

  view(): Uint8Array {
    return this.buf.subarray(0, this.length)
  }

  bytes(): ArrayBuffer {
    return this.length === this.buf.length ? this.buf.buffer : this.buf.buffer.slice(0, this.length)
  }

  private resize(capacity: number): void {
    const next = new Uint8Array(capacity)
    next.set(this.view())
    this.buf = next
  }
}

/** The size of the whole NIfTI-1 or NIfTI-2 file whose header *head* starts
 *  with (either byte order): `vox_offset` plus the voxel data. Null when the
 *  header is not one or the size is implausible; it only sizes a buffer, which
 *  grows when the file turns out longer. */
function niftiByteLength(head: Uint8Array): number | null {
  if (head.length < 348) return null
  const v = new DataView(head.buffer, head.byteOffset, head.byteLength)
  for (const le of [true, false]) {
    const hdrSize = v.getInt32(0, le)
    let bitpix: number
    let offset: number
    const dims: number[] = []
    if (hdrSize === 348) {
      bitpix = v.getInt16(72, le)
      offset = v.getFloat32(108, le)
      for (let i = 0; i < 8; i++) dims.push(v.getInt16(40 + 2 * i, le))
    } else if (hdrSize === 540 && head.length >= 540) {
      bitpix = v.getInt16(14, le)
      offset = Number(v.getBigInt64(168, le))
      for (let i = 0; i < 8; i++) dims.push(Number(v.getBigInt64(16 + 8 * i, le)))
    } else {
      continue
    }
    let voxels = 1
    for (let i = 1; i <= Math.min(Math.max(dims[0], 1), 7); i++) voxels *= Math.max(dims[i], 1)
    const size = offset + Math.ceil((voxels * bitpix) / 8)
    // 8 GiB is beyond what a browser allocates in one buffer anyway.
    return bitpix > 0 && offset >= 348 && Number.isSafeInteger(size) && size <= 2 ** 33 ? size : null
  }
  return null
}

/** Inflate the gzip stream *reader* delivers (its first chunk already read),
 *  passing the output to *onOut* as it comes. The read loop hands each chunk to
 *  the decompressor without waiting for it to be inflated, so a slow link and
 *  the inflate overlap instead of following one another.
 *
 *  Niivue reads a `.nii.gz` with this same DecompressionStream, so a stream
 *  rejected here (truncated, corrupt, data after the end) would fail there
 *  too: it is reported as unreadable, and the rest of it is not downloaded. */
async function inflateStream(
  reader: ReadableStreamDefaultReader<Uint8Array<ArrayBuffer>>,
  first: Uint8Array<ArrayBuffer>,
  onWire: (n: number) => void,
  onOut: (chunk: Uint8Array) => void,
): Promise<void> {
  const ds = new DecompressionStream('gzip')
  const writer = ds.writable.getWriter()
  const out = ds.readable.getReader()
  const drain = (async () => {
    for (;;) {
      const next = await out.read().catch(() => {
        throw new Error('not a readable volume')
      })
      if (next.done) return
      onOut(next.value)
    }
  })()
  let failed = false
  drain.catch(() => {
    failed = true
    reader.cancel().catch(() => {})
  })
  try {
    let chunk: Uint8Array<ArrayBuffer> | undefined = first
    while (chunk && !failed) {
      onWire(chunk.length)
      writer.write(chunk).catch(() => {})
      const next: ReadableStreamReadResult<Uint8Array<ArrayBuffer>> = await reader.read()
      chunk = next.done ? undefined : next.value
    }
    writer.close().catch(() => {})
  } catch (e) {
    // The download failed: the inflate ends with it.
    writer.abort(e).catch(() => {})
    throw e
  }
  await drain
}

/** The response body as Niivue will read it, with progress reported on *d*.
 *
 *  A `.nii.gz` is inflated while it arrives rather than after: Niivue would
 *  otherwise inflate it itself on every remount, and doing it after the last
 *  byte put 3.1–4 s (the 235 MB test CT) on top of the transfer. It is
 *  restricted to `.nii.gz` by the caller: Niivue picks its reader from the file
 *  name, so inflated bytes need a name to present them under, and `.mgz` or
 *  `.nrrd.gz` have none. A body the server compressed for the trip
 *  (`X-Decoded-Length`) is inflated back into the file it was. */
async function readVolumeBody(
  r: Response,
  gzipped: boolean,
  d: Download,
): Promise<{ buffer: ArrayBuffer; inflated: boolean }> {
  const reader = r.body?.getReader()
  const first = reader ? await reader.read() : null
  if (!reader || !first || first.done) return { buffer: new ArrayBuffer(0), inflated: false }
  const decodedTotal = sizeHeader(r, 'x-decoded-length')
  // Under a Content-Encoding, Content-Length counts bytes this code never sees.
  const encoded = r.headers.has('content-encoding')
  const wireTotal = encoded ? null : sizeHeader(r, 'content-length')
  const rate = new RateWindow()
  let wire = 0
  const onWire = (n: number) => {
    wire += n
    rate.add(n)
    if (decodedTotal === null) reportProgress(d, wire, wireTotal)
  }
  let body: { buffer: ArrayBuffer; inflated: boolean }
  if (decodedTotal !== null) {
    const sink = new ByteSink(decodedTotal)
    await inflateStream(reader, first.value, onWire, (chunk) => {
      if (sink.length + chunk.length > decodedTotal) throw new Error('the file changed while it was sent')
      sink.push(chunk)
      reportProgress(d, sink.length, decodedTotal)
    })
    if (sink.length < decodedTotal) throw new Error('the download was cut off')
    body = { buffer: sink.bytes(), inflated: false }
  } else if (
    gzipped &&
    first.value[0] === 0x1f &&
    first.value[1] === 0x8b &&
    typeof DecompressionStream !== 'undefined'
  ) {
    const sink = new ByteSink(1 << 16)
    let sized = false
    await inflateStream(reader, first.value, onWire, (chunk) => {
      sink.push(chunk)
      // 540 bytes hold either NIfTI header; the size it gives saves growing
      // the buffer by doubling, which costs a copy each time.
      if (!sized && sink.length >= 540) {
        sized = true
        sink.reserve(niftiByteLength(sink.view()) ?? (wireTotal ?? 0) * 3)
      }
    })
    body = { buffer: sink.bytes(), inflated: true }
  } else {
    // Stored as it is, including a `.nii.gz` that is not gzip after all:
    // Niivue then reads it under its own name, as it did before.
    const sink = new ByteSink(wireTotal ?? 1 << 20)
    let chunk: Uint8Array<ArrayBuffer> | undefined = first.value
    while (chunk) {
      sink.push(chunk)
      onWire(chunk.length)
      const next: ReadableStreamReadResult<Uint8Array<ArrayBuffer>> = await reader.read()
      chunk = next.done ? undefined : next.value
    }
    body = { buffer: sink.bytes(), inflated: false }
  }
  recordLinkRate(rate.rate(), decodedTotal === null && !body.inflated && !encoded)
  return body
}

// ── Link speed ───────────────────────────────────────────────────
//
// An uncompressed volume can be asked for gzip-compressed (`?gzip=1`, see
// server.py `get_raw`). That pays only on a link slower than both the server's
// compression and the browser's inflate, whatever the ratio: measured, zlib
// level 1 takes in 82 MB/s on one server core (EPYC 7413), and Node 24's
// DecompressionStream puts out 116 MB/s; COMPRESS_BELOW keeps a margin under
// the lower. Over 20 MB/s a 515 MB raw CT then arrives in 12 s, not 26 s. On
// localhost, where the link carries 800 MB/s, the same file would take 6 s
// instead of 0.6 s, so compression is asked for only once a download in this
// page has shown the link to be slow; until then every file travels as
// stored, as it always did.
//
// Only a download that is neither inflated here nor sent compressed measures
// the link: inflating runs on this thread and paces the reads, so those give a
// lower bound at most. The measured stretch restarts after a main-thread stall
// (the reads around it bunch up) and while another volume downloads alongside.

/** The suffixes server.py `_RAW_VOLUME_SUFFIXES` compresses on request. */
const RAW_VOLUME_EXT = /\.(nii|mgh|img|v16)$/i
/** Link speed (bytes/s) below which an uncompressed volume travels compressed. */
const COMPRESS_BELOW = 60e6
/** Shorter stretches measure the round trip more than the link. */
const SAMPLE_MIN_BYTES = 8e6
const HEARTBEAT_MS = 20
/** A heartbeat this much later than due means the main thread was busy. */
const STALL_MS = 50

/** The link speed in bytes/s, null until a download in this page measured it. */
let linkRate: number | null = null
let stallEpoch = 0
let heartbeat: number | null = null

function compressInTransit(url: string): boolean {
  return (
    linkRate !== null &&
    linkRate < COMPRESS_BELOW &&
    RAW_VOLUME_EXT.test(url) &&
    typeof DecompressionStream !== 'undefined'
  )
}

/** Count main-thread stalls while downloads run (see RateWindow). */
function startHeartbeat(): void {
  if (heartbeat !== null) return
  let last = performance.now()
  heartbeat = window.setInterval(() => {
    const now = performance.now()
    if (now - last > HEARTBEAT_MS + STALL_MS) stallEpoch++
    last = now
  }, HEARTBEAT_MS)
}

function stopHeartbeat(): void {
  if (heartbeat === null) return
  window.clearInterval(heartbeat)
  heartbeat = null
}

/** The bytes one download received over its latest stretch without a
 *  main-thread stall and without another volume downloading alongside. */
class RateWindow {
  private epoch = stallEpoch
  private start = 0
  private last = 0
  private bytes = 0

  add(n: number): void {
    const now = performance.now()
    if (this.start === 0 || this.epoch !== stallEpoch || downloads.size > 1) {
      // This chunk arrived before `now`, so it only opens the stretch.
      this.epoch = stallEpoch
      this.start = now
      this.bytes = 0
    } else {
      this.bytes += n
    }
    this.last = now
  }

  /** Bytes/s over the stretch, or null when it is too short to tell. */
  rate(): number | null {
    const seconds = (this.last - this.start) / 1000
    return this.bytes >= SAMPLE_MIN_BYTES && seconds > 0 ? this.bytes / seconds : null
  }
}

/** Fold a finished download's rate into the estimate. An exact one replaces
 *  it; a lower bound can only raise it, and says nothing without one. */
function recordLinkRate(rate: number | null, exact: boolean): void {
  if (rate === null) return
  if (exact) linkRate = rate
  else if (linkRate !== null && rate > linkRate) linkRate = rate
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
 *  Niivue would look for the image itself, by replacing a literal upper-case
 *  `HDR` in the URL with `IMG` — so only an upper-case pair ever loaded, and
 *  only when opened by its header. Both files are fetched here instead, through
 *  the volume cache, and the sibling is looked for under each case it may have. */
async function fetchPair(
  path: string,
  opts: FetchOptions,
): Promise<{ hdrName: string; hdr: CachedVolume; img: CachedVolume }> {
  const name = path.split('/').pop() ?? path
  const dir = path.slice(0, path.length - name.length)
  const own = await fetchVolume(rawUrl(path), false, opts)
  const candidates = pairSiblingNames(name)
  for (const candidate of candidates) {
    try {
      const sibling = await fetchVolume(rawUrl(dir + candidate), false, opts)
      return /\.hdr$/i.test(name)
        ? { hdrName: name, hdr: own, img: sibling }
        : { hdrName: candidate, hdr: sibling, img: own }
    } catch (e) {
      if (!(e instanceof MissingFileError)) throw e
    }
  }
  throw new Error(`${candidates[0]} is missing`)
}

/** A volume file as Niivue will read it: the format comes from `name`, and a
 *  header/image pair carries its image half separately. */
interface VolumeFile {
  name: string
  buffer: ArrayBuffer
  imgBuffer?: ArrayBuffer
  /** The file's ETag ('' when unknown), which changes when a tool rewrites
   *  the file; a header/image pair has both files' ETags. */
  etag: string
}

/** The bytes of the volume at *path*, from the volume cache. Throws an Error
 *  whose message is the reason, worded for the viewer. */
async function fetchVolumeFile(path: string, opts: FetchOptions): Promise<VolumeFile> {
  const name = path.split('/').pop() ?? path
  if (PAIR_EXT.test(name)) {
    const { hdrName, hdr, img } = await fetchPair(path, opts)
    // Rewriting either file makes it another image.
    const etag = hdr.etag && img.etag ? `${hdr.etag} ${img.etag}` : ''
    return { name: hdrName, buffer: hdr.buffer, imgBuffer: img.buffer, etag }
  }
  const entry = await fetchVolume(rawUrl(path), /\.nii\.gz$/i.test(name), opts)
  const as = entry.inflated ? name.replace(/\.gz$/i, '') : name
  return { name: as, buffer: entry.buffer, etag: entry.etag }
}

/** Parse *file* into an image that is not on screen yet, so the caller can set
 *  its window, frame or style before its one GPU upload (see showVolumes).
 *
 *  Niivue reads `buffer` straight through and takes the format from `name`,
 *  leaving `url` as a label: no Blob copy, no object URL, and no fetch of it.
 *  Its parser copies the voxels, so the cached buffer is never modified. A
 *  pair's image half is taken as a URL only, so the bytes held here are lent
 *  to it as an object URL for the length of the parse. Niivue's parser errors
 *  (a trace of its own internals, for a truncated or mislabelled file) become
 *  one reason. */
async function parseVolume(file: VolumeFile, signal?: AbortSignal): Promise<NVImage> {
  signal?.throwIfAborted()
  const imgUrl = file.imgBuffer ? URL.createObjectURL(new Blob([file.imgBuffer])) : undefined
  try {
    const vol = await NVImage.loadFromUrl({
      url: file.name,
      name: file.name,
      buffer: file.buffer,
      urlImgData: imgUrl,
    })
    if (vol.hdr && vol.img) return vol
  } catch {
    // reported below
  } finally {
    if (imgUrl) URL.revokeObjectURL(imgUrl)
  }
  throw new Error('not a readable volume')
}

/** Put *base*, and *overlay* over it, on screen. Niivue's `addVolume` uploads
 *  every volume it holds to the GPU again (texture, orientation pass and the
 *  3D render's gradient), so the base goes
 *  in as a plain list entry and only the last volume through `addVolume`: one
 *  upload for both. Skipping `addVolumeFromUrl` skips only its record of the
 *  options for saving a document and URL lookups, which this viewer does not
 *  use. */
function showVolumes(nv: Niivue, base: NVImage, overlay?: NVImage): void {
  try {
    nv.volumes = overlay ? [base] : []
    nv.addVolume(overlay ?? base)
  } catch {
    throw new Error('not a readable volume')
  }
  // Niivue reports some unreadable files by adding nothing rather than throwing.
  if (nv.volumes.length !== (overlay ? 2 : 1)) throw new Error('not a readable volume')
}

/** What the loaded overlay turned out to be — derived from its data once. */
interface OverlayInfo {
  kind: OverlayKind
  maxLabel: number
  stats: LabelStat[]
  names: Map<number, string>
  /** False when the file could not be routed through the atlas shader and is
   *  drawn by Niivue's generic one, whose label colours are approximate. */
  exactColors: boolean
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
  /** Supersampling factor via forceDevicePixelRatio: 'native' matches the
   *  display, '2x'/'4x' render larger then downsample (smoother edges, more
   *  GPU). Both antialias and renderScale are set at
   *  canvas-attach time, so a change remounts the view rather than applying live. */
  renderScale: RenderScale
}

/** Map a RenderScale to Niivue's forceDevicePixelRatio (0 = window.devicePixelRatio). */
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

const SLICE_TYPE_BY_PLANE: Record<SlicePlane, SLICE_TYPE> = {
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
 *  or volume. Below one device pixel a line falls between pixel centres and
 *  vanishes from some panes; 1.5 shows every line at both 1x and 2x. */
const CROSSHAIR_CSS_PX = 1.5

/** Niivue draws the crosshair as geometry sized in millimetres and rebuilds it
 *  only when the crosshair moves. Forget the cached position so the next draw
 *  rebuilds it at the current width. */
function rebuildCrosshair(nv: Niivue): void {
  if (nv.crosshairs3D) nv.crosshairs3D.mm = Float32Array.of(NaN, NaN, NaN, NaN)
}

/** Keep the crosshair at CROSSHAIR_CSS_PX on screen. Niivue only sizes it in
 *  voxels, millimetres or a percent of the volume, so a fixed width turns
 *  thinner than a pixel on a small pane (it vanished depending on the window
 *  size). After every draw — Niivue calls drawScene for its own redraws too —
 *  the width is re-derived from the panes' scale and, when it changed, the
 *  scene is drawn once more. A width of 0 (crosshair off) is left alone. */
function keepCrosshairOnScreen(nv: Niivue): void {
  const draw = nv.drawScene.bind(nv)
  nv.drawScene = () => {
    const out = draw()
    if (nv.opts.crosshairWidth <= 0) return out
    let pxPerMm = Infinity
    for (const tile of nv.screenSlices) {
      if (tile.axCorSag === SLICE_TYPE.RENDER || tile.fovMM.length < 2 || tile.fovMM[0] <= 0) {
        continue
      }
      pxPerMm = Math.min(pxPerMm, tile.leftTopWidthHeight[2] / tile.fovMM[0])
    }
    if (!Number.isFinite(pxPerMm) || pxPerMm <= 0) return out
    const mm = (CROSSHAIR_CSS_PX * (nv.uiData.dpr || 1)) / pxPerMm
    if (Math.abs(mm - nv.opts.crosshairWidth) <= 0.02 * mm) return out
    nv.opts.crosshairWidth = mm
    rebuildCrosshair(nv)
    return draw()
  }
}

/** Apply the full settings set to a live Niivue instance (idempotent).
 *  Niivue filters every layer the same way, and a label map sampled linearly
 *  blends ids into colours no label has — so a label overlay pins nearest. */
function applyViewerSettings(nv: Niivue, s: ViewerSettings, labelOverlay: boolean): void {
  nv.setInterpolation(s.interpolation === 'nearest' || labelOverlay)
  // Not setRadiologicalConvention(): it uploads every volume to the GPU again
  // for a flag Niivue only reads when drawing, and the draw below is enough.
  nv.opts.isRadiologicalConvention = s.radiological
  nv.setSliceType(SLICE_TYPE_BY_PLANE[s.slicePlane])
  // In millimetres, re-derived after each draw (keepCrosshairOnScreen): any
  // width above 0 turns it on, and the draw below corrects it.
  nv.opts.crosshairWidthUnit = 'mm'
  if (!s.crosshair) nv.setCrosshairWidth(0)
  else if (nv.opts.crosshairWidth <= 0) nv.setCrosshairWidth(1)
  rebuildCrosshair(nv)
  nv.opts.multiplanarShowRender = s.showRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER
  nv.drawScene()
}

// Niivue's INITIAL_SCENE_DATA, which it does not expose. Kept here so the reset
// lands exactly where a freshly loaded volume starts.
const INITIAL_AZIMUTH = 110
const INITIAL_ELEVATION = 10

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
  nv.scene.pan2Dxyzmm = [0, 0, 0, 1]
}

/** Zoom the slices about the crosshair. The 3D render keeps its own scale
 *  (`volScaleMultiplier`, which a plain wheel over that tile changes).
 *
 * `pan2Dxyzmm[3]` is the 2D zoom factor. The pan is shifted by the change in
 * zoom times the crosshair's millimetre position, so the structure under the
 * crosshair stays put instead of the volume growing out of a corner — the same
 * correction Niivue applies on its own zoom path. Returns the zoom in force
 * afterwards.
 */
function applyZoom(nv: Niivue, factor: number): number {
  const current = nv.scene.pan2Dxyzmm[3]
  let next = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, current * factor))
  // Land on 1x exactly when a step comes within rounding of it, so zooming in
  // and back out clears the readout.
  if (Math.abs(next - 1) < 1e-6) next = 1
  if (next === current) return current
  const change = current - next
  const mm = nv.frac2mm(nv.scene.crosshairPos)
  nv.scene.pan2Dxyzmm[3] = next
  for (let i = 0; i < 3; i++) nv.scene.pan2Dxyzmm[i] += change * mm[i]
  nv.drawScene()
  return next
}

/** The zoom as the status bar shows it. */
function zoomPercent(zoom: number): number {
  return Math.round(zoom * 100)
}

/** Return pan, zoom, rotation, and slice position to their just-loaded state.
 *
 * Deliberately not Niivue's `setDefaults()`: that also replaces the whole opts
 * object, which would undo the settings applied by `applyViewerSettings` and
 * re-enable Niivue's own drag-and-drop handler — the one this viewer switches
 * off so it cannot swallow overlay drops. Assigning the scene fields touches
 * the view and nothing else.
 */
function resetView(nv: Niivue): void {
  clearZoom(nv)
  nv.scene.volScaleMultiplier = 1
  nv.scene.renderAzimuth = INITIAL_AZIMUTH
  nv.scene.renderElevation = INITIAL_ELEVATION
  nv.scene.crosshairPos = [0.5, 0.5, 0.5]
  nv.drawScene()
  nv.createOnLocationChange()
}

// ── Overlay styling ──────────────────────────────────────────────

/** Read what the loaded overlay is, once, from its data. A 4D label map's
 *  counts are for *frame*, the one on screen. */
async function describeOverlay(
  vol: NVImage,
  path: string,
  forcedKind: OverlayKind | null,
  frame: number,
): Promise<OverlayInfo> {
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
  let exactColors = true
  if (kind === 'label') {
    stats = labelStats(img, dims, frame)
    maxLabel = stats.length ? stats[stats.length - 1].id : Math.ceil(vol.global_max ?? 1)
    // A 4D label map (a cine segmentation) is counted one frame at a time, but
    // the colour table must cover every id in every frame.
    if ((vol.nFrame4D ?? 1) > 1) {
      let m = 0
      for (let i = 0; i < img.length; i++) if (img[i] > m) m = img[i]
      maxLabel = Math.max(maxLabel, Math.ceil(m))
    }
    exactColors = routeThroughAtlasShader(vol, maxLabel)
    names = await fetchLabelNames(path)
  }
  return {
    kind,
    maxLabel,
    stats,
    names,
    exactColors,
    dims,
    pixDims,
    min: vol.global_min ?? 0,
    max: vol.global_max ?? 1,
    robustMin: vol.robust_min ?? vol.cal_min ?? 0,
    robustMax: vol.robust_max ?? vol.cal_max ?? 1,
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

/** What in an overlay's state decides how it is drawn, as one key. */
function styleKey(state: OverlayState): string {
  const isolate = state.isolate ? state.isolate.join(',') : '-'
  return [state.opacity, state.hidden, state.colormap, state.threshold, isolate].join('|')
}

/** Style the overlay image (kind, colormap, threshold, isolation, visibility)
 *  after *state*, on the image alone: it may not be on screen yet. Returns
 *  false, touching nothing, when nothing that decides the style changed. */
function setOverlayStyle(ov: OverlayVol, state: OverlayState): boolean {
  const key = styleKey(state)
  if (key === ov.styleKey) return false
  ov.styleKey = key
  const { vol, info } = ov
  if (info.kind === 'label') {
    // Opaque background entry only on the atlas route: the generic fallback
    // shader would paint id 0 with it.
    vol.setColormapLabel(buildLabelColormap(Math.max(info.maxLabel, 1), labelColor, info.exactColors))
    // Isolation zeroes the hidden ids in the uploaded voxels rather than making
    // their colours transparent: Niivue's atlas shader averages a voxel's alpha
    // with its six neighbours', so a transparent id next to a visible one would
    // still be drawn at 1/7 — a faint shadow of the hidden structure. Id 0 is
    // skipped before that step. The original data stays in `raw` for the
    // readout and the legend's jump.
    const key = state.isolate ? state.isolate.join(',') : ''
    if (key !== ov.isolateKey) {
      vol.img = state.isolate ? maskLabels(ov.raw, state.isolate, info.maxLabel) : ov.raw
      ov.isolateKey = key
    }
    // The atlas shader (see routeThroughAtlasShader) takes colour and alpha
    // straight from the table; these only matter on the generic fallback path.
    vol.colormapType = COLORMAP_TYPE_TRANSPARENT_BELOW_MIN
    vol.cal_min = 0.5
    vol.cal_max = Math.max(info.maxLabel, 1) + 0.5
  } else {
    vol.colormapLabel = null
    // The colormap setter re-histograms the whole volume; only touch it on a change.
    if (vol.colormap !== state.colormap) vol.colormap = state.colormap
    vol.colormapType = COLORMAP_TYPE_TRANSPARENT_BELOW_MIN
    vol.cal_min = state.threshold ?? defaultThreshold(info)
    // Top of the colour scale at the robust maximum, not the global one: a few
    // bright voxels would otherwise squeeze everything else into the dark end.
    vol.cal_max = Math.max(info.robustMax, vol.cal_min + 1e-6)
  }
  vol.opacity = state.hidden ? 0 : state.opacity
  return true
}

/** Restyle the overlay on screen after *state*. Re-run on every state change,
 *  but the GPU upload that shows a new style (every volume again, see
 *  showVolumes) happens only when the style changed. */
function styleOverlay(nv: Niivue, ov: OverlayVol, state: OverlayState): void {
  if (setOverlayStyle(ov, state)) nv.updateGLVolume()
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
  /** The loaded voxels, untouched by isolation (`vol.img` may be a masked copy). */
  raw: NonNullable<NVImage['img']>
  /** The isolation `vol.img` currently reflects ('' = none). */
  isolateKey: string
  /** The style `vol` currently has (see styleKey; '' = not styled yet). */
  styleKey: string
}

/** A copy of *raw* with every id not in *keep* set to 0 (background). */
function maskLabels(
  raw: NonNullable<NVImage['img']>,
  keep: readonly number[],
  maxLabel: number,
): NonNullable<NVImage['img']> {
  const table = new Uint8Array(Math.max(0, Math.floor(maxLabel)) + 1)
  for (const id of keep) if (id >= 0 && id < table.length) table[id] = 1
  const out = new (raw.constructor as new (n: number) => typeof raw)(raw.length)
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i]
    out[i] = v > 0 && v < table.length && table[v] === 1 ? v : 0
  }
  return out
}

/** The overlay *state* names, read, described and styled but not yet on
 *  screen, so that it reaches the GPU once (see showVolumes). A 4D overlay
 *  starts on the base's frame, *baseFrame*, or its own last one. */
async function prepareOverlay(
  state: OverlayState,
  baseFrame: number,
  opts: FetchOptions,
): Promise<OverlayVol> {
  const vol = await parseVolume(await fetchVolumeFile(state.path, opts), opts.signal)
  const frames = vol.nFrame4D ?? 1
  if (frames > 1) vol.frame4D = Math.min(baseFrame, frames - 1)
  const info = await describeOverlay(vol, state.path, state.kind, vol.frame4D ?? 0)
  const loaded: OverlayVol = {
    path: state.path,
    vol,
    info,
    raw: vol.img ?? new Uint8Array(),
    isolateKey: '',
    styleKey: '',
  }
  setOverlayStyle(loaded, state)
  return loaded
}

/** A download the loading cover reports on. */
type CoverProgress = { what: 'volume' | 'overlay' } & LoadProgress

/** The text on the loading cover: what is loading and, during a download, how
 *  much of it has arrived, in decimal megabytes as file sizes are given. */
function loadingLabel(progress: CoverProgress | null): string {
  if (!progress) return 'Loading volume…'
  const what = progress.what === 'overlay' ? 'Loading overlay…' : 'Loading volume…'
  if (progress.done === 0) return what
  const mb = (n: number) => (n >= 10e6 ? Math.round(n / 1e6) : (n / 1e6).toFixed(1))
  return progress.total
    ? `${what} ${mb(progress.done)} of ${mb(progress.total)} MB`
    : `${what} ${mb(progress.done)} MB`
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
  const [progress, setProgress] = useState<CoverProgress | null>(null)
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
      const panning = nv.uiData.activeDragMode === DRAG_MODE.pan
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
  // Aborted when the view goes, so its downloads and parses stop waiting.
  const mountAbortRef = useRef<AbortController | null>(null)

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
    const dpr = nv.uiData.dpr ?? 1
    const x = (clientX - rect.left) * dpr
    const y = (clientY - rect.top) * dpr
    const tile = nv.screenSlices.find((t) => {
      const [l, tp, w, h] = t.leftTopWidthHeight
      return x >= l && x < l + w && y >= tp && y < tp + h
    })
    if (!tile || tile.axCorSag > 2) return
    paneRef.current = tile.axCorSag
    const frac = nv.canvasPos2frac([x, y])
    if (frac[0] < 0) return
    // World mm (isForceSliceMM): without it Niivue returns its orthogonalised
    // slice space, which differs from world on an oblique scan.
    const mm = nv.frac2mm(frac, 0, true)
    const vox = nv.frac2vox(frac)
    const values = nv.volumes.map((v) => {
      const vx = v.mm2vox([mm[0], mm[1], mm[2]])
      return v.getValue(vx[0], vx[1], vx[2], v.frame4D)
    })
    // The overlay's uploaded voxels may be masked by isolation; report the file's.
    const ov = overlayVolRef.current
    if (ov && values.length > 1 && ov.vol.img !== ov.raw) {
      const [nx, ny, nz] = ov.info.dims
      const [i, j, k] = ov.vol.mm2vox([mm[0], mm[1], mm[2]])
      values[1] =
        i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz
          ? ov.raw[i + j * nx + k * nx * ny + ov.vol.frame4D * nx * ny * nz]
          : NaN
    }
    hoverNext.current = {
      vox: [vox[0], vox[1], vox[2]],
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
   *  overlay so a cine segmentation stays on its image. Both volumes are
   *  switched before the one GL update. */
  const applyFrame = useCallback((f: number) => {
    const nv = nvRef.current
    if (!nv || nv.volumes.length === 0) return
    const base = nv.volumes[0]
    const n = base.nFrame4D ?? 1
    const next = n > 1 ? ((f % n) + n) % n : 0
    const ov = overlayVolRef.current
    const ovFrames = ov?.vol.nFrame4D ?? 1
    const ovNext = Math.min(next, ovFrames - 1)
    const changed = base.frame4D !== next || (ov != null && ov.vol.frame4D !== ovNext)
    base.frame4D = next
    if (ov) ov.vol.frame4D = ovNext
    if (changed) nv.updateGLVolume()
    if (ov && ovFrames > 1 && ov.info.kind === 'label' && changed) {
      // The legend counts the frame on screen.
      ov.info = { ...ov.info, stats: labelStats(ov.raw, ov.info.dims, ovNext) }
      setOverlayVol({ ...ov })
    }
    frameRef.current = next
    lastFrameByPath.set(path, next)
    setFrame(next)
    const p = pointerRef.current
    if (p) sampleAt(p.x, p.y)
  }, [path, sampleAt])

  /** Say the overlay *state* named could not be shown, and fall back to none;
   *  unless a newer choice superseded it, whose own pass reports its outcome. */
  const reportOverlayFailure = useCallback(
    (state: OverlayState, e: unknown) => {
      if (overlayRef.current.path !== state.path) return
      const name = state.path.split('/').pop() ?? state.path
      setOverlayError(`Could not load overlay ${name}: ${failureReason(e)}`)
      onOverlayChangeRef.current({ ...EMPTY_OVERLAY, base: path })
    },
    [path],
  )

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
        styleOverlay(nv, current, state)
        return
      }
      // Drop every overlay, whatever got stacked (index 0 is the base image).
      while (nv.volumes.length > 1) {
        nv.removeVolume(nv.volumes[nv.volumes.length - 1])
      }
      overlayVolRef.current = null
      setOverlayVol(null)
      if (state.path) {
        // A new attempt replaces the message of the last one. Not cleared when
        // there is no path: that is also the pass a failure itself triggers.
        setOverlayError(null)
        // Read and styled before it is added, so it reaches the GPU once.
        const loaded = await prepareOverlay(state, nv.volumes[0].frame4D ?? 0, {
          signal: mountAbortRef.current?.signal,
          owner: path,
        })
        // The instance may have been torn down, or the request superseded,
        // while the data was being read; a later chained call handles the rest.
        if (nvRef.current !== nv || overlayRef.current.path !== state.path) return
        // The state may have moved on meanwhile (an opacity drag).
        setOverlayStyle(loaded, overlayRef.current)
        try {
          nv.addVolume(loaded.vol)
        } catch {
          throw new Error('not a readable volume')
        }
        if (nv.volumes.length !== 2) throw new Error('not a readable volume')
        overlayVolRef.current = loaded
        setOverlayVol(loaded)
        // A 4D overlay joins the base on its current frame: free when it
        // started there, one upload if the base moved on while it loaded.
        if ((loaded.vol.nFrame4D ?? 1) > 1) applyFrame(frameRef.current)
      }
      // The overlay set changed: a label map pins nearest sampling.
      nv.setInterpolation(
        settingsRef.current.interpolation === 'nearest' ||
          overlayVolRef.current?.info.kind === 'label',
      )
    } catch (e) {
      // A torn-down instance must not clear the overlay a newer mount is restoring.
      if (nvRef.current !== nv) return
      // Leave the base image alone on screen: drop whatever the failed attempt
      // added before it broke, so no layer is drawn that no control addresses.
      try {
        while (nv.volumes.length > 1) nv.removeVolume(nv.volumes[nv.volumes.length - 1])
      } catch {
        // best-effort; the base volume is index 0 and was not touched
      }
      overlayVolRef.current = null
      setOverlayVol(null)
      nv.setInterpolation(settingsRef.current.interpolation === 'nearest')
      reportOverlayFailure(state, e)
    }
  }, [path, applyFrame, reportOverlayFailure])

  // Base volume: one Niivue instance per mounted view (remounted via key on
  // path change, and on resize-settle), so overlay state always starts clean.
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const s0 = settingsRef.current
    const nv = new Niivue({
      // Seed the creation-time opts from the current viewer settings (the rest
      // are applied after load / live). Nearest interpolation keeps a
      // segmentation overlay's integer labels crisp instead of blending IDs at
      // boundaries; native DPR renders crisp slices; the 3D render is part of
      // the multiplanar layout. All are user-toggleable in the viewer settings.
      isNearestInterpolation: s0.interpolation === 'nearest',
      forceDevicePixelRatio: RENDER_SCALE_DPR[s0.renderScale],
      multiplanarShowRender: s0.showRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER,
      backColor: [0, 0, 0, 1],
      // Suppress Niivue's own canvas "loading ..." text — our spinner overlay
      // is the single loading affordance.
      loadingText: '',
      // Niivue's own canvas drop handler stopPropagation()s every drop (to load
      // OS files as a new base image). We handle overlay drops ourselves in the
      // capture phase, so disable Niivue's to avoid it hijacking the base image.
      dragAndDropEnabled: false,
    })
    nvRef.current = nv
    keepCrosshairOnScreen(nv)
    // Crosshair readout. Niivue fires this on every pointer move over the
    // canvas; coalesce to one React update per frame.
    let pending: Readout | null = null
    let raf = 0
    nv.onLocationChange = (location: unknown) => {
      const loc = location as NiiVueLocation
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
    }
    // Right-drag (Niivue's contrast mode) changes the base window; mirror it.
    nv.onIntensityChange = (vol: NVImage) => {
      if (vol === nv.volumes[0]) {
        const next = { min: vol.cal_min ?? 0, max: vol.cal_max ?? 1 }
        lastWindowByPath.set(path, next)
        setWin(next)
      }
    }
    let cancelled = false
    // The base file's validator, for the zoom/pan memory (see lastViewByPath).
    let baseEtag = ''
    const abort = new AbortController()
    mountAbortRef.current = abort
    const { signal } = abort
    // The download starts before the canvas is set up, so the two overlap.
    // It joins a running download of the file (counting as its waiter at
    // once) before downloads nobody waits for any more are stopped, so the
    // overlay of the file closed is not stopped when it is the one opened.
    const baseFile = fetchVolumeFile(path, {
      signal,
      owner: path,
      onProgress: (p) => setProgress({ what: 'volume', ...p }),
    })
    // Awaited below; a failure before then must not count as unhandled.
    baseFile.catch(() => {})
    abandonDownloads(path)
    const load = async () => {
      setLoading(true)
      setLoadError(null)
      try {
        // MSAA (anti-aliasing) follows the antialias setting. AA smooths edges
        // (3D render, crosshair, slice boundaries) but multiplies the
        // framebuffer's GPU memory — the trigger for WebGL context loss on
        // memory-constrained GPUs — so it's toggleable. Independent of the
        // render scale (supersampling), which is set via forceDevicePixelRatio.
        await nv.attachToCanvas(canvas, s0.antialias)
        // Niivue makes the canvas focusable and binds its own hotkeys to it
        // (V cycles the layout, M the drag mode, H/J/K/L move the crosshair),
        // which would silently diverge from the settings shown. Keep focus on
        // the dropzone, whose handler owns the keys; wheel scrolling does not
        // need focus.
        canvas.removeAttribute('tabindex')
        // Zoomed in, the reader has to be able to pan. Niivue already pans on
        // a middle-button drag whatever the drag mode, which a trackpad or a
        // two-button mouse cannot do, so panning is also put on shift/ctrl +
        // left. The middle and right buttons are spelled out as what they
        // already did: right-drag windowing is what the status bar's Window
        // hint promises. Shift as well as ctrl because macOS turns a
        // ctrl-click into a right-click.
        nv.setMouseEventConfig({
          leftButton: {
            primary: DRAG_MODE.crosshair,
            withShift: DRAG_MODE.pan,
            withCtrl: DRAG_MODE.pan,
          },
          rightButton: DRAG_MODE.contrast,
          centerButton: DRAG_MODE.pan,
        })
        const file = await baseFile
        if (cancelled) return
        baseEtag = file.etag
        setProgress(null)
        // Parsing the volume and its WebGL upload + first 3D render run
        // synchronously on the main thread — a big volume briefly freezes the
        // tab. Yield a frame here so the loading cover paints before that
        // blocking work starts, instead of the viewer just appearing hung.
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))
        if (cancelled) return
        const base = await parseVolume(file, signal)
        const hdr = base.hdr
        const gmin = base.global_min ?? 0
        const gmax = base.global_max ?? 1
        const info = {
          dims: [hdr?.dims[1] ?? 0, hdr?.dims[2] ?? 0, hdr?.dims[3] ?? 0] as [number, number, number],
          pixDims: [hdr?.pixDims[1] ?? 1, hdr?.pixDims[2] ?? 1, hdr?.pixDims[3] ?? 1] as [number, number, number],
          min: gmin,
          max: gmax,
          robustMin: base.robust_min ?? base.cal_min ?? gmin,
          robustMax: base.robust_max ?? base.cal_max ?? gmax,
          frames: base.nFrame4D ?? 1,
          isCT: looksLikeCT(gmin, gmax),
        }
        // What changes how the base is drawn is set before its one GPU upload
        // (see showVolumes): a window chosen before the rebuild (or the last
        // time this file was open), which takes precedence over the header's,
        // and the frame a 4D file was last shown at.
        const kept = lastWindowByPath.get(path)
        if (kept) {
          base.cal_min = kept.min
          base.cal_max = kept.max
        }
        if (info.frames > 1) base.frame4D = ((frameRef.current % info.frames) + info.frames) % info.frames
        // Restore a persisted overlay so it survives the resize-rebuild remount
        // (which rebuilds this view fresh — see the parent Viewer), in the same
        // upload as the base. Read now, so one chosen during the download counts.
        const want = overlayRef.current
        let restored: OverlayVol | null = null
        if (want.path) {
          try {
            restored = await prepareOverlay(want, base.frame4D ?? 0, {
              signal,
              owner: path,
              onProgress: (p) => setProgress({ what: 'overlay', ...p }),
            })
          } catch (e) {
            if (cancelled) return
            reportOverlayFailure(want, e)
          }
          if (cancelled) return
          setProgress(null)
          // Superseded meanwhile: the chained applyOverlay shows the new one.
          if (overlayRef.current.path !== want.path) restored = null
        }
        if (restored) setOverlayStyle(restored, overlayRef.current)
        try {
          showVolumes(nv, base, restored?.vol)
        } catch (e) {
          if (!restored) throw e
          // Throws again when the base is what failed; otherwise the base
          // stays on screen and the overlay is reported.
          showVolumes(nv, base)
          reportOverlayFailure(want, e)
          restored = null
        }
        overlayVolRef.current = restored
        setOverlayVol(restored)
        applyViewerSettings(nv, settingsRef.current, restored?.info.kind === 'label')
        setBaseInfo(info)
        setWin({ min: base.cal_min ?? gmin, max: base.cal_max ?? gmax })
        // Likewise the zoom and pan from before a rebuild, unless the file
        // has been rewritten since: they described the old image.
        const keptView = lastViewByPath.get(path)
        if (keptView && keptView.etag === baseEtag) {
          const [px, py, pz, pzoom] = keptView.pan
          nv.scene.pan2Dxyzmm = [px, py, pz, pzoom]
          nv.scene.crosshairPos = [...keptView.crosshair]
          setZoom(pzoom)
          nv.drawScene()
        } else {
          lastViewByPath.delete(path)
        }
        nv.createOnLocationChange()
        // The frame went up with the base; this brings the controls to it.
        if (frameRef.current > 0) applyFrame(frameRef.current)
      } catch (e) {
        if (!cancelled) {
          setLoadError(`Could not load ${path.split('/').pop() ?? path}: ${failureReason(e)}`)
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
          setProgress(null)
        }
      }
    }
    // Seed the overlay-op chain with the base load (which now also restores a
    // persisted overlay) so an overlay dropped before the base finished loading
    // can't race it.
    overlayOpRef.current = load()
    return () => {
      cancelled = true
      abort.abort()
      // Remember the zoom, pan and crosshair for the remount a resize or a
      // reopen brings. Read before cleanup() below, while the scene is intact.
      if (nv.volumes.length > 0) {
        const [px, py, pz, pzoom] = nv.scene.pan2Dxyzmm
        const [cx, cy, cz] = nv.scene.crosshairPos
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
      // The hover frame (hoverRaf) is left to fire: a setState after unmount
      // is a no-op in React 19, and touching that ref here would make the
      // pointer handler's writes trip react-hooks/immutability.
      // Each opened file (and each resize-settle) remounts this view and builds
      // a fresh Niivue + WebGL context. cleanup() removes Niivue's observers and
      // listeners, then we force-release the GL context: browsers cap live
      // contexts (~16) and drop the oldest once exceeded, which janks the whole
      // tab — so a long session must not leak them.
      try {
        nv.cleanup()
        nv.gl?.getExtension('WEBGL_lose_context')?.loseContext()
      } catch {
        // best-effort teardown
      }
    }
  }, [url, path, applyFrame, reportOverlayFailure])

  // Apply live setting changes to the open volume. `antialias` and
  // `renderScale` are excluded here — both are creation-time, so changing them
  // remounts this view via its key (see Viewer). The guard skips the initial
  // mount before the volume has loaded; the load effect applies settings then.
  useEffect(() => {
    const nv = nvRef.current
    if (nv && nv.volumes.length > 0) applyViewerSettings(nv, settings, overlayVolRef.current?.info.kind === 'label')
  }, [settings])

  // Restore the default view when the panel's reset button fires. Token 0 is the
  // initial mount, where the view is already at its defaults and there is nothing
  // to undo.
  useEffect(() => {
    if (resetToken === 0) return
    const nv = nvRef.current
    if (nv && nv.volumes.length > 0) {
      resetView(nv)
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
    const canvas = canvasRef.current
    if (!nv || !canvas || nv.volumes.length === 0) return
    const stem = (path.split('/').pop() ?? 'volume').replace(VOLUME_EXT_I, '')
    nv.drawScene()
    saveCanvasPng(canvas, `${stem}.png`)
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
    // moveCrosshairInVox redraws and fires onLocationChange itself.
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
    const base = nv.volumes[0]
    base.cal_min = Math.min(min, max)
    base.cal_max = Math.max(min, max)
    nv.updateGLVolume()
    lastWindowByPath.set(path, { min: base.cal_min, max: base.cal_max })
    setWin({ min: base.cal_min, max: base.cal_max })
  }

  /** Move the crosshair into a label: its centroid, or — for a curved or
   *  hollow structure whose centroid lies outside it — the nearest voxel that
   *  carries the id (native voxel → world mm → frac). */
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
    const frac = nv.mm2frac(mm, 0, true)
    nv.scene.crosshairPos = [frac[0], frac[1], frac[2]]
    nv.drawScene()
    nv.createOnLocationChange()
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
          <span>{loadingLabel(progress)}</span>
        </div>
      )}
    </div>
  )
}


/** Download the WebGL canvas as an opaque PNG. The GL framebuffer keeps partial
 *  alpha where the crosshair and anti-aliased edges were blended; on screen the
 *  browser composites that over the dark page, but an exported file would show
 *  it washed out over white in any image viewer — so flatten onto the viewer's
 *  black first. Must run right after a draw: the buffer is not preserved. */
function saveCanvasPng(canvas: HTMLCanvasElement, filename: string): void {
  const flat = document.createElement('canvas')
  flat.width = canvas.width
  flat.height = canvas.height
  const ctx = flat.getContext('2d')
  if (!ctx) return
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, flat.width, flat.height)
  ctx.drawImage(canvas, 0, 0)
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
      {!info.exactColors && (
        <div className="label-legend-foot">Colours are approximate for this file type.</div>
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
