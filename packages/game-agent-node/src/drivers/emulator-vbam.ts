import type { Buffer } from 'node:buffer'
import type { ChildProcessWithoutNullStreams } from 'node:child_process'

import type {
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicVisibleTextLine,
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
  GoalMode,
  RunPolicy,
  RuntimePerceptionTuning,
  SuccessCriteriaConfig,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, isAbsolute, relative, resolve } from 'node:path'

import {
  checkActionConsequenceViolation,
  computeDifferenceHashFromGrayscale,
  DEFAULT_RUNTIME_TUNING,
  findForbiddenPatternMatch,
} from '@proj-airi/game-agent-core'

import {
  computeMeanLuminance,
  computeRgbDiffRatio,
  loadWorkspaceSharp,
} from './image-utils'

export const DEFAULT_LOCAL_OCR_URL = 'http://127.0.0.1:18082'

const HANDHELD_FPS = 16777216 / 280896
const MAX_HELD_FRAMES_PER_STEP = 15
const MAX_GAP_FRAMES_PER_STEP = 60

const GAMEPAD_KEY_BITS: Record<string, number> = {
  a: 1,
  z: 1,
  b: 2,
  x: 2,
  select: 4,
  backspace: 4,
  start: 8,
  enter: 8,
  return: 8,
  right: 16,
  arrowright: 16,
  left: 32,
  arrowleft: 32,
  up: 64,
  arrowup: 64,
  down: 128,
  arrowdown: 128,
  r: 256,
  l: 512,
}

const CANONICAL_KEY_NAME: Record<string, string> = {
  a: 'a',
  z: 'a',
  b: 'b',
  x: 'b',
  select: 'select',
  backspace: 'select',
  start: 'start',
  enter: 'start',
  return: 'start',
  right: 'right',
  arrowright: 'right',
  left: 'left',
  arrowleft: 'left',
  up: 'up',
  arrowup: 'up',
  down: 'down',
  arrowdown: 'down',
  r: 'r',
  l: 'l',
}

const DIRECTIONAL_KEYS = new Set(['up', 'down', 'left', 'right'])
export const DECLARED_GAMEPAD_KEYS = ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select']

export interface PixelScenarioSpec {
  scenarioId: string
  title: string
  category?: string
  statePath: string
  goal: string
  intent?: string
  goalMode?: GoalMode
  maxSteps?: number
  forbiddenTextPatterns?: string[]
  successCriteria?: SuccessCriteriaConfig
}

export interface PixelGameSuiteConfig {
  suiteId: string
  domainId?: string
  displayName: string
  driver: string
  wslDistro?: string
  vbamBinary: string
  romPath: string
  upscaleFactor?: number
  goalMode?: GoalMode
  knowledgePackPath?: string
  defaultRunPolicy?: Partial<RunPolicy>
  safetyPolicy?: {
    forbiddenTextPatterns?: string[]
  }
  scenarios: PixelScenarioSpec[]
}

export function winToWslPath(rawPath: string): string {
  const trimmed = rawPath.trim()
  if (trimmed.startsWith('/'))
    return trimmed
  const abs = resolve(trimmed)
  const match = /^([a-z]):[\\/](.*)$/i.exec(abs)
  if (match) {
    const drive = match[1]!.toLowerCase()
    const rest = match[2]!.replaceAll('\\', '/')
    return `/mnt/${drive}/${rest}`
  }
  return abs.replaceAll('\\', '/')
}

function shellQuote(arg: string): string {
  return `'${arg.replaceAll('\'', '\'"\'"\'')}'`
}

function normalizeHardwareKey(rawKey: string): string | undefined {
  const norm = rawKey.trim().toLowerCase()
  return CANONICAL_KEY_NAME[norm]
}

function keyToMask(canonicalKey: string): number {
  return GAMEPAD_KEY_BITS[canonicalKey] ?? 0
}

async function runWslCommand(wslDistro: string, command: string): Promise<void> {
  await new Promise<void>((resolvePromise, rejectPromise) => {
    const child = spawn('wsl.exe', ['-d', wslDistro, '--', 'bash', '-lc', command], {
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stderr = ''
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk)
    })
    child.on('error', rejectPromise)
    child.on('exit', (code) => {
      if (code === 0)
        resolvePromise()
      else
        rejectPromise(new Error(`WSL command failed (${code}): ${stderr.trim()}`))
    })
  })
}

export class VbamHeadlessProtocolClient {
  private proc: ChildProcessWithoutNullStreams | undefined
  private lineBuffer = ''
  private stderrTail: string[] = []
  private pending = new Map<number, {
    resolve: (payload: Record<string, unknown>) => void
    reject: (err: Error) => void
  }>()

  private serial = 0
  private currentFrameCount = 0
  private closed = false

  constructor(
    private readonly options: {
      wslDistro: string
      vbamBinary: string
      romPath: string
      statePath: string
      workDir: string
      commandTimeoutMs?: number
    },
  ) {}

  get frameCount(): number {
    return this.currentFrameCount
  }

  async start(): Promise<void> {
    if (this.proc)
      return

    await mkdir(this.options.workDir, { recursive: true })
    const frameDir = resolve(this.options.workDir, 'native-frames')
    await mkdir(frameDir, { recursive: true })

    const localStateWin = resolve(this.options.workDir, 'initial.sgm')
    const wslSrcState = winToWslPath(this.options.statePath)
    const wslDstState = winToWslPath(localStateWin)
    await runWslCommand(this.options.wslDistro, `cp -f ${shellQuote(wslSrcState)} ${shellQuote(wslDstState)}`)

    const args = [
      '-d',
      this.options.wslDistro,
      '--',
      this.options.vbamBinary,
      winToWslPath(this.options.romPath),
      wslDstState,
      winToWslPath(frameDir),
    ]
    const proc = spawn('wsl.exe', args, { stdio: ['pipe', 'pipe', 'pipe'] })
    this.proc = proc

    const handshakePromise = this.awaitReply(0)

    proc.stdout.setEncoding('utf8')
    proc.stdout.on('data', (chunk: string) => {
      this.lineBuffer += chunk
      while (true) {
        const nl = this.lineBuffer.indexOf('\n')
        if (nl === -1)
          break
        const line = this.lineBuffer.slice(0, nl).replace(/\r$/, '')
        this.lineBuffer = this.lineBuffer.slice(nl + 1)
        this.handleStdoutLine(line)
      }
    })

    proc.stderr.setEncoding('utf8')
    proc.stderr.on('data', (chunk: string) => {
      for (const line of chunk.split(/\r?\n/)) {
        if (!line.trim())
          continue
        this.stderrTail.push(line)
        if (this.stderrTail.length > 30)
          this.stderrTail.shift()
      }
    })

    proc.on('exit', (code) => {
      const err = new Error(`Headless emulator exited (${code ?? 'null'}): ${this.stderrTail.slice(-6).join(' | ')}`)
      for (const entry of this.pending.values())
        entry.reject(err)
      this.pending.clear()
    })

    proc.on('error', (err) => {
      for (const entry of this.pending.values())
        entry.reject(err)
      this.pending.clear()
    })

    const ready = await handshakePromise
    if (ready.protocol !== 1)
      throw new Error(`Unsupported emulator handshake: ${JSON.stringify(ready)}`)
    this.currentFrameCount = Number(ready.frames ?? 0)
  }

  private handleStdoutLine(line: string): void {
    if (!line.startsWith('HEADLESS ')) {
      if (line.trim()) {
        this.stderrTail.push(line)
        if (this.stderrTail.length > 30)
          this.stderrTail.shift()
      }
      return
    }
    let payload: Record<string, unknown>
    try {
      payload = JSON.parse(line.slice(9)) as Record<string, unknown>
    }
    catch {
      return
    }
    const id = Number(payload.id)
    const waiter = this.pending.get(id)
    if (!waiter)
      return
    this.pending.delete(id)
    if (payload.ok !== true)
      waiter.reject(new Error(`Headless emulator command id=${id} failed: ${JSON.stringify(payload)}`))
    else
      waiter.resolve(payload)
  }

  private awaitReply(expectedId: number): Promise<Record<string, unknown>> {
    const timeoutMs = this.options.commandTimeoutMs ?? 20000
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(expectedId)
        rejectPromise(new Error(`Emulator timeout waiting for id=${expectedId}; stderr=${this.stderrTail.slice(-6).join(' | ')}`))
      }, timeoutMs)

      this.pending.set(expectedId, {
        resolve: (payload) => {
          clearTimeout(timer)
          resolvePromise(payload)
        },
        reject: (err) => {
          clearTimeout(timer)
          rejectPromise(err)
        },
      })
    })
  }

  private async sendCommand(verb: string, args: string): Promise<Record<string, unknown>> {
    if (this.closed || !this.proc || !this.proc.stdin.writable)
      throw new Error('Headless emulator process is not running')
    this.serial += 1
    const id = this.serial
    const wait = this.awaitReply(id)
    this.proc.stdin.write(`${verb} ${id} ${args}\n`)
    return await wait
  }

  async capture(filename: string): Promise<string> {
    const cleanName = basename(filename)
    const reply = await this.sendCommand('CAPTURE', cleanName)
    const afterFrames = Number(reply.frames ?? 0)
    if (afterFrames !== this.currentFrameCount)
      throw new Error(`CAPTURE unexpectedly advanced frames: ${this.currentFrameCount} -> ${afterFrames}`)

    const outPath = resolve(this.options.workDir, 'native-frames', cleanName)
    const deadline = Date.now() + 2500
    while (!existsSync(outPath) && Date.now() < deadline)
      await new Promise(r => setTimeout(r, 15))
    if (!existsSync(outPath))
      throw new Error(`Captured PNG missing on disk: ${outPath}`)
    return outPath
  }

  async saveState(filename: string): Promise<string> {
    const cleanName = basename(filename)
    await this.sendCommand('SAVE', cleanName)
    const outPath = resolve(this.options.workDir, 'native-frames', cleanName)
    const deadline = Date.now() + 2500
    while (!existsSync(outPath) && Date.now() < deadline)
      await new Promise(r => setTimeout(r, 15))
    if (!existsSync(outPath))
      throw new Error(`Saved .sgm missing on disk: ${outPath}`)
    return outPath
  }

  async loadState(savedStateWinPath: string): Promise<void> {
    if (!existsSync(savedStateWinPath))
      throw new Error(`Checkpoint .sgm does not exist: ${savedStateWinPath}`)
    await this.close()
    this.closed = false
    this.serial = 0
    this.lineBuffer = ''
    this.stderrTail = []
    this.options.statePath = savedStateWinPath
    await this.start()
  }

  private async sendStepChunk(mask: number, held: number, gap: number): Promise<number> {
    const before = this.currentFrameCount
    const reply = await this.sendCommand('STEP', `${Math.trunc(mask)} ${Math.trunc(held)} ${Math.trunc(gap)}`)
    const got = Number(reply.frames)
    const expected = before + Math.trunc(held) + Math.trunc(gap)
    if (got !== expected)
      throw new Error(`Frame count mismatch: expected ${expected}, got ${got}`)
    this.currentFrameCount = got
    return got
  }

  async step(mask: number, held: number, gap: number): Promise<number> {
    let remHeld = Math.max(0, Math.trunc(held))
    let remGap = Math.max(0, Math.trunc(gap))
    if (remHeld === 0 && remGap === 0)
      return this.currentFrameCount

    if (remHeld <= MAX_HELD_FRAMES_PER_STEP && remGap <= MAX_GAP_FRAMES_PER_STEP)
      return await this.sendStepChunk(mask, remHeld, remGap)

    while (remHeld > 0) {
      const chunk = Math.min(MAX_HELD_FRAMES_PER_STEP, remHeld)
      remHeld -= chunk
      const tailGap = remHeld === 0 && remGap <= MAX_GAP_FRAMES_PER_STEP ? remGap : 0
      remGap -= tailGap
      await this.sendStepChunk(mask, chunk, tailGap)
    }
    while (remGap > 0) {
      const chunk = Math.min(MAX_GAP_FRAMES_PER_STEP, remGap)
      remGap -= chunk
      await this.sendStepChunk(0, 0, chunk)
    }
    return this.currentFrameCount
  }

  async close(): Promise<void> {
    if (this.closed)
      return
    this.closed = true
    const proc = this.proc
    this.proc = undefined
    if (!proc)
      return

    try {
      proc.stdin.end()
    }
    catch {
      // Ignore closed pipe
    }
    if (proc.exitCode === null) {
      await new Promise<void>((resolvePromise) => {
        const timer = setTimeout(() => {
          try {
            proc.kill('SIGTERM')
          }
          catch {
            // Ignore
          }
          setTimeout(() => {
            if (proc.exitCode === null) {
              try {
                proc.kill('SIGKILL')
              }
              catch {
                // Ignore
              }
            }
            resolvePromise()
          }, 500)
        }, 800)
        proc.once('exit', () => {
          clearTimeout(timer)
          resolvePromise()
        })
      })
    }
  }
}

export async function buildPixelObservationFromNativePng(params: {
  nativePngBuf: Buffer
  frameNumber: number
  captureSeq: number
  screenshotDir: string
  upscaleFactor: number
  filePrefix?: string
  prevRgb?: Uint8Array
  startRgb?: Uint8Array
  prevSurfaceHash?: string
  perceptionTuning?: Partial<RuntimePerceptionTuning>
}): Promise<{ observation: AtomicSurfaceObservation, rgbRaw: Uint8Array }> {
  const {
    nativePngBuf,
    frameNumber,
    captureSeq,
    screenshotDir,
    upscaleFactor,
    filePrefix = 'frame',
    prevRgb,
    startRgb,
    prevSurfaceHash,
    perceptionTuning,
  } = params
  const sharp = loadWorkspaceSharp()
  const darkLuminanceThreshold = perceptionTuning?.darkFrameLuminance ?? DEFAULT_RUNTIME_TUNING.perception.darkFrameLuminance
  const staticDiffThreshold = perceptionTuning?.pixelStaticDiff ?? DEFAULT_RUNTIME_TUNING.perception.pixelStaticDiff
  await mkdir(screenshotDir, { recursive: true })

  const { data: rgbRaw, info } = await sharp(nativePngBuf)
    .removeAlpha()
    .toColourspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true })

  const nativeWidth = info.width
  const nativeHeight = info.height
  const meanLuminance = computeMeanLuminance(rgbRaw)
  const isDarkFrame = meanLuminance < darkLuminanceThreshold

  const { data: gray9x8 } = await sharp(nativePngBuf)
    .resize(9, 8, { fit: 'fill', kernel: 'nearest' })
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true })
  const perceptualHash = computeDifferenceHashFromGrayscale(gray9x8, 9, 8)
  const surfaceHash = `px-${createHash('sha256').update(rgbRaw).digest('hex').slice(0, 12)}`

  const pixelDiffRatio = computeRgbDiffRatio(prevRgb, rgbRaw)
  const effectiveStartRgb = startRgb ?? rgbRaw
  const diffFromStart = computeRgbDiffRatio(effectiveStartRgb, rgbRaw)
  const changed = prevRgb ? (pixelDiffRatio ?? 0) >= staticDiffThreshold : true

  const upscaleW = nativeWidth * upscaleFactor
  const upscaleH = nativeHeight * upscaleFactor
  const upscaledBuf = await sharp(nativePngBuf)
    .resize(upscaleW, upscaleH, { kernel: 'nearest' })
    .png()
    .toBuffer()
  const obsShotPath = resolve(screenshotDir, `${filePrefix}-${String(captureSeq).padStart(4, '0')}.png`)
  await writeFile(obsShotPath, upscaledBuf)

  const observation: AtomicSurfaceObservation = {
    observationId: `px-obs-${captureSeq}-f${frameNumber}`,
    surfaceHash,
    surfaceMode: 'pixel',
    title: 'Headless Framebuffer',
    viewport: { width: upscaleW, height: upscaleH },
    hasCanvas: false,
    hasActiveDialog: false,
    availableKeys: [...DECLARED_GAMEPAD_KEYS],
    frameMetrics: {
      frameNumber,
      meanLuminance: Number(meanLuminance.toFixed(2)),
      isDarkFrame,
      perceptualHash,
      diffFromStart: diffFromStart !== undefined ? Number(diffFromStart.toFixed(4)) : 0,
    },
    visibleTextBlocks: [],
    elements: [],
    diffFromPrevious: prevSurfaceHash !== undefined
      ? {
          changed,
          addedElements: [],
          removedElements: [],
          changedElements: [],
          addedTextSnippets: [],
          removedTextSnippets: [],
          screenshotChanged: surfaceHash !== prevSurfaceHash,
          pixelDiffRatio: pixelDiffRatio !== undefined ? Number(pixelDiffRatio.toFixed(4)) : undefined,
        }
      : undefined,
    screenshotPath: obsShotPath,
    screenshotBase64: upscaledBuf.toString('base64'),
    capturedAt: new Date().toISOString(),
    evidenceRefs: [`frame:${frameNumber}`, `shot:${obsShotPath}`],
  }

  return {
    observation,
    rgbRaw: new Uint8Array(rgbRaw),
  }
}

export async function createHeadlessPixelGamepadDriver(params: {
  client: VbamHeadlessProtocolClient
  screenshotDir: string
  upscaleFactor?: number
  ocrUrl?: string
  interactiveFastSettle?: boolean
  perceptionTuning?: Partial<RuntimePerceptionTuning>
  declaredKeys?: string[]
  consequencePolicy?: ConsequenceCommitPolicy
  consequenceLexicon?: ConsequenceLexicon
}): Promise<AtomicSurfaceDriver> {
  const {
    client,
    screenshotDir,
    ocrUrl,
    interactiveFastSettle = false,
    perceptionTuning,
    consequencePolicy,
    consequenceLexicon,
  } = params
  const effectiveDeclaredKeys = (params.declaredKeys && params.declaredKeys.length > 0
    ? params.declaredKeys.map(k => k.trim().toLowerCase()).filter(Boolean)
    : [...DECLARED_GAMEPAD_KEYS])
  const declaredKeySet = new Set(effectiveDeclaredKeys)
  const sharp = loadWorkspaceSharp()
  const perception = {
    ...DEFAULT_RUNTIME_TUNING.perception,
    ...perceptionTuning,
  }
  const darkLuminanceThreshold = perception.darkFrameLuminance
  const settleStaticDiffThreshold = perception.pixelSettleStaticDiff
  const upscaleFactor = Math.max(1, Math.round(params.upscaleFactor ?? 2))
  await mkdir(screenshotDir, { recursive: true })

  let captureSeq = 0
  let probeSeq = 0
  let shotSeq = 0
  let startRgbRaw: Uint8Array | undefined
  let cachedState: {
    frameNumber: number
    nativePngPath: string
    nativeWidth: number
    nativeHeight: number
    rgbRaw: Uint8Array
    observation: AtomicSurfaceObservation
  } | undefined

  const analyzeAndBuildObservation = async (): Promise<AtomicSurfaceObservation> => {
    const frameNumber = client.frameCount
    if (cachedState && cachedState.frameNumber === frameNumber)
      return cachedState.observation

    captureSeq += 1
    const nativePngPath = await client.capture(`native-${String(captureSeq).padStart(4, '0')}.png`)
    const nativeBuf = await readFile(nativePngPath)
    const built = await buildPixelObservationFromNativePng({
      nativePngBuf: nativeBuf,
      frameNumber,
      captureSeq,
      screenshotDir,
      upscaleFactor,
      filePrefix: 'frame',
      prevRgb: cachedState?.rgbRaw,
      startRgb: startRgbRaw,
      prevSurfaceHash: cachedState?.observation.surfaceHash,
      perceptionTuning,
    })
    if (!startRgbRaw)
      startRgbRaw = built.rgbRaw

    cachedState = {
      frameNumber,
      nativePngPath,
      nativeWidth: Math.max(1, Math.round(built.observation.viewport.width / upscaleFactor)),
      nativeHeight: Math.max(1, Math.round(built.observation.viewport.height / upscaleFactor)),
      rgbRaw: built.rgbRaw,
      observation: built.observation,
    }
    return built.observation
  }

  const captureScreenshot: NonNullable<AtomicSurfaceDriver['captureScreenshot']> = async (label, options) => {
    if (!cachedState || cachedState.frameNumber !== client.frameCount)
      await analyzeAndBuildObservation()
    const state = cachedState!
    const region = options?.region
    if (!region) {
      return {
        path: state.observation.screenshotPath,
        base64: state.observation.screenshotBase64,
      }
    }

    const [x1, y1, x2, y2] = region
    const left = Math.max(0, Math.min(state.nativeWidth - 2, Math.floor(x1 * state.nativeWidth)))
    const top = Math.max(0, Math.min(state.nativeHeight - 2, Math.floor(y1 * state.nativeHeight)))
    const width = Math.max(4, Math.min(state.nativeWidth - left, Math.ceil((x2 - x1) * state.nativeWidth)))
    const height = Math.max(4, Math.min(state.nativeHeight - top, Math.ceil((y2 - y1) * state.nativeHeight)))
    const zoomScale = Math.max(2, upscaleFactor * 2)
    const cropBuf = await sharp(state.nativePngPath)
      .extract({ left, top, width, height })
      .resize(width * zoomScale, height * zoomScale, { kernel: 'nearest' })
      .png()
      .toBuffer()

    const cleanLabel = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '') || 'zoom'
    const zoomPath = resolve(screenshotDir, `zoom-${String(++shotSeq).padStart(3, '0')}-${cleanLabel}.png`)
    await writeFile(zoomPath, cropBuf)
    return {
      path: zoomPath,
      base64: cropBuf.toString('base64'),
      region,
    }
  }

  const probeFrameStats = async () => {
    probeSeq += 1
    const probePath = await client.capture(`probe-${String(probeSeq).padStart(5, '0')}.png`)
    const probeBuf = await readFile(probePath)
    await rm(probePath, { force: true }).catch(() => undefined)
    const { data: rgbRaw } = await sharp(probeBuf)
      .removeAlpha()
      .toColourspace('srgb')
      .raw()
      .toBuffer({ resolveWithObject: true })
    const meanLuminance = computeMeanLuminance(rgbRaw)
    return {
      rgbRaw: new Uint8Array(rgbRaw),
      meanLuminance,
      isDarkFrame: meanLuminance < darkLuminanceThreshold,
    }
  }

  const settleVisualMotion = async (options?: { extendedActionSettle?: boolean }) => {
    let prevProbe = await probeFrameStats()
    const extended = Boolean(options?.extendedActionSettle)
    const maxSettleSlices = extended ? 14 : 5
    const sliceFrames = extended ? 18 : 14
    const effectiveStaticThreshold = extended
      ? Math.min(settleStaticDiffThreshold, 0.0005)
      : settleStaticDiffThreshold
    const requiredQuietSlices = extended ? 2 : 1
    let consecutiveQuietSlices = 0

    for (let s = 0; s < maxSettleSlices; s += 1) {
      await client.step(0, 0, sliceFrames)
      const nextProbe = await probeFrameStats()
      const sliceDiff = computeRgbDiffRatio(prevProbe.rgbRaw, nextProbe.rgbRaw) ?? 0
      prevProbe = nextProbe
      if (!nextProbe.isDarkFrame && sliceDiff < effectiveStaticThreshold) {
        consecutiveQuietSlices += 1
        if (consecutiveQuietSlices >= requiredQuietSlices)
          break
      }
      else {
        consecutiveQuietSlices = 0
      }
    }
  }

  const readVisibleText: AtomicSurfaceDriver['readVisibleText'] = ocrUrl
    ? async (options) => {
      if (!cachedState || cachedState.frameNumber !== client.frameCount)
        await analyzeAndBuildObservation()
      const state = cachedState!
      const nativeBuf = await readFile(state.nativePngPath)
      let roi = { x: 0, y: 0, width: state.nativeWidth, height: state.nativeHeight }
      const region = options?.region
      if (region) {
        const [x1, y1, x2, y2] = region
        const x = Math.max(0, Math.min(state.nativeWidth - 1, Math.floor(Math.min(x1, x2) * state.nativeWidth)))
        const y = Math.max(0, Math.min(state.nativeHeight - 1, Math.floor(Math.min(y1, y2) * state.nativeHeight)))
        const xEnd = Math.max(x + 1, Math.min(state.nativeWidth, Math.ceil(Math.max(x1, x2) * state.nativeWidth)))
        const yEnd = Math.max(y + 1, Math.min(state.nativeHeight, Math.ceil(Math.max(y1, y2) * state.nativeHeight)))
        roi = { x, y, width: xEnd - x, height: yEnd - y }
      }
      const scale = roi.width * roi.height <= 250_000 ? 3 : (roi.width * roi.height <= 800_000 ? 2 : 1)
      const croppedWidth = roi.width * scale
      const croppedHeight = roi.height * scale
      const cropBuf = await sharp(nativeBuf)
        .extract({ left: roi.x, top: roi.y, width: roi.width, height: roi.height })
        .resize(croppedWidth, croppedHeight, { kernel: sharp.kernel.nearest })
        .png()
        .toBuffer()
      const imageDataUrl = `data:image/png;base64,${cropBuf.toString('base64')}`
      const endpoint = `${ocrUrl.replace(/\/$/, '')}/ocr`
      try {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: AbortSignal.timeout(12000),
          body: JSON.stringify({ imageDataUrl }),
        })
        if (!res.ok) {
          console.warn(`[pixel-driver] OCR endpoint ${endpoint} returned HTTP ${res.status}`)
          return { lines: [], rawText: '' }
        }
        const data = await res.json() as {
          lines?: Array<{
            text?: string
            score?: number
            confidence?: number
            box?: Array<{ x: number, y: number }> | [number, number, number, number]
          }>
          text?: string
        }
        const lines: AtomicVisibleTextLine[] = (Array.isArray(data.lines) ? data.lines : [])
          .filter(item => typeof item?.text === 'string' && item.text.trim().length > 0)
          .map((item) => {
            let normBox: [number, number, number, number] | undefined
            if (Array.isArray(item.box) && item.box.length === 4 && typeof item.box[0] === 'number') {
              normBox = item.box as [number, number, number, number]
            }
            else if (Array.isArray(item.box) && item.box.length > 0) {
              const pts = item.box as Array<{ x: number, y: number }>
              const xs = pts.map(p => roi.x + p.x / scale)
              const ys = pts.map(p => roi.y + p.y / scale)
              normBox = [
                Number((Math.min(...xs) / state.nativeWidth).toFixed(4)),
                Number((Math.min(...ys) / state.nativeHeight).toFixed(4)),
                Number((Math.max(...xs) / state.nativeWidth).toFixed(4)),
                Number((Math.max(...ys) / state.nativeHeight).toFixed(4)),
              ]
            }
            return {
              text: item.text!.trim(),
              score: item.score ?? item.confidence,
              box: normBox,
            }
          })
        const rawText = data.text?.trim() || lines.map(l => l.text).join('\n')
        return { lines, rawText }
      }
      catch (err) {
        console.warn(`[pixel-driver] OCR request failed (${endpoint}): ${err instanceof Error ? err.message : String(err)}`)
        return { lines: [], rawText: '' }
      }
    }
    : undefined

  const executeAction: AtomicSurfaceDriver['executeAction'] = async ({
    action,
    forbiddenTextPatterns,
  }) => {
    const preObs = await analyzeAndBuildObservation()

    if (consequencePolicy) {
      const violation = checkActionConsequenceViolation(
        action,
        preObs.elements,
        consequenceLexicon,
        consequencePolicy,
        preObs.viewport,
      )
      if (violation) {
        return {
          dispatched: false,
          actionSummary: `blocked:consequence_blocked:${violation.consequence}`,
          error: `Blocked by ConsequencePolicy (${violation.consequence}) on "${violation.label}"`,
          afterObservation: preObs,
          evidenceRefs: [`policy:consequence_blocked:${violation.consequence}`],
          unexpectedEffects: [`consequence_blocked:${violation.consequence}`],
        }
      }
    }

    if (action.op === 'wait') {
      const frames = Math.min(180, Math.max(12, Math.ceil((action.ms * HANDHELD_FPS) / 1000)))
      await client.step(0, 0, frames)
      const afterObs = await analyzeAndBuildObservation()
      return {
        dispatched: true,
        actionSummary: `wait(${action.ms}ms/${frames}f)`,
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    if (action.op !== 'press_key') {
      return {
        dispatched: false,
        actionSummary: `unsupported:${action.op}`,
        error: `Hardware gamepad driver supports press_key and wait, got ${action.op}`,
        afterObservation: preObs,
        evidenceRefs: ['gamepad:unsupported_op'],
      }
    }

    const canonical = normalizeHardwareKey(action.key)
    const forbiddenHit = findForbiddenPatternMatch(
      [action.key, canonical ?? ''],
      forbiddenTextPatterns ?? [],
    )
    if (forbiddenHit) {
      return {
        dispatched: false,
        actionSummary: `forbidden_key:${action.key}`,
        error: `Blocked by forbiddenTextPatterns (${forbiddenHit}) on key "${action.key}"`,
        afterObservation: preObs,
        evidenceRefs: ['policy:forbidden_key'],
        unexpectedEffects: ['forbidden_pattern_blocked'],
      }
    }

    const mask = canonical ? keyToMask(canonical) : 0
    if (!canonical || mask === 0 || !declaredKeySet.has(canonical)) {
      return {
        dispatched: false,
        actionSummary: `invalid_key:${action.key}`,
        error: `Undeclared or unknown gamepad key "${action.key}". Allowed: [${effectiveDeclaredKeys.join(', ')}]`,
        afterObservation: preObs,
        evidenceRefs: ['gamepad:invalid_key'],
      }
    }

    const repeat = Math.min(4, Math.max(1, Math.round(action.repeat ?? 1)))
    if (DIRECTIONAL_KEYS.has(canonical)) {
      const customHeld = action.holdMs !== undefined
        ? Math.min(45, Math.max(4, Math.ceil((action.holdMs * HANDHELD_FPS) / 1000)))
        : 11
      for (let i = 0; i < repeat; i += 1) {
        const gap = i === repeat - 1 ? 14 : 10
        await client.step(mask, customHeld, gap)
      }
      if (!interactiveFastSettle) {
        const postMoveProbe = await probeFrameStats()
        if (postMoveProbe.isDarkFrame)
          await settleVisualMotion()
      }
    }
    else {
      const heldFrames = action.holdMs !== undefined
        ? Math.min(45, Math.max(4, Math.ceil((action.holdMs * HANDHELD_FPS) / 1000)))
        : 6
      for (let i = 0; i < repeat; i += 1) {
        const gap = i === repeat - 1 ? 16 : 12
        await client.step(mask, heldFrames, gap)
      }
      if (!interactiveFastSettle)
        await settleVisualMotion({ extendedActionSettle: true })
    }

    let afterObs = await analyzeAndBuildObservation()
    if (!interactiveFastSettle && afterObs.frameMetrics?.isDarkFrame) {
      for (let settleTries = 0; settleTries < 2 && afterObs.frameMetrics?.isDarkFrame; settleTries += 1) {
        await client.step(0, 0, 18)
        afterObs = await analyzeAndBuildObservation()
      }
    }
    return {
      dispatched: true,
      actionSummary: repeat > 1 ? `press_key ${canonical} x${repeat}` : `press_key ${canonical}`,
      afterObservation: afterObs,
      evidenceRefs: afterObs.evidenceRefs,
    }
  }

  const checkpointFiles = new Map<string, string>()
  const sessionSlotNamespace = randomBytes(4).toString('hex')
  let checkpointSeq = 0

  const checkpoint: AtomicSurfaceDriver['checkpoint'] = async (label) => {
    const clean = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '').slice(0, 20) || 'slot'
    const slotId = `sgm-${sessionSlotNamespace}-${++checkpointSeq}-${clean}`
    const filePath = await client.saveState(`${slotId}.sgm`)
    checkpointFiles.set(slotId, filePath)
    return { slotId }
  }

  const restore: AtomicSurfaceDriver['restore'] = async (slotId) => {
    const filePath = checkpointFiles.get(slotId)
    if (!filePath)
      throw new Error(`Unknown emulator checkpoint slotId: ${slotId}`)
    await client.loadState(filePath)
    cachedState = undefined
    const observation = await analyzeAndBuildObservation()
    return { observation }
  }

  return {
    capabilities: {
      driverId: 'emulator-vbam',
      clockModel: 'stepped_paused',
      inputModes: ['gamepad'],
      declaredKeys: effectiveDeclaredKeys,
      nativeLayers: ['frame'],
      checkpoint: {
        maxSlots: 8,
        supportsBranchTree: true,
      },
      supportsRegionScreenshot: true,
      supportsOcr: Boolean(ocrUrl),
      supportsSaveLoad: true,
      tuning: {
        darkFrameLuminance: perception.darkFrameLuminance,
      },
    },
    observe: analyzeAndBuildObservation,
    executeAction,
    captureScreenshot,
    checkpoint,
    restore,
    readVisibleText,
    close: async () => await client.close(),
  }
}

const LOGICAL_SCENARIO_ID_RE = /^[A-Z0-9][\w.-]{0,79}$/i
const PIXEL_SESSION_OWNER_MARKER = '.airi-pixel-session-owner.json'

/**
 * Validates that a pixel validation `scenarioId` is strictly a safe logical identifier
 * (rejecting path traversal, path separators, drive letters, and control characters).
 */
export function sanitizeLogicalScenarioId(rawScenarioId: string): string {
  const clean = rawScenarioId.trim()
  if (
    !clean
    || clean === '.'
    || clean === '..'
    || clean.includes('..')
    || clean.includes('/')
    || clean.includes('\\')
    || clean.includes(':')
    || !LOGICAL_SCENARIO_ID_RE.test(clean)
  ) {
    throw new Error(`Invalid pixel scenarioId "${rawScenarioId}": must be a logical identifier without path traversal or separators.`)
  }
  return clean
}

async function resolveCanonicalRealPath(targetPath: string): Promise<string> {
  const abs = resolve(targetPath)
  try {
    return await realpath(abs)
  }
  catch {
    const parent = dirname(abs)
    if (parent !== abs) {
      const parentReal = await resolveCanonicalRealPath(parent)
      return resolve(parentReal, basename(abs))
    }
    return abs
  }
}

function arePathsEqualOrNested(a: string, b: string): boolean {
  const normA = process.platform === 'win32' ? a.toLowerCase() : a
  const normB = process.platform === 'win32' ? b.toLowerCase() : b
  if (normA === normB)
    return true
  const relAB = relative(normA, normB)
  if (relAB && !relAB.startsWith('..') && !isAbsolute(relAB))
    return true
  const relBA = relative(normB, normA)
  if (relBA && !relBA.startsWith('..') && !isAbsolute(relBA))
    return true
  return false
}

export interface IsolatedPixelSessionWorkDir {
  readonly scenarioDirName: string
  readonly scenarioOutDir: string
  readonly vbamSessionWorkDir: string
  readonly sessionId: string
  readonly cleanupSessionWorkDir: () => Promise<void>
}

/**
 * Creates an exclusive, unpredictable per-run emulator working directory physically isolated
 * from the read-only input savestate and ROM directories (`M13-Int-FINAL P0-07`).
 */
export async function prepareIsolatedPixelSessionWorkDir(params: {
  outDir: string
  scenarioId: string
  statePath: string
  romPath: string
}): Promise<IsolatedPixelSessionWorkDir> {
  const scenarioDirName = sanitizeLogicalScenarioId(params.scenarioId)
  const resolvedOutDir = resolve(params.outDir)
  const scenarioOutDir = resolve(resolvedOutDir, scenarioDirName)
  const inputStateDir = dirname(resolve(params.statePath))
  const inputRomDir = dirname(resolve(params.romPath))

  const [realOutDir, realScenarioOutDir, realStateDir, realRomDir] = await Promise.all([
    resolveCanonicalRealPath(resolvedOutDir),
    resolveCanonicalRealPath(scenarioOutDir),
    resolveCanonicalRealPath(inputStateDir),
    resolveCanonicalRealPath(inputRomDir),
  ])

  const relScenarioFromOut = relative(
    process.platform === 'win32' ? realOutDir.toLowerCase() : realOutDir,
    process.platform === 'win32' ? realScenarioOutDir.toLowerCase() : realScenarioOutDir,
  )
  if (!relScenarioFromOut || relScenarioFromOut.startsWith('..') || isAbsolute(relScenarioFromOut)) {
    throw new Error(`Pixel scenario output directory escaped outDir boundary: ${scenarioOutDir}`)
  }

  for (const [label, protectedDir] of [
    ['input savestate directory', realStateDir],
    ['input ROM directory', realRomDir],
  ] as const) {
    if (arePathsEqualOrNested(realScenarioOutDir, protectedDir)) {
      throw new Error(
        `Refusing to use pixel workDir "${realScenarioOutDir}": overlaps with protected ${label} "${protectedDir}".`,
      )
    }
  }

  await mkdir(scenarioOutDir, { recursive: true })
  const sessionId = `vbam-session-${Date.now()}-${randomBytes(6).toString('hex')}`
  const vbamSessionWorkDir = resolve(scenarioOutDir, sessionId)
  await mkdir(vbamSessionWorkDir, { recursive: false })

  const realSessionDir = await resolveCanonicalRealPath(vbamSessionWorkDir)
  const relSessionFromScenario = relative(
    process.platform === 'win32' ? realScenarioOutDir.toLowerCase() : realScenarioOutDir,
    process.platform === 'win32' ? realSessionDir.toLowerCase() : realSessionDir,
  )
  if (
    !relSessionFromScenario
    || relSessionFromScenario.startsWith('..')
    || isAbsolute(relSessionFromScenario)
    || arePathsEqualOrNested(realSessionDir, realStateDir)
    || arePathsEqualOrNested(realSessionDir, realRomDir)
  ) {
    await rm(vbamSessionWorkDir, { recursive: true, force: true })
    throw new Error(`Isolated pixel session workDir "${realSessionDir}" violated physical isolation boundary.`)
  }

  const ownerMarkerPath = resolve(vbamSessionWorkDir, PIXEL_SESSION_OWNER_MARKER)
  await writeFile(ownerMarkerPath, JSON.stringify({
    sessionId,
    scenarioId: scenarioDirName,
    createdAt: new Date().toISOString(),
  }, null, 2), 'utf8')

  const cleanupSessionWorkDir = async (): Promise<void> => {
    if (!existsSync(ownerMarkerPath))
      return
    try {
      const parsed = JSON.parse(await readFile(ownerMarkerPath, 'utf8')) as { sessionId?: string }
      if (parsed.sessionId !== sessionId)
        return
      const currentReal = await resolveCanonicalRealPath(vbamSessionWorkDir)
      if (arePathsEqualOrNested(currentReal, realStateDir) || arePathsEqualOrNested(currentReal, realRomDir))
        return
      await rm(vbamSessionWorkDir, { recursive: true, force: true })
    }
    catch {
      // Never delete if ownership verification fails
    }
  }

  return {
    scenarioDirName,
    scenarioOutDir,
    vbamSessionWorkDir,
    sessionId,
    cleanupSessionWorkDir,
  }
}
