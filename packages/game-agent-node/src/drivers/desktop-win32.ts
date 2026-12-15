import type { ChildProcessWithoutNullStreams } from 'node:child_process'
import type { Interface as ReadlineInterface } from 'node:readline'

import type {
  AtomicActionExecutionResult,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  AtomicVisibleTextLine,
  RuntimePerceptionTuning,
  SurfaceInputMode,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

import {
  actionMatchesForbiddenPattern,
  computeDifferenceHashFromGrayscale,
  DEFAULT_RUNTIME_TUNING,
  denormalizePointerPointIfOutOfViewport,
  findForbiddenPatternMatch,
  isKeepableOcrLine,
  mergePipeSeparatedDescriptions,
} from '@proj-airi/game-agent-core'

import {
  computeMeanLuminance,
  computeRgbDiffRatio,
  isSolidWhiteBlankFrame,
  loadWorkspaceSharp,
} from './image-utils'
import { createOpenVocabVisionGrounder } from './open-vocab-vision-grounder'
import {
  assignSpatialDuplicateEntityIds,
  computeBBoxIoU,
  detectHighSalienceTextlessIcons,
} from './visual-icon-detector'

export interface Win32RectBounds {
  left: number
  top: number
  width: number
  height: number
}

export interface Win32ClientCropRegion {
  left: number
  top: number
  width: number
  height: number
  applied: boolean
}

export interface Win32InspectedWindowInfo {
  ok: boolean
  windowId?: string
  processId?: number
  title?: string
  isWindow?: boolean
  isVisible?: boolean
  isMinimized?: boolean
  isCloaked?: boolean
  cloakFlags?: number
  foregroundWindowId?: string
  cursorX?: number
  cursorY?: number
  extendedBounds?: Win32RectBounds
  clientScreenBounds?: Win32RectBounds
  message?: string
}

export interface Win32ActionAuditReceipt {
  ok: boolean
  action: string
  windowId?: string
  resolvedChildWindowId?: string
  foregroundBefore?: string
  foregroundAfter?: string
  foregroundStolen?: boolean
  cursorBeforeX?: number
  cursorBeforeY?: number
  cursorAfterX?: number
  cursorAfterY?: number
  cursorMoved?: boolean
  mutedSessions?: number
  launchedProcessId?: number
  commandId?: number
  message?: string
}

export interface Win32BackgroundInputChannel {
  ping: () => Promise<{ ok: boolean, message?: string }>
  inspectWindow: (params: {
    windowId?: string
    processId?: number
    titleIncludes?: string
    restoreMinimizedNoActivate?: boolean
  }) => Promise<Win32InspectedWindowInfo>
  clickClientPoint: (params: {
    windowId: string
    x: number
    y: number
    button?: 'left' | 'right' | 'middle'
    clickCount?: 1 | 2
    holdMs?: number
    primeLocalQueue?: boolean
  }) => Promise<Win32ActionAuditReceipt>
  dragClientPoints: (params: {
    windowId: string
    fromX: number
    fromY: number
    toX: number
    toY: number
    steps?: number
    durationMs?: number
    holdMs?: number
  }) => Promise<Win32ActionAuditReceipt>
  hoverClientPoint: (params: {
    windowId: string
    x: number
    y: number
  }) => Promise<Win32ActionAuditReceipt>
  sendVirtualKey: (params: {
    windowId: string
    keyToken: string
    repeat?: number
    holdMs?: number
    gapMs?: number
    primeLocalQueue?: boolean
  }) => Promise<Win32ActionAuditReceipt>
  sendTextChars: (params: {
    windowId: string
    text: string
    submit?: boolean
    primeLocalQueue?: boolean
  }) => Promise<Win32ActionAuditReceipt>
  muteProcessAudio: (params: {
    processId: number
  }) => Promise<Win32ActionAuditReceipt>
  launchProcessNoActivate: (params: {
    executablePath: string
    args?: string
    workingDirectory?: string
    env?: Record<string, string>
  }) => Promise<Win32ActionAuditReceipt>
  sendMenuCommand: (params: {
    windowId: string
    menuPath?: readonly number[]
    commandId?: number
  }) => Promise<Win32ActionAuditReceipt>
  captureClientSurface?: (params: {
    windowId: string
  }) => Promise<{
    ok: boolean
    imageBase64?: string
    width?: number
    height?: number
    clientCropApplied?: boolean
    captureBackend?: string
    message?: string
  }>
  dispose: () => void
}

export interface WgcRawFrameCapture {
  ok: boolean
  imageBase64?: string
  width?: number
  height?: number
  frameFreshness?: 'fresh' | 'reused'
  capturedAt?: number
  windowBounds?: { x: number, y: number, width: number, height: number }
  isCloaked?: boolean
  message?: string
}

export interface Win32WgcStreamClient {
  capture: (params: {
    windowId: string
    maxWidth?: number
    maxHeight?: number
    requireFreshFrame?: boolean
    resetStream?: boolean
    timeoutMs?: number
  }) => Promise<WgcRawFrameCapture>
  dispose: () => void
}

export interface Win32DriverTelemetry {
  foregroundStealCount: number
  cursorDriftCount: number
  clientCropAppliedCount: number
  settleLoopsTriggered: number
  totalSettleWaitMs: number
  actionsDispatched: number
  wgcBlankFallbackCount: number
}

export interface Win32WindowAtomicSurfaceDriver extends AtomicSurfaceDriver {
  getTelemetry: () => Win32DriverTelemetry
  getWindowId: () => string
}

export interface CreateWin32WindowAtomicSurfaceDriverOptions {
  windowId: string
  screenshotDir?: string
  ocrUrl?: string
  surfaceMode?: 'mixed' | 'pixel'
  inputModes?: readonly SurfaceInputMode[]
  declaredKeys?: readonly string[]
  keyMap?: Readonly<Record<string, string>>
  defaultSettleMs?: number
  maxSettleWaitMs?: number
  settleSliceMs?: number
  settleDiffThreshold?: number
  keyHoldMs?: number
  keyGapMs?: number
  clickHoldMs?: number
  attachScreenshotOnObserve?: boolean
  enableVisualIconDetector?: boolean
  enableGridSlots?: boolean
  maxVisualIconCandidates?: number
  externalDetectorUrl?: string
  externalDetectorTimeoutMs?: number
  openVocabDinoUrl?: string
  openVocabSam3Url?: string
  openVocabApiKey?: string
  openVocabPrompt?: string
  openVocabTimeoutMs?: number
  perceptionTuning?: Partial<RuntimePerceptionTuning>
  preferredCaptureBackend?: 'wgc' | 'printwindow'
  wgcHelperPath?: string
  wgcClient?: Win32WgcStreamClient
  inputChannel?: Win32BackgroundInputChannel
  ownInputChannel?: boolean
  ownWgcClient?: boolean
}

const VIRTUAL_KEY_TABLE: Readonly<Record<string, number>> = {
  'BACK': 0x08,
  'BACKSPACE': 0x08,
  'TAB': 0x09,
  'ENTER': 0x0D,
  'RETURN': 0x0D,
  'SHIFT': 0x10,
  'CTRL': 0x11,
  'CONTROL': 0x11,
  'ALT': 0x12,
  'PAUSE': 0x13,
  'ESC': 0x1B,
  'ESCAPE': 0x1B,
  'SPACE': 0x20,
  'SPACEBAR': 0x20,
  'PAGEUP': 0x21,
  'PRIOR': 0x21,
  'PAGEDOWN': 0x22,
  'NEXT': 0x22,
  'END': 0x23,
  'HOME': 0x24,
  'LEFT': 0x25,
  'ARROWLEFT': 0x25,
  'UP': 0x26,
  'ARROWUP': 0x26,
  'RIGHT': 0x27,
  'ARROWRIGHT': 0x27,
  'DOWN': 0x28,
  'ARROWDOWN': 0x28,
  'INSERT': 0x2D,
  'DELETE': 0x2E,
  'KP_PAGEUP': 0x21,
  'KP_PAGEDOWN': 0x22,
  'KP_END': 0x23,
  'KP_HOME': 0x24,
  'KP_LEFT': 0x25,
  'KP_UP': 0x26,
  'KP_RIGHT': 0x27,
  'KP_DOWN': 0x28,
  'KP_INSERT': 0x2D,
  'KP_DELETE': 0x2E,
  'KP_0': 0x60,
  'KP_1': 0x61,
  'KP_2': 0x62,
  'KP_3': 0x63,
  'KP_4': 0x64,
  'KP_5': 0x65,
  'KP_6': 0x66,
  'KP_7': 0x67,
  'KP_8': 0x68,
  'KP_9': 0x69,
  'KP_MULTIPLY': 0x6A,
  'KP_ADD': 0x6B,
  'KP_SEPARATOR': 0x6C,
  'KP_SUBTRACT': 0x6D,
  'KP_DECIMAL': 0x6E,
  'KP_DIVIDE': 0x6F,
  ';': 0xBA,
  '=': 0xBB,
  ',': 0xBC,
  '-': 0xBD,
  '.': 0xBE,
  '/': 0xBF,
  '`': 0xC0,
  '[': 0xDB,
  '\\': 0xDC,
  ']': 0xDD,
  '\'': 0xDE,
}

const EXTENDED_NAVIGATION_VKS = new Set<number>([
  0x21,
  0x22,
  0x23,
  0x24,
  0x25,
  0x26,
  0x27,
  0x28,
  0x2D,
  0x2E,
])

export interface ResolvedVirtualKeySpec {
  logicalKey: string
  mappedToken: string
  virtualKey: number
  isNumpadToken: boolean
  isExtended: boolean
}

/**
 * Resolves a logical key name (via an optional declarative `keyMap`) into a Win32
 * virtual-key code and extended-key bit flag without any application-specific hardcoding.
 * `KP_*` numpad navigation tokens intentionally keep `isExtended = false` so message-driven
 * desktop frameworks resolve numpad bindings independently of physical NumLock state.
 */
export function resolveVirtualKeyToken(
  logicalKey: string,
  keyMap?: Readonly<Record<string, string>>,
): ResolvedVirtualKeySpec {
  const rawTrimmed = logicalKey.trim()
  if (!rawTrimmed)
    throw new Error('Empty key token cannot be mapped to a Win32 virtual key.')

  const lower = rawTrimmed.toLowerCase()
  let mapped = rawTrimmed
  if (keyMap) {
    const direct = keyMap[rawTrimmed] ?? keyMap[lower] ?? keyMap[rawTrimmed.toUpperCase()]
    if (direct && direct.trim())
      mapped = direct.trim()
  }

  const upper = mapped.toUpperCase()
  const isNumpadToken = upper.startsWith('KP_')

  if (upper.length === 1 && /^[A-Z0-9]$/.test(upper)) {
    const vk = upper.charCodeAt(0)
    return {
      logicalKey: rawTrimmed,
      mappedToken: upper,
      virtualKey: vk,
      isNumpadToken: false,
      isExtended: false,
    }
  }

  const fnMatch = /^F([1-9]|1\d|2[0-4])$/.exec(upper)
  if (fnMatch) {
    const vk = 0x70 + Number(fnMatch[1]) - 1
    return {
      logicalKey: rawTrimmed,
      mappedToken: upper,
      virtualKey: vk,
      isNumpadToken: false,
      isExtended: false,
    }
  }

  const tableVk = VIRTUAL_KEY_TABLE[upper]
  if (tableVk !== undefined) {
    return {
      logicalKey: rawTrimmed,
      mappedToken: upper,
      virtualKey: tableVk,
      isNumpadToken,
      isExtended: EXTENDED_NAVIGATION_VKS.has(tableVk) && !isNumpadToken,
    }
  }

  throw new Error(`Unsupported Win32 virtual key token "${mapped}" (from key "${logicalKey}").`)
}

/**
 * Guardrail `D3`: Computes the exact 1:1 client-area crop rectangle inside a WGC
 * `DWMWA_EXTENDED_FRAME_BOUNDS` capture so window title bars, native menu bars, and
 * outer resize borders are stripped prior to OCR, dHash, and pointer element synthesis.
 */
export function computeClientCropRegion(params: {
  imageWidth: number
  imageHeight: number
  extendedBounds?: Win32RectBounds
  clientScreenBounds?: Win32RectBounds
}): Win32ClientCropRegion {
  const imgW = Math.max(2, Math.round(params.imageWidth))
  const imgH = Math.max(2, Math.round(params.imageHeight))
  const ext = params.extendedBounds
  const cli = params.clientScreenBounds
  if (
    !ext
    || !cli
    || ext.width <= 0
    || ext.height <= 0
    || cli.width <= 0
    || cli.height <= 0
  ) {
    return { left: 0, top: 0, width: imgW, height: imgH, applied: false }
  }

  const scaleX = imgW / ext.width
  const scaleY = imgH / ext.height
  const rawOffsetX = (cli.left - ext.left) * scaleX
  const rawOffsetY = (cli.top - ext.top) * scaleY
  const rawWidth = cli.width * scaleX
  const rawHeight = cli.height * scaleY

  const left = Math.max(0, Math.min(imgW - 2, Math.round(rawOffsetX)))
  const top = Math.max(0, Math.min(imgH - 2, Math.round(rawOffsetY)))
  const width = Math.max(2, Math.min(imgW - left, Math.round(rawWidth)))
  const height = Math.max(2, Math.min(imgH - top, Math.round(rawHeight)))

  const applied = left > 0 || top > 0 || width < imgW || height < imgH
  return { left, top, width, height, applied }
}

function findWorkspaceRootDir(): string {
  let curr = resolve(dirname(fileURLToPath(import.meta.url)))
  for (let depth = 0; depth < 8; depth += 1) {
    if (existsSync(resolve(curr, 'pnpm-workspace.yaml')))
      return curr
    const parent = dirname(curr)
    if (parent === curr)
      break
    curr = parent
  }
  return process.cwd()
}

export function resolveStandaloneWgcHelperPath(explicitPath?: string): string {
  const fromArg = explicitPath?.trim() || process.env.AIRI_WGC_CAPTURE_HELPER_PATH?.trim()
  if (fromArg)
    return resolve(fromArg)

  const root = findWorkspaceRootDir()
  const candidates = [
    resolve(root, 'apps', 'stage-tamagotchi', 'native', 'wgc-capture', 'Airi.WgcCapture.exe'),
    resolve(process.cwd(), 'apps', 'stage-tamagotchi', 'native', 'wgc-capture', 'Airi.WgcCapture.exe'),
    resolve(process.cwd(), 'native', 'wgc-capture', 'Airi.WgcCapture.exe'),
  ]
  return candidates.find(candidate => existsSync(candidate)) ?? candidates[0]!
}

/**
 * Pure-Node persistent `Airi.WgcCapture.exe stream-window --stdin` client (`D1`):
 * zero Electron dependencies, cursor-free capture, and strict `DWMWA_CLOAKED == 0` validation.
 */
export function createWin32WgcStreamClient(options: {
  helperPath?: string
  defaultTimeoutMs?: number
  spawnProcess?: typeof spawn
} = {}): Win32WgcStreamClient {
  const helperPath = resolveStandaloneWgcHelperPath(options.helperPath)
  const defaultTimeoutMs = options.defaultTimeoutMs ?? 6000
  const spawnFn = options.spawnProcess ?? spawn
  const maxStdoutBytes = 32 * 1024 * 1024

  let disposed = false
  let child: ChildProcessWithoutNullStreams | undefined
  let lineReader: ReadlineInterface | undefined
  let queue: Promise<unknown> = Promise.resolve()
  const pending: Array<{
    resolve: (res: WgcRawFrameCapture) => void
    reject: (err: Error) => void
    timer: NodeJS.Timeout
  }> = []

  const recycleProcess = () => {
    const active = child
    const activeReader = lineReader
    child = undefined
    lineReader = undefined
    activeReader?.close()
    active?.kill()
  }

  const dispose = () => {
    disposed = true
    recycleProcess()
    for (const item of pending.splice(0)) {
      clearTimeout(item.timer)
      item.reject(new Error('WGC stream client disposed'))
    }
  }

  const rejectAllForProc = (targetProc: ChildProcessWithoutNullStreams, err: Error) => {
    if (child !== targetProc)
      return
    child = undefined
    lineReader?.close()
    lineReader = undefined
    for (const item of pending.splice(0)) {
      clearTimeout(item.timer)
      item.reject(err)
    }
  }

  const ensureProcess = (): ChildProcessWithoutNullStreams => {
    if (disposed)
      throw new Error('WGC stream client has been disposed.')
    if (child && !child.killed)
      return child
    if (!options.spawnProcess && !existsSync(helperPath))
      throw new Error(`WGC capture binary not found at: ${helperPath}`)

    const proc = spawnFn(helperPath, ['stream-window', '--stdin'], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    child = proc
    const procReader = createInterface({ input: proc.stdout, crlfDelay: Infinity })
    lineReader = procReader
    let procStderrTail = ''
    procReader.on('line', (line) => {
      if (child !== proc)
        return
      const next = pending.shift()
      if (!next)
        return
      clearTimeout(next.timer)
      if (Buffer.byteLength(line, 'utf8') > maxStdoutBytes) {
        recycleProcess()
        next.reject(new Error('WGC stdout frame exceeded 32 MiB limit'))
        return
      }
      try {
        const parsed = JSON.parse(line.trim()) as {
          ok?: boolean
          imageBase64?: string
          width?: number
          height?: number
          frameFreshness?: 'fresh' | 'reused'
          capturedAt?: number
          windowState?: {
            isCloaked?: boolean
            bounds?: { x: number, y: number, width: number, height: number }
          }
          message?: string
        } | null
        if (!parsed || typeof parsed !== 'object' || !parsed.ok || !parsed.imageBase64) {
          recycleProcess()
          next.resolve({
            ok: false,
            message: (parsed && typeof parsed === 'object' ? parsed.message : undefined) ?? 'WGC helper returned non-ok response.',
          })
          return
        }
        next.resolve({
          ok: true,
          imageBase64: parsed.imageBase64,
          width: parsed.width,
          height: parsed.height,
          frameFreshness: parsed.frameFreshness,
          capturedAt: parsed.capturedAt,
          windowBounds: parsed.windowState?.bounds,
          isCloaked: parsed.windowState?.isCloaked,
        })
      }
      catch (err) {
        recycleProcess()
        next.reject(err instanceof Error ? err : new Error(String(err)))
      }
    })
    proc.stderr.on('data', (chunk: Buffer) => {
      procStderrTail = `${procStderrTail}${chunk.toString('utf8')}`.slice(-4096)
    })
    proc.on('error', (err) => {
      procReader.close()
      rejectAllForProc(proc, err)
    })
    proc.on('close', (code) => {
      procReader.close()
      rejectAllForProc(proc, new Error(procStderrTail.trim() || `WGC helper exited (${code})`))
    })
    return proc
  }

  const captureOnce = (params: {
    windowId: string
    maxWidth?: number
    maxHeight?: number
    requireFreshFrame?: boolean
    resetStream?: boolean
    timeoutMs?: number
  }): Promise<WgcRawFrameCapture> => {
    if (process.platform !== 'win32') {
      return Promise.resolve({
        ok: false,
        message: 'WGC window capture requires win32 platform.',
      })
    }
    return new Promise<WgcRawFrameCapture>((resolveCap, rejectCap) => {
      let proc: ChildProcessWithoutNullStreams
      try {
        proc = ensureProcess()
      }
      catch (err) {
        resolveCap({
          ok: false,
          message: err instanceof Error ? err.message : String(err),
        })
        return
      }

      const timeoutMs = params.timeoutMs ?? defaultTimeoutMs
      const entry = {
        resolve: resolveCap,
        reject: rejectCap,
        timer: undefined as unknown as NodeJS.Timeout,
      }
      entry.timer = setTimeout(() => {
        const idx = pending.indexOf(entry)
        if (idx >= 0)
          pending.splice(idx, 1)
        if (child === proc)
          recycleProcess()
        resolveCap({
          ok: false,
          message: `WGC stream capture timed out after ${timeoutMs}ms`,
        })
      }, timeoutMs)

      pending.push(entry)
      const reqLine = `${JSON.stringify({
        windowId: params.windowId,
        width: params.maxWidth ?? 3840,
        height: params.maxHeight ?? 2160,
        format: 'png',
        quality: 100,
        resetStream: Boolean(params.resetStream),
        requireFreshFrame: Boolean(params.requireFreshFrame),
      })}\n`
      proc.stdin.write(reqLine, 'utf8', (err) => {
        if (!err)
          return
        const idx = pending.indexOf(entry)
        if (idx >= 0) {
          pending.splice(idx, 1)
          clearTimeout(entry.timer)
          entry.resolve({ ok: false, message: err.message })
        }
        if (child === proc)
          recycleProcess()
      })
    })
  }

  return {
    capture: (params) => {
      const next = queue.then(() => captureOnce(params), () => captureOnce(params))
      queue = next.catch(() => undefined)
      return next
    },
    dispose,
  }
}

/**
 * Guardrail `D2` (`I10: Foreground & Physical Input Isolation`):
 * Persistent PowerShell + C# non-activating Win32 background input, window-bounds
 * inspection, non-activating process launcher, and CoreAudio per-PID mute daemon.
 *
 * Strictly prohibited APIs (0 occurrences in this daemon):
 * - No foreground activation calls
 * - No global physical cursor or keyboard injection calls
 * - No system clipboard reads or writes
 * - No cross-thread focus attachment
 */
export const WIN32_BACKGROUND_DAEMON_SCRIPT = String.raw`
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
  [Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
  [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
}
catch {}

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

public static class AiriWin32BgDaemon {
  public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

  [StructLayout(LayoutKind.Sequential)]
  public struct POINT {
    public int X;
    public int Y;
    public POINT(int x, int y) { X = x; Y = y; }
  }

  [StructLayout(LayoutKind.Sequential)]
  public struct RECT {
    public int Left;
    public int Top;
    public int Right;
    public int Bottom;
  }

  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  public struct STARTUPINFOW {
    public int cb;
    public string lpReserved;
    public string lpDesktop;
    public string lpTitle;
    public int dwX;
    public int dwY;
    public int dwXSize;
    public int dwYSize;
    public int dwXCountChars;
    public int dwYCountChars;
    public int dwFillAttribute;
    public int dwFlags;
    public short wShowWindow;
    public short cbReserved2;
    public IntPtr lpReserved2;
    public IntPtr hStdInput;
    public IntPtr hStdOutput;
    public IntPtr hStdError;
  }

  [StructLayout(LayoutKind.Sequential)]
  public struct PROCESS_INFORMATION {
    public IntPtr hProcess;
    public IntPtr hThread;
    public uint dwProcessId;
    public uint dwThreadId;
  }

  [DllImport("user32.dll")] private static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] private static extern IntPtr SetThreadDpiAwarenessContext(IntPtr dpiContext);
  [DllImport("user32.dll")] public static extern bool IsWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
  [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT pt);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr hWnd, out RECT rect);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr hWnd, ref POINT pt);
  [DllImport("user32.dll")] public static extern bool ScreenToClient(IntPtr hWnd, ref POINT pt);
  [DllImport("user32.dll")] private static extern IntPtr ChildWindowFromPointEx(IntPtr hwndParent, POINT pt, uint flags);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr lParam);
  [DllImport("user32.dll")] public static extern bool EnumChildWindows(IntPtr hWndParent, EnumWindowsProc cb, IntPtr lParam);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetWindowTextW(IntPtr hWnd, StringBuilder sb, int maxCount);
  [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)] private static extern bool PostMessageW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
  [DllImport("user32.dll")] public static extern uint MapVirtualKey(uint uCode, uint uMapType);
  [DllImport("user32.dll")] private static extern IntPtr GetMenu(IntPtr hWnd);
  [DllImport("user32.dll")] private static extern IntPtr GetSubMenu(IntPtr hMenu, int nPos);
  [DllImport("user32.dll")] private static extern uint GetMenuItemID(IntPtr hMenu, int nPos);
  [DllImport("user32.dll")] private static extern bool PrintWindow(IntPtr hwnd, IntPtr hdcBlt, uint nFlags);
  [DllImport("user32.dll")] private static extern IntPtr GetDC(IntPtr hWnd);
  [DllImport("user32.dll")] private static extern int ReleaseDC(IntPtr hWnd, IntPtr hDC);
  [DllImport("gdi32.dll")] private static extern bool BitBlt(IntPtr hdcDest, int xDest, int yDest, int wDest, int hDest, IntPtr hdcSrc, int xSrc, int ySrc, int rop);
  [DllImport("dwmapi.dll")] private static extern int DwmGetWindowAttribute(IntPtr hwnd, int dwAttribute, out RECT pvAttribute, int cbAttribute);
  [DllImport("dwmapi.dll")] private static extern int DwmGetWindowAttribute(IntPtr hwnd, int dwAttribute, out uint pvAttribute, int cbAttribute);
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
  private static extern bool CreateProcessW(
    string lpApplicationName,
    StringBuilder lpCommandLine,
    IntPtr lpProcessAttributes,
    IntPtr lpThreadAttributes,
    bool bInheritHandles,
    uint dwCreationFlags,
    IntPtr lpEnvironment,
    string lpCurrentDirectory,
    ref STARTUPINFOW lpStartupInfo,
    out PROCESS_INFORMATION lpProcessInformation);
  [DllImport("kernel32.dll")] private static extern bool CloseHandle(IntPtr hObject);

  private const int SW_SHOWNOACTIVATE = 4;
  private const int DWMWA_EXTENDED_FRAME_BOUNDS = 9;
  private const int DWMWA_CLOAKED = 14;
  private const uint CWP_SKIPINVISIBLE = 0x0001;
  private const uint CWP_SKIPDISABLED = 0x0002;
  private const uint WM_ACTIVATE = 0x0006;
  private const uint WM_SETFOCUS = 0x0007;
  private const uint WM_ACTIVATEAPP = 0x001C;
  private const uint WM_KEYDOWN = 0x0100;
  private const uint WM_KEYUP = 0x0101;
  private const uint WM_CHAR = 0x0102;
  private const uint WM_COMMAND = 0x0111;
  private const uint WM_MOUSEMOVE = 0x0200;
  private const uint WM_LBUTTONDOWN = 0x0201;
  private const uint WM_LBUTTONUP = 0x0202;
  private const uint WM_LBUTTONDBLCLK = 0x0203;
  private const uint WM_RBUTTONDOWN = 0x0204;
  private const uint WM_RBUTTONUP = 0x0205;
  private const uint WM_RBUTTONDBLCLK = 0x0206;
  private const uint WM_MBUTTONDOWN = 0x0207;
  private const uint WM_MBUTTONUP = 0x0208;
  private const uint WM_MBUTTONDBLCLK = 0x0209;
  private const int STARTF_USESHOWWINDOW = 0x00000001;
  private const uint CREATE_UNICODE_ENVIRONMENT = 0x00000400;

  public static void EnableDpiV2() {
    try { SetProcessDPIAware(); } catch {}
    try { SetThreadDpiAwarenessContext(new IntPtr(-4)); } catch {}
  }

  public static string ReadTitle(IntPtr hWnd) {
    var sb = new StringBuilder(512);
    int len = GetWindowTextW(hWnd, sb, sb.Capacity);
    return len > 0 ? sb.ToString(0, len) : "";
  }

  public static uint GetCloakFlags(IntPtr hWnd) {
    uint flags = 0;
    int hr = DwmGetWindowAttribute(hWnd, DWMWA_CLOAKED, out flags, sizeof(uint));
    return hr == 0 ? flags : 0u;
  }

  public static RECT GetExtendedBounds(IntPtr hWnd) {
    RECT ext;
    int hr = DwmGetWindowAttribute(hWnd, DWMWA_EXTENDED_FRAME_BOUNDS, out ext, Marshal.SizeOf(typeof(RECT)));
    if (hr == 0 && (ext.Right - ext.Left) > 0 && (ext.Bottom - ext.Top) > 0) {
      return ext;
    }
    GetWindowRect(hWnd, out ext);
    return ext;
  }

  public static bool GetClientScreenBounds(IntPtr hWnd, out RECT screenRect) {
    screenRect = new RECT();
    RECT c;
    if (!GetClientRect(hWnd, out c)) return false;
    int cw = c.Right - c.Left;
    int ch = c.Bottom - c.Top;
    if (cw <= 0 || ch <= 0) return false;
    POINT origin = new POINT(0, 0);
    if (!ClientToScreen(hWnd, ref origin)) return false;
    screenRect.Left = origin.X;
    screenRect.Top = origin.Y;
    screenRect.Right = origin.X + cw;
    screenRect.Bottom = origin.Y + ch;
    return true;
  }

  public static void RestoreNoActivateIfMinimized(IntPtr hWnd) {
    if (IsIconic(hWnd)) {
      ShowWindow(hWnd, SW_SHOWNOACTIVATE);
      Thread.Sleep(140);
    }
  }

  public static IntPtr FindWindowByQuery(int targetPid, string titleSub) {
    EnableDpiV2();
    IntPtr best = IntPtr.Zero;
    long bestArea = -1;
    EnumWindows(delegate(IntPtr hWnd, IntPtr lParam) {
      if (!IsWindow(hWnd) || !IsWindowVisible(hWnd)) return true;
      uint pid = 0;
      GetWindowThreadProcessId(hWnd, out pid);
      if (targetPid > 0 && pid != (uint)targetPid) return true;
      if (GetCloakFlags(hWnd) != 0) return true;
      string title = ReadTitle(hWnd);
      if (!string.IsNullOrEmpty(titleSub) && title.IndexOf(titleSub, StringComparison.OrdinalIgnoreCase) < 0) {
        return true;
      }
      RECT ext = GetExtendedBounds(hWnd);
      long w = Math.Max(0, ext.Right - ext.Left);
      long h = Math.Max(0, ext.Bottom - ext.Top);
      long area = w * h;
      if (w >= 120 && h >= 90 && area > bestArea) {
        bestArea = area;
        best = hWnd;
      }
      return true;
    }, IntPtr.Zero);
    return best;
  }

  public static IntPtr ResolveDeepestChild(IntPtr rootHwnd, int clientX, int clientY, out int localX, out int localY) {
    localX = clientX;
    localY = clientY;
    if (rootHwnd == IntPtr.Zero) return IntPtr.Zero;
    POINT origin = new POINT(0, 0);
    if (!ClientToScreen(rootHwnd, ref origin)) return IntPtr.Zero;
    int screenX = origin.X + clientX;
    int screenY = origin.Y + clientY;

    IntPtr child = ChildWindowFromPointEx(rootHwnd, new POINT(clientX, clientY), CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
    if (child == IntPtr.Zero || child == rootHwnd) return rootHwnd;

    IntPtr current = child;
    for (int depth = 0; depth < 16; depth++) {
      POINT pt = new POINT(screenX, screenY);
      if (!ScreenToClient(current, ref pt)) return IntPtr.Zero;
      IntPtr sub = ChildWindowFromPointEx(current, pt, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
      if (sub == IntPtr.Zero || sub == current) {
        localX = pt.X;
        localY = pt.Y;
        return current;
      }
      current = sub;
    }
    POINT fin = new POINT(screenX, screenY);
    if (!ScreenToClient(current, ref fin)) return IntPtr.Zero;
    localX = fin.X;
    localY = fin.Y;
    return current;
  }

  public static IntPtr ResolvePrimaryRenderSurface(IntPtr rootHwnd) {
    RECT c;
    if (!GetClientRect(rootHwnd, out c)) return rootHwnd;
    int cx = Math.Max(1, (c.Right - c.Left) / 2);
    int cy = Math.Max(1, (c.Bottom - c.Top) / 2);
    int lx, ly;
    IntPtr leaf = ResolveDeepestChild(rootHwnd, cx, cy, out lx, out ly);
    return leaf != IntPtr.Zero ? leaf : rootHwnd;
  }

  public static void PrimeLocalMessageQueue(IntPtr rootHwnd, IntPtr leafHwnd) {
    PostMessageW(rootHwnd, WM_ACTIVATEAPP, new IntPtr(1), IntPtr.Zero);
    PostMessageW(rootHwnd, WM_ACTIVATE, new IntPtr(1), IntPtr.Zero);
    PostMessageW(leafHwnd, WM_SETFOCUS, IntPtr.Zero, IntPtr.Zero);
    Thread.Sleep(15);
  }

  private static IntPtr PackCoords(int x, int y) {
    int packed = ((y & 0xFFFF) << 16) | (x & 0xFFFF);
    return new IntPtr(packed);
  }

  private static bool TryPackCoords(int x, int y, out IntPtr packed, out string err) {
    if (x < short.MinValue || x > short.MaxValue || y < short.MinValue || y > short.MaxValue) {
      packed = IntPtr.Zero;
      err = "Client coordinates (" + x + "," + y + ") exceed signed 16-bit Win32 lParam bounds.";
      return false;
    }
    packed = PackCoords(x, y);
    err = null;
    return true;
  }

  public static bool ClickClient(
    IntPtr rootHwnd,
    int x,
    int y,
    string button,
    int clickCount,
    int holdMs,
    bool primeQueue,
    out IntPtr leafHwnd,
    out string err
  ) {
    EnableDpiV2();
    err = null;
    leafHwnd = rootHwnd;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    RestoreNoActivateIfMinimized(rootHwnd);

    int lx, ly;
    leafHwnd = ResolveDeepestChild(rootHwnd, x, y, out lx, out ly);
    if (leafHwnd == IntPtr.Zero) { err = "Coordinate transformation failed for ClickClient."; return false; }
    if (primeQueue) PrimeLocalMessageQueue(rootHwnd, leafHwnd);

    uint wmDown = WM_LBUTTONDOWN, wmUp = WM_LBUTTONUP, wmDbl = WM_LBUTTONDBLCLK, mk = 1;
    if (string.Equals(button, "right", StringComparison.OrdinalIgnoreCase)) {
      wmDown = WM_RBUTTONDOWN; wmUp = WM_RBUTTONUP; wmDbl = WM_RBUTTONDBLCLK; mk = 2;
    }
    else if (string.Equals(button, "middle", StringComparison.OrdinalIgnoreCase)) {
      wmDown = WM_MBUTTONDOWN; wmUp = WM_MBUTTONUP; wmDbl = WM_MBUTTONDBLCLK; mk = 0x10;
    }

    IntPtr lp;
    if (!TryPackCoords(lx, ly, out lp, out err)) return false;
    PostMessageW(leafHwnd, WM_MOUSEMOVE, IntPtr.Zero, lp);
    Thread.Sleep(25);
    int count = Math.Max(1, Math.Min(2, clickCount));
    for (int i = 0; i < count; i++) {
      uint downMsg = (i == 1) ? wmDbl : wmDown;
      if (!PostMessageW(leafHwnd, downMsg, new IntPtr((int)mk), lp)) {
        err = "PostMessageW mouse-down failed: " + Marshal.GetLastWin32Error();
        return false;
      }
      Thread.Sleep(Math.Max(15, holdMs));
      if (!PostMessageW(leafHwnd, wmUp, IntPtr.Zero, lp)) {
        err = "PostMessageW mouse-up failed: " + Marshal.GetLastWin32Error();
        return false;
      }
      if (i == 0 && count == 2) Thread.Sleep(45);
    }
    return true;
  }

  public static bool DragClient(
    IntPtr rootHwnd,
    int fromX,
    int fromY,
    int toX,
    int toY,
    int steps,
    int durationMs,
    int holdMs,
    out IntPtr leafHwnd,
    out string err
  ) {
    EnableDpiV2();
    err = null;
    leafHwnd = rootHwnd;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    RestoreNoActivateIfMinimized(rootHwnd);

    int lfx, lfy;
    leafHwnd = ResolveDeepestChild(rootHwnd, fromX, fromY, out lfx, out lfy);
    if (leafHwnd == IntPtr.Zero) { err = "Coordinate transformation failed for DragClient start."; return false; }
    POINT origin = new POINT(0, 0);
    if (!ClientToScreen(rootHwnd, ref origin)) { err = "ClientToScreen failed in DragClient."; return false; }
    POINT endPt = new POINT(origin.X + toX, origin.Y + toY);
    if (!ScreenToClient(leafHwnd, ref endPt)) { err = "ScreenToClient failed in DragClient."; return false; }

    IntPtr startLp, endLp;
    if (!TryPackCoords(lfx, lfy, out startLp, out err)) return false;
    if (!TryPackCoords(endPt.X, endPt.Y, out endLp, out err)) return false;

    PostMessageW(leafHwnd, WM_MOUSEMOVE, IntPtr.Zero, startLp);
    Thread.Sleep(20);
    if (!PostMessageW(leafHwnd, WM_LBUTTONDOWN, new IntPtr(1), startLp)) {
      err = "PostMessageW drag down failed.";
      return false;
    }
    IntPtr lastMoveLp = endLp;
    try {
      Thread.Sleep(Math.Max(15, holdMs));
      int n = Math.Max(2, Math.Min(60, steps));
      int stepWait = Math.Max(5, durationMs / n);
      for (int i = 1; i <= n; i++) {
        int ix = (int)Math.Round(lfx + (endPt.X - lfx) * ((double)i / n));
        int iy = (int)Math.Round(lfy + (endPt.Y - lfy) * ((double)i / n));
        IntPtr stepLp;
        if (!TryPackCoords(ix, iy, out stepLp, out err)) return false;
        lastMoveLp = stepLp;
        if (!PostMessageW(leafHwnd, WM_MOUSEMOVE, new IntPtr(1), stepLp)) {
          err = "PostMessageW drag move failed at step " + i + ".";
          return false;
        }
        Thread.Sleep(stepWait);
      }
    }
    finally {
      if (!PostMessageW(leafHwnd, WM_LBUTTONUP, IntPtr.Zero, lastMoveLp)) {
        if (err == null) err = "PostMessageW drag WM_LBUTTONUP failed.";
      }
    }
    return err == null;
  }

  public static bool HoverClient(IntPtr rootHwnd, int x, int y, out IntPtr leafHwnd, out string err) {
    EnableDpiV2();
    err = null;
    leafHwnd = rootHwnd;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    int lx, ly;
    leafHwnd = ResolveDeepestChild(rootHwnd, x, y, out lx, out ly);
    if (leafHwnd == IntPtr.Zero) { err = "Coordinate transformation failed for HoverClient."; return false; }
    IntPtr lp;
    if (!TryPackCoords(lx, ly, out lp, out err)) return false;
    if (!PostMessageW(leafHwnd, WM_MOUSEMOVE, IntPtr.Zero, lp)) {
      err = "PostMessageW hover failed.";
      return false;
    }
    return true;
  }

  public static bool PostVirtualKey(
    IntPtr rootHwnd,
    int vk,
    bool isExtended,
    int repeat,
    int holdMs,
    int gapMs,
    bool primeQueue,
    out IntPtr leafHwnd,
    out string err
  ) {
    EnableDpiV2();
    err = null;
    leafHwnd = rootHwnd;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    RestoreNoActivateIfMinimized(rootHwnd);

    leafHwnd = ResolvePrimaryRenderSurface(rootHwnd);
    if (primeQueue) PrimeLocalMessageQueue(rootHwnd, leafHwnd);

    uint scan = MapVirtualKey((uint)vk, 0);
    uint extBit = isExtended ? (1u << 24) : 0u;
    uint downL = 1u | (scan << 16) | extBit;
    uint upL = downL | (1u << 30) | (1u << 31);

    int count = Math.Max(1, Math.Min(8, repeat));
    for (int i = 0; i < count; i++) {
      if (!PostMessageW(leafHwnd, WM_KEYDOWN, new IntPtr(vk), new IntPtr(unchecked((int)downL)))) {
        err = "PostMessageW WM_KEYDOWN failed: " + Marshal.GetLastWin32Error();
        return false;
      }
      Thread.Sleep(Math.Max(20, holdMs));
      if (!PostMessageW(leafHwnd, WM_KEYUP, new IntPtr(vk), new IntPtr(unchecked((int)upL)))) {
        err = "PostMessageW WM_KEYUP failed: " + Marshal.GetLastWin32Error();
        return false;
      }
      if (i < count - 1) Thread.Sleep(Math.Max(25, gapMs));
    }
    return true;
  }

  public static bool PostTextChars(
    IntPtr rootHwnd,
    string text,
    bool submit,
    bool primeQueue,
    out IntPtr leafHwnd,
    out string err
  ) {
    EnableDpiV2();
    err = null;
    leafHwnd = rootHwnd;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    RestoreNoActivateIfMinimized(rootHwnd);

    leafHwnd = ResolvePrimaryRenderSurface(rootHwnd);
    if (primeQueue) PrimeLocalMessageQueue(rootHwnd, leafHwnd);

    if (!string.IsNullOrEmpty(text)) {
      foreach (char ch in text) {
        if (!PostMessageW(leafHwnd, WM_CHAR, new IntPtr((int)ch), new IntPtr(1))) {
          err = "PostMessageW WM_CHAR failed: " + Marshal.GetLastWin32Error();
          return false;
        }
        Thread.Sleep(12);
      }
    }
    if (submit) {
      string enterErr;
      IntPtr unusedLeaf;
      return PostVirtualKey(rootHwnd, 0x0D, false, 1, 35, 20, false, out unusedLeaf, out enterErr);
    }
    return true;
  }

  public static bool PostMenuCommand(IntPtr rootHwnd, int[] menuPath, int explicitCommandId, out uint resolvedCmdId, out string err) {
    resolvedCmdId = 0;
    err = null;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return false; }
    if (explicitCommandId > 0) {
      resolvedCmdId = (uint)explicitCommandId;
    }
    else {
      if (menuPath == null || menuPath.Length == 0) {
        err = "Either commandId or menuPath is required.";
        return false;
      }
      IntPtr menu = GetMenu(rootHwnd);
      if (menu == IntPtr.Zero) {
        IntPtr leaf = ResolvePrimaryRenderSurface(rootHwnd);
        PostMessageW(leaf, WM_MOUSEMOVE, new IntPtr(1), PackCoords(64, 64));
        Thread.Sleep(90);
        menu = GetMenu(rootHwnd);
      }
      if (menu == IntPtr.Zero) {
        err = "Target window has no Win32 HMENU.";
        return false;
      }
      IntPtr cur = menu;
      for (int i = 0; i < menuPath.Length - 1; i++) {
        cur = GetSubMenu(cur, menuPath[i]);
        if (cur == IntPtr.Zero) {
          err = "SubMenu not found at depth " + i;
          return false;
        }
      }
      uint cmd = GetMenuItemID(cur, menuPath[menuPath.Length - 1]);
      if (cmd == 0 || cmd == uint.MaxValue) {
        err = "MenuItemID could not be resolved.";
        return false;
      }
      resolvedCmdId = cmd;
    }
    if (!PostMessageW(rootHwnd, WM_COMMAND, new IntPtr((long)resolvedCmdId), IntPtr.Zero)) {
      err = "PostMessageW WM_COMMAND failed.";
      return false;
    }
    return true;
  }

  private static bool HasVisiblePixels(Bitmap bmp, int x0, int y0, int rw, int rh) {
    int maxX = Math.Min(bmp.Width - 1, x0 + rw - 1);
    int maxY = Math.Min(bmp.Height - 1, y0 + rh - 1);
    int startX = Math.Max(0, x0);
    int startY = Math.Max(0, y0);
    if (maxX <= startX || maxY <= startY) return false;
    int stepX = Math.Max(1, (maxX - startX) / 8);
    int stepY = Math.Max(1, (maxY - startY) / 8);
    int minLum = 255;
    int maxLum = 0;
    bool hasNonBlankColor = false;
    for (int y = startY; y <= maxY; y += stepY) {
      for (int x = startX; x <= maxX; x += stepX) {
        Color c = bmp.GetPixel(x, y);
        int lum = (int)(0.299 * c.R + 0.587 * c.G + 0.114 * c.B);
        if (lum < minLum) minLum = lum;
        if (lum > maxLum) maxLum = lum;
        bool isNearBlack = c.R <= 2 && c.G <= 2 && c.B <= 2;
        bool isNearWhite = c.R >= 253 && c.G >= 253 && c.B >= 253;
        if (!isNearBlack && !isNearWhite) hasNonBlankColor = true;
      }
    }
    return hasNonBlankColor || (maxLum - minLum >= 6);
  }

  private static HashSet<long> PrintWindowVerifiedHwnds = new HashSet<long>();
  private static int CaptureCallSeq = 0;

  private static bool IsWindowOccludedByHigherZOrder(IntPtr targetHwnd) {
    RECT targetRect;
    if (!GetClientScreenBounds(targetHwnd, out targetRect)) return false;
    bool seenTarget = false;
    bool occluded = false;
    EnumWindows(delegate(IntPtr hWnd, IntPtr lParam) {
      if (hWnd == targetHwnd) {
        seenTarget = true;
        return false;
      }
      if (seenTarget) return false;
      if (!IsWindow(hWnd) || !IsWindowVisible(hWnd) || IsIconic(hWnd)) return true;
      if (GetCloakFlags(hWnd) != 0) return true;
      RECT other = GetExtendedBounds(hWnd);
      int ow = other.Right - other.Left;
      int oh = other.Bottom - other.Top;
      if (ow < 32 || oh < 32) return true;
      bool intersects = other.Left < targetRect.Right
        && other.Right > targetRect.Left
        && other.Top < targetRect.Bottom
        && other.Bottom > targetRect.Top;
      if (intersects) {
        occluded = true;
        return false;
      }
      return true;
    }, IntPtr.Zero);
    return occluded;
  }

  public static string CaptureClientPngBase64(
    IntPtr rootHwnd,
    out int outW,
    out int outH,
    out bool cropApplied,
    out string backend,
    out string err
  ) {
    EnableDpiV2();
    outW = 0;
    outH = 0;
    cropApplied = false;
    backend = "win32-printwindow-client";
    err = null;
    if (!IsWindow(rootHwnd)) { err = "Invalid target window handle."; return null; }
    RestoreNoActivateIfMinimized(rootHwnd);

    RECT ext = GetExtendedBounds(rootHwnd);
    RECT cli;
    if (!GetClientRect(rootHwnd, out cli)) { err = "GetClientRect failed."; return null; }
    int rootW = cli.Right - cli.Left;
    int rootH = cli.Bottom - cli.Top;
    if (rootW <= 0 || rootH <= 0 || rootW > 8192 || rootH > 8192) { err = "Target client area is empty or out of bounds."; return null; }
    outW = rootW;
    outH = rootH;
    int extW = Math.Max(0, ext.Right - ext.Left);
    int extH = Math.Max(0, ext.Bottom - ext.Top);
    cropApplied = (extW > rootW) || (extH > rootH);

    if ((++CaptureCallSeq & 31) == 0) {
      try {
        GCSettings.LargeObjectHeapCompactionMode = GCLargeObjectHeapCompactionMode.CompactOnce;
        GC.Collect(2, GCCollectionMode.Forced, true, true);
        GC.WaitForPendingFinalizers();
      }
      catch {}
    }

    long rootKey = rootHwnd.ToInt64();
    using (var bmp = new Bitmap(rootW, rootH, PixelFormat.Format32bppArgb)) {
      using (var g = Graphics.FromImage(bmp)) {
        IntPtr hdc = IntPtr.Zero;
        try {
          hdc = g.GetHdc();
          PrintWindow(rootHwnd, hdc, 3u /* PW_CLIENTONLY | PW_RENDERFULLCONTENT */);
        }
        finally {
          if (hdc != IntPtr.Zero) g.ReleaseHdc(hdc);
        }
      }

      bool rootHasVisible = HasVisiblePixels(bmp, 0, 0, rootW, rootH);
      if (rootHasVisible) {
        PrintWindowVerifiedHwnds.Add(rootKey);
      }
      bool allowBitBltFallback = !PrintWindowVerifiedHwnds.Contains(rootKey) && !IsWindowOccludedByHigherZOrder(rootHwnd);

      IntPtr leaf = ResolvePrimaryRenderSurface(rootHwnd);
      if (leaf != IntPtr.Zero && leaf != rootHwnd && IsWindow(leaf)) {
        RECT leafRc;
        if (GetClientRect(leaf, out leafRc)) {
          int lw = leafRc.Right - leafRc.Left;
          int lh = leafRc.Bottom - leafRc.Top;
          if (lw >= (int)(rootW * 0.75) && lh >= (int)(rootH * 0.75) && !rootHasVisible) {
            POINT rootOrigin = new POINT(0, 0);
            POINT leafOrigin = new POINT(0, 0);
            ClientToScreen(rootHwnd, ref rootOrigin);
            ClientToScreen(leaf, ref leafOrigin);
            int ox = leafOrigin.X - rootOrigin.X;
            int oy = leafOrigin.Y - rootOrigin.Y;
            using (var leafBmp = new Bitmap(lw, lh, PixelFormat.Format32bppArgb)) {
              using (var lg = Graphics.FromImage(leafBmp)) {
                IntPtr lhdc = lg.GetHdc();
                PrintWindow(leaf, lhdc, 2u /* PW_RENDERFULLCONTENT */);
                lg.ReleaseHdc(lhdc);
              }
              if (HasVisiblePixels(leafBmp, 0, 0, lw, lh)) {
                PrintWindowVerifiedHwnds.Add(rootKey);
                backend = "win32-child-printwindow-client";
              }
              else if (allowBitBltFallback) {
                using (var lg = Graphics.FromImage(leafBmp)) {
                  IntPtr lhdc = lg.GetHdc();
                  IntPtr srcDc = GetDC(leaf);
                  if (srcDc != IntPtr.Zero) {
                    BitBlt(lhdc, 0, 0, lw, lh, srcDc, 0, 0, 0x00CC0020);
                    ReleaseDC(leaf, srcDc);
                    backend = "win32-child-bitblt-client";
                  }
                  lg.ReleaseHdc(lhdc);
                }
              }
              using (var g = Graphics.FromImage(bmp)) {
                g.DrawImageUnscaled(leafBmp, ox, oy);
              }
            }
          }
        }
      }
      else if (!rootHasVisible && allowBitBltFallback) {
        using (var g = Graphics.FromImage(bmp)) {
          IntPtr hdc = g.GetHdc();
          IntPtr srcDc = GetDC(rootHwnd);
          if (srcDc != IntPtr.Zero) {
            BitBlt(hdc, 0, 0, rootW, rootH, srcDc, 0, 0, 0x00CC0020);
            ReleaseDC(rootHwnd, srcDc);
            backend = "win32-bitblt-client";
          }
          g.ReleaseHdc(hdc);
        }
      }

      using (var ms = new MemoryStream()) {
        bmp.Save(ms, ImageFormat.Png);
        return Convert.ToBase64String(ms.ToArray());
      }
    }
  }

  public static uint LaunchNoActivate(string exePath, string args, string workDir, Dictionary<string, string> extraEnv, out string err) {
    err = null;
    var si = new STARTUPINFOW();
    si.cb = Marshal.SizeOf(typeof(STARTUPINFOW));
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = (short)SW_SHOWNOACTIVATE;

    var cmdBuilder = new StringBuilder();
    cmdBuilder.Append('"').Append(exePath).Append('"');
    if (!string.IsNullOrWhiteSpace(args)) {
      cmdBuilder.Append(' ').Append(args);
    }

    IntPtr envPtr = IntPtr.Zero;
    try {
      if (extraEnv != null && extraEnv.Count > 0) {
        var merged = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (System.Collections.DictionaryEntry de in Environment.GetEnvironmentVariables()) {
          string k = Convert.ToString(de.Key);
          if (!string.IsNullOrEmpty(k)) merged[k] = Convert.ToString(de.Value) ?? "";
        }
        foreach (var kv in extraEnv) {
          merged[kv.Key] = kv.Value ?? "";
        }
        var envSb = new StringBuilder();
        foreach (var kv in merged) {
          envSb.Append(kv.Key).Append('=').Append(kv.Value).Append('\0');
        }
        envSb.Append('\0');
        byte[] unicodeBytes = Encoding.Unicode.GetBytes(envSb.ToString());
        envPtr = Marshal.AllocHGlobal(unicodeBytes.Length);
        Marshal.Copy(unicodeBytes, 0, envPtr, unicodeBytes.Length);
      }

      PROCESS_INFORMATION pi;
      uint flags = envPtr != IntPtr.Zero ? CREATE_UNICODE_ENVIRONMENT : 0u;
      bool ok = CreateProcessW(
        null,
        cmdBuilder,
        IntPtr.Zero,
        IntPtr.Zero,
        false,
        flags,
        envPtr,
        string.IsNullOrWhiteSpace(workDir) ? null : workDir,
        ref si,
        out pi);
      if (!ok) {
        err = "CreateProcessW failed with error " + Marshal.GetLastWin32Error();
        return 0;
      }
      if (pi.hThread != IntPtr.Zero) CloseHandle(pi.hThread);
      if (pi.hProcess != IntPtr.Zero) CloseHandle(pi.hProcess);
      return pi.dwProcessId;
    }
    finally {
      if (envPtr != IntPtr.Zero) Marshal.FreeHGlobal(envPtr);
    }
  }

  // Per-PID CoreAudio session muting (ISimpleAudioVolume) — never touches system master volume
  [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
  private class MMDeviceEnumeratorCom {}

  [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IMMDeviceEnumerator {
    int EnumAudioEndpoints(int dataFlow, uint stateMask, out IMMDeviceCollection devices);
  }

  [ComImport, Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IMMDeviceCollection {
    int GetCount(out uint count);
    int Item(uint index, out IMMDevice device);
  }

  [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IMMDevice {
    int Activate(ref Guid iid, uint clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
  }

  [ComImport, Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IAudioSessionManager2 {
    int GetAudioSessionControl(IntPtr guid, uint flags, out IntPtr ctrl);
    int GetSimpleAudioVolume(IntPtr guid, uint flags, out IntPtr vol);
    int GetSessionEnumerator(out IAudioSessionEnumerator enumerator);
  }

  [ComImport, Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IAudioSessionEnumerator {
    int GetCount(out int count);
    int GetSession(int index, [MarshalAs(UnmanagedType.IUnknown)] out object session);
  }

  [ComImport, Guid("BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface IAudioSessionControl2 {
    int GetState(out int state);
    int GetDisplayName(out IntPtr name);
    int SetDisplayName(IntPtr name, IntPtr ctx);
    int GetIconPath(out IntPtr path);
    int SetIconPath(IntPtr path, IntPtr ctx);
    int GetGroupingParam(out Guid guid);
    int SetGroupingParam(ref Guid guid, IntPtr ctx);
    int RegisterAudioSessionNotification(IntPtr client);
    int UnregisterAudioSessionNotification(IntPtr client);
    int GetSessionIdentifier(out IntPtr id);
    int GetSessionInstanceIdentifier(out IntPtr id);
    int GetProcessId(out uint pid);
  }

  [ComImport, Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  private interface ISimpleAudioVolume {
    int SetMasterVolume(float level, ref Guid eventContext);
    int GetMasterVolume(out float level);
    int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, ref Guid eventContext);
    int GetMute([MarshalAs(UnmanagedType.Bool)] out bool bMute);
  }

  public static int MuteProcessSessions(uint targetPid) {
    if (targetPid == 0) return 0;
    int muted = 0;
    IMMDeviceEnumerator enumerator = null;
    IMMDeviceCollection devices = null;
    try {
      enumerator = (IMMDeviceEnumerator)new MMDeviceEnumeratorCom();
      if (enumerator.EnumAudioEndpoints(0 /* eRender */, 1 /* DEVICE_STATE_ACTIVE */, out devices) != 0 || devices == null) {
        return 0;
      }
      uint devCount = 0;
      devices.GetCount(out devCount);
      Guid mgrGuid = typeof(IAudioSessionManager2).GUID;
      for (uint d = 0; d < devCount; d++) {
        IMMDevice dev = null;
        object mgrObj = null;
        IAudioSessionEnumerator sessEnum = null;
        try {
          if (devices.Item(d, out dev) != 0 || dev == null) continue;
          if (dev.Activate(ref mgrGuid, 23, IntPtr.Zero, out mgrObj) != 0 || mgrObj == null) continue;
          var mgr = (IAudioSessionManager2)mgrObj;
          if (mgr.GetSessionEnumerator(out sessEnum) != 0 || sessEnum == null) continue;
          int sessCount = 0;
          sessEnum.GetCount(out sessCount);
          for (int s = 0; s < sessCount; s++) {
            object sessObj = null;
            try {
              if (sessEnum.GetSession(s, out sessObj) != 0 || sessObj == null) continue;
              var ctrl2 = sessObj as IAudioSessionControl2;
              if (ctrl2 == null) continue;
              uint pid = 0;
              ctrl2.GetProcessId(out pid);
              if (pid == targetPid) {
                var vol = sessObj as ISimpleAudioVolume;
                if (vol != null) {
                  Guid ctx = Guid.Empty;
                  vol.SetMasterVolume(0.0f, ref ctx);
                  vol.SetMute(true, ref ctx);
                  muted++;
                }
              }
            }
            finally {
              if (sessObj != null) Marshal.ReleaseComObject(sessObj);
            }
          }
        }
        finally {
          if (sessEnum != null) Marshal.ReleaseComObject(sessEnum);
          if (mgrObj != null) Marshal.ReleaseComObject(mgrObj);
          if (dev != null) Marshal.ReleaseComObject(dev);
        }
      }
    }
    catch {}
    finally {
      if (devices != null) Marshal.ReleaseComObject(devices);
      if (enumerator != null) Marshal.ReleaseComObject(enumerator);
    }
    return muted;
  }
}
"@

[AiriWin32BgDaemon]::EnableDpiV2()
[Console]::Out.WriteLine((@{ ok = $true; ready = $true } | ConvertTo-Json -Compress))
[Console]::Out.Flush()

function Resolve-HwndFromString([string]$raw) {
  if ([string]::IsNullOrWhiteSpace($raw)) { return [IntPtr]::Zero }
  $t = $raw.Trim()
  if ($t.StartsWith('0x', [StringComparison]::OrdinalIgnoreCase)) {
    return [IntPtr]::new([Convert]::ToInt64($t.Substring(2), 16))
  }
  return [IntPtr]::new([Convert]::ToInt64($t, 10))
}

while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ([string]::IsNullOrWhiteSpace($line)) { continue }
  $reqId = $null
  try {
    $req = $line | ConvertFrom-Json
    $reqId = $req.requestId
    $op = [string]$req.op
    [AiriWin32BgDaemon]::EnableDpiV2()

    if ($op -eq 'ping') {
      $resp = @{ requestId = $reqId; ok = $true; action = 'ping' }
    }
    elseif ($op -eq 'inspect_window') {
      $explicitHwnd = Resolve-HwndFromString ([string]$req.windowId)
      $qPid = if ($null -ne $req.processId) { [int]$req.processId } else { 0 }
      $qTitle = if ($null -ne $req.titleIncludes) { [string]$req.titleIncludes } else { '' }
      $hwnd = $explicitHwnd
      if ($hwnd -eq [IntPtr]::Zero) {
        $hwnd = [AiriWin32BgDaemon]::FindWindowByQuery($qPid, $qTitle)
      }
      if ($hwnd -eq [IntPtr]::Zero -or -not [AiriWin32BgDaemon]::IsWindow($hwnd)) {
        $resp = @{ requestId = $reqId; ok = $false; isWindow = $false; message = 'Target window was not found.' }
      }
      else {
        [uint32]$ownerPid = 0
        [AiriWin32BgDaemon]::GetWindowThreadProcessId($hwnd, [ref]$ownerPid) | Out-Null
        if ($explicitHwnd -ne [IntPtr]::Zero -and $qPid -gt 0 -and $ownerPid -ne [uint32]$qPid) {
          $resp = @{
            requestId = $reqId
            ok = $false
            isWindow = $false
            message = "Target HWND $($hwnd.ToInt64()) belongs to PID $ownerPid, expected $qPid."
          }
        }
        else {
          if ($req.restoreMinimizedNoActivate -ne $false) {
            [AiriWin32BgDaemon]::RestoreNoActivateIfMinimized($hwnd)
          }
        $ext = [AiriWin32BgDaemon]::GetExtendedBounds($hwnd)
        $cliRect = New-Object AiriWin32BgDaemon+RECT
        $hasCli = [AiriWin32BgDaemon]::GetClientScreenBounds($hwnd, [ref]$cliRect)
        $cloak = [AiriWin32BgDaemon]::GetCloakFlags($hwnd)
        $fg = [AiriWin32BgDaemon]::GetForegroundWindow()
        $cur = New-Object AiriWin32BgDaemon+POINT
        [AiriWin32BgDaemon]::GetCursorPos([ref]$cur) | Out-Null
        $resp = @{
          requestId = $reqId
          ok = $true
          windowId = $hwnd.ToInt64().ToString()
          processId = [int]$ownerPid
          title = [AiriWin32BgDaemon]::ReadTitle($hwnd)
          isWindow = $true
          isVisible = [AiriWin32BgDaemon]::IsWindowVisible($hwnd)
          isMinimized = [AiriWin32BgDaemon]::IsIconic($hwnd)
          isCloaked = ($cloak -ne 0)
          cloakFlags = [int]$cloak
          foregroundWindowId = $fg.ToInt64().ToString()
          cursorX = $cur.X
          cursorY = $cur.Y
          extendedBounds = @{
            left = $ext.Left
            top = $ext.Top
            width = [Math]::Max(0, $ext.Right - $ext.Left)
            height = [Math]::Max(0, $ext.Bottom - $ext.Top)
          }
          clientScreenBounds = if ($hasCli) {
            @{
              left = $cliRect.Left
              top = $cliRect.Top
              width = [Math]::Max(0, $cliRect.Right - $cliRect.Left)
              height = [Math]::Max(0, $cliRect.Bottom - $cliRect.Top)
            }
          } else { $null }
        }
        }
      }
    }
    elseif ($op -eq 'mute_process') {
      $targetPid = [uint32][int]$req.processId
      $count = [AiriWin32BgDaemon]::MuteProcessSessions($targetPid)
      $resp = @{ requestId = $reqId; ok = $true; action = 'mute_process'; mutedSessions = $count }
    }
    elseif ($op -eq 'capture_client_surface') {
      $hwnd = Resolve-HwndFromString ([string]$req.windowId)
      $capW = 0
      $capH = 0
      $cropApp = $false
      $capBackend = $null
      $capErr = $null
      $b64 = [AiriWin32BgDaemon]::CaptureClientPngBase64($hwnd, [ref]$capW, [ref]$capH, [ref]$cropApp, [ref]$capBackend, [ref]$capErr)
      $resp = @{
        requestId = $reqId
        ok = (-not [string]::IsNullOrEmpty($b64))
        action = 'capture_client_surface'
        imageBase64 = $b64
        width = $capW
        height = $capH
        clientCropApplied = [bool]$cropApp
        captureBackend = $capBackend
        message = $capErr
      }
      [Console]::Out.WriteLine(($resp | ConvertTo-Json -Compress -Depth 6))
      [Console]::Out.Flush()
      $b64 = $null
      $resp = $null
      continue
    }
    elseif ($op -eq 'launch_no_activate') {
      $envDict = New-Object 'System.Collections.Generic.Dictionary[string,string]'
      if ($null -ne $req.env) {
        foreach ($prop in $req.env.PSObject.Properties) {
          $envDict[$prop.Name] = [string]$prop.Value
        }
      }
      $launchErr = $null
      $pidOut = [AiriWin32BgDaemon]::LaunchNoActivate(
        [string]$req.executablePath,
        [string]$req.args,
        [string]$req.workingDirectory,
        $envDict,
        [ref]$launchErr
      )
      $resp = @{
        requestId = $reqId
        ok = ($pidOut -gt 0)
        action = 'launch_no_activate'
        launchedProcessId = [int]$pidOut
        message = $launchErr
      }
    }
    else {
      $hwnd = Resolve-HwndFromString ([string]$req.windowId)
      $fgBefore = [AiriWin32BgDaemon]::GetForegroundWindow()
      $curBefore = New-Object AiriWin32BgDaemon+POINT
      [AiriWin32BgDaemon]::GetCursorPos([ref]$curBefore) | Out-Null

      $leaf = $hwnd
      $errMsg = $null
      $okAct = $false
      $cmdIdOut = [uint32]0

      if ($op -eq 'click') {
        $btn = if ($req.button) { [string]$req.button } else { 'left' }
        $cnt = if ($req.clickCount) { [int]$req.clickCount } else { 1 }
        $hold = if ($req.holdMs) { [int]$req.holdMs } else { 45 }
        $prime = ($req.primeLocalQueue -ne $false)
        $okAct = [AiriWin32BgDaemon]::ClickClient($hwnd, [int]$req.x, [int]$req.y, $btn, $cnt, $hold, $prime, [ref]$leaf, [ref]$errMsg)
      }
      elseif ($op -eq 'drag') {
        $steps = if ($req.steps) { [int]$req.steps } else { 18 }
        $dur = if ($req.durationMs) { [int]$req.durationMs } else { 320 }
        $hold = if ($req.holdMs) { [int]$req.holdMs } else { 45 }
        $okAct = [AiriWin32BgDaemon]::DragClient($hwnd, [int]$req.fromX, [int]$req.fromY, [int]$req.toX, [int]$req.toY, $steps, $dur, $hold, [ref]$leaf, [ref]$errMsg)
      }
      elseif ($op -eq 'hover') {
        $okAct = [AiriWin32BgDaemon]::HoverClient($hwnd, [int]$req.x, [int]$req.y, [ref]$leaf, [ref]$errMsg)
      }
      elseif ($op -eq 'press_key') {
        $rep = if ($req.repeat) { [int]$req.repeat } else { 1 }
        $hold = if ($req.holdMs) { [int]$req.holdMs } else { 65 }
        $gap = if ($req.gapMs) { [int]$req.gapMs } else { 90 }
        $prime = ($req.primeLocalQueue -ne $false)
        $okAct = [AiriWin32BgDaemon]::PostVirtualKey($hwnd, [int]$req.vk, [bool]$req.isExtended, $rep, $hold, $gap, $prime, [ref]$leaf, [ref]$errMsg)
      }
      elseif ($op -eq 'type') {
        $prime = ($req.primeLocalQueue -ne $false)
        $okAct = [AiriWin32BgDaemon]::PostTextChars($hwnd, [string]$req.text, [bool]$req.submit, $prime, [ref]$leaf, [ref]$errMsg)
      }
      elseif ($op -eq 'send_menu_command') {
        $pathArr = if ($null -ne $req.menuPath) { @($req.menuPath | ForEach-Object { [int]$_ }) } else { @() }
        $expCmd = if ($null -ne $req.commandId) { [int]$req.commandId } else { 0 }
        $okAct = [AiriWin32BgDaemon]::PostMenuCommand($hwnd, [int[]]$pathArr, $expCmd, [ref]$cmdIdOut, [ref]$errMsg)
      }
      else {
        $errMsg = "Unsupported daemon op: $op"
      }

      $fgAfter = [AiriWin32BgDaemon]::GetForegroundWindow()
      $curAfter = New-Object AiriWin32BgDaemon+POINT
      [AiriWin32BgDaemon]::GetCursorPos([ref]$curAfter) | Out-Null
      $stolen = ($fgBefore -ne [IntPtr]::Zero) -and ($fgBefore -ne $hwnd) -and ($fgAfter -eq $hwnd)
      $moved = ($curBefore.X -ne $curAfter.X) -or ($curBefore.Y -ne $curAfter.Y)

      $resp = @{
        requestId = $reqId
        ok = $okAct
        action = $op
        windowId = $hwnd.ToInt64().ToString()
        resolvedChildWindowId = $leaf.ToInt64().ToString()
        foregroundBefore = $fgBefore.ToInt64().ToString()
        foregroundAfter = $fgAfter.ToInt64().ToString()
        foregroundStolen = [bool]$stolen
        cursorBeforeX = $curBefore.X
        cursorBeforeY = $curBefore.Y
        cursorAfterX = $curAfter.X
        cursorAfterY = $curAfter.Y
        cursorMoved = [bool]$moved
        commandId = [int]$cmdIdOut
        message = $errMsg
      }
    }
  }
  catch {
    $resp = @{
      requestId = $reqId
      ok = $false
      action = 'exception'
      message = $_.Exception.Message
    }
  }
  [Console]::Out.WriteLine(($resp | ConvertTo-Json -Compress -Depth 6))
  [Console]::Out.Flush()
}
`

export function createWin32BackgroundInputChannel(options: {
  keyMap?: Readonly<Record<string, string>>
  startTimeoutMs?: number
  commandTimeoutMs?: number
  spawnProcess?: typeof spawn
} = {}): Win32BackgroundInputChannel {
  const startTimeoutMs = options.startTimeoutMs ?? 15000
  const commandTimeoutMs = options.commandTimeoutMs ?? 30000
  const spawnFn = options.spawnProcess ?? spawn

  let disposed = false
  let child: ChildProcessWithoutNullStreams | undefined
  let lineReader: ReadlineInterface | undefined
  let tempDir: string | undefined
  let readyPromise: Promise<void> | undefined
  let reqSeq = 0
  const pending = new Map<string, {
    resolve: (val: Record<string, unknown>) => void
    reject: (err: Error) => void
    timer: NodeJS.Timeout
  }>()

  const recycleDaemon = () => {
    const proc = child
    const activeReader = lineReader
    const activeTempDir = tempDir
    child = undefined
    readyPromise = undefined
    lineReader = undefined
    tempDir = undefined
    activeReader?.close()
    proc?.kill()
    if (activeTempDir) {
      try {
        rmSync(activeTempDir, { recursive: true, force: true })
      }
      catch {
        // ignore temp cleanup failure
      }
    }
  }

  const dispose = () => {
    disposed = true
    recycleDaemon()
    for (const item of pending.values()) {
      clearTimeout(item.timer)
      item.reject(new Error('Win32 background input channel disposed'))
    }
    pending.clear()
  }

  const ensureDaemon = async (): Promise<ChildProcessWithoutNullStreams> => {
    if (disposed)
      throw new Error('Win32 background input channel has been disposed.')
    if (!options.spawnProcess && process.platform !== 'win32')
      throw new Error('Win32 background input daemon requires Windows platform.')
    if (child && !child.killed && readyPromise) {
      await readyPromise
      return child
    }

    const procTempDir = mkdtempSync(join(tmpdir(), 'airi-win32-bg-'))
    tempDir = procTempDir
    const scriptPath = join(procTempDir, 'bg-daemon.ps1')
    writeFileSync(scriptPath, WIN32_BACKGROUND_DAEMON_SCRIPT, { encoding: 'utf8' })

    let procStderrTail = ''
    const proc = spawnFn('powershell.exe', [
      '-NoProfile',
      '-NonInteractive',
      '-ExecutionPolicy',
      'Bypass',
      '-File',
      scriptPath,
    ], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    child = proc
    const rl = createInterface({ input: proc.stdout, crlfDelay: Infinity })
    lineReader = rl

    let resolveReady!: () => void
    let rejectReady!: (err: Error) => void
    let isReady = false
    const procReadyPromise = new Promise<void>((res, rej) => {
      resolveReady = res
      rejectReady = rej
    })
    readyPromise = procReadyPromise

    const cleanupInstanceTemp = () => {
      try {
        rmSync(procTempDir, { recursive: true, force: true })
      }
      catch {
        // ignore temp cleanup failure
      }
      if (tempDir === procTempDir)
        tempDir = undefined
    }

    const readyTimer = setTimeout(() => {
      if (!isReady) {
        rl.close()
        proc.kill()
        cleanupInstanceTemp()
        if (child === proc) {
          child = undefined
          readyPromise = undefined
          lineReader = undefined
        }
        rejectReady(new Error(`Win32 background daemon timed out starting (${startTimeoutMs}ms): ${procStderrTail}`))
      }
    }, startTimeoutMs)

    rl.on('line', (line) => {
      if (child !== proc)
        return
      const trimmed = line.trim()
      if (!trimmed)
        return
      let parsed: Record<string, unknown> | null
      try {
        parsed = JSON.parse(trimmed) as Record<string, unknown> | null
      }
      catch {
        return
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))
        return
      if (!isReady && parsed.ready === true) {
        isReady = true
        clearTimeout(readyTimer)
        resolveReady()
        return
      }
      const id = typeof parsed.requestId === 'string' ? parsed.requestId : undefined
      if (id && pending.has(id)) {
        const entry = pending.get(id)!
        pending.delete(id)
        clearTimeout(entry.timer)
        entry.resolve(parsed)
      }
    })

    proc.stderr.on('data', (chunk: Buffer) => {
      procStderrTail = `${procStderrTail}${chunk.toString('utf8')}`.slice(-4096)
    })
    proc.on('error', (err) => {
      clearTimeout(readyTimer)
      rl.close()
      cleanupInstanceTemp()
      if (!isReady)
        rejectReady(err)
      if (child !== proc)
        return
      child = undefined
      readyPromise = undefined
      lineReader = undefined
      for (const item of pending.values()) {
        clearTimeout(item.timer)
        item.reject(err)
      }
      pending.clear()
    })
    proc.on('close', (code) => {
      clearTimeout(readyTimer)
      rl.close()
      cleanupInstanceTemp()
      const err = new Error(`Win32 background daemon exited (${code}): ${procStderrTail.trim()}`)
      if (!isReady)
        rejectReady(err)
      if (child !== proc)
        return
      for (const item of pending.values()) {
        clearTimeout(item.timer)
        item.reject(err)
      }
      pending.clear()
      child = undefined
      readyPromise = undefined
      lineReader = undefined
    })

    await procReadyPromise
    return proc
  }

  const sendRequest = async (payload: Record<string, unknown>, timeoutOverrideMs?: number): Promise<Record<string, unknown>> => {
    const proc = await ensureDaemon()
    const requestId = `bg-${++reqSeq}`
    const timeoutMs = timeoutOverrideMs ?? commandTimeoutMs
    return await new Promise<Record<string, unknown>>((resolveReq, rejectReq) => {
      const timer = setTimeout(() => {
        pending.delete(requestId)
        if (pending.size === 0)
          recycleDaemon()
        rejectReq(new Error(`Win32 background daemon op "${String(payload.op)}" timed out after ${timeoutMs}ms`))
      }, timeoutMs)
      pending.set(requestId, { resolve: resolveReq, reject: rejectReq, timer })
      proc.stdin.write(`${JSON.stringify({ ...payload, requestId })}\n`, 'utf8', (err) => {
        if (!err)
          return
        pending.delete(requestId)
        clearTimeout(timer)
        rejectReq(err)
      })
    })
  }

  return {
    ping: async () => {
      const res = await sendRequest({ op: 'ping' })
      return { ok: Boolean(res.ok), message: typeof res.message === 'string' ? res.message : undefined }
    },
    inspectWindow: async (params) => {
      const res = await sendRequest({ op: 'inspect_window', ...params })
      return res as unknown as Win32InspectedWindowInfo
    },
    clickClientPoint: async (params) => {
      const res = await sendRequest({ op: 'click', ...params })
      return res as unknown as Win32ActionAuditReceipt
    },
    dragClientPoints: async (params) => {
      const timeout = Math.max(commandTimeoutMs, (params.durationMs ?? 320) + 5000)
      const res = await sendRequest({ op: 'drag', ...params }, timeout)
      return res as unknown as Win32ActionAuditReceipt
    },
    hoverClientPoint: async (params) => {
      const res = await sendRequest({ op: 'hover', ...params })
      return res as unknown as Win32ActionAuditReceipt
    },
    sendVirtualKey: async (params) => {
      const spec = resolveVirtualKeyToken(params.keyToken, options.keyMap)
      const repeat = Math.max(1, Math.min(8, Math.round(params.repeat ?? 1)))
      const holdMs = params.holdMs ?? 65
      const gapMs = params.gapMs ?? 90
      const timeout = Math.max(commandTimeoutMs, repeat * (holdMs + gapMs) + 4000)
      const res = await sendRequest({
        op: 'press_key',
        windowId: params.windowId,
        vk: spec.virtualKey,
        isExtended: spec.isExtended,
        repeat,
        holdMs,
        gapMs,
        primeLocalQueue: params.primeLocalQueue,
      }, timeout)
      return res as unknown as Win32ActionAuditReceipt
    },
    sendTextChars: async (params) => {
      const timeout = Math.max(commandTimeoutMs, params.text.length * 30 + 4000)
      const res = await sendRequest({ op: 'type', ...params }, timeout)
      return res as unknown as Win32ActionAuditReceipt
    },
    muteProcessAudio: async (params) => {
      const res = await sendRequest({ op: 'mute_process', processId: params.processId })
      return res as unknown as Win32ActionAuditReceipt
    },
    launchProcessNoActivate: async (params) => {
      const res = await sendRequest({ op: 'launch_no_activate', ...params })
      return res as unknown as Win32ActionAuditReceipt
    },
    sendMenuCommand: async (params) => {
      const res = await sendRequest({ op: 'send_menu_command', ...params })
      return res as unknown as Win32ActionAuditReceipt
    },
    captureClientSurface: async (params) => {
      if (reqSeq > 0 && reqSeq % 450 === 0 && pending.size === 0) {
        // Proactively recycle stateless PowerShell GDI+ helper during multi-hour marathons
        // so unmanaged GDI+ / LOH heap usage remains bounded well below OS process limits.
        recycleDaemon()
      }
      const res = await sendRequest({ op: 'capture_client_surface', windowId: params.windowId })
      if (!res.ok && pending.size === 0) {
        recycleDaemon()
      }
      return {
        ok: Boolean(res.ok),
        imageBase64: typeof res.imageBase64 === 'string' ? res.imageBase64 : undefined,
        width: typeof res.width === 'number' ? res.width : undefined,
        height: typeof res.height === 'number' ? res.height : undefined,
        clientCropApplied: Boolean(res.clientCropApplied),
        captureBackend: typeof res.captureBackend === 'string' ? res.captureBackend : undefined,
        message: typeof res.message === 'string' ? res.message : undefined,
      }
    },
    dispose,
  }
}

export async function invokeWin32OcrEndpoint(params: {
  ocrUrl: string
  pngBuffer: Buffer
  fullWidth: number
  fullHeight: number
  region?: [number, number, number, number]
}): Promise<{ lines: AtomicVisibleTextLine[], rawText: string, ocrOk: boolean }> {
  try {
    const sharp = loadWorkspaceSharp()
    let cropLeft = 0
    let cropTop = 0
    let targetBuf = params.pngBuffer
    if (params.region) {
      const [x1, y1, x2, y2] = params.region
      cropLeft = Math.max(0, Math.min(params.fullWidth - 2, Math.floor(x1 * params.fullWidth)))
      cropTop = Math.max(0, Math.min(params.fullHeight - 2, Math.floor(y1 * params.fullHeight)))
      const width = Math.max(4, Math.min(params.fullWidth - cropLeft, Math.ceil((x2 - x1) * params.fullWidth)))
      const height = Math.max(4, Math.min(params.fullHeight - cropTop, Math.ceil((y2 - y1) * params.fullHeight)))
      targetBuf = await sharp(params.pngBuffer).extract({ left: cropLeft, top: cropTop, width, height }).png().toBuffer()
    }
    const endpoint = `${params.ocrUrl.replace(/\/+$/, '')}/ocr`
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageDataUrl: `data:image/png;base64,${targetBuf.toString('base64')}`,
      }),
      signal: AbortSignal.timeout(12000),
    })
    if (!resp.ok)
      return { lines: [], rawText: '', ocrOk: false }
    const data = await resp.json() as {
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
          const [bx1, by1, bx2, by2] = item.box as [number, number, number, number]
          if (params.region) {
            const [rx1, ry1, rx2, ry2] = params.region
            const rw = Math.max(0.0001, rx2 - rx1)
            const rh = Math.max(0.0001, ry2 - ry1)
            normBox = [
              Number(Math.min(1, Math.max(0, rx1 + bx1 * rw)).toFixed(4)),
              Number(Math.min(1, Math.max(0, ry1 + by1 * rh)).toFixed(4)),
              Number(Math.min(1, Math.max(0, rx1 + bx2 * rw)).toFixed(4)),
              Number(Math.min(1, Math.max(0, ry1 + by2 * rh)).toFixed(4)),
            ]
          }
          else {
            normBox = [bx1, by1, bx2, by2]
          }
        }
        else if (Array.isArray(item.box) && item.box.length > 0) {
          const pts = item.box as Array<{ x: number, y: number }>
          const xs = pts.map(p => cropLeft + p.x)
          const ys = pts.map(p => cropTop + p.y)
          normBox = [
            Number(Math.min(1, Math.max(0, Math.min(...xs) / params.fullWidth)).toFixed(4)),
            Number(Math.min(1, Math.max(0, Math.min(...ys) / params.fullHeight)).toFixed(4)),
            Number(Math.min(1, Math.max(0, Math.max(...xs) / params.fullWidth)).toFixed(4)),
            Number(Math.min(1, Math.max(0, Math.max(...ys) / params.fullHeight)).toFixed(4)),
          ]
        }
        return {
          text: item.text!.trim(),
          score: item.score ?? item.confidence,
          box: normBox,
        }
      })
    return {
      lines,
      rawText: data.text?.trim() || lines.map(l => l.text).join('\n'),
      ocrOk: true,
    }
  }
  catch {
    return { lines: [], rawText: '', ocrOk: false }
  }
}

interface AnalyzedWin32ClientFrame {
  croppedPng: Buffer
  width: number
  height: number
  title: string
  rgbRaw: Uint8Array
  meanLuminance: number
  isDarkFrame: boolean
  isSolidWhiteBlank: boolean
  perceptualHash: string
  cropApplied: boolean
  captureBackend: 'wgc' | 'printwindow'
}

/**
 * Pure-Node Win32 Background Window `AtomicSurfaceDriver` (`M5-1`, Guardrails `D1 .. D4`):
 * - `D1`: Drives `Airi.WgcCapture.exe stream-window --stdin` directly without Electron;
 * - `D2`: Non-activating background `PostMessageW` mouse/key/text channel with per-action
 *   `GetForegroundWindow()` & `GetCursorPos()` zero-steal telemetry;
 * - `D3`: `DWMWA_EXTENDED_FRAME_BOUNDS` -> `GetClientRect` 1:1 pixel crop eliminating title-bar
 *   and menu-bar vertical offsets;
 * - `D4`: Real-time 64-bit dHash, `pixelDiffRatio`, `meanLuminance`, bounded typewriter/transition
 *   settle loop (`<= 1200ms`), and declarative `surfaceMode` / `inputModes` / `keyMap` gating.
 */
export function createWin32WindowAtomicSurfaceDriver(
  options: CreateWin32WindowAtomicSurfaceDriverOptions,
): Win32WindowAtomicSurfaceDriver {
  const {
    windowId,
    screenshotDir,
    ocrUrl,
    surfaceMode = 'mixed',
    inputModes = surfaceMode === 'pixel' ? ['gamepad'] : ['pointer', 'keyboard'],
    declaredKeys,
    keyMap,
    defaultSettleMs = 220,
    maxSettleWaitMs = 1200,
    settleSliceMs = 140,
    settleDiffThreshold = 0.012,
    keyHoldMs = 70,
    keyGapMs = 95,
    clickHoldMs = 45,
    attachScreenshotOnObserve = true,
    enableVisualIconDetector = true,
    enableGridSlots = false,
    maxVisualIconCandidates = enableGridSlots ? 10 : 6,
    externalDetectorUrl,
    externalDetectorTimeoutMs,
    openVocabDinoUrl,
    openVocabSam3Url,
    openVocabApiKey,
    openVocabPrompt,
    openVocabTimeoutMs = 2500,
    perceptionTuning,
    preferredCaptureBackend = 'wgc',
  } = options

  const effectiveOpenVocabDinoUrl = (openVocabDinoUrl ?? process.env.AIRI_OPEN_VOCAB_DINO_URL ?? '').trim()
  const effectiveOpenVocabSam3Url = (openVocabSam3Url ?? process.env.AIRI_OPEN_VOCAB_SAM3_URL ?? '').trim()
  const effectiveOpenVocabApiKey = (openVocabApiKey ?? process.env.AIRI_VISION_API_KEY ?? '').trim() || undefined
  const effectiveOpenVocabPrompt = (openVocabPrompt ?? 'icon button . item slot . close button . dialog button').trim()
  const openVocabGrounder = (effectiveOpenVocabDinoUrl || effectiveOpenVocabSam3Url)
    ? createOpenVocabVisionGrounder({
        ...(effectiveOpenVocabDinoUrl ? { dinoBaseUrl: effectiveOpenVocabDinoUrl } : {}),
        ...(effectiveOpenVocabSam3Url ? { samBaseUrl: effectiveOpenVocabSam3Url } : {}),
        ...(effectiveOpenVocabApiKey ? { apiKey: effectiveOpenVocabApiKey } : {}),
        timeoutMs: openVocabTimeoutMs,
      })
    : undefined

  const perception = {
    ...DEFAULT_RUNTIME_TUNING.perception,
    ...perceptionTuning,
  }
  const sharp = loadWorkspaceSharp()
  const wgcClient = options.wgcClient ?? createWin32WgcStreamClient({ helperPath: options.wgcHelperPath })
  const ownWgc = options.ownWgcClient ?? !options.wgcClient
  const inputChannel = options.inputChannel ?? createWin32BackgroundInputChannel({ keyMap })
  const ownInput = options.ownInputChannel ?? !options.inputChannel

  const effectiveDeclaredKeys = declaredKeys && declaredKeys.length > 0
    ? [...declaredKeys]
    : (keyMap && Object.keys(keyMap).length > 0 ? Object.keys(keyMap) : undefined)

  const telemetry: Win32DriverTelemetry = {
    foregroundStealCount: 0,
    cursorDriftCount: 0,
    clientCropAppliedCount: 0,
    settleLoopsTriggered: 0,
    totalSettleWaitMs: 0,
    actionsDispatched: 0,
    wgcBlankFallbackCount: 0,
  }

  let frameSeq = 0
  let shotSeq = 0
  let startRgbRaw: Uint8Array | undefined
  let prevRgbRaw: Uint8Array | undefined
  let prevSurfaceHash: string | undefined
  let prevDetectedIconCacheKey: string | undefined
  let prevDetectedIcons: AtomicUiElement[] | undefined
  let prevSafetyAuditElements: AtomicUiElement[] | undefined
  let prevObservationSafetyAuditElements: AtomicUiElement[] | undefined
  let lastSafetyAuditElements: AtomicUiElement[] | undefined
  let lastSafetyAuditObsId: string | undefined
  let lastClientExactFrameKey: string | undefined
  const fullFrameOcrByExactKey = new Map<string, { lines: AtomicVisibleTextLine[], rawText: string }>()
  let lastObservation: AtomicSurfaceObservation | undefined
  let pendingPostActionObs: AtomicSurfaceObservation | undefined
  let lastClientPng: Buffer | undefined
  let activeCaptureBackend: 'wgc' | 'printwindow' = preferredCaptureBackend
  let wgcUnavailableOnDesktop = false
  let wgcBlankFallbackProbesAfterUnavailable = 0

  const sleep = (ms: number) => new Promise<void>(resolveTimer => setTimeout(resolveTimer, ms))

  const recordAuditReceipt = (receipt: Win32ActionAuditReceipt) => {
    telemetry.actionsDispatched += 1
    if (receipt.foregroundStolen)
      telemetry.foregroundStealCount += 1
    if (receipt.cursorMoved)
      telemetry.cursorDriftCount += 1
  }

  const decodeWgcCaptureToClientPng = async (
    rawCap: WgcRawFrameCapture,
    inspected: Win32InspectedWindowInfo,
  ): Promise<{ croppedPng: Buffer, cropApplied: boolean }> => {
    const rawBuf = Buffer.from(rawCap.imageBase64!, 'base64')
    const meta = await sharp(rawBuf).metadata()
    const rawW = meta.width ?? rawCap.width ?? 1280
    const rawH = meta.height ?? rawCap.height ?? 720

    const extBounds = inspected.ok && inspected.extendedBounds
      ? inspected.extendedBounds
      : (rawCap.windowBounds
          ? {
              left: rawCap.windowBounds.x,
              top: rawCap.windowBounds.y,
              width: rawCap.windowBounds.width,
              height: rawCap.windowBounds.height,
            }
          : undefined)
    const clientBounds = inspected.ok ? inspected.clientScreenBounds : undefined
    const crop = computeClientCropRegion({
      imageWidth: rawW,
      imageHeight: rawH,
      extendedBounds: extBounds,
      clientScreenBounds: clientBounds,
    })

    let pipeline = sharp(rawBuf)
    let cropApplied = false
    if (crop.applied) {
      pipeline = pipeline.extract({
        left: crop.left,
        top: crop.top,
        width: crop.width,
        height: crop.height,
      })
      cropApplied = true
    }

    const targetW = clientBounds && clientBounds.width > 0 ? clientBounds.width : crop.width
    const targetH = clientBounds && clientBounds.height > 0 ? clientBounds.height : crop.height
    if (targetW !== crop.width || targetH !== crop.height)
      pipeline = pipeline.resize(targetW, targetH, { fit: 'fill' })

    const croppedPng = await pipeline.png().toBuffer()
    return { croppedPng, cropApplied }
  }

  const decodeRgbAndGray = async (pngBuf: Buffer): Promise<{
    rgbRaw: Uint8Array
    grayRaw: Uint8Array
    width: number
    height: number
    grayWidth: number
    grayHeight: number
  }> => {
    const { data: rgbBuf, info: rgbInfo } = await sharp(pngBuf)
      .removeAlpha()
      .toColourspace('srgb')
      .raw()
      .toBuffer({ resolveWithObject: true })
    const { data: grayBuf, info: grayInfo } = await sharp(pngBuf)
      .greyscale()
      .raw()
      .toBuffer({ resolveWithObject: true })
    return {
      rgbRaw: new Uint8Array(rgbBuf),
      grayRaw: new Uint8Array(grayBuf),
      width: rgbInfo.width,
      height: rgbInfo.height,
      grayWidth: grayInfo.width,
      grayHeight: grayInfo.height,
    }
  }

  const grabAndAnalyzeClientFrame = async (requireFreshFrame = false): Promise<AnalyzedWin32ClientFrame> => {
    let inspected: Win32InspectedWindowInfo | undefined
    let inspectErr: unknown
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        inspected = await inputChannel.inspectWindow({ windowId, restoreMinimizedNoActivate: true })
        break
      }
      catch (err) {
        inspectErr = err
        if (attempt < 3)
          await sleep(1000 * attempt)
      }
    }
    if (!inspected)
      throw inspectErr instanceof Error ? inspectErr : new Error(String(inspectErr))

    let rawCap: WgcRawFrameCapture | undefined
    if (activeCaptureBackend === 'wgc' && !wgcUnavailableOnDesktop) {
      rawCap = await wgcClient.capture({ windowId, maxWidth: 3840, maxHeight: 2160, requireFreshFrame })
      if (
        (!rawCap.ok || !rawCap.imageBase64)
        && /capture item size is empty/i.test(rawCap.message ?? '')
        && typeof inputChannel.captureClientSurface === 'function'
      ) {
        // Non-DWM Win32 desktops (e.g. isolated `HDESK` stations) report 0x0 GraphicsCaptureItem size;
        // fall back cleanly to direct client-area `PrintWindow`/`BitBlt` without leaving the desktop.
        wgcUnavailableOnDesktop = true
        activeCaptureBackend = 'printwindow'
      }
    }

    let croppedPng: Buffer
    let cropApplied = false
    let usedBackend: 'wgc' | 'printwindow' = 'wgc'

    if (activeCaptureBackend === 'printwindow' && typeof inputChannel.captureClientSurface === 'function') {
      let directCap: Awaited<ReturnType<NonNullable<Win32BackgroundInputChannel['captureClientSurface']>>> | undefined
      let captureErr: unknown
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const candidate = await inputChannel.captureClientSurface({ windowId })
          if (candidate.ok && candidate.imageBase64) {
            directCap = candidate
            break
          }
          captureErr = new Error(`Win32 client surface capture failed for windowId=${windowId}: ${candidate.message ?? 'empty_image'}`)
        }
        catch (err) {
          captureErr = err
        }
        if (attempt < 3)
          await sleep(1200 * attempt)
      }
      if (!directCap || !directCap.ok || !directCap.imageBase64) {
        throw captureErr instanceof Error
          ? captureErr
          : new Error(`Win32 client surface capture failed for windowId=${windowId}: empty_image`)
      }
      croppedPng = Buffer.from(directCap.imageBase64, 'base64')
      cropApplied = Boolean(directCap.clientCropApplied)
      usedBackend = 'printwindow'
    }
    else {
      if (!rawCap || !rawCap.ok || !rawCap.imageBase64)
        throw new Error(`Win32 WGC capture failed for windowId=${windowId}: ${rawCap?.message ?? 'empty_image'}`)

      const decodedWgc = await decodeWgcCaptureToClientPng(rawCap, inspected)
      croppedPng = decodedWgc.croppedPng
      cropApplied = decodedWgc.cropApplied
      usedBackend = 'wgc'
    }

    let pixels = await decodeRgbAndGray(croppedPng)
    let solidWhiteBlank = isSolidWhiteBlankFrame(pixels.rgbRaw)

    // Generic blank-white `PrintWindow` auto-fallback to WGC (`M14-3`, `I2 = 0`):
    // Unfocused D3D11/DXGI windows frequently return a pure-white GDI brush to `PrintWindow`
    // while WGC (`Windows.Graphics.Capture`) captures the live D3D11 swapchain cleanly with
    // zero foreground activation and Guardrail `D3` 1:1 `GetClientRect` cropping.
    // Explicitly excludes dark frames (`meanLuminance < darkFrameLuminance`) and bright CG cuts.
    const canProbeWgcForBlankWhite = usedBackend === 'printwindow'
      && solidWhiteBlank
      && (!wgcUnavailableOnDesktop || wgcBlankFallbackProbesAfterUnavailable < 1)
    if (canProbeWgcForBlankWhite) {
      if (wgcUnavailableOnDesktop)
        wgcBlankFallbackProbesAfterUnavailable += 1
      const wgcFallback = await wgcClient
        .capture({
          windowId,
          maxWidth: 3840,
          maxHeight: 2160,
          requireFreshFrame,
          resetStream: true,
        })
        .catch((): WgcRawFrameCapture => ({ ok: false, message: 'wgc_fallback_exception' }))
      if (wgcFallback.ok && wgcFallback.imageBase64) {
        const decodedFallback = await decodeWgcCaptureToClientPng(wgcFallback, inspected)
        const fallbackPixels = await decodeRgbAndGray(decodedFallback.croppedPng)
        if (!isSolidWhiteBlankFrame(fallbackPixels.rgbRaw)) {
          croppedPng = decodedFallback.croppedPng
          cropApplied = decodedFallback.cropApplied
          pixels = fallbackPixels
          solidWhiteBlank = false
          usedBackend = 'wgc'
          wgcUnavailableOnDesktop = false
          activeCaptureBackend = 'wgc'
          telemetry.wgcBlankFallbackCount += 1
        }
      }
      else if (/capture item size is empty/i.test(wgcFallback.message ?? '')) {
        wgcUnavailableOnDesktop = true
      }
    }

    if (cropApplied)
      telemetry.clientCropAppliedCount += 1

    const rgbRaw = pixels.rgbRaw
    const grayRaw = pixels.grayRaw
    const meanLuminance = computeMeanLuminance(rgbRaw)
    const isDarkFrame = meanLuminance < perception.darkFrameLuminance
    const perceptualHash = computeDifferenceHashFromGrayscale(grayRaw, pixels.grayWidth, pixels.grayHeight)

    return {
      croppedPng,
      width: pixels.width,
      height: pixels.height,
      title: (inspected.ok && inspected.title) ? inspected.title : `Window ${windowId}`,
      rgbRaw,
      meanLuminance,
      isDarkFrame,
      isSolidWhiteBlank: solidWhiteBlank,
      perceptualHash,
      cropApplied,
      captureBackend: usedBackend,
    }
  }

  const settleAndCommitObservation = async (params: {
    includeScreenshot: boolean
    runSettleLoop: boolean
  }): Promise<AtomicSurfaceObservation> => {
    let analyzed = await grabAndAnalyzeClientFrame(params.runSettleLoop)

    if (params.runSettleLoop && maxSettleWaitMs > 0 && settleSliceMs > 0) {
      let elapsedSettle = 0
      let prevProbeRgb = analyzed.rgbRaw
      let triggeredLoop = false

      // Sample once more if dark transition or check whether typewriter/animation is still moving
      while (elapsedSettle + settleSliceMs <= maxSettleWaitMs) {
        await sleep(settleSliceMs)
        elapsedSettle += settleSliceMs
        const nextFrame = await grabAndAnalyzeClientFrame(true)
        const sliceDiff = computeRgbDiffRatio(prevProbeRgb, nextFrame.rgbRaw) ?? 0
        prevProbeRgb = nextFrame.rgbRaw
        analyzed = nextFrame

        if (!nextFrame.isDarkFrame && sliceDiff <= settleDiffThreshold)
          break
        triggeredLoop = true
      }

      if (triggeredLoop)
        telemetry.settleLoopsTriggered += 1
      telemetry.totalSettleWaitMs += elapsedSettle
    }

    frameSeq += 1
    if (!startRgbRaw)
      startRgbRaw = analyzed.rgbRaw

    const pixelDiffRatio = computeRgbDiffRatio(prevRgbRaw, analyzed.rgbRaw)
    const diffFromStart = computeRgbDiffRatio(startRgbRaw, analyzed.rgbRaw) ?? 0
    const fullPngSha256 = createHash('sha256').update(analyzed.croppedPng).digest('hex')
    const shaPrefix = fullPngSha256.slice(0, 8)
    const exactFrameKey = `${analyzed.width}x${analyzed.height}:${fullPngSha256}`
    // Combine perceptual dHash with fine digest when visual motion exceeds static threshold so
    // subtle 1px cursor blinks can still leverage `pixelDiffRatio < pixelStaticDiff` OCR caching.
    const isVisuallyStatic = prevSurfaceHash !== undefined
      && pixelDiffRatio !== undefined
      && pixelDiffRatio < perception.pixelStaticDiff
    const surfaceHash = isVisuallyStatic
      ? prevSurfaceHash!
      : `win32-${analyzed.perceptualHash.slice(0, 8)}-${shaPrefix}`
    const changed = prevSurfaceHash !== undefined
      ? (!isVisuallyStatic && surfaceHash !== prevSurfaceHash)
      : true

    let screenshotPath: string | undefined
    const shouldAttachShot = attachScreenshotOnObserve || params.includeScreenshot
    if (screenshotDir) {
      await mkdir(screenshotDir, { recursive: true })
      screenshotPath = resolve(screenshotDir, `frame-${String(++shotSeq).padStart(4, '0')}.png`)
      await writeFile(screenshotPath, analyzed.croppedPng)
    }

    const fetchOrGetFullFrameOcr = async (
      pngBuf: Buffer,
      fullW: number,
      fullH: number,
      frameKey: string,
    ): Promise<{ lines: AtomicVisibleTextLine[], rawText: string, ocrOk: boolean }> => {
      if (!ocrUrl)
        return { lines: [], rawText: '', ocrOk: true }
      const cached = fullFrameOcrByExactKey.get(frameKey)
      if (cached)
        return { ...cached, ocrOk: true }
      const fetched = await invokeWin32OcrEndpoint({
        ocrUrl,
        pngBuffer: pngBuf,
        fullWidth: fullW,
        fullHeight: fullH,
      })
      // `P2-11`: Only cache genuine `ocrOk === true` responses (including legitimate 0-line frames);
      // never poison exact-frame caches with degraded timeout / HTTP-error empty fallbacks!
      if (fetched.ocrOk) {
        if (fullFrameOcrByExactKey.size >= 32) {
          const oldest = fullFrameOcrByExactKey.keys().next().value
          if (oldest !== undefined)
            fullFrameOcrByExactKey.delete(oldest)
        }
        fullFrameOcrByExactKey.set(frameKey, { lines: fetched.lines, rawText: fetched.rawText })
      }
      return fetched
    }

    const cloneUiElement = (el: AtomicUiElement): AtomicUiElement => ({
      ...el,
      bbox: { ...el.bbox },
      ...(el.guardBBoxes ? { guardBBoxes: el.guardBBoxes.map(b => ({ ...b })) } : {}),
    })

    const supportsPointer = inputModes.some(m => m === 'pointer' || m === 'pointer_xy' || m === 'dom_ref')
    let detectedIcons: AtomicUiElement[] = []
    let frameSafetyAuditElements: AtomicUiElement[] = []
    let observationSafetyAuditElements: AtomicUiElement[] = []
    if (
      (enableVisualIconDetector || Boolean(openVocabGrounder))
      && supportsPointer
      && (surfaceMode === 'mixed' || surfaceMode === 'pixel')
      && !analyzed.isDarkFrame
    ) {
      // `P1-1`: Key detector cache strictly by exact viewport dimensions + full SHA-256 digest
      // so a 40x40 icon disappearing (`diff = 0.0017 < pixelStaticDiff`) or a same-byte-count
      // viewport resize (`1280x720 -> 960x960`) NEVER reuses stale icon boxes!
      const iconCacheKey = `${exactFrameKey}:${ocrUrl ?? ''}:${enableVisualIconDetector ? maxVisualIconCandidates : 0}:${enableGridSlots ? 1 : 0}:${effectiveOpenVocabDinoUrl}:${effectiveOpenVocabSam3Url}:${openVocabGrounder ? effectiveOpenVocabPrompt : ''}`
      if (prevDetectedIconCacheKey === iconCacheKey && prevDetectedIcons !== undefined) {
        detectedIcons = prevDetectedIcons.map(cloneUiElement)
        frameSafetyAuditElements = (prevSafetyAuditElements ?? detectedIcons).map(cloneUiElement)
        observationSafetyAuditElements = (prevObservationSafetyAuditElements ?? []).map(cloneUiElement)
      }
      else {
        // `P2-9`: When `ocrUrl` is configured, resolve full-frame OCR lines first (sharing cache with
        // `readVisibleText` so zero duplicate HTTP calls occur) and deduplicate against ALL OCR bboxes
        // BEFORE `maxVisualIconCandidates` truncation!
        let existingOcrElements: AtomicUiElement[] = []
        let rawOpenVocabElements: AtomicUiElement[] = []
        let ocrHealthyForCache = true
        let openVocabHealthyForCache = true
        if (ocrUrl) {
          const ocrForIcons = await fetchOrGetFullFrameOcr(
            analyzed.croppedPng,
            analyzed.width,
            analyzed.height,
            exactFrameKey,
          )
          ocrHealthyForCache = ocrForIcons.ocrOk
          existingOcrElements = ocrForIcons.lines
            .filter(line => Boolean(line.box) && isKeepableOcrLine(line.text.trim(), line.score))
            .map((line, idx) => {
              const [nx1, ny1, nx2, ny2] = line.box!
              const x = Math.max(0, Math.round(Math.min(nx1, nx2) * analyzed.width))
              const y = Math.max(0, Math.round(Math.min(ny1, ny2) * analyzed.height))
              const width = Math.max(8, Math.round(Math.abs(nx2 - nx1) * analyzed.width))
              const height = Math.max(8, Math.round(Math.abs(ny2 - ny1) * analyzed.height))
              return {
                ref: `ocr-pre-${idx + 1}`,
                source: 'ocr' as const,
                role: 'button',
                tag: 'canvas-ocr',
                name: line.text.trim(),
                disabled: false,
                bbox: { x, y, width, height },
              }
            })
        }

        if (enableVisualIconDetector) {
          detectedIcons = await detectHighSalienceTextlessIcons({
            pngBuffer: analyzed.croppedPng,
            rgbRaw: analyzed.rgbRaw,
            viewport: { width: analyzed.width, height: analyzed.height },
            existingOcrElements,
            maxCandidates: maxVisualIconCandidates,
            enableGridSlots,
            externalDetectorUrl,
            externalDetectorTimeoutMs,
          })
        }

        if (openVocabGrounder && effectiveOpenVocabPrompt.length > 0) {
          const ovRes = await openVocabGrounder.ground({
            prompt: effectiveOpenVocabPrompt,
            pngBuffer: analyzed.croppedPng,
            viewport: { width: analyzed.width, height: analyzed.height },
            timeoutMs: openVocabTimeoutMs,
          })
          if (ovRes.telemetry.rejectedReason)
            openVocabHealthyForCache = false
          rawOpenVocabElements = [
            ...ovRes.elements,
            ...(ovRes.safetyAuditElements ?? []),
          ].map(cloneUiElement)
          if (ovRes.safetyAuditElements && ovRes.safetyAuditElements.length > 0)
            observationSafetyAuditElements = ovRes.safetyAuditElements.map(cloneUiElement)

          const mergeOvIntoLocalIcons = (ovEl: AtomicUiElement, ovCx: number, ovCy: number): boolean => {
            let merged = false
            for (const localIcon of detectedIcons) {
              const overlapsLocal = computeBBoxIoU(ovEl.bbox, localIcon.bbox) >= 0.30
                || (
                  ovCx >= localIcon.bbox.x - 2
                  && ovCx <= localIcon.bbox.x + localIcon.bbox.width + 2
                  && ovCy >= localIcon.bbox.y - 2
                  && ovCy <= localIcon.bbox.y + localIcon.bbox.height + 2
                )
              if (!overlapsLocal)
                continue
              merged = true
              if (ovEl.description)
                localIcon.description = mergePipeSeparatedDescriptions(localIcon.description, ovEl.description)
              if (ovEl.name) {
                const openParenIdx = localIcon.name.endsWith(')') ? localIcon.name.lastIndexOf('(') : -1
                const baseLabel = (openParenIdx > 0 ? localIcon.name.slice(0, openParenIdx) : localIcon.name).trim()
                const existingParen = openParenIdx > 0 ? localIcon.name.slice(openParenIdx + 1, -1) : undefined
                const mergedExtra = mergePipeSeparatedDescriptions(existingParen, ovEl.name)
                if (mergedExtra && mergedExtra.toLowerCase() !== baseLabel.toLowerCase())
                  localIcon.name = `${baseLabel} (${mergedExtra})`
              }
              localIcon.guardBBoxes = [
                ...(localIcon.guardBBoxes ?? []),
                { ...ovEl.bbox },
                ...(ovEl.guardBBoxes ? ovEl.guardBBoxes.map(b => ({ ...b })) : []),
              ]
            }
            return merged
          }

          if (ovRes.safetyAuditElements && ovRes.safetyAuditElements.length > 0) {
            // `M12-2.5 P0-01` + `M12-2.6 P0-01`: Propagate Stage-1 verified DINO `safetyAuditElements` (on Stage-2 SAM3 rejection
            // OR `maxDetections` overflow tail #49+) onto overlapping local icons (and `observation.safetyAuditElements` -> `elementSynthesisProvider` OCR elements)
            // WITHOUT exposing unrefined/overflow `ov*` elements as standalone interactive targets!
            for (const auditEl of ovRes.safetyAuditElements) {
              const ovCx = auditEl.bbox.x + auditEl.bbox.width / 2
              const ovCy = auditEl.bbox.y + auditEl.bbox.height / 2
              mergeOvIntoLocalIcons(auditEl, ovCx, ovCy)
            }
          }

          const nextOvElements: AtomicUiElement[] = []
          let ovSeq = 0
          for (const ovEl of ovRes.elements) {
            const ovCx = ovEl.bbox.x + ovEl.bbox.width / 2
            const ovCy = ovEl.bbox.y + ovEl.bbox.height / 2

            // `M12-2.1 P0-01`: When merging an open-vocab box into a smaller overlapping local icon,
            // preserve BOTH the risk-front-loaded description AND the full `ovEl.bbox` inside `localIcon.guardBBoxes`
            // so pointer clicks landing outside `localIcon.bbox` yet inside `ovEl.bbox` (e.g. `(1020, 628)`) remain 100% protected!
            if (mergeOvIntoLocalIcons(ovEl, ovCx, ovCy))
              continue

            // `M12-2.2 P0-N01`: Never drop an open-vocab element that carries a semantic label against `existingOcrElements`
            // via substring heuristics (`"Purchases".includes("purchase")` is true, yet `\bpurchase\b` whole-word consequence
            // auditing does NOT match `"Purchases"`!). Only drop purely generic `'visual target'` boxes already enclosed by OCR;
            // all labelled `ovEl` pass through so standalone callers see `ovEl` directly AND `elementSynthesisProvider`
            // unconditionally merges `ovEl.description` + `ovEl.bbox`/`ovEl.guardBBoxes` onto the overlapping `e*` OCR element!
            const normOvPhrase = ovEl.name.trim().toLowerCase()
            let genericOnlyEnclosedByOcr = false
            if (!normOvPhrase || normOvPhrase === 'visual target') {
              for (const ocrEl of existingOcrElements) {
                const ocrContainsBox = ovEl.bbox.x >= ocrEl.bbox.x
                  && ovEl.bbox.y >= ocrEl.bbox.y
                  && (ovEl.bbox.x + ovEl.bbox.width) <= (ocrEl.bbox.x + ocrEl.bbox.width)
                  && (ovEl.bbox.y + ovEl.bbox.height) <= (ocrEl.bbox.y + ocrEl.bbox.height)
                if (ocrContainsBox && (computeBBoxIoU(ovEl.bbox, ocrEl.bbox) >= 0.30 || (ovCx >= ocrEl.bbox.x && ovCx <= ocrEl.bbox.x + ocrEl.bbox.width && ovCy >= ocrEl.bbox.y && ovCy <= ocrEl.bbox.y + ocrEl.bbox.height))) {
                  genericOnlyEnclosedByOcr = true
                  break
                }
              }
            }
            if (genericOnlyEnclosedByOcr)
              continue

            ovSeq += 1
            nextOvElements.push({
              ...ovEl,
              ref: `ov${ovSeq}`,
            })
          }

          if (nextOvElements.length > 0 || detectedIcons.length > 0) {
            detectedIcons = [...detectedIcons, ...nextOvElements]
            assignSpatialDuplicateEntityIds(detectedIcons)
          }
        }

        frameSafetyAuditElements = [
          ...existingOcrElements.map(cloneUiElement),
          ...detectedIcons.map(cloneUiElement),
          ...rawOpenVocabElements,
        ]

        if (ocrHealthyForCache && openVocabHealthyForCache) {
          prevDetectedIconCacheKey = iconCacheKey
          prevDetectedIcons = detectedIcons.map(cloneUiElement)
          prevSafetyAuditElements = frameSafetyAuditElements.map(cloneUiElement)
          prevObservationSafetyAuditElements = observationSafetyAuditElements.map(cloneUiElement)
        }
        else {
          prevDetectedIconCacheKey = undefined
          prevDetectedIcons = undefined
          prevSafetyAuditElements = undefined
          prevObservationSafetyAuditElements = undefined
        }
      }
    }
    else if (analyzed.isDarkFrame) {
      prevDetectedIconCacheKey = undefined
      prevDetectedIcons = []
      prevSafetyAuditElements = []
      prevObservationSafetyAuditElements = []
    }

    const observation: AtomicSurfaceObservation = {
      observationId: `win32-obs-${frameSeq}-${surfaceHash}`,
      surfaceHash,
      surfaceMode,
      url: `win32://window/${windowId}`,
      title: analyzed.title,
      viewport: { width: analyzed.width, height: analyzed.height },
      hasCanvas: surfaceMode === 'mixed' && supportsPointer,
      hasActiveDialog: false,
      ...(surfaceMode === 'pixel' && effectiveDeclaredKeys
        ? { availableKeys: [...effectiveDeclaredKeys] }
        : {}),
      frameMetrics: {
        frameNumber: frameSeq,
        meanLuminance: Number(analyzed.meanLuminance.toFixed(2)),
        isDarkFrame: analyzed.isDarkFrame,
        ...(analyzed.isSolidWhiteBlank ? { isBlankFrame: true } : {}),
        perceptualHash: analyzed.perceptualHash,
        diffFromStart: Number(diffFromStart.toFixed(4)),
      },
      visibleTextBlocks: [],
      elements: detectedIcons,
      ...(observationSafetyAuditElements.length > 0
        ? { safetyAuditElements: observationSafetyAuditElements.map(cloneUiElement) }
        : {}),
      diffFromPrevious: prevSurfaceHash !== undefined
        ? {
            changed,
            addedElements: [],
            removedElements: [],
            changedElements: [],
            addedTextSnippets: [],
            removedTextSnippets: [],
            screenshotChanged: changed,
            ...(pixelDiffRatio !== undefined ? { pixelDiffRatio: Number(pixelDiffRatio.toFixed(4)) } : {}),
          }
        : undefined,
      ...(shouldAttachShot
        ? {
            screenshotBase64: analyzed.croppedPng.toString('base64'),
            ...(screenshotPath ? { screenshotPath } : {}),
          }
        : {}),
      capturedAt: new Date().toISOString(),
      evidenceRefs: [
        `win32:${windowId}:${surfaceHash}`,
        `win32:capture_backend:${analyzed.captureBackend}`,
        ...(analyzed.isSolidWhiteBlank ? ['win32:capture_solid_white_blank'] : []),
        ...(screenshotPath ? [`shot:${screenshotPath}`] : []),
      ],
    }

    prevRgbRaw = analyzed.rgbRaw
    prevSurfaceHash = surfaceHash
    lastClientPng = analyzed.croppedPng
    lastClientExactFrameKey = exactFrameKey
    lastObservation = observation
    lastSafetyAuditObsId = observation.observationId
    lastSafetyAuditElements = frameSafetyAuditElements.length > 0 ? frameSafetyAuditElements : observation.elements
    return observation
  }

  const captureScreenshot: NonNullable<AtomicSurfaceDriver['captureScreenshot']> = async (label, cropOpts) => {
    if (!lastClientPng || !lastObservation)
      await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: false })
    let targetBuf = lastClientPng!
    const vp = lastObservation!.viewport
    const region = cropOpts?.region
    if (region) {
      const [x1, y1, x2, y2] = region
      const left = Math.max(0, Math.min(vp.width - 2, Math.floor(x1 * vp.width)))
      const top = Math.max(0, Math.min(vp.height - 2, Math.floor(y1 * vp.height)))
      const width = Math.max(4, Math.min(vp.width - left, Math.ceil((x2 - x1) * vp.width)))
      const height = Math.max(4, Math.min(vp.height - top, Math.ceil((y2 - y1) * vp.height)))
      targetBuf = await sharp(targetBuf)
        .extract({ left, top, width, height })
        .png()
        .toBuffer()
    }
    const base64 = targetBuf.toString('base64')
    if (!screenshotDir)
      return { base64, ...(region ? { region } : {}) }
    await mkdir(screenshotDir, { recursive: true })
    const clean = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '') || 'zoom'
    const path = resolve(screenshotDir, `zoom-${String(++shotSeq).padStart(4, '0')}-${clean}.png`)
    await writeFile(path, targetBuf)
    return { path, base64, ...(region ? { region } : {}) }
  }

  const readVisibleText: AtomicSurfaceDriver['readVisibleText'] = ocrUrl
    ? async (ocrOpts) => {
      if (!lastClientPng || !lastObservation)
        await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: false })
      if (!ocrOpts?.region && lastClientExactFrameKey) {
        const cached = fullFrameOcrByExactKey.get(lastClientExactFrameKey)
        if (cached)
          return cached
      }
      const fetched = await invokeWin32OcrEndpoint({
        ocrUrl,
        pngBuffer: lastClientPng!,
        fullWidth: lastObservation!.viewport.width,
        fullHeight: lastObservation!.viewport.height,
        region: ocrOpts?.region,
      })
      if (!ocrOpts?.region && lastClientExactFrameKey && fetched.ocrOk) {
        if (fullFrameOcrByExactKey.size >= 32) {
          const oldest = fullFrameOcrByExactKey.keys().next().value
          if (oldest !== undefined)
            fullFrameOcrByExactKey.delete(oldest)
        }
        fullFrameOcrByExactKey.set(lastClientExactFrameKey, { lines: fetched.lines, rawText: fetched.rawText })
      }
      return { lines: fetched.lines, rawText: fetched.rawText }
    }
    : undefined

  const executeAction = async (params: {
    action: AtomicUiAction
    forbiddenTextPatterns?: readonly string[]
    settleMs?: number
  }): Promise<AtomicActionExecutionResult> => {
    const { action } = params
    pendingPostActionObs = undefined
    const preObs = lastObservation ?? await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: false })
    const patterns = params.forbiddenTextPatterns ?? []
    if (patterns.length > 0) {
      const auditElements = (lastSafetyAuditObsId === preObs.observationId && lastSafetyAuditElements)
        ? lastSafetyAuditElements
        : preObs.elements
      const preBlocked = actionMatchesForbiddenPattern(action, auditElements, patterns, preObs.viewport)
      if (preBlocked) {
        return {
          dispatched: false,
          actionSummary: `blocked:${preBlocked}`,
          blockedByPolicy: preBlocked,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: preObs,
          evidenceRefs: [`win32:forbidden_pattern:${preBlocked}`],
        }
      }
    }
    const baseWait = params.settleMs ?? defaultSettleMs
    const supportsPointer = inputModes.some(m => m === 'pointer' || m === 'pointer_xy' || m === 'dom_ref')
    const supportsKey = inputModes.some(m => m === 'keyboard' || m === 'gamepad')
    const supportsText = inputModes.some(m => m === 'keyboard' || m === 'text')

    if ((action.op === 'click' || action.op === 'hover' || action.op === 'drag' || action.op === 'scroll') && !supportsPointer) {
      return {
        dispatched: false,
        actionSummary: `unsupported_mode:${action.op}`,
        error: `Win32 driver inputModes=[${inputModes.join(',')}] does not permit pointer op="${action.op}".`,
        afterObservation: preObs,
        evidenceRefs: ['win32:input_mode_disallowed'],
      }
    }
    if (action.op === 'press_key' && !supportsKey) {
      return {
        dispatched: false,
        actionSummary: 'unsupported_mode:press_key',
        error: `Win32 driver inputModes=[${inputModes.join(',')}] does not permit press_key.`,
        afterObservation: preObs,
        evidenceRefs: ['win32:input_mode_disallowed'],
      }
    }
    if (action.op === 'type' && !supportsText) {
      return {
        dispatched: false,
        actionSummary: 'unsupported_mode:type',
        error: `Win32 driver inputModes=[${inputModes.join(',')}] does not permit type.`,
        afterObservation: preObs,
        evidenceRefs: ['win32:input_mode_disallowed'],
      }
    }
    if (action.op === 'press_key' && effectiveDeclaredKeys && effectiveDeclaredKeys.length > 0) {
      const normKey = action.key.trim().toLowerCase()
      const allowedSet = new Set(effectiveDeclaredKeys.map(k => k.trim().toLowerCase()))
      if (!allowedSet.has(normKey)) {
        return {
          dispatched: false,
          actionSummary: `undeclared_key:${action.key}`,
          error: `Key "${action.key}" is not in driver declaredKeys=[${effectiveDeclaredKeys.join(', ')}].`,
          afterObservation: preObs,
          evidenceRefs: ['win32:undeclared_key'],
        }
      }
    }

    if (action.op === 'wait') {
      const waitMs = Math.min(5000, Math.max(100, action.ms))
      await sleep(waitMs)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: true })
      pendingPostActionObs = afterObs
      return {
        dispatched: true,
        actionSummary: `wait(${waitMs}ms)`,
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    if (action.op === 'click') {
      if (action.x === undefined || action.y === undefined) {
        return {
          dispatched: false,
          actionSummary: 'click:missing_coords',
          error: 'Win32 client driver requires resolved (x, y) client coordinates.',
          afterObservation: preObs,
          evidenceRefs: ['win32:click_missing_coords'],
        }
      }
      const resolvedPt = denormalizePointerPointIfOutOfViewport({
        x: action.x,
        y: action.y,
        viewport: preObs.viewport,
      })
      const cx = resolvedPt.x
      const cy = resolvedPt.y
      const receipt = await inputChannel.clickClientPoint({
        windowId,
        x: cx,
        y: cy,
        button: 'left',
        clickCount: action.doubleClick ? 2 : 1,
        holdMs: clickHoldMs,
      })
      recordAuditReceipt(receipt)
      await sleep(baseWait)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: true })
      pendingPostActionObs = afterObs
      return {
        dispatched: receipt.ok,
        actionSummary: `click(${cx},${cy})`,
        ...(receipt.ok ? {} : { error: receipt.message ?? 'win32_bg_click_failed' }),
        afterObservation: afterObs,
        evidenceRefs: [...afterObs.evidenceRefs, `win32:click:${cx},${cy}`],
      }
    }

    if (action.op === 'hover') {
      if (action.x === undefined || action.y === undefined) {
        return {
          dispatched: false,
          actionSummary: 'hover:missing_coords',
          error: 'Win32 client hover requires resolved (x, y) coordinates.',
          afterObservation: preObs,
          evidenceRefs: ['win32:hover_missing_coords'],
        }
      }
      const resolvedPt = denormalizePointerPointIfOutOfViewport({
        x: action.x,
        y: action.y,
        viewport: preObs.viewport,
      })
      const cx = resolvedPt.x
      const cy = resolvedPt.y
      const receipt = await inputChannel.hoverClientPoint({ windowId, x: cx, y: cy })
      recordAuditReceipt(receipt)
      await sleep(baseWait)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: false })
      return {
        dispatched: receipt.ok,
        actionSummary: `hover(${cx},${cy})`,
        ...(receipt.ok ? {} : { error: receipt.message ?? 'win32_bg_hover_failed' }),
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    if (action.op === 'drag') {
      if (
        action.fromX === undefined
        || action.fromY === undefined
        || action.toX === undefined
        || action.toY === undefined
      ) {
        return {
          dispatched: false,
          actionSummary: 'drag:missing_coords',
          error: 'Win32 client drag requires resolved fromX/fromY/toX/toY coordinates.',
          afterObservation: preObs,
          evidenceRefs: ['win32:drag_missing_coords'],
        }
      }
      const fromPt = denormalizePointerPointIfOutOfViewport({
        x: action.fromX,
        y: action.fromY,
        viewport: preObs.viewport,
      })
      const toPt = denormalizePointerPointIfOutOfViewport({
        x: action.toX,
        y: action.toY,
        viewport: preObs.viewport,
      })
      const fx = fromPt.x
      const fy = fromPt.y
      const tx = toPt.x
      const ty = toPt.y
      const receipt = await inputChannel.dragClientPoints({
        windowId,
        fromX: fx,
        fromY: fy,
        toX: tx,
        toY: ty,
      })
      recordAuditReceipt(receipt)
      await sleep(baseWait)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: true })
      pendingPostActionObs = afterObs
      return {
        dispatched: receipt.ok,
        actionSummary: `drag(${fx},${fy}->${tx},${ty})`,
        ...(receipt.ok ? {} : { error: receipt.message ?? 'win32_bg_drag_failed' }),
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    if (action.op === 'press_key') {
      const blocked = findForbiddenPatternMatch([action.key], patterns)
      if (blocked) {
        return {
          dispatched: false,
          actionSummary: `blocked:${blocked}`,
          blockedByPolicy: blocked,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: preObs,
          evidenceRefs: [`policy-blocked:${blocked}`],
        }
      }
      const repeat = Math.min(4, Math.max(1, Math.round(action.repeat ?? 1)))
      let receipt: Win32ActionAuditReceipt
      try {
        receipt = await inputChannel.sendVirtualKey({
          windowId,
          keyToken: action.key,
          repeat,
          holdMs: action.holdMs ?? keyHoldMs,
          gapMs: keyGapMs,
        })
        recordAuditReceipt(receipt)
      }
      catch (err) {
        return {
          dispatched: false,
          actionSummary: `press_key(${action.key}):invalid`,
          error: err instanceof Error ? err.message : String(err),
          afterObservation: preObs,
          evidenceRefs: ['win32:invalid_key'],
        }
      }
      await sleep(baseWait)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: true })
      pendingPostActionObs = afterObs
      return {
        dispatched: receipt.ok,
        actionSummary: repeat > 1 ? `press_key ${action.key} x${repeat}` : `press_key ${action.key}`,
        ...(receipt.ok ? {} : { error: receipt.message ?? 'win32_bg_key_failed' }),
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    if (action.op === 'type') {
      const blocked = findForbiddenPatternMatch([action.text], patterns)
      if (blocked) {
        return {
          dispatched: false,
          actionSummary: `blocked:${blocked}`,
          blockedByPolicy: blocked,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: preObs,
          evidenceRefs: [`policy-blocked:${blocked}`],
        }
      }
      const receipt = await inputChannel.sendTextChars({
        windowId,
        text: action.text,
        submit: Boolean(action.submit),
      })
      recordAuditReceipt(receipt)
      await sleep(baseWait)
      const afterObs = await settleAndCommitObservation({ includeScreenshot: true, runSettleLoop: true })
      pendingPostActionObs = afterObs
      return {
        dispatched: receipt.ok,
        actionSummary: `type("${action.text.slice(0, 24)}")`,
        ...(receipt.ok ? {} : { error: receipt.message ?? 'win32_bg_type_failed' }),
        afterObservation: afterObs,
        evidenceRefs: afterObs.evidenceRefs,
      }
    }

    return {
      dispatched: false,
      actionSummary: `unsupported:${action.op}`,
      error: `Win32 background driver does not support op="${action.op}".`,
      afterObservation: preObs,
      evidenceRefs: ['win32:unsupported_op'],
    }
  }

  return {
    capabilities: {
      driverId: 'desktop-win32',
      clockModel: 'realtime_async',
      inputModes: [...inputModes],
      ...(effectiveDeclaredKeys ? { declaredKeys: [...effectiveDeclaredKeys] } : {}),
      nativeLayers: ['frame'],
      supportsRegionScreenshot: true,
      supportsOcr: Boolean(ocrUrl),
      ...(perceptionTuning ? { tuning: { ...perceptionTuning } } : {}),
    },
    observe: async (opts) => {
      if (pendingPostActionObs) {
        const consumed = pendingPostActionObs
        pendingPostActionObs = undefined
        return consumed
      }
      return await settleAndCommitObservation({
        includeScreenshot: opts?.includeScreenshot ?? true,
        runSettleLoop: false,
      })
    },
    executeAction,
    captureScreenshot,
    ...(readVisibleText ? { readVisibleText } : {}),
    close: async () => {
      if (ownWgc)
        wgcClient.dispose()
      if (ownInput)
        inputChannel.dispose()
    },
    getTelemetry: () => ({ ...telemetry }),
    getWindowId: () => windowId,
  }
}
