import type {
  GameValidationProfile,
  RuntimePerceptionTuning,
  SurfaceInputMode,
} from '@proj-airi/game-agent-core'

import type { Win32BackgroundInputChannel } from './desktop-win32'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  closeSync,
  existsSync,
  constants as fsConstants,
  fsyncSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  readSync,
  renameSync,
  rmSync,
  utimesSync,
  writeSync,
} from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { dirname, isAbsolute, join, parse, relative, resolve } from 'node:path'
import { gunzipSync, gzipSync } from 'node:zlib'

export interface DesktopTextReplacementRule {
  pattern: string
  flags?: string
  replacement: string
}

export interface DesktopGzipInt32ZeroPatch {
  offset: number
  expectedVersionInt32AtZero?: number
  maxAllowedBitmask?: number
}

export interface DesktopStagedCopyRule {
  sourcePath: string
  destRelativePath: string
  optional?: boolean
  textReplacements?: DesktopTextReplacementRule[]
  zeroGzipPayloadInt32AtOffset?: DesktopGzipInt32ZeroPatch
}

export interface DesktopIniSectionPatch {
  section: string
  settings: Record<string, string>
}

export interface DesktopExternalIniGuardConfig {
  iniPath: string
  patchInPlace?: boolean
  writeIsolatedCopyToRelativePath?: string
  patches: DesktopIniSectionPatch[]
}

export interface DesktopDirFilePatchRule {
  relativePath: string
  optional?: boolean
  textReplacements: DesktopTextReplacementRule[]
}

export interface DesktopDirJsonPatchRule {
  relativePath: string
  optional?: boolean
  createIfMissing?: boolean
  set: Record<string, unknown>
  indent?: number
}

export interface DesktopExternalDirBackupGuardConfig {
  dirPath: string
  filePatches?: DesktopDirFilePatchRule[]
  jsonPatches?: DesktopDirJsonPatchRule[]
  unexpectedNewFilePolicy?: 'quarantine_and_clean' | 'preserve_in_place'
}

export interface DesktopPostLaunchMenuSequence {
  waitBeforeMs?: number
  menuPath?: number[]
  commandId?: number
  waitAfterMs?: number
}

export interface DesktopLaunchIsolationConfig {
  workDir: string
  walDir?: string
  cleanWorkDirOnStart?: boolean
  sourceReadOnlyPaths?: string[]
  stagedFiles?: DesktopStagedCopyRule[]
  externalIniGuard?: DesktopExternalIniGuardConfig
  externalDirBackupGuard?: DesktopExternalDirBackupGuardConfig
  externalDirBackupGuards?: DesktopExternalDirBackupGuardConfig[]
}

export interface DesktopManagedLaunchConfig {
  executablePath: string
  argsTemplate?: string
  workingDirectory?: string
  env?: Record<string, string>
  muteAudio?: boolean
  windowReadyTimeoutMs?: number
  titleIncludes?: string
  initialSettleMs?: number
  postLaunchMenuCommands?: DesktopPostLaunchMenuSequence[]
  isolation?: DesktopLaunchIsolationConfig
}

export interface DesktopGameSuiteConfig extends GameValidationProfile {
  suiteId?: string
  driver: 'desktop-win32'
  surfaceMode?: 'mixed' | 'pixel'
  inputModes?: SurfaceInputMode[]
  declaredKeys?: string[]
  keyMap?: Record<string, string>
  perceptionTuning?: Partial<RuntimePerceptionTuning>
  defaultSettleMs?: number
  maxSettleWaitMs?: number
  settleSliceMs?: number
  settleDiffThreshold?: number
  keyHoldMs?: number
  keyGapMs?: number
  clickHoldMs?: number
  maxSteps?: number
  windowMatch?: {
    windowId?: string
    processId?: number
    titleIncludes?: string
  }
  launch?: DesktopManagedLaunchConfig
}

export interface ReadOnlyPathDigestSnapshot {
  rootPath: string
  existed?: boolean
  entries: Record<string, { size: number, sha256: string, mtimeMs: number }>
}

export interface IsolationGuardVerificationReceipt {
  workDir: string
  walDir?: string
  walRecoveredOnStart?: boolean
  stagedFileCount: number
  iniOriginalSha256?: string
  iniRestoredSha256?: string
  iniRestoredExact?: boolean
  dirProtectedPath?: string
  dirBackupPath?: string
  dirQuarantinePath?: string
  dirQuarantinedFiles?: string[]
  dirQuarantinedModifiedFiles?: string[]
  dirOriginalFileCount?: number
  dirRestoredFileCount?: number
  dirDeletedNewFileCount?: number
  dirRestoredExact?: boolean
  dirViolations?: string[]
  sourceReadOnlyVerified: boolean
  sourceViolations: string[]
}

export interface PreparedIsolationGuard {
  workDir: string
  walDir: string
  walRecoveredOnStart: boolean
  transactionId: string
  isolatedIniPath?: string
  stagedFileCount: number
  expandTemplate: (raw?: string) => string
  bindManagedProcessId: (pid: number) => void
  rollbackAndVerify: () => IsolationGuardVerificationReceipt
}

export interface PrepareDesktopLaunchIsolationOptions {
  isProcessAliveImpl?: (pid: number) => boolean
  terminateProcessByPidImpl?: (pid: number) => void
  sharedLockRootDir?: string
  registryLockTimeoutMs?: number
  simulatedOwnerPid?: number
  onTargetLocksAcquired?: (releaseLocksForSimulatedCrash: () => void) => void
}

// NOTICE: libuv `UV_FS_O_EXLOCK` (`0x10000000`, `include/uv/win.h`) instructs Win32 `CreateFileW`
// to open the target lockfile with `dwShareMode = 0`, providing an OS-kernel exclusive handle lock
// that blocks concurrent openers (same-process or cross-process) and auto-releases on `SIGKILL`.
const WIN32_UV_FS_O_EXLOCK = 0x10000000

interface AcquiredTargetLockHandle {
  targetPath: string
  key: string
  lockPath: string
  targetMetaPath: string
  walLocationPath: string
  fd: number
  closed: boolean
}

function isLockHandleHeldLiveOnDiskSync(
  lockPath: string,
  targetMetaPath: string,
  checkProcessAlive: (pid: number) => boolean,
): { held: boolean, targetPath?: string } {
  let metaTargetPath: string | undefined
  let metaPid: number | undefined
  if (existsSync(targetMetaPath)) {
    try {
      const parsed = JSON.parse(readFileSync(targetMetaPath, 'utf8')) as { targetPath?: unknown, pid?: unknown }
      if (typeof parsed.targetPath === 'string' && parsed.targetPath.trim())
        metaTargetPath = parsed.targetPath
      if (typeof parsed.pid === 'number' && Number.isInteger(parsed.pid) && parsed.pid > 0)
        metaPid = parsed.pid
    }
    catch {
      // Fall back to handle probe below
    }
  }

  if (process.platform === 'win32') {
    let probeFd: number | undefined
    try {
      probeFd = openSync(lockPath, fsConstants.O_RDWR | WIN32_UV_FS_O_EXLOCK)
      closeSync(probeFd)
      return { held: false, targetPath: metaTargetPath }
    }
    catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code
      if (code === 'EBUSY' || code === 'EPERM' || code === 'EACCES')
        return { held: true, targetPath: metaTargetPath }
      return { held: false, targetPath: metaTargetPath }
    }
  }

  if (metaPid !== undefined && checkProcessAlive(metaPid))
    return { held: true, targetPath: metaTargetPath }
  return { held: existsSync(lockPath), targetPath: metaTargetPath }
}

function acquireRegistryLockFdSync(
  sharedLockRoot: string,
  timeoutMs = 3000,
): { registryFd: number, registryLockPath: string } {
  assertNoJunctionAncestorsSync(sharedLockRoot, 'Shared target lock root')
  mkdirSync(sharedLockRoot, { recursive: true })

  const registryLockPath = resolve(sharedLockRoot, '__registry.lock')
  const openFlags = process.platform === 'win32'
    ? (fsConstants.O_CREAT | fsConstants.O_RDWR | WIN32_UV_FS_O_EXLOCK)
    : 'wx'

  const regDeadline = Date.now() + Math.max(1, timeoutMs)
  while (true) {
    try {
      const registryFd = openSync(registryLockPath, openFlags)
      return { registryFd, registryLockPath }
    }
    catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code
      if ((code === 'EBUSY' || code === 'EEXIST' || code === 'EPERM' || code === 'EACCES') && Date.now() < regDeadline) {
        continue
      }
      throw new Error(`Shared target lock registry "${registryLockPath}" busy (${String(code ?? err)}).`)
    }
  }
}

function acquireExclusiveTargetLockSetSync(
  sharedLockRoot: string,
  targets: readonly { kind: 'dir' | 'ini', targetPath: string }[],
  transactionId: string,
  ownerPid: number,
  checkProcessAlive: (pid: number) => boolean,
  registryLockTimeoutMs = 3000,
): AcquiredTargetLockHandle[] {
  if (targets.length === 0)
    return []
  const { registryFd, registryLockPath } = acquireRegistryLockFdSync(sharedLockRoot, registryLockTimeoutMs)
  const openFlags = process.platform === 'win32'
    ? (fsConstants.O_CREAT | fsConstants.O_RDWR | WIN32_UV_FS_O_EXLOCK)
    : 'wx'

  const acquired: AcquiredTargetLockHandle[] = []
  try {
    // 0. `V2-02` (`M8.2.3`): Promote any crashed `ACTIVE` ancestor directory WAL overlapping our requested targets
    // into the effective lock set BEFORE checking active lock overlaps or running recovery, so two sibling child-INI
    // transactions (`D/a.ini`, `D/b.ini`) can never concurrently recover ancestor directory `D` without holding `D`'s lock!
    const effectiveTargets: Array<{ kind: 'dir' | 'ini', targetPath: string }> = [...targets]
    const existingEntries = readdirSync(sharedLockRoot)
    for (const entryName of existingEntries) {
      if (!entryName.endsWith('.wal-location.json'))
        continue
      try {
        const pointer = JSON.parse(readFileSync(resolve(sharedLockRoot, entryName), 'utf8')) as {
          walSlotDir?: unknown
          kind?: unknown
          targetPath?: unknown
        }
        if (
          pointer.kind === 'dir'
          && typeof pointer.targetPath === 'string'
          && pointer.targetPath.trim()
          && typeof pointer.walSlotDir === 'string'
          && pointer.walSlotDir.trim()
          && existsSync(pointer.walSlotDir)
          && targets.some(req => arePathsOverlapping(pointer.targetPath as string, req.targetPath))
        ) {
          const pendingDir = readValidatedDirManifestSync(pointer.walSlotDir)
          if (
            pendingDir?.status === 'ACTIVE'
            && !effectiveTargets.some(t => normalizeComparablePath(t.targetPath) === normalizeComparablePath(pointer.targetPath as string))
          ) {
            effectiveTargets.push({ kind: 'dir', targetPath: pointer.targetPath })
          }
        }
      }
      catch (pointerErr) {
        if (pointerErr instanceof Error && !pointerErr.message.startsWith('Unexpected token'))
          throw pointerErr
      }
    }
    effectiveTargets.sort((a, b) => normalizeComparablePath(a.targetPath).localeCompare(normalizeComparablePath(b.targetPath)))

    // 1. `V2-02` P0: Before acquiring any target lock, reject ANY live ancestor or descendant overlapping lock
    // (and fail closed if any live lock handle is held without valid `.target.json` metadata)!
    for (const entryName of existingEntries) {
      if (!entryName.endsWith('.lock') || entryName === '__registry.lock')
        continue
      const otherKey = entryName.slice(0, -'.lock'.length)
      const otherLockPath = resolve(sharedLockRoot, entryName)
      const otherMetaPath = resolve(sharedLockRoot, `${otherKey}.target.json`)
      const probe = isLockHandleHeldLiveOnDiskSync(otherLockPath, otherMetaPath, checkProcessAlive)
      if (!probe.held)
        continue
      if (!probe.targetPath) {
        throw new Error(
          `Refusing isolation lock acquisition: active lock "${otherLockPath}" is held without readable targetPath metadata.`,
        )
      }
      for (const req of effectiveTargets) {
        if (arePathsOverlapping(probe.targetPath, req.targetPath)) {
          throw new Error(
            `Protected target "${req.targetPath}" is already locked by overlapping active isolation target "${probe.targetPath}".`,
          )
        }
      }
    }

    // 2. Acquire deterministic OS exclusive lock handles for every effective target path
    const seenKeys = new Set<string>()
    for (const req of effectiveTargets) {
      const key = sha256Hex(Buffer.from(normalizeComparablePath(req.targetPath), 'utf8'))
      if (seenKeys.has(key))
        continue
      seenKeys.add(key)
      const lockPath = resolve(sharedLockRoot, `${key}.lock`)
      const targetMetaPath = resolve(sharedLockRoot, `${key}.target.json`)
      const walLocationPath = resolve(sharedLockRoot, `${key}.wal-location.json`)

      let fd: number
      try {
        fd = openSync(lockPath, openFlags)
      }
      catch (err) {
        const code = (err as NodeJS.ErrnoException | undefined)?.code
        if (code === 'EBUSY' || code === 'EEXIST' || code === 'EPERM' || code === 'EACCES') {
          throw new Error(
            `Protected target "${req.targetPath}" is already locked by another active isolation transaction (${code}).`,
          )
        }
        throw err
      }

      const metaJson = JSON.stringify({
        schemaVersion: 'airi-isolation-target-lock.v1',
        pid: ownerPid,
        transactionId,
        kind: req.kind,
        targetPath: req.targetPath,
        acquiredAt: new Date().toISOString(),
      }, null, 2)
      const payload = Buffer.from(metaJson, 'utf8')
      writeSync(fd, payload, 0, payload.length, 0)
      fsyncSync(fd)
      writeFileAtomicSync(targetMetaPath, metaJson)

      acquired.push({
        targetPath: req.targetPath,
        key,
        lockPath,
        targetMetaPath,
        walLocationPath,
        fd,
        closed: false,
      })
    }
    return acquired
  }
  catch (err) {
    releaseTargetLockHandlesUnderRegistrySync(acquired)
    throw err
  }
  finally {
    try {
      closeSync(registryFd)
    }
    catch {
      // Ignore registry close error
    }
    try {
      rmSync(registryLockPath, { force: true })
    }
    catch {
      // Safe on Windows if another caller immediately opens registry lock
    }
  }
}

function releaseTargetLockHandlesUnderRegistrySync(locks: readonly AcquiredTargetLockHandle[]): void {
  for (let i = locks.length - 1; i >= 0; i--) {
    const lock = locks[i]!
    if (lock.closed)
      continue
    lock.closed = true
    // `V2-02` (`M8.2.3`): Unlink `.target.json` BEFORE closing the OS exclusive lock descriptor (`lock.fd`)
    // and while holding `__registry.lock`, so a contending process can never acquire `lockPath`, write fresh
    // `.target.json` metadata, and have the releasing process unlink the new holder's metadata!
    try {
      rmSync(lock.targetMetaPath, { force: true })
    }
    catch {
      // Best-effort sidecar cleanup before releasing exclusive handle
    }
    try {
      closeSync(lock.fd)
    }
    catch {
      // Ignore already-closed descriptor
    }
    try {
      rmSync(lock.lockPath, { force: true })
    }
    catch {
      // On Windows another contender may immediately acquire the released handle; safe to leave file shell
    }
  }
}

function releaseExclusiveTargetLocksSync(
  sharedLockRoot: string,
  locks: readonly AcquiredTargetLockHandle[],
  registryLockTimeoutMs = 3000,
): void {
  if (locks.length === 0 || locks.every(l => l.closed))
    return
  // `V2-02` (`M8.2.4`): Always acquire `__registry.lock` (creating `sharedLockRoot` if needed and failing closed
  // on timeout/error) BEFORE unlinking `.target.json` or closing target lock descriptors!
  const { registryFd, registryLockPath } = acquireRegistryLockFdSync(sharedLockRoot, registryLockTimeoutMs)
  try {
    releaseTargetLockHandlesUnderRegistrySync(locks)
  }
  finally {
    try {
      closeSync(registryFd)
    }
    catch {
      // Ignore registry close error
    }
    try {
      rmSync(registryLockPath, { force: true })
    }
    catch {
      // Safe on Windows if another caller immediately opens registry lock
    }
  }
}

let atomicWriteCounter = 0
let walTransactionCounter = 0

function sha256Hex(buf: Buffer): string {
  return createHash('sha256').update(buf).digest('hex')
}

function computeFileSha256Sync(filePath: string): string {
  const fd = openSync(filePath, 'r')
  try {
    const hash = createHash('sha256')
    const chunkBuf = Buffer.allocUnsafe(4 * 1024 * 1024)
    let bytesRead = 0
    do {
      bytesRead = readSync(fd, chunkBuf, 0, chunkBuf.length, null)
      if (bytesRead > 0)
        hash.update(chunkBuf.subarray(0, bytesRead))
    } while (bytesRead > 0)
    return hash.digest('hex')
  }
  finally {
    closeSync(fd)
  }
}

function writeFileAtomicSync(targetPath: string, content: Buffer | string): void {
  mkdirSync(dirname(targetPath), { recursive: true })
  const tmpPath = `${targetPath}.airi-tmp-${process.pid}-${++atomicWriteCounter}`
  const buf = typeof content === 'string' ? Buffer.from(content, 'utf8') : content
  const fd = openSync(tmpPath, 'w')
  try {
    let offset = 0
    while (offset < buf.length) {
      offset += writeSync(fd, buf, offset, buf.length - offset)
    }
    fsyncSync(fd)
  }
  finally {
    closeSync(fd)
  }

  // `R2-05`: Strictly atomic rename replacement (with brief retry for transient Windows EPERM/EBUSY).
  // NEVER fall back to non-atomic direct `writeFileSync(targetPath, buf)` truncation!
  let lastRenameErr: unknown
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      renameSync(tmpPath, targetPath)
      return
    }
    catch (err) {
      lastRenameErr = err
      const code = (err as NodeJS.ErrnoException | undefined)?.code
      if (code !== 'EPERM' && code !== 'EBUSY' && code !== 'EACCES')
        break
    }
  }
  try {
    rmSync(tmpPath, { force: true })
  }
  catch {
    // Best-effort temp cleanup before propagating rename error
  }
  throw lastRenameErr instanceof Error
    ? lastRenameErr
    : new Error(`Atomic file replacement failed for "${targetPath}": ${String(lastRenameErr)}`)
}

function normalizeComparablePath(rawPath: string): string {
  const resolved = resolve(rawPath)
  const parsed = parse(resolved)
  const trimmed = resolved.length > parsed.root.length ? resolved.replace(/[\\/]+$/, '') : resolved
  return process.platform === 'win32' ? trimmed.toLowerCase() : trimmed
}

function isSameOrSubPath(parentPath: string, candidatePath: string): boolean {
  const normParent = normalizeComparablePath(parentPath)
  const normCand = normalizeComparablePath(candidatePath)
  if (normParent === normCand)
    return true
  const rel = relative(normParent, normCand)
  return rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel)
}

function arePathsOverlapping(pathA: string, pathB: string): boolean {
  return isSameOrSubPath(pathA, pathB) || isSameOrSubPath(pathB, pathA)
}

function assertNoSymlinkChainSync(rootDir: string, targetPath: string, label: string): void {
  const normRoot = resolve(rootDir)
  const normTarget = resolve(targetPath)
  const rel = relative(normRoot, normTarget)
  if (!rel || rel.startsWith('..') || isAbsolute(rel))
    return
  const parts = rel.split(/[\\/]+/).filter(Boolean)
  let cur = normRoot
  if (existsSync(cur) && lstatSync(cur).isSymbolicLink()) {
    throw new Error(`${label} root cannot be a symlink or directory junction: ${cur}`)
  }
  for (const part of parts) {
    cur = join(cur, part)
    if (existsSync(cur) && lstatSync(cur).isSymbolicLink()) {
      throw new Error(`${label} cannot traverse symlink or directory junction: ${cur}`)
    }
  }
}

function assertStrictContainedPath(rootDir: string, rawRelativePath: string, label: string): string {
  if (!rawRelativePath || !rawRelativePath.trim())
    throw new Error(`${label} cannot be empty.`)
  if (isAbsolute(rawRelativePath) || /^[a-z]:/i.test(rawRelativePath.trim()))
    throw new Error(`${label} must be a relative path inside ${rootDir}, got "${rawRelativePath}".`)
  const resolvedRoot = resolve(rootDir)
  const resolvedTarget = resolve(resolvedRoot, rawRelativePath)
  const rel = relative(resolvedRoot, resolvedTarget)
  if (!rel || rel === '.' || rel.startsWith('..') || isAbsolute(rel)) {
    throw new Error(`${label} escapes target root (${resolvedRoot}): "${rawRelativePath}" -> "${resolvedTarget}".`)
  }
  assertNoSymlinkChainSync(resolvedRoot, resolvedTarget, label)
  return resolvedTarget
}

function assertNoJunctionAncestorsSync(targetPath: string, label: string): void {
  let probe = resolve(targetPath)
  while (true) {
    if (existsSync(probe) && lstatSync(probe).isSymbolicLink()) {
      throw new Error(`Unsafe ${label} (symlink/junction in ancestor chain disallowed): ${probe}`)
    }
    const parent = dirname(probe)
    if (parent === probe)
      break
    probe = parent
  }
}

function assertEmptyOrOwnedSandboxSync(workDir: string): void {
  if (!existsSync(workDir))
    return
  if (lstatSync(workDir).isSymbolicLink()) {
    throw new Error(`Refusing to clean symbolic link / junction workDir: ${workDir}`)
  }
  const entries = readdirSync(workDir)
  if (entries.length === 0)
    return

  const ownerMarkerPath = resolve(workDir, '.airi-sandbox-owner.json')
  if (!existsSync(ownerMarkerPath) || lstatSync(ownerMarkerPath).isSymbolicLink()) {
    throw new Error(
      `Refusing to clean non-empty unowned directory "${workDir}" (missing valid .airi-sandbox-owner.json).`,
    )
  }
  let parsedOwner: { workDir?: unknown, schemaVersion?: unknown }
  try {
    parsedOwner = JSON.parse(readFileSync(ownerMarkerPath, 'utf8')) as { workDir?: unknown, schemaVersion?: unknown }
  }
  catch (err) {
    throw new Error(
      `Refusing to clean "${workDir}": unreadable .airi-sandbox-owner.json (${err instanceof Error ? err.message : String(err)}).`,
    )
  }
  if (
    parsedOwner.schemaVersion !== 'airi-sandbox-owner.v1'
    || typeof parsedOwner.workDir !== 'string'
    || normalizeComparablePath(parsedOwner.workDir) !== normalizeComparablePath(workDir)
  ) {
    throw new Error(
      `Refusing to clean "${workDir}": .airi-sandbox-owner.json schemaVersion or ownership mismatch (schemaVersion="${String(parsedOwner.schemaVersion)}", recorded="${String(parsedOwner.workDir)}").`,
    )
  }
}

function assertSafeSandboxWorkDir(
  rawWorkDir: string,
  workDir: string,
  repoRoot: string,
  protectedPaths: readonly string[],
): void {
  if (!rawWorkDir || !rawWorkDir.trim()) {
    throw new Error('DesktopLaunchIsolationConfig.workDir cannot be empty.')
  }
  const parsed = parse(workDir)
  if (normalizeComparablePath(workDir) === normalizeComparablePath(parsed.root)) {
    throw new Error(`Unsafe isolation workDir (filesystem root disallowed): ${workDir}`)
  }
  const forbiddenExactRoots = [
    homedir(),
    resolve(repoRoot),
    process.env.USERPROFILE,
    process.env.APPDATA,
    process.env.LOCALAPPDATA,
    process.env.WINDIR,
    process.env.ProgramFiles,
    process.env['ProgramFiles(x86)'],
  ].filter((v): v is string => Boolean(v && v.trim()))

  // `R2-02` P0: Block `workDir` if it equals OR is an ancestor containing any protected system/repo root!
  for (const rootCandidate of forbiddenExactRoots) {
    if (isSameOrSubPath(workDir, rootCandidate)) {
      throw new Error(`Unsafe isolation workDir (matches or contains protected system/repo root "${rootCandidate}"): ${workDir}`)
    }
  }

  // `R2-02` P0: Inspect the ENTIRE ancestor chain up to drive root for symlinks/junctions!
  assertNoJunctionAncestorsSync(workDir, 'isolation workDir')

  for (const protectedPath of protectedPaths) {
    if (arePathsOverlapping(workDir, protectedPath)) {
      throw new Error(`Unsafe isolation workDir "${workDir}" overlaps protected path "${protectedPath}".`)
    }
  }
}

export function expandWindowsEnvVars(rawPath: string): string {
  return rawPath.replace(/%([^%]+)%/g, (full, name: string) => {
    const val = process.env[name]
    return val !== undefined ? val : full
  })
}

function replaceTemplateTokens(raw: string, workDir: string, isolatedIniPath?: string): string {
  const workDirDoubleBackslash = workDir.replaceAll('\\', '\\\\')
  const workDirForward = workDir.replaceAll('\\', '/')
  return raw
    .replaceAll('{{workDir}}', workDir)
    .replaceAll('{{workDirEscaped}}', workDirDoubleBackslash)
    .replaceAll('{{workDirPosix}}', workDirForward)
    .replaceAll('{{isolatedIniPath}}', isolatedIniPath ?? '')
}

/**
 * Applies regex text replacements while preserving original BOM & encoding
 * (`UTF-16LE` with `FF FE`, `UTF-8` with `EF BB BF`, or BOM-free `UTF-8`).
 */
export function applyEncodingPreservingTextReplacements(
  rawBytes: Buffer,
  rules: readonly DesktopTextReplacementRule[],
  tokenExpander: (val: string) => string = v => v,
): Buffer {
  const isUtf16Le = rawBytes.length >= 2 && rawBytes[0] === 0xFF && rawBytes[1] === 0xFE
  const isUtf8Bom = !isUtf16Le && rawBytes.length >= 3 && rawBytes[0] === 0xEF && rawBytes[1] === 0xBB && rawBytes[2] === 0xBF

  let text = isUtf16Le
    ? rawBytes.subarray(2).toString('utf16le')
    : (isUtf8Bom ? rawBytes.subarray(3).toString('utf8') : rawBytes.toString('utf8'))

  for (const rule of rules) {
    const re = new RegExp(rule.pattern, rule.flags ?? 'g')
    text = text.replace(re, tokenExpander(rule.replacement))
  }

  if (isUtf16Le) {
    const body = Buffer.from(text, 'utf16le')
    return Buffer.concat([Buffer.from([0xFF, 0xFE]), body])
  }
  if (isUtf8Bom) {
    const body = Buffer.from(text, 'utf8')
    return Buffer.concat([Buffer.from([0xEF, 0xBB, 0xBF]), body])
  }
  return Buffer.from(text, 'utf8')
}

const FORBIDDEN_JSON_PATCH_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

function expandJsonPatchValue(
  value: unknown,
  tokenExpander: (val: string) => string,
): unknown {
  if (typeof value === 'string')
    return tokenExpander(value)
  if (Array.isArray(value))
    return value.map(item => expandJsonPatchValue(item, tokenExpander))
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (FORBIDDEN_JSON_PATCH_KEYS.has(k))
        throw new Error(`Unsafe JSON patch key disallowed: "${k}".`)
      out[k] = expandJsonPatchValue(v, tokenExpander)
    }
    return out
  }
  return value
}

function setNestedJsonPath(
  root: Record<string, unknown>,
  rawPath: string,
  value: unknown,
): void {
  const trimmed = rawPath.trim()
  if (!trimmed)
    throw new Error('JSON patch key path cannot be empty.')
  const segments = trimmed.split('.')
  for (const seg of segments) {
    if (!seg || FORBIDDEN_JSON_PATCH_KEYS.has(seg))
      throw new Error(`Invalid or unsafe JSON patch path segment "${seg}" in "${rawPath}".`)
  }
  let cursor: Record<string, unknown> = root
  for (let i = 0; i < segments.length - 1; i++) {
    const seg = segments[i]!
    const existing = cursor[seg]
    if (!existing || typeof existing !== 'object' || Array.isArray(existing)) {
      const nextObj: Record<string, unknown> = {}
      cursor[seg] = nextObj
      cursor = nextObj
    }
    else {
      cursor = existing as Record<string, unknown>
    }
  }
  cursor[segments.at(-1)!] = value
}

/**
 * Applies generic JSON object key/value overrides (`M14-3`, `I2 = 0`) while preserving
 * UTF-8 BOM presence and validating root JSON object integrity before atomic write-back.
 * Supports top-level keys (`"IS_FULLSCREEN": 0`) and dotted nested paths (`"BGM.TYPE": 0`).
 */
export function applyEncodingPreservingJsonPatches(
  rawBytes: Buffer | undefined,
  rules: readonly Pick<DesktopDirJsonPatchRule, 'set' | 'indent'>[],
  tokenExpander: (val: string) => string = v => v,
): Buffer {
  const isUtf8Bom = Boolean(
    rawBytes
    && rawBytes.length >= 3
    && rawBytes[0] === 0xEF
    && rawBytes[1] === 0xBB
    && rawBytes[2] === 0xBF,
  )
  let rootObj: Record<string, unknown> = {}
  if (rawBytes !== undefined) {
    const rawText = (isUtf8Bom ? rawBytes.subarray(3) : rawBytes).toString('utf8').trim()
    if (rawText.length > 0) {
      let parsed: unknown
      try {
        parsed = JSON.parse(rawText)
      }
      catch (err) {
        throw new Error(`Failed to parse JSON patch target: ${err instanceof Error ? err.message : String(err)}`)
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('JSON patch target root must be a plain JSON object.')
      }
      rootObj = parsed as Record<string, unknown>
    }
  }

  let indent: number | undefined = 2
  for (const rule of rules) {
    if (rule.indent !== undefined)
      indent = Math.max(0, Math.min(8, Math.floor(rule.indent)))
    for (const [keyPath, rawVal] of Object.entries(rule.set)) {
      setNestedJsonPath(rootObj, keyPath, expandJsonPatchValue(rawVal, tokenExpander))
    }
  }

  const serialized = indent && indent > 0
    ? `${JSON.stringify(rootObj, null, indent)}\n`
    : JSON.stringify(rootObj)
  const body = Buffer.from(serialized, 'utf8')
  return isUtf8Bom ? Buffer.concat([Buffer.from([0xEF, 0xBB, 0xBF]), body]) : body
}

/**
 * Patches an INI document in-memory across named `[Section]` blocks while preserving
 * line endings and unrelated sections.
 */
export function patchIniDocumentText(
  content: string,
  patches: readonly DesktopIniSectionPatch[],
  tokenExpander: (val: string) => string = v => v,
): string {
  const eol = content.includes('\r\n') ? '\r\n' : '\n'
  const lines = content.split(/\r?\n/)

  for (const patch of patches) {
    const targetHeader = `[${patch.section.trim()}]`.toLowerCase()
    let secStart = -1
    let secEnd = lines.length
    for (let i = 0; i < lines.length; i++) {
      const trimmed = lines[i]!.trim()
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        if (secStart === -1 && trimmed.toLowerCase() === targetHeader) {
          secStart = i
        }
        else if (secStart !== -1) {
          secEnd = i
          break
        }
      }
    }

    if (secStart === -1) {
      if (lines.length > 0 && lines.at(-1) !== '')
        lines.push('')
      lines.push(`[${patch.section.trim()}]`)
      for (const [k, rawV] of Object.entries(patch.settings))
        lines.push(`${k}=${tokenExpander(rawV)}`)
      continue
    }

    for (const [key, rawVal] of Object.entries(patch.settings)) {
      const expandedVal = tokenExpander(rawVal)
      const keyLower = key.trim().toLowerCase()
      let replaced = false
      for (let j = secStart + 1; j < secEnd; j++) {
        const eqIdx = lines[j]!.indexOf('=')
        if (eqIdx > 0) {
          const existingKey = lines[j]!.slice(0, eqIdx).trim().toLowerCase()
          if (existingKey === keyLower) {
            lines[j] = `${key}=${expandedVal}`
            replaced = true
            break
          }
        }
      }
      if (!replaced) {
        lines.splice(secStart + 1, 0, `${key}=${expandedVal}`)
        secEnd += 1
      }
    }
  }

  return lines.join(eol)
}

/**
 * Clears a 32-bit integer inside a gzipped binary save-state payload (e.g. hardware
 * audio channel enable bitmask) inside the isolated copy ONLY, leaving original user
 * files 100% untouched.
 */
export function zeroInt32InGzipPayload(
  compressedBytes: Buffer,
  patch: DesktopGzipInt32ZeroPatch,
): Buffer {
  const payload = Buffer.from(gunzipSync(compressedBytes))
  if (patch.offset < 0 || payload.length < patch.offset + 4) {
    throw new Error(`Gzip payload (${payload.length} B) is shorter than patch offset ${patch.offset} + 4.`)
  }
  if (patch.expectedVersionInt32AtZero !== undefined) {
    const version = payload.readInt32LE(0)
    if (version !== patch.expectedVersionInt32AtZero) {
      throw new Error(`Unexpected gzip state header version ${version} (expected ${patch.expectedVersionInt32AtZero}).`)
    }
  }
  if (patch.maxAllowedBitmask !== undefined) {
    const curVal = payload.readInt32LE(patch.offset)
    if (curVal < 0 || (curVal & ~patch.maxAllowedBitmask) !== 0) {
      throw new Error(`Unexpected bitmask 0x${curVal.toString(16)} at offset ${patch.offset}.`)
    }
  }
  payload.writeInt32LE(0, patch.offset)
  return gzipSync(payload)
}

export function captureReadOnlyPathSnapshot(rawPath: string): ReadOnlyPathDigestSnapshot {
  const rootPath = resolve(expandWindowsEnvVars(rawPath))
  const entries: ReadOnlyPathDigestSnapshot['entries'] = {}
  if (!existsSync(rootPath))
    return { rootPath, existed: false, entries }

  const st = lstatSync(rootPath)
  if (st.isSymbolicLink()) {
    const linkTarget = readlinkSync(rootPath)
    entries['.'] = {
      size: 0,
      sha256: `symlink:${sha256Hex(Buffer.from(linkTarget, 'utf8'))}`,
      mtimeMs: Math.round(st.mtimeMs),
    }
    return { rootPath, existed: true, entries }
  }

  if (st.isFile()) {
    entries['.'] = {
      size: st.size,
      sha256: computeFileSha256Sync(rootPath),
      mtimeMs: Math.round(st.mtimeMs),
    }
    return { rootPath, existed: true, entries }
  }

  if (st.isDirectory()) {
    const walk = (currDir: string) => {
      const names = readdirSync(currDir).sort()
      for (const name of names) {
        const child = join(currDir, name)
        const relKey = relative(rootPath, child).replaceAll('\\', '/')
        const cst = lstatSync(child)
        if (cst.isSymbolicLink()) {
          const linkTarget = readlinkSync(child)
          entries[relKey] = {
            size: 0,
            sha256: `symlink:${sha256Hex(Buffer.from(linkTarget, 'utf8'))}`,
            mtimeMs: Math.round(cst.mtimeMs),
          }
          continue
        }
        if (cst.isDirectory()) {
          walk(child)
        }
        else if (cst.isFile()) {
          entries[relKey] = {
            size: cst.size,
            sha256: computeFileSha256Sync(child),
            mtimeMs: Math.round(cst.mtimeMs),
          }
        }
      }
    }
    walk(rootPath)
  }
  return { rootPath, existed: true, entries }
}

export function diffReadOnlySnapshots(
  before: readonly ReadOnlyPathDigestSnapshot[],
  after: readonly ReadOnlyPathDigestSnapshot[],
): string[] {
  const violations: string[] = []
  for (let i = 0; i < before.length; i++) {
    const b = before[i]!
    const a = after[i]
    if (!a) {
      violations.push(`Missing post-run snapshot for ${b.rootPath}`)
      continue
    }
    if (b.existed !== undefined && a.existed !== undefined && b.existed !== a.existed) {
      violations.push(`Protected source root existence changed for ${b.rootPath}: before=${b.existed} after=${a.existed}`)
      continue
    }
    const bKeys = Object.keys(b.entries).sort()
    const aKeys = Object.keys(a.entries).sort()
    if (bKeys.join('|') !== aKeys.join('|')) {
      violations.push(`Directory entry list changed in ${b.rootPath}: before=[${bKeys.join(',')}] after=[${aKeys.join(',')}]`)
      continue
    }
    for (const k of bKeys) {
      const be = b.entries[k]!
      const ae = a.entries[k]!
      if (be.size !== ae.size || be.sha256 !== ae.sha256 || be.mtimeMs !== ae.mtimeMs) {
        violations.push(`Protected source file mutated: ${k === '.' ? b.rootPath : join(b.rootPath, k)}`)
      }
    }
  }
  return violations
}

interface BackedUpDirectoryFileRecord {
  absPath: string
  relativePosixPath: string
  originalBytes: Buffer
  sha256: string
  patchedSha256?: string
  atimeMs: number
  mtimeMs: number
}

interface WalIniManifest {
  kind: 'ini'
  status: 'ACTIVE' | 'COMMITTED_CLEAN' | 'RECOVERED_ON_STARTUP'
  transactionId?: string
  ownerPid?: number
  spawnedPid?: number
  targetPath: string
  existedBefore: boolean
  originalSha256?: string
  createdAt: string
  recoveredAt?: string
}

interface WalDirManifest {
  kind: 'dir'
  status: 'ACTIVE' | 'COMMITTED_CLEAN' | 'RECOVERED_ON_STARTUP'
  transactionId?: string
  ownerPid?: number
  spawnedPid?: number
  targetPath: string
  existedBefore: boolean
  unexpectedNewFilePolicy: 'quarantine_and_clean' | 'preserve_in_place'
  createdAt: string
  recoveredAt?: string
  files: Array<{
    relativePosixPath: string
    size: number
    sha256: string
    patchedSha256?: string
    atimeMs: number
    mtimeMs: number
  }>
}

function collectFilesRecursivelySync(rootDir: string, rejectSymlinks = true): Array<{ absPath: string, relPosix: string }> {
  if (!existsSync(rootDir))
    return []
  if (rejectSymlinks && lstatSync(rootDir).isSymbolicLink()) {
    throw new Error(`Refusing to traverse symbolic link or directory junction root: ${rootDir}`)
  }
  const out: Array<{ absPath: string, relPosix: string }> = []
  const walk = (currDir: string) => {
    const names = readdirSync(currDir).sort()
    for (const name of names) {
      const child = join(currDir, name)
      const st = lstatSync(child)
      if (st.isSymbolicLink()) {
        if (rejectSymlinks)
          throw new Error(`Refusing to traverse symbolic link or directory junction inside protected directory: ${child}`)
        continue
      }
      if (st.isDirectory()) {
        walk(child)
      }
      else if (st.isFile()) {
        out.push({
          absPath: child,
          relPosix: relative(rootDir, child).replaceAll('\\', '/'),
        })
      }
    }
  }
  walk(rootDir)
  return out
}

function removeEmptySubdirectoriesSync(rootDir: string): void {
  if (!existsSync(rootDir))
    return
  const walk = (currDir: string): boolean => {
    const names = readdirSync(currDir)
    for (const name of names) {
      const child = join(currDir, name)
      const st = lstatSync(child)
      if (!st.isSymbolicLink() && st.isDirectory()) {
        const childEmpty = walk(child)
        if (childEmpty)
          rmSync(child, { recursive: true, force: true })
      }
    }
    return readdirSync(currDir).length === 0
  }
  const names = readdirSync(rootDir)
  for (const name of names) {
    const child = join(rootDir, name)
    const st = lstatSync(child)
    if (!st.isSymbolicLink() && st.isDirectory() && walk(child))
      rmSync(child, { recursive: true, force: true })
  }
}

function computeWalSlotDir(walRootDir: string, prefix: 'ini' | 'dir', targetPath: string): string {
  const key = sha256Hex(Buffer.from(normalizeComparablePath(targetPath), 'utf8')).slice(0, 16)
  return resolve(walRootDir, `${prefix}-${key}`)
}

function isValidWalTransactionId(txId: unknown): txId is string {
  return typeof txId === 'string' && /^[\w-]{1,120}$/.test(txId)
}

function isValidOptionalPositivePid(pid: unknown): boolean {
  return pid === undefined || (typeof pid === 'number' && Number.isInteger(pid) && pid > 0)
}

function readValidatedIniManifestSync(slotDir: string): WalIniManifest | undefined {
  assertNoJunctionAncestorsSync(slotDir, 'WAL slot')
  const manifestPath = resolve(slotDir, 'wal-manifest.json')
  if (!existsSync(manifestPath))
    return undefined
  let parsed: unknown
  try {
    parsed = JSON.parse(readFileSync(manifestPath, 'utf8'))
  }
  catch (err) {
    throw new Error(`Corrupt INI WAL manifest JSON at "${manifestPath}": ${err instanceof Error ? err.message : String(err)}`)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Invalid INI WAL manifest object at "${manifestPath}".`)
  }
  const rec = parsed as Partial<WalIniManifest>
  if (
    rec.kind !== 'ini'
    || (rec.status !== 'ACTIVE' && rec.status !== 'COMMITTED_CLEAN' && rec.status !== 'RECOVERED_ON_STARTUP')
    || typeof rec.targetPath !== 'string'
    || !rec.targetPath.trim()
    || typeof rec.existedBefore !== 'boolean'
    || (rec.transactionId !== undefined && !isValidWalTransactionId(rec.transactionId))
    || !isValidOptionalPositivePid(rec.ownerPid)
    || !isValidOptionalPositivePid(rec.spawnedPid)
  ) {
    throw new Error(`Invalid INI WAL manifest schema at "${manifestPath}".`)
  }
  if (
    (rec.originalSha256 !== undefined && (typeof rec.originalSha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(rec.originalSha256)))
    || rec.existedBefore !== Boolean(rec.originalSha256)
  ) {
    throw new Error(`Contradictory INI WAL manifest at "${manifestPath}".`)
  }
  return rec as WalIniManifest
}

function readValidatedDirManifestSync(slotDir: string): WalDirManifest | undefined {
  assertNoJunctionAncestorsSync(slotDir, 'WAL slot')
  const manifestPath = resolve(slotDir, 'wal-manifest.json')
  if (!existsSync(manifestPath))
    return undefined
  let parsed: unknown
  try {
    parsed = JSON.parse(readFileSync(manifestPath, 'utf8'))
  }
  catch (err) {
    throw new Error(`Corrupt directory WAL manifest JSON at "${manifestPath}": ${err instanceof Error ? err.message : String(err)}`)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Invalid directory WAL manifest object at "${manifestPath}".`)
  }
  const rec = parsed as Partial<WalDirManifest>
  if (
    rec.kind !== 'dir'
    || (rec.status !== 'ACTIVE' && rec.status !== 'COMMITTED_CLEAN' && rec.status !== 'RECOVERED_ON_STARTUP')
    || typeof rec.targetPath !== 'string'
    || !rec.targetPath.trim()
    || typeof rec.existedBefore !== 'boolean'
    || (rec.unexpectedNewFilePolicy !== 'quarantine_and_clean' && rec.unexpectedNewFilePolicy !== 'preserve_in_place')
    || (rec.transactionId !== undefined && !isValidWalTransactionId(rec.transactionId))
    || !isValidOptionalPositivePid(rec.ownerPid)
    || !isValidOptionalPositivePid(rec.spawnedPid)
    || !Array.isArray(rec.files)
    || rec.files.some(f => !f || typeof f.relativePosixPath !== 'string' || typeof f.sha256 !== 'string' || typeof f.size !== 'number')
  ) {
    throw new Error(`Invalid directory WAL manifest schema at "${manifestPath}".`)
  }
  if (!rec.existedBefore && rec.files.length > 0) {
    throw new Error(`Contradictory directory WAL manifest at "${manifestPath}" (existedBefore=false with non-empty files).`)
  }
  return rec as WalDirManifest
}

function assertWalNotOwnedByLiveProcessSync(
  manifest: Pick<WalIniManifest | WalDirManifest, 'ownerPid' | 'spawnedPid' | 'targetPath' | 'transactionId'>,
  checkProcessAlive: (pid: number) => boolean,
): void {
  if (typeof manifest.spawnedPid === 'number' && manifest.spawnedPid > 0 && checkProcessAlive(manifest.spawnedPid)) {
    throw new Error(
      `Refusing to recover ACTIVE WAL (${manifest.transactionId ?? 'unknown'}) for "${manifest.targetPath}": managed target process PID=${manifest.spawnedPid} is still alive.`,
    )
  }
  if (
    typeof manifest.ownerPid === 'number'
    && manifest.ownerPid > 0
    && checkProcessAlive(manifest.ownerPid)
  ) {
    throw new Error(
      `Refusing to recover ACTIVE WAL (${manifest.transactionId ?? 'unknown'}) for "${manifest.targetPath}": owner runner process PID=${manifest.ownerPid} is still alive.`,
    )
  }
}

function writeAndVerifyQuarantineCopySync(dstPath: string, rawBytes: Buffer): void {
  const expectedSha = sha256Hex(rawBytes)
  writeFileAtomicSync(dstPath, rawBytes)
  const actualSha = sha256Hex(readFileSync(dstPath))
  if (actualSha !== expectedSha) {
    throw new Error(`Quarantine copy SHA-256 verification failed for "${dstPath}".`)
  }
}

function recoverPendingIniWalSync(
  slotDir: string,
  expectedPath: string,
  checkProcessAlive: (pid: number) => boolean,
): boolean {
  const manifestPath = resolve(slotDir, 'wal-manifest.json')
  const manifest = readValidatedIniManifestSync(slotDir)
  if (!manifest || manifest.status !== 'ACTIVE')
    return false

  if (normalizeComparablePath(manifest.targetPath) !== normalizeComparablePath(expectedPath)) {
    throw new Error(
      `INI WAL target mismatch at "${slotDir}": manifest="${manifest.targetPath}" expected="${expectedPath}".`,
    )
  }
  assertWalNotOwnedByLiveProcessSync(manifest, checkProcessAlive)
  assertNoJunctionAncestorsSync(expectedPath, 'INI WAL target')

  const backupPath = resolve(slotDir, 'original.ini.bak')
  if (!manifest.existedBefore) {
    if (existsSync(expectedPath)) {
      if (lstatSync(expectedPath).isSymbolicLink()) {
        throw new Error(`Refusing to delete symbolic link INI target during WAL recovery: ${expectedPath}`)
      }
      rmSync(expectedPath, { force: true })
    }
  }
  else {
    if (!existsSync(backupPath)) {
      throw new Error(`Crashed INI WAL at ${slotDir} is missing original.ini.bak for ${expectedPath}.`)
    }
    const raw = readFileSync(backupPath)
    if (!manifest.originalSha256 || sha256Hex(raw) !== manifest.originalSha256) {
      throw new Error(`Crashed INI WAL backup SHA-256 corrupted in ${backupPath}.`)
    }
    writeFileAtomicSync(expectedPath, raw)
    const afterSha = sha256Hex(readFileSync(expectedPath))
    if (afterSha !== manifest.originalSha256) {
      throw new Error(`Failed to verify crashed INI WAL restoration for ${expectedPath}.`)
    }
  }
  manifest.status = 'RECOVERED_ON_STARTUP'
  manifest.recoveredAt = new Date().toISOString()
  writeFileAtomicSync(manifestPath, JSON.stringify(manifest, null, 2))
  return true
}

function recoverPendingDirWalSync(
  slotDir: string,
  expectedPath: string,
  checkProcessAlive: (pid: number) => boolean,
): boolean {
  const manifestPath = resolve(slotDir, 'wal-manifest.json')
  const manifest = readValidatedDirManifestSync(slotDir)
  if (!manifest || manifest.status !== 'ACTIVE')
    return false

  if (normalizeComparablePath(manifest.targetPath) !== normalizeComparablePath(expectedPath)) {
    throw new Error(
      `Directory WAL target mismatch at "${slotDir}": manifest="${manifest.targetPath}" expected="${expectedPath}".`,
    )
  }
  assertWalNotOwnedByLiveProcessSync(manifest, checkProcessAlive)
  assertNoJunctionAncestorsSync(expectedPath, 'Directory WAL target')

  assertNoJunctionAncestorsSync(slotDir, 'WAL slot')
  const filesDir = resolve(slotDir, 'files')
  const txFolder = manifest.transactionId ?? `crash-${Date.now()}`
  if (!isValidWalTransactionId(txFolder)) {
    throw new Error(`Invalid WAL transactionId for quarantine path: "${String(txFolder)}".`)
  }
  const crashQuarantineDir = assertStrictContainedPath(slotDir, `quarantine/${txFolder}/new`, 'WAL quarantine')
  const crashModifiedQuarantineDir = assertStrictContainedPath(slotDir, `quarantine/${txFolder}/modified`, 'WAL modified quarantine')

  // `R2-04` + `R2-05`: Pre-verify EVERY backup file and its SHA-256 digest BEFORE touching `expectedPath`!
  const verifiedBackups = new Map<string, { rec: WalDirManifest['files'][number], raw: Buffer, targetAbs: string }>()
  if (manifest.existedBefore) {
    for (const rec of manifest.files) {
      const bakSrc = assertStrictContainedPath(filesDir, rec.relativePosixPath, 'WAL backup file')
      if (!existsSync(bakSrc)) {
        throw new Error(`Crashed directory WAL at ${slotDir} is missing backup file ${rec.relativePosixPath}.`)
      }
      const raw = readFileSync(bakSrc)
      if (sha256Hex(raw) !== rec.sha256) {
        throw new Error(`Crashed directory WAL backup SHA-256 mismatch on ${bakSrc}.`)
      }
      const dst = assertStrictContainedPath(expectedPath, rec.relativePosixPath, 'WAL restore file')
      verifiedBackups.set(normalizeComparablePath(dst), { rec, raw, targetAbs: dst })
    }
  }

  if (!manifest.existedBefore) {
    if (existsSync(expectedPath)) {
      const leftover = collectFilesRecursivelySync(expectedPath, true)
      for (const item of leftover) {
        const qDst = assertStrictContainedPath(crashQuarantineDir, item.relPosix, 'WAL crash quarantine path')
        writeAndVerifyQuarantineCopySync(qDst, readFileSync(item.absPath))
      }
      // `R2-07`: Honor `preserve_in_place` identically during crash recovery!
      if (manifest.unexpectedNewFilePolicy !== 'preserve_in_place') {
        rmSync(expectedPath, { recursive: true, force: true })
      }
    }
  }
  else {
    mkdirSync(expectedPath, { recursive: true })
    const current = collectFilesRecursivelySync(expectedPath, true)
    for (const cur of current) {
      const backed = verifiedBackups.get(normalizeComparablePath(cur.absPath))
      if (!backed) {
        const qDst = assertStrictContainedPath(crashQuarantineDir, cur.relPosix, 'WAL crash quarantine path')
        writeAndVerifyQuarantineCopySync(qDst, readFileSync(cur.absPath))
        if (manifest.unexpectedNewFilePolicy !== 'preserve_in_place')
          rmSync(cur.absPath, { force: true })
      }
      else {
        const curBytes = readFileSync(cur.absPath)
        const curSha = sha256Hex(curBytes)
        if (curSha !== backed.rec.sha256 && (!backed.rec.patchedSha256 || curSha !== backed.rec.patchedSha256)) {
          const qModDst = assertStrictContainedPath(
            crashModifiedQuarantineDir,
            cur.relPosix,
            'WAL crash modified quarantine path',
          )
          writeAndVerifyQuarantineCopySync(qModDst, curBytes)
        }
      }
    }
    removeEmptySubdirectoriesSync(expectedPath)

    for (const { rec, raw, targetAbs } of verifiedBackups.values()) {
      writeFileAtomicSync(targetAbs, raw)
      const restoredSha = sha256Hex(readFileSync(targetAbs))
      if (restoredSha !== rec.sha256) {
        throw new Error(`Post-restore SHA-256 verification failed for "${targetAbs}" during directory WAL recovery.`)
      }
      try {
        utimesSync(targetAbs, new Date(rec.atimeMs), new Date(rec.mtimeMs))
      }
      catch {
        // Ignore timestamp update issues on restricted filesystems
      }
    }
  }

  manifest.status = 'RECOVERED_ON_STARTUP'
  manifest.recoveredAt = new Date().toISOString()
  writeFileAtomicSync(manifestPath, JSON.stringify(manifest, null, 2))
  return true
}

/**
 * Guardrail `D5`: Prepares an isolated sandbox directory using an out-of-workDir
 * Write-Ahead Backup Journal (WAL) + two-phase atomic commit.
 */
export function prepareDesktopLaunchIsolation(
  config: DesktopLaunchIsolationConfig,
  repoRoot = process.cwd(),
  options: PrepareDesktopLaunchIsolationOptions = {},
): PreparedIsolationGuard {
  const checkProcessAlive = options.isProcessAliveImpl ?? isProcessAlive
  const terminateProcessSync = options.terminateProcessByPidImpl ?? terminateOwnedProcessByPid
  const effectiveOwnerPid = options.simulatedOwnerPid ?? process.pid
  const sharedLockRoot = options.sharedLockRootDir ?? resolve(tmpdir(), 'airi-desktop-isolation-locks-v1')
  const registryLockTimeoutMs = options.registryLockTimeoutMs ?? 3000
  const transactionId = `tx-${Date.now()}-${effectiveOwnerPid}-${++walTransactionCounter}`
  const rawWorkDir = expandWindowsEnvVars(config.workDir ?? '')
  const workDir = resolve(repoRoot, rawWorkDir)

  const resolvedSourcePaths = (config.sourceReadOnlyPaths ?? []).map(p =>
    resolve(repoRoot, expandWindowsEnvVars(p)),
  )
  const externalIniResolvedPath = config.externalIniGuard
    ? resolve(repoRoot, expandWindowsEnvVars(config.externalIniGuard.iniPath))
    : undefined
  const externalDirResolvedPath = config.externalDirBackupGuard
    ? resolve(repoRoot, expandWindowsEnvVars(config.externalDirBackupGuard.dirPath))
    : undefined

  const protectedPaths = [
    ...resolvedSourcePaths,
    ...(externalIniResolvedPath ? [externalIniResolvedPath] : []),
    ...(externalDirResolvedPath ? [externalDirResolvedPath] : []),
  ]
  assertSafeSandboxWorkDir(rawWorkDir, workDir, repoRoot, protectedPaths)
  // `V2-01` P0: Verify `workDir` is empty or already carries a valid `.airi-sandbox-owner.json` BEFORE ANY sandbox write
  // (regardless of `cleanWorkDirOnStart`), preventing automatic claiming of non-empty user directories!
  assertEmptyOrOwnedSandboxSync(workDir)

  const walRootDir = config.walDir
    ? resolve(repoRoot, expandWindowsEnvVars(config.walDir))
    : resolve(dirname(workDir), '.airi-isolation-wal')
  if (arePathsOverlapping(walRootDir, workDir)) {
    throw new Error(`WAL directory "${walRootDir}" must not overlap workDir "${workDir}".`)
  }
  for (const prot of protectedPaths) {
    if (arePathsOverlapping(walRootDir, prot)) {
      throw new Error(`WAL directory "${walRootDir}" must not overlap protected path "${prot}".`)
    }
  }
  assertNoJunctionAncestorsSync(walRootDir, 'WAL rootDir')
  if (externalDirResolvedPath)
    assertNoJunctionAncestorsSync(externalDirResolvedPath, 'externalDirBackupGuard.dirPath')
  if (externalIniResolvedPath)
    assertNoJunctionAncestorsSync(externalIniResolvedPath, 'externalIniGuard.iniPath')
  mkdirSync(walRootDir, { recursive: true })

  // `R2-01` P0: When `externalIniGuard.iniPath` resides inside `externalDirBackupGuard.dirPath`,
  // unify ALL backup, patch, and recovery ownership under the single directory WAL transaction!
  const iniInsideProtectedDir = Boolean(
    externalIniResolvedPath
    && externalDirResolvedPath
    && isSameOrSubPath(externalDirResolvedPath, externalIniResolvedPath),
  )

  const iniWalSlotDir = (!iniInsideProtectedDir && externalIniResolvedPath && config.externalIniGuard?.patchInPlace)
    ? computeWalSlotDir(walRootDir, 'ini', externalIniResolvedPath)
    : undefined
  const legacyNestedIniWalSlotDir = (iniInsideProtectedDir && externalIniResolvedPath && config.externalIniGuard?.patchInPlace)
    ? computeWalSlotDir(walRootDir, 'ini', externalIniResolvedPath)
    : undefined
  const dirWalSlotDir = externalDirResolvedPath
    ? computeWalSlotDir(walRootDir, 'dir', externalDirResolvedPath)
    : undefined

  // `V2-02` P0: Acquire OS-level exclusive target locks for BOTH `externalDirResolvedPath` AND `externalIniResolvedPath`
  // (whether nested or standalone!) with ancestor/descendant overlap detection BEFORE WAL recovery or snapshotting!
  const lockTargets: Array<{ kind: 'dir' | 'ini', targetPath: string, localSlotDir: string }> = []
  if (externalDirResolvedPath && dirWalSlotDir) {
    lockTargets.push({ kind: 'dir', targetPath: externalDirResolvedPath, localSlotDir: dirWalSlotDir })
  }
  if (externalIniResolvedPath && (iniWalSlotDir || legacyNestedIniWalSlotDir)) {
    lockTargets.push({
      kind: 'ini',
      targetPath: externalIniResolvedPath,
      localSlotDir: (iniWalSlotDir ?? legacyNestedIniWalSlotDir)!,
    })
  }
  lockTargets.sort((a, b) => normalizeComparablePath(a.targetPath).localeCompare(normalizeComparablePath(b.targetPath)))

  const acquiredTargetLocks = acquireExclusiveTargetLockSetSync(
    sharedLockRoot,
    lockTargets,
    transactionId,
    effectiveOwnerPid,
    checkProcessAlive,
    registryLockTimeoutMs,
  )

  options.onTargetLocksAcquired?.(() => {
    releaseExclusiveTargetLocksSync(sharedLockRoot, acquiredTargetLocks, registryLockTimeoutMs)
  })

  let walArmed = false
  try {
    // `R2-01` + `V2-03`: Cross-verify any dual ACTIVE WALs (directory WAL + nested INI WAL, local or foreign)
    // BEFORE modifying disk! Reject conflicting existence flags, original SHA-256 digests, or transaction IDs!
    const verifyDualNestedWalConsistency = (
      dirSlot: string | undefined,
      iniSlot: string | undefined,
      iniTargetPath: string | undefined,
    ) => {
      if (!dirSlot || !iniSlot || !iniTargetPath)
        return
      const pendingIni = readValidatedIniManifestSync(iniSlot)
      const pendingDir = readValidatedDirManifestSync(dirSlot)
      if (!pendingIni || pendingIni.status !== 'ACTIVE' || !pendingDir || pendingDir.status !== 'ACTIVE')
        return
      if (!isSameOrSubPath(pendingDir.targetPath, pendingIni.targetPath))
        return

      const dirIniRecord = pendingDir.files.find(f =>
        normalizeComparablePath(resolve(pendingDir.targetPath, f.relativePosixPath))
        === normalizeComparablePath(pendingIni.targetPath),
      )
      const dirSaysExisted = pendingDir.existedBefore && Boolean(dirIniRecord)
      if (pendingIni.existedBefore !== dirSaysExisted) {
        throw new Error(
          `Conflicting dual ACTIVE WAL existence state for "${iniTargetPath}" (dir existed=${String(dirSaysExisted)}, ini existed=${String(pendingIni.existedBefore)}).`,
        )
      }
      if (pendingIni.existedBefore && dirIniRecord && pendingIni.originalSha256 !== dirIniRecord.sha256) {
        throw new Error(
          `Conflicting dual ACTIVE WAL SHA-256 baseline for "${iniTargetPath}" (dir sha=${dirIniRecord.sha256}, ini sha=${String(pendingIni.originalSha256)}).`,
        )
      }
      if (pendingIni.transactionId && pendingDir.transactionId && pendingIni.transactionId !== pendingDir.transactionId) {
        throw new Error(
          `Conflicting dual ACTIVE WAL transaction ownership for "${iniTargetPath}" (dir tx=${pendingDir.transactionId}, ini tx=${pendingIni.transactionId}).`,
        )
      }
    }

    verifyDualNestedWalConsistency(dirWalSlotDir, legacyNestedIniWalSlotDir, externalIniResolvedPath)

    // Step 0: Recover any pending crashed WAL transactions (including cross-workDir or overlapping WALs recorded in shared lock pointers) BEFORE cleaning workDir or snapshotting!
    let walRecoveredOnStart = false
    const pointerFiles = existsSync(sharedLockRoot)
      ? readdirSync(sharedLockRoot).filter(n => n.endsWith('.wal-location.json'))
      : []
    const foreignDirPointers: Array<{ targetPath: string, walSlotDir: string }> = []
    const foreignIniPointers: Array<{ targetPath: string, walSlotDir: string }> = []
    for (const pf of pointerFiles) {
      try {
        const pointer = JSON.parse(readFileSync(resolve(sharedLockRoot, pf), 'utf8')) as {
          walSlotDir?: unknown
          kind?: unknown
          targetPath?: unknown
        }
        if (
          typeof pointer.walSlotDir === 'string'
          && pointer.walSlotDir.trim()
          && existsSync(pointer.walSlotDir)
          && typeof pointer.targetPath === 'string'
          && pointer.targetPath.trim()
          && lockTargets.some(t => arePathsOverlapping(t.targetPath, pointer.targetPath as string))
        ) {
          if (pointer.kind === 'dir')
            foreignDirPointers.push({ targetPath: pointer.targetPath, walSlotDir: pointer.walSlotDir })
          else if (pointer.kind === 'ini')
            foreignIniPointers.push({ targetPath: pointer.targetPath, walSlotDir: pointer.walSlotDir })
        }
      }
      catch (pointerErr) {
        if (pointerErr instanceof Error && !pointerErr.message.startsWith('Unexpected token'))
          throw pointerErr
      }
    }

    for (const dPtr of [
      ...foreignDirPointers.map(p => p.walSlotDir),
      ...(dirWalSlotDir ? [dirWalSlotDir] : []),
    ]) {
      for (const iPtr of [
        ...foreignIniPointers,
        ...(iniWalSlotDir && externalIniResolvedPath
          ? [{ targetPath: externalIniResolvedPath, walSlotDir: iniWalSlotDir }]
          : []),
        ...(legacyNestedIniWalSlotDir && externalIniResolvedPath
          ? [{ targetPath: externalIniResolvedPath, walSlotDir: legacyNestedIniWalSlotDir }]
          : []),
      ]) {
        verifyDualNestedWalConsistency(dPtr, iPtr.walSlotDir, iPtr.targetPath)
      }
    }

    const recoveredDirTargets: string[] = []
    for (const dPtr of foreignDirPointers) {
      if (!dirWalSlotDir || normalizeComparablePath(dPtr.walSlotDir) !== normalizeComparablePath(dirWalSlotDir)) {
        if (recoverPendingDirWalSync(dPtr.walSlotDir, dPtr.targetPath, checkProcessAlive)) {
          walRecoveredOnStart = true
          recoveredDirTargets.push(dPtr.targetPath)
        }
      }
    }
    if (dirWalSlotDir && externalDirResolvedPath && recoverPendingDirWalSync(dirWalSlotDir, externalDirResolvedPath, checkProcessAlive)) {
      walRecoveredOnStart = true
      recoveredDirTargets.push(externalDirResolvedPath)
    }

    for (const iPtr of foreignIniPointers) {
      const alreadyCoveredByDir = recoveredDirTargets.some(dt => isSameOrSubPath(dt, iPtr.targetPath))
      if (alreadyCoveredByDir) {
        const m = readValidatedIniManifestSync(iPtr.walSlotDir)
        if (m && m.status === 'ACTIVE') {
          m.status = 'RECOVERED_ON_STARTUP'
          m.recoveredAt = new Date().toISOString()
          writeFileAtomicSync(resolve(iPtr.walSlotDir, 'wal-manifest.json'), JSON.stringify(m, null, 2))
        }
        continue
      }
      if (!iniWalSlotDir || normalizeComparablePath(iPtr.walSlotDir) !== normalizeComparablePath(iniWalSlotDir)) {
        if (recoverPendingIniWalSync(iPtr.walSlotDir, iPtr.targetPath, checkProcessAlive))
          walRecoveredOnStart = true
      }
    }
    if (iniWalSlotDir && externalIniResolvedPath) {
      const standaloneIniManifest = readValidatedIniManifestSync(iniWalSlotDir)
      if (standaloneIniManifest && standaloneIniManifest.status === 'ACTIVE') {
        const coveredByDir = recoveredDirTargets.some(dt => isSameOrSubPath(dt, externalIniResolvedPath))
        if (coveredByDir) {
          standaloneIniManifest.status = 'RECOVERED_ON_STARTUP'
          standaloneIniManifest.recoveredAt = new Date().toISOString()
          writeFileAtomicSync(resolve(iniWalSlotDir, 'wal-manifest.json'), JSON.stringify(standaloneIniManifest, null, 2))
        }
        else if (recoverPendingIniWalSync(iniWalSlotDir, externalIniResolvedPath, checkProcessAlive)) {
          walRecoveredOnStart = true
        }
      }
    }
    if (legacyNestedIniWalSlotDir && externalIniResolvedPath) {
      const legacyIniManifest = readValidatedIniManifestSync(legacyNestedIniWalSlotDir)
      if (legacyIniManifest && legacyIniManifest.status === 'ACTIVE') {
        const coveredByDir = recoveredDirTargets.some(dt => isSameOrSubPath(dt, externalIniResolvedPath))
        if (coveredByDir) {
          legacyIniManifest.status = 'RECOVERED_ON_STARTUP'
          legacyIniManifest.recoveredAt = new Date().toISOString()
          writeFileAtomicSync(resolve(legacyNestedIniWalSlotDir, 'wal-manifest.json'), JSON.stringify(legacyIniManifest, null, 2))
        }
        else if (recoverPendingIniWalSync(legacyNestedIniWalSlotDir, externalIniResolvedPath, checkProcessAlive)) {
          walRecoveredOnStart = true
        }
      }
    }

    const isolatedIniPath = (config.externalIniGuard?.writeIsolatedCopyToRelativePath)
      ? assertStrictContainedPath(workDir, config.externalIniGuard.writeIsolatedCopyToRelativePath, 'writeIsolatedCopyToRelativePath')
      : undefined

    for (const rule of config.stagedFiles ?? []) {
      assertStrictContainedPath(workDir, rule.destRelativePath, 'stagedFiles.destRelativePath')
    }
    if (externalDirResolvedPath && config.externalDirBackupGuard?.filePatches) {
      for (const patchRule of config.externalDirBackupGuard.filePatches) {
        assertStrictContainedPath(externalDirResolvedPath, patchRule.relativePath, 'externalDirBackupGuard.filePatches.relativePath')
      }
    }
    if (externalDirResolvedPath && config.externalDirBackupGuard?.jsonPatches) {
      for (const jsonRule of config.externalDirBackupGuard.jsonPatches) {
        assertStrictContainedPath(externalDirResolvedPath, jsonRule.relativePath, 'externalDirBackupGuard.jsonPatches.relativePath')
      }
    }

    const expandTemplate = (raw = '') => replaceTemplateTokens(expandWindowsEnvVars(raw), workDir, isolatedIniPath)

    // Phase 1: Pre-read & pre-compute ALL staged files, INI patches, and directory patches in memory BEFORE mutating external files!
    const beforeSnapshots = resolvedSourcePaths.map(p => captureReadOnlyPathSnapshot(p))

    const computedStagedOutputs: Array<{ dst: string, bytes: Buffer }> = []
    for (const rule of config.stagedFiles ?? []) {
      const src = resolve(repoRoot, expandWindowsEnvVars(rule.sourcePath))
      if (!existsSync(src)) {
        if (rule.optional)
          continue
        throw new Error(`Required staged source file does not exist: ${src}`)
      }
      if (lstatSync(src).isSymbolicLink()) {
        throw new Error(`Staged source file cannot be a symbolic link: ${src}`)
      }
      const dst = assertStrictContainedPath(workDir, rule.destRelativePath, 'stagedFiles.destRelativePath')
      const srcBytes = readFileSync(src)
      let outBytes: Buffer
      if (rule.textReplacements && rule.textReplacements.length > 0) {
        outBytes = applyEncodingPreservingTextReplacements(srcBytes, rule.textReplacements, expandTemplate)
      }
      else if (rule.zeroGzipPayloadInt32AtOffset) {
        outBytes = zeroInt32InGzipPayload(srcBytes, rule.zeroGzipPayloadInt32AtOffset)
      }
      else {
        outBytes = srcBytes
      }
      computedStagedOutputs.push({ dst, bytes: outBytes })
    }

    const externalDirExistedBefore = externalDirResolvedPath ? existsSync(externalDirResolvedPath) : false
    const unexpectedNewFilePolicy = config.externalDirBackupGuard?.unexpectedNewFilePolicy ?? 'quarantine_and_clean'
    const backedUpDirFiles = new Map<string, BackedUpDirectoryFileRecord>()
    const computedDirPatchesByKey = new Map<string, { targetFile: string, relPosix: string, patchedBytes: Buffer }>()

    if (externalDirResolvedPath && config.externalDirBackupGuard && externalDirExistedBefore) {
      const discovered = collectFilesRecursivelySync(externalDirResolvedPath, true)
      for (const item of discovered) {
        const st = lstatSync(item.absPath)
        const bytes = readFileSync(item.absPath)
        // `R2-01`: Key `backedUpDirFiles` strictly by `normalizeComparablePath(item.absPath)`
        // so Windows case-insensitive paths (`Saves/Config.ini` vs `Saves/config.ini`) always resolve!
        backedUpDirFiles.set(normalizeComparablePath(item.absPath), {
          absPath: item.absPath,
          relativePosixPath: item.relPosix,
          originalBytes: bytes,
          sha256: sha256Hex(bytes),
          atimeMs: st.atimeMs,
          mtimeMs: st.mtimeMs,
        })
      }

      // `V2-06`: Chain multiple `filePatches` targeting the same normalized path sequentially in memory
      // so every target file is committed at most once while retaining `origRecord.originalBytes` as sole baseline!
      for (const patchRule of config.externalDirBackupGuard.filePatches ?? []) {
        const targetFile = assertStrictContainedPath(externalDirResolvedPath, patchRule.relativePath, 'externalDirBackupGuard.filePatches.relativePath')
        const normPatchKey = normalizeComparablePath(targetFile)
        const origRecord = backedUpDirFiles.get(normPatchKey)
        if (!origRecord) {
          if (patchRule.optional)
            continue
          throw new Error(`Required externalDirBackupGuard patch target does not exist: ${targetFile}`)
        }
        const priorPending = computedDirPatchesByKey.get(normPatchKey)
        const inputBytes = priorPending ? priorPending.patchedBytes : origRecord.originalBytes
        const patchedBytes = applyEncodingPreservingTextReplacements(
          inputBytes,
          patchRule.textReplacements,
          expandTemplate,
        )
        origRecord.patchedSha256 = sha256Hex(patchedBytes)
        computedDirPatchesByKey.set(normPatchKey, {
          targetFile: origRecord.absPath,
          relPosix: origRecord.relativePosixPath,
          patchedBytes,
        })
      }
    }

    if (externalDirResolvedPath && config.externalDirBackupGuard?.jsonPatches) {
      for (const jsonRule of config.externalDirBackupGuard.jsonPatches) {
        const targetFile = assertStrictContainedPath(
          externalDirResolvedPath,
          jsonRule.relativePath,
          'externalDirBackupGuard.jsonPatches.relativePath',
        )
        const normPatchKey = normalizeComparablePath(targetFile)
        const origRecord = backedUpDirFiles.get(normPatchKey)
        const priorPending = computedDirPatchesByKey.get(normPatchKey)
        if (!origRecord && !priorPending) {
          if (jsonRule.createIfMissing) {
            const createdBytes = applyEncodingPreservingJsonPatches(undefined, [jsonRule], expandTemplate)
            computedDirPatchesByKey.set(normPatchKey, {
              targetFile,
              relPosix: relative(externalDirResolvedPath, targetFile).replaceAll('\\', '/'),
              patchedBytes: createdBytes,
            })
            continue
          }
          if (jsonRule.optional)
            continue
          throw new Error(`Required externalDirBackupGuard JSON patch target does not exist: ${targetFile}`)
        }
        const inputBytes = priorPending ? priorPending.patchedBytes : origRecord!.originalBytes
        const patchedBytes = applyEncodingPreservingJsonPatches(inputBytes, [jsonRule], expandTemplate)
        if (origRecord)
          origRecord.patchedSha256 = sha256Hex(patchedBytes)
        computedDirPatchesByKey.set(normPatchKey, {
          targetFile: origRecord ? origRecord.absPath : priorPending!.targetFile,
          relPosix: origRecord ? origRecord.relativePosixPath : priorPending!.relPosix,
          patchedBytes,
        })
      }
    }

    let externalIniExistedBefore = false
    let externalIniCommitPath = externalIniResolvedPath
    let originalIniBytes: Buffer | undefined
    let originalIniSha256: string | undefined
    let computedPatchedIniText: string | undefined

    if (config.externalIniGuard && externalIniResolvedPath) {
      const guard = config.externalIniGuard
      if (iniInsideProtectedDir && externalDirResolvedPath) {
        const dirRec = backedUpDirFiles.get(normalizeComparablePath(externalIniResolvedPath))
        if (!dirRec && existsSync(externalIniResolvedPath)) {
          throw new Error(`INI backup ownership mismatch for nested target "${externalIniResolvedPath}".`)
        }
        if (dirRec) {
          externalIniExistedBefore = true
          externalIniCommitPath = dirRec.absPath
          originalIniBytes = dirRec.originalBytes
          originalIniSha256 = dirRec.sha256
        }
      }
      else if (existsSync(externalIniResolvedPath)) {
        if (lstatSync(externalIniResolvedPath).isSymbolicLink()) {
          throw new Error(`External INI target cannot be a symbolic link: ${externalIniResolvedPath}`)
        }
        externalIniExistedBefore = true
        originalIniBytes = readFileSync(externalIniResolvedPath)
        originalIniSha256 = sha256Hex(originalIniBytes)
      }

      // `V2-06`: Layer `guard.patches` on top of the folded directory patch bytes (keeping `originalIniBytes` as sole baseline)
      // and delete the pending map entry so the merged bytes are committed strictly once!
      const normIniKey = externalIniCommitPath ? normalizeComparablePath(externalIniCommitPath) : undefined
      const pendingDirIniPatch = (iniInsideProtectedDir && normIniKey)
        ? computedDirPatchesByKey.get(normIniKey)
        : undefined
      const baseBytesForIniPatch = pendingDirIniPatch
        ? pendingDirIniPatch.patchedBytes
        : originalIniBytes
      const existingText = baseBytesForIniPatch ? baseBytesForIniPatch.toString('utf8') : ''
      computedPatchedIniText = patchIniDocumentText(existingText, guard.patches, expandTemplate)
      if (guard.patchInPlace && iniInsideProtectedDir) {
        if (normIniKey) {
          computedDirPatchesByKey.delete(normIniKey)
        }
        const dirRec = backedUpDirFiles.get(normalizeComparablePath(externalIniResolvedPath))
        if (dirRec)
          dirRec.patchedSha256 = sha256Hex(Buffer.from(computedPatchedIniText, 'utf8'))
      }
    }

    // `R2-02` P0: Require `.airi-sandbox-owner.json` ownership proof BEFORE cleaning any non-empty existing `workDir`!
    if (config.cleanWorkDirOnStart && existsSync(workDir)) {
      assertEmptyOrOwnedSandboxSync(workDir)
      rmSync(workDir, { recursive: true, force: true })
    }
    mkdirSync(workDir, { recursive: true })
    writeFileAtomicSync(
      resolve(workDir, '.airi-sandbox-owner.json'),
      JSON.stringify({
        schemaVersion: 'airi-sandbox-owner.v1',
        pid: process.pid,
        transactionId,
        createdAt: new Date().toISOString(),
        workDir,
      }, null, 2),
    )

    for (const staged of computedStagedOutputs) {
      writeFileAtomicSync(staged.dst, staged.bytes)
    }
    const stagedFileCount = computedStagedOutputs.length

    if (isolatedIniPath && computedPatchedIniText !== undefined) {
      writeFileAtomicSync(isolatedIniPath, computedPatchedIniText)
    }
    if (originalIniBytes) {
      writeFileAtomicSync(resolve(workDir, '.external-ini.backup'), originalIniBytes)
    }

    let externalDirBackupPath: string | undefined
    if (externalDirResolvedPath) {
      externalDirBackupPath = resolve(workDir, '.external-dir-backup')
      mkdirSync(externalDirBackupPath, { recursive: true })
      if (externalDirExistedBefore) {
        const manifestEntries: Array<{ relativePosixPath: string, size: number, sha256: string, mtimeMs: number }> = []
        for (const rec of backedUpDirFiles.values()) {
          const diskBackupFile = assertStrictContainedPath(externalDirBackupPath, rec.relativePosixPath, 'workDir backup file')
          writeFileAtomicSync(diskBackupFile, rec.originalBytes)
          manifestEntries.push({
            relativePosixPath: rec.relativePosixPath,
            size: rec.originalBytes.length,
            sha256: rec.sha256,
            mtimeMs: Math.round(rec.mtimeMs),
          })
        }
        writeFileAtomicSync(
          resolve(workDir, '.external-dir-manifest.json'),
          JSON.stringify({
            protectedDirPath: externalDirResolvedPath,
            capturedAt: new Date().toISOString(),
            fileCount: manifestEntries.length,
            files: manifestEntries,
          }, null, 2),
        )
      }
    }

    if (iniWalSlotDir && externalIniResolvedPath && config.externalIniGuard?.patchInPlace) {
      mkdirSync(iniWalSlotDir, { recursive: true })
      if (originalIniBytes) {
        writeFileAtomicSync(resolve(iniWalSlotDir, 'original.ini.bak'), originalIniBytes)
      }
      const iniManifest: WalIniManifest = {
        kind: 'ini',
        status: 'ACTIVE',
        transactionId,
        ownerPid: effectiveOwnerPid,
        targetPath: externalIniResolvedPath,
        existedBefore: externalIniExistedBefore,
        ...(originalIniSha256 ? { originalSha256: originalIniSha256 } : {}),
        createdAt: new Date().toISOString(),
      }
      writeFileAtomicSync(resolve(iniWalSlotDir, 'wal-manifest.json'), JSON.stringify(iniManifest, null, 2))
      walArmed = true
      const lockRec = acquiredTargetLocks.find(l => normalizeComparablePath(l.targetPath) === normalizeComparablePath(externalIniResolvedPath))
      if (lockRec) {
        writeFileAtomicSync(lockRec.walLocationPath, JSON.stringify({
          kind: 'ini',
          targetPath: externalIniResolvedPath,
          walSlotDir: iniWalSlotDir,
          transactionId,
          ownerPid: effectiveOwnerPid,
        }, null, 2))
      }
    }

    if (dirWalSlotDir && externalDirResolvedPath) {
      const walFilesDir = resolve(dirWalSlotDir, 'files')
      if (existsSync(walFilesDir))
        rmSync(walFilesDir, { recursive: true, force: true })
      mkdirSync(walFilesDir, { recursive: true })
      for (const rec of backedUpDirFiles.values()) {
        const walFileDst = assertStrictContainedPath(walFilesDir, rec.relativePosixPath, 'WAL dir backup file')
        writeFileAtomicSync(walFileDst, rec.originalBytes)
      }
      const dirManifest: WalDirManifest = {
        kind: 'dir',
        status: 'ACTIVE',
        transactionId,
        ownerPid: effectiveOwnerPid,
        targetPath: externalDirResolvedPath,
        existedBefore: externalDirExistedBefore,
        unexpectedNewFilePolicy,
        createdAt: new Date().toISOString(),
        files: [...backedUpDirFiles.values()].map(rec => ({
          relativePosixPath: rec.relativePosixPath,
          size: rec.originalBytes.length,
          sha256: rec.sha256,
          ...(rec.patchedSha256 ? { patchedSha256: rec.patchedSha256 } : {}),
          atimeMs: rec.atimeMs,
          mtimeMs: rec.mtimeMs,
        })),
      }
      writeFileAtomicSync(resolve(dirWalSlotDir, 'wal-manifest.json'), JSON.stringify(dirManifest, null, 2))
      walArmed = true
      const lockRec = acquiredTargetLocks.find(l => normalizeComparablePath(l.targetPath) === normalizeComparablePath(externalDirResolvedPath))
      if (lockRec) {
        writeFileAtomicSync(lockRec.walLocationPath, JSON.stringify({
          kind: 'dir',
          targetPath: externalDirResolvedPath,
          walSlotDir: dirWalSlotDir,
          transactionId,
          ownerPid: effectiveOwnerPid,
        }, null, 2))
      }
    }

    let rolledBack = false
    let walCommittedClean = false
    let pendingReceipt: IsolationGuardVerificationReceipt | undefined
    let cachedReceipt: IsolationGuardVerificationReceipt | undefined
    let hooksRegistered = false
    let managedProcessId = 0

    const assertOwnedActiveWalSync = (phase: string) => {
      if (iniWalSlotDir) {
        const parsed = readValidatedIniManifestSync(iniWalSlotDir)
        if (
          !parsed
          || parsed.status !== 'ACTIVE'
          || parsed.transactionId !== transactionId
          || parsed.ownerPid !== effectiveOwnerPid
        ) {
          throw new Error(`WAL ownership lost for INI "${iniWalSlotDir}" during ${phase} (expected tx=${transactionId}, pid=${effectiveOwnerPid}).`)
        }
      }
      if (dirWalSlotDir) {
        const parsed = readValidatedDirManifestSync(dirWalSlotDir)
        if (
          !parsed
          || parsed.status !== 'ACTIVE'
          || parsed.transactionId !== transactionId
          || parsed.ownerPid !== effectiveOwnerPid
        ) {
          throw new Error(`WAL ownership lost for directory "${dirWalSlotDir}" during ${phase} (expected tx=${transactionId}, pid=${effectiveOwnerPid}).`)
        }
      }
    }

    const bindManagedProcessId = (pid: number) => {
      if (!Number.isInteger(pid) || pid <= 0)
        return
      assertOwnedActiveWalSync('bindManagedProcessId')
      managedProcessId = pid
      if (iniWalSlotDir) {
        const parsed = readValidatedIniManifestSync(iniWalSlotDir)!
        parsed.spawnedPid = pid
        writeFileAtomicSync(resolve(iniWalSlotDir, 'wal-manifest.json'), JSON.stringify(parsed, null, 2))
      }
      if (dirWalSlotDir) {
        const parsed = readValidatedDirManifestSync(dirWalSlotDir)!
        parsed.spawnedPid = pid
        writeFileAtomicSync(resolve(dirWalSlotDir, 'wal-manifest.json'), JSON.stringify(parsed, null, 2))
      }
    }

    // `R2-05` + `V2-02`: Verify strict WAL ownership and NEVER silently skip missing manifests when committing `COMMITTED_CLEAN`!
    const markWalCommittedClean = () => {
      assertOwnedActiveWalSync('markWalCommittedClean')
      if (iniWalSlotDir) {
        const mp = resolve(iniWalSlotDir, 'wal-manifest.json')
        const parsed = readValidatedIniManifestSync(iniWalSlotDir)
        if (!parsed)
          throw new Error(`Missing INI WAL manifest during commit at "${mp}".`)
        parsed.status = 'COMMITTED_CLEAN'
        writeFileAtomicSync(mp, JSON.stringify(parsed, null, 2))
      }
      if (dirWalSlotDir) {
        const mp = resolve(dirWalSlotDir, 'wal-manifest.json')
        const parsed = readValidatedDirManifestSync(dirWalSlotDir)
        if (!parsed)
          throw new Error(`Missing directory WAL manifest during commit at "${mp}".`)
        parsed.status = 'COMMITTED_CLEAN'
        writeFileAtomicSync(mp, JSON.stringify(parsed, null, 2))
      }
    }

    let unregisterEmergencyHooks = () => {}

    const rollbackAndVerify = (): IsolationGuardVerificationReceipt => {
      if (rolledBack && cachedReceipt)
        return cachedReceipt

      // Phase 1 (`!walCommittedClean` — still holding all OS target locks):
      // Verify live process + active WAL ownership, restore external directory & INI files,
      // compute `afterSnapshots` & `pendingReceipt` WHILE holding target locks, and mark WAL `COMMITTED_CLEAN`.
      if (!walCommittedClean) {
        // `R2-06`: Refuse to roll back and mark WAL `COMMITTED_CLEAN` while the managed target process is still alive!
        if (managedProcessId > 0 && checkProcessAlive(managedProcessId)) {
          throw new Error(
            `Refusing isolation rollback while managed target process PID=${managedProcessId} is still alive; keeping WAL ACTIVE.`,
          )
        }

        // `V2-02` P0: Verify active WAL ownership BEFORE modifying any external files during rollback!
        assertOwnedActiveWalSync('rollbackAndVerify')

        unregisterEmergencyHooks()

        let iniRestoredSha256: string | undefined
        let iniRestoredExact: boolean | undefined
        let iniRollbackErr: unknown

        let dirRestoredExact: boolean | undefined
        let dirRestoredFileCount: number | undefined
        let dirDeletedNewFileCount: number | undefined
        let dirViolations: string[] | undefined
        let dirQuarantinePath: string | undefined
        const dirQuarantinedFiles: string[] = []
        const dirQuarantinedModifiedFiles: string[] = []

        if (externalDirResolvedPath) {
          dirViolations = []
          let deletedCount = 0
          let restoredCount = 0
          // `R2-07` + `V2-03`: Validate quarantine root containment from verified WAL base
          const quarantineBase = dirWalSlotDir ?? walRootDir
          assertNoJunctionAncestorsSync(quarantineBase, 'WAL quarantine base')
          const sessionQuarantineDir = assertStrictContainedPath(quarantineBase, `quarantine/${transactionId}/new`, 'WAL session quarantine')
          const sessionModifiedQuarantineDir = assertStrictContainedPath(quarantineBase, `quarantine/${transactionId}/modified`, 'WAL session modified quarantine')
          const workQuarantineDir = resolve(workDir, '.quarantined-new-files')
          dirQuarantinePath = sessionQuarantineDir

          try {
            assertNoJunctionAncestorsSync(externalDirResolvedPath, 'Protected directory rollback')
            if (!externalDirExistedBefore) {
              if (existsSync(externalDirResolvedPath)) {
                const postFiles = collectFilesRecursivelySync(externalDirResolvedPath, true)
                for (const item of postFiles) {
                  const rawBytes = readFileSync(item.absPath)
                  writeAndVerifyQuarantineCopySync(
                    assertStrictContainedPath(sessionQuarantineDir, item.relPosix, 'quarantine file'),
                    rawBytes,
                  )
                  if (existsSync(workDir))
                    writeFileAtomicSync(assertStrictContainedPath(workQuarantineDir, item.relPosix, 'workDir quarantine file'), rawBytes)
                  dirQuarantinedFiles.push(item.relPosix)
                }
                if (unexpectedNewFilePolicy !== 'preserve_in_place') {
                  deletedCount = postFiles.length
                  rmSync(externalDirResolvedPath, { recursive: true, force: true })
                }
              }
              dirRestoredFileCount = 0
              dirDeletedNewFileCount = deletedCount
              dirRestoredExact = unexpectedNewFilePolicy === 'preserve_in_place'
                ? true
                : !existsSync(externalDirResolvedPath)
              if (!dirRestoredExact)
                dirViolations.push(`Newly created directory could not be removed: ${externalDirResolvedPath}`)
            }
            else {
              mkdirSync(externalDirResolvedPath, { recursive: true })
              const currentFiles = collectFilesRecursivelySync(externalDirResolvedPath, true)
              for (const cur of currentFiles) {
                const backed = backedUpDirFiles.get(normalizeComparablePath(cur.absPath))
                if (!backed) {
                  const rawBytes = readFileSync(cur.absPath)
                  writeAndVerifyQuarantineCopySync(
                    assertStrictContainedPath(sessionQuarantineDir, cur.relPosix, 'quarantine file'),
                    rawBytes,
                  )
                  if (existsSync(workDir))
                    writeFileAtomicSync(assertStrictContainedPath(workQuarantineDir, cur.relPosix, 'workDir quarantine file'), rawBytes)
                  dirQuarantinedFiles.push(cur.relPosix)
                  if (unexpectedNewFilePolicy !== 'preserve_in_place') {
                    rmSync(cur.absPath, { force: true })
                    deletedCount += 1
                  }
                }
                else {
                  const curBytes = readFileSync(cur.absPath)
                  const curSha = sha256Hex(curBytes)
                  if (curSha !== backed.sha256 && (!backed.patchedSha256 || curSha !== backed.patchedSha256)) {
                    writeAndVerifyQuarantineCopySync(
                      assertStrictContainedPath(sessionModifiedQuarantineDir, cur.relPosix, 'modified quarantine file'),
                      curBytes,
                    )
                    dirQuarantinedModifiedFiles.push(cur.relPosix)
                  }
                }
              }
              removeEmptySubdirectoriesSync(externalDirResolvedPath)

              for (const rec of backedUpDirFiles.values()) {
                const dst = assertStrictContainedPath(externalDirResolvedPath, rec.relativePosixPath, 'restore file')
                writeFileAtomicSync(dst, rec.originalBytes)
                try {
                  utimesSync(dst, new Date(rec.atimeMs), new Date(rec.mtimeMs))
                }
                catch {
                // Ignore timestamp update issues on restricted filesystems
                }
                restoredCount += 1
              }

              const verifyFiles = collectFilesRecursivelySync(externalDirResolvedPath, true)
              const expectedKeys = [...backedUpDirFiles.keys()].sort()
              const actualKeys = verifyFiles
                .map(f => normalizeComparablePath(f.absPath))
                .filter(k => unexpectedNewFilePolicy !== 'preserve_in_place' || backedUpDirFiles.has(k))
                .sort()
              if (expectedKeys.join('|') !== actualKeys.join('|')) {
                dirViolations.push(
                  `Restored directory file set mismatch in ${externalDirResolvedPath}: expected=${expectedKeys.length} actual=${actualKeys.length}`,
                )
              }
              for (const vf of verifyFiles) {
                const expected = backedUpDirFiles.get(normalizeComparablePath(vf.absPath))
                if (!expected) {
                  if (unexpectedNewFilePolicy !== 'preserve_in_place')
                    dirViolations.push(`Unexpected leftover file in protected directory: ${vf.absPath}`)
                  continue
                }
                const actualSha = sha256Hex(readFileSync(vf.absPath))
                if (actualSha !== expected.sha256) {
                  dirViolations.push(
                    `SHA-256 mismatch on restored file ${vf.absPath}: expected=${expected.sha256} actual=${actualSha}`,
                  )
                }
              }
              dirRestoredFileCount = restoredCount
              dirDeletedNewFileCount = deletedCount
              dirRestoredExact = dirViolations.length === 0
            }
          }
          catch (err) {
            dirViolations.push(`Directory rollback threw error: ${err instanceof Error ? err.message : String(err)}`)
            dirRestoredExact = false
          }
        }

        if (externalIniResolvedPath && externalIniCommitPath) {
          try {
            if (config.externalIniGuard?.patchInPlace && !iniInsideProtectedDir) {
              assertNoJunctionAncestorsSync(externalIniCommitPath, 'External INI rollback')
              if (!externalIniExistedBefore) {
                if (existsSync(externalIniCommitPath))
                  rmSync(externalIniCommitPath, { force: true })
              }
              else if (originalIniBytes) {
                writeFileAtomicSync(externalIniCommitPath, originalIniBytes)
              }
            }
            if (externalIniExistedBefore && originalIniSha256) {
              const afterBytes = readFileSync(externalIniCommitPath)
              iniRestoredSha256 = sha256Hex(afterBytes)
              iniRestoredExact = iniRestoredSha256 === originalIniSha256
            }
            else if (!externalIniExistedBefore && config.externalIniGuard?.patchInPlace) {
              iniRestoredExact = unexpectedNewFilePolicy === 'preserve_in_place' && iniInsideProtectedDir
                ? true
                : !existsSync(externalIniCommitPath)
            }
          }
          catch (err) {
            iniRollbackErr = err
            iniRestoredExact = false
          }
        }

        const afterSnapshots = resolvedSourcePaths.map(p => captureReadOnlyPathSnapshot(p))
        const sourceViolations = diffReadOnlySnapshots(beforeSnapshots, afterSnapshots)

        const candidateReceipt: IsolationGuardVerificationReceipt = {
          workDir,
          walDir: walRootDir,
          walRecoveredOnStart,
          stagedFileCount,
          ...(originalIniSha256 ? { iniOriginalSha256: originalIniSha256 } : {}),
          ...(iniRestoredSha256 ? { iniRestoredSha256 } : {}),
          ...(iniRestoredExact !== undefined ? { iniRestoredExact } : {}),
          ...(externalDirResolvedPath
            ? {
                dirProtectedPath: externalDirResolvedPath,
                ...(externalDirBackupPath ? { dirBackupPath: externalDirBackupPath } : {}),
                ...(dirQuarantinePath ? { dirQuarantinePath } : {}),
                ...(dirQuarantinedFiles.length > 0 ? { dirQuarantinedFiles } : {}),
                ...(dirQuarantinedModifiedFiles.length > 0 ? { dirQuarantinedModifiedFiles } : {}),
                dirOriginalFileCount: backedUpDirFiles.size,
                dirRestoredFileCount,
                dirDeletedNewFileCount,
                dirRestoredExact,
                dirViolations,
              }
            : {}),
          sourceReadOnlyVerified: sourceViolations.length === 0,
          sourceViolations,
        }

        const isRestorationClean = (iniRestoredExact === undefined || iniRestoredExact === true)
          && (dirRestoredExact === undefined || dirRestoredExact === true)
          && !iniRollbackErr

        if (!isRestorationClean) {
          return candidateReceipt
        }

        markWalCommittedClean()
        pendingReceipt = candidateReceipt
        walCommittedClean = true
      }

      // Phase 2 (`walCommittedClean === true` — ONLY release OS target locks under `__registry.lock`
      // and freeze `cachedReceipt`; NEVER touch or rewrite external files once WAL is `COMMITTED_CLEAN`!):
      releaseExclusiveTargetLocksSync(sharedLockRoot, acquiredTargetLocks, registryLockTimeoutMs)
      cachedReceipt = pendingReceipt!
      rolledBack = true
      return cachedReceipt
    }

    const hasExternalInPlaceMutation = Boolean(
      (config.externalIniGuard?.patchInPlace && externalIniResolvedPath)
      || externalDirResolvedPath,
    )
    if (hasExternalInPlaceMutation) {
    // `R2-06`: Emergency exit hooks MUST terminate any runner-spawned game process first and keep WAL ACTIVE
    // if the writer cannot be synchronously confirmed dead!
      const emergencyHandler = () => {
        try {
          if (managedProcessId > 0 && checkProcessAlive(managedProcessId)) {
            terminateProcessSync(managedProcessId)
            if (checkProcessAlive(managedProcessId))
              return
          }
          rollbackAndVerify()
        }
        catch {
        // Leave WAL ACTIVE on disk for next startup recovery if emergency teardown could not cleanly complete
        }
      }
      const onSigInt = () => {
        emergencyHandler()
      }
      const onSigTerm = () => {
        emergencyHandler()
      }
      const onUncaught = () => {
        emergencyHandler()
      }
      process.once('SIGINT', onSigInt)
      process.once('SIGTERM', onSigTerm)
      process.once('uncaughtExceptionMonitor', onUncaught)
      process.once('exit', emergencyHandler)
      hooksRegistered = true
      unregisterEmergencyHooks = () => {
        if (!hooksRegistered)
          return
        hooksRegistered = false
        process.removeListener('SIGINT', onSigInt)
        process.removeListener('SIGTERM', onSigTerm)
        process.removeListener('uncaughtExceptionMonitor', onUncaught)
        process.removeListener('exit', emergencyHandler)
      }
    }

    try {
      for (const patch of computedDirPatchesByKey.values()) {
        writeFileAtomicSync(patch.targetFile, patch.patchedBytes)
      }
      if (config.externalIniGuard?.patchInPlace && externalIniCommitPath && computedPatchedIniText !== undefined) {
        writeFileAtomicSync(externalIniCommitPath, computedPatchedIniText)
      }
    }
    catch (commitErr) {
      rollbackAndVerify()
      throw commitErr
    }

    return {
      workDir,
      walDir: walRootDir,
      walRecoveredOnStart,
      transactionId,
      ...(isolatedIniPath ? { isolatedIniPath } : {}),
      stagedFileCount,
      expandTemplate,
      bindManagedProcessId,
      rollbackAndVerify,
    }
  }
  catch (setupErr) {
    if (!walArmed) {
      try {
        releaseExclusiveTargetLocksSync(sharedLockRoot, acquiredTargetLocks, registryLockTimeoutMs)
      }
      catch (releaseErr) {
        throw new AggregateError(
          [setupErr, releaseErr],
          `Isolation setup failed and target lock release also failed: ${setupErr instanceof Error ? setupErr.message : String(setupErr)}`,
        )
      }
    }
    throw setupErr
  }
}

export interface ManagedDesktopTargetHandle {
  windowId: string
  processId?: number
  launchedByRunner: boolean
  processMuted: boolean
  mutedSessionCount: number
  cleanup: () => Promise<IsolationGuardVerificationReceipt | undefined>
}

function isProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0)
    return false
  try {
    process.kill(pid, 0)
    return true
  }
  catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code
    return code === 'EPERM'
  }
}

export function terminateOwnedProcessByPid(pid: number): void {
  if (!Number.isInteger(pid) || pid <= 0)
    return
  if (process.platform === 'win32') {
    try {
      execFileSync('taskkill.exe', ['/PID', String(pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
      })
    }
    catch {
      // Ignore if already terminated
    }
  }
  try {
    process.kill(pid)
  }
  catch {
    // Process may already have exited
  }
}

async function terminateOwnedProcessAndWait(pid: number, timeoutMs = 4000): Promise<boolean> {
  if (!Number.isInteger(pid) || pid <= 0)
    return true
  terminateOwnedProcessByPid(pid)
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (!isProcessAlive(pid))
      return true
    await new Promise<void>(r => setTimeout(r, 80))
  }
  return !isProcessAlive(pid)
}

/**
 * Launches or attaches to a Win32 target window without stealing foreground focus,
 * enforces CoreAudio per-PID muting, runs optional non-activating menu setup commands,
 * and returns a `cleanup()` closure that kills ONLY the runner-spawned PID and verifies
 * atomic configuration/source-directory isolation (`D5`).
 */
export interface DesktopIsolationReceiptVerificationInput {
  isolation?: DesktopLaunchIsolationConfig
  receipts: readonly (IsolationGuardVerificationReceipt | undefined)[]
  expectedReceiptCount: number
}

export type IsolationGuardCheckStatus = 'verified' | 'failed' | 'not_applicable'

export interface DesktopIsolationReceiptVerificationSummary {
  expectedReceiptCount: number
  receivedReceiptCount: number
  requiresSourceReadOnlyGuard: boolean
  requiresIniGuard: boolean
  requiresDirGuard: boolean
  sourceReadOnlyStatus: IsolationGuardCheckStatus
  iniRestoredStatus: IsolationGuardCheckStatus
  dirRestoredStatus: IsolationGuardCheckStatus
  allSourcesReadOnlyVerified: boolean
  allIniRestoredExact: boolean
  allDirRestoredExact: boolean
  allGuardsPassed: boolean
  failureReasons: string[]
  sourceViolations: string[]
  dirViolations: string[]
}

/**
 * Fail-closed verifier for desktop launch isolation receipts (`D5`).
 * Prevents vacuous `Array.prototype.every()` false-greens when a profile declares
 * `sourceReadOnlyPaths`, `externalIniGuard`, or `externalDirBackupGuard(s)` yet
 * fewer than `expectedReceiptCount` (at least 1) verification receipts are collected.
 */
export function verifyDesktopIsolationReceipts(
  input: DesktopIsolationReceiptVerificationInput,
): DesktopIsolationReceiptVerificationSummary {
  const validReceipts = input.receipts.filter(
    (r): r is IsolationGuardVerificationReceipt => Boolean(r),
  )
  const isolation = input.isolation
  const requiresSourceReadOnlyGuard = Boolean(
    isolation?.sourceReadOnlyPaths && isolation.sourceReadOnlyPaths.length > 0,
  )
  const requiresIniGuard = Boolean(isolation?.externalIniGuard)
  const requiresIniExactBoolean = Boolean(isolation?.externalIniGuard?.patchInPlace)
  const requiresDirGuard = Boolean(
    isolation?.externalDirBackupGuard
    || (isolation?.externalDirBackupGuards && isolation.externalDirBackupGuards.length > 0),
  )
  const anyGuardRequired = requiresSourceReadOnlyGuard || requiresIniGuard || requiresDirGuard

  const normalizedExpected = Number.isFinite(input.expectedReceiptCount)
    ? Math.max(0, Math.floor(input.expectedReceiptCount))
    : 0
  const effectiveExpected = anyGuardRequired ? Math.max(1, normalizedExpected) : normalizedExpected
  const missingReceipts = anyGuardRequired && validReceipts.length < effectiveExpected

  const failureReasons: string[] = []
  if (missingReceipts) {
    failureReasons.push(
      `missing_isolation_receipts(expected>=${effectiveExpected},received=${validReceipts.length})`,
    )
  }

  const sourceViolations = validReceipts.flatMap(r => r.sourceViolations ?? [])
  const dirViolations = validReceipts.flatMap(r => r.dirViolations ?? [])

  let sourceReadOnlyStatus: IsolationGuardCheckStatus
  let allSourcesReadOnlyVerified: boolean
  if (requiresSourceReadOnlyGuard) {
    if (missingReceipts) {
      sourceReadOnlyStatus = 'failed'
      allSourcesReadOnlyVerified = false
      failureReasons.push('missing_isolation_receipts:source_read_only')
    }
    else {
      const ok = validReceipts.every(r => r.sourceReadOnlyVerified === true && (r.sourceViolations?.length ?? 0) === 0)
      sourceReadOnlyStatus = ok ? 'verified' : 'failed'
      allSourcesReadOnlyVerified = ok
      if (!ok)
        failureReasons.push('source_read_only_violation')
    }
  }
  else {
    const unexpectedFailure = validReceipts.some(r => r.sourceReadOnlyVerified === false || (r.sourceViolations?.length ?? 0) > 0)
    if (unexpectedFailure) {
      sourceReadOnlyStatus = 'failed'
      allSourcesReadOnlyVerified = false
      failureReasons.push('source_read_only_violation')
    }
    else {
      sourceReadOnlyStatus = 'not_applicable'
      allSourcesReadOnlyVerified = true
    }
  }

  let iniRestoredStatus: IsolationGuardCheckStatus
  let allIniRestoredExact: boolean
  if (requiresIniGuard) {
    if (missingReceipts) {
      iniRestoredStatus = 'failed'
      allIniRestoredExact = false
      failureReasons.push('missing_isolation_receipts:external_ini')
    }
    else {
      const ok = validReceipts.every(r =>
        requiresIniExactBoolean ? r.iniRestoredExact === true : r.iniRestoredExact !== false,
      )
      iniRestoredStatus = ok ? 'verified' : 'failed'
      allIniRestoredExact = ok
      if (!ok) {
        const missingField = requiresIniExactBoolean && validReceipts.some(r => r.iniRestoredExact === undefined)
        failureReasons.push(missingField ? 'missing_ini_restoration_field' : 'ini_restoration_mismatch')
      }
    }
  }
  else {
    const unexpectedFailure = validReceipts.some(r => r.iniRestoredExact === false)
    if (unexpectedFailure) {
      iniRestoredStatus = 'failed'
      allIniRestoredExact = false
      failureReasons.push('ini_restoration_mismatch')
    }
    else {
      iniRestoredStatus = 'not_applicable'
      allIniRestoredExact = true
    }
  }

  let dirRestoredStatus: IsolationGuardCheckStatus
  let allDirRestoredExact: boolean
  if (requiresDirGuard) {
    if (missingReceipts) {
      dirRestoredStatus = 'failed'
      allDirRestoredExact = false
      failureReasons.push('missing_isolation_receipts:external_dir_backup')
    }
    else {
      const ok = validReceipts.every(r => r.dirRestoredExact === true && (r.dirViolations?.length ?? 0) === 0)
      dirRestoredStatus = ok ? 'verified' : 'failed'
      allDirRestoredExact = ok
      if (!ok) {
        const missingField = validReceipts.some(r => r.dirRestoredExact === undefined)
        failureReasons.push(missingField ? 'missing_dir_restoration_field' : 'dir_restoration_mismatch')
      }
    }
  }
  else {
    const unexpectedFailure = validReceipts.some(r => r.dirRestoredExact === false || (r.dirViolations?.length ?? 0) > 0)
    if (unexpectedFailure) {
      dirRestoredStatus = 'failed'
      allDirRestoredExact = false
      failureReasons.push('dir_restoration_mismatch')
    }
    else {
      dirRestoredStatus = 'not_applicable'
      allDirRestoredExact = true
    }
  }

  return {
    expectedReceiptCount: effectiveExpected,
    receivedReceiptCount: validReceipts.length,
    requiresSourceReadOnlyGuard,
    requiresIniGuard,
    requiresDirGuard,
    sourceReadOnlyStatus,
    iniRestoredStatus,
    dirRestoredStatus,
    allSourcesReadOnlyVerified,
    allIniRestoredExact,
    allDirRestoredExact,
    allGuardsPassed: allSourcesReadOnlyVerified && allIniRestoredExact && allDirRestoredExact,
    failureReasons,
    sourceViolations,
    dirViolations,
  }
}

export const DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES = 6

export interface DesktopMatchLifecycleResult<TResult, TTelemetry> {
  result: TResult
  telemetry: TTelemetry
  isolationReceipt?: IsolationGuardVerificationReceipt
}

/**
 * Executes a single managed desktop match while guaranteeing that driver closure,
 * target process termination, WAL rollback (`isolationReceipt`), and Win32 input
 * channel disposal ALWAYS run in `finally` — including on blank-capture early abort
 * or unexpected match errors (`M15-BLANK-CIRCUIT-BREAKER` + Guardrail `D5`).
 */
export async function runDesktopMatchWithIsolationLifecycle<
  TTarget extends Pick<ManagedDesktopTargetHandle, 'windowId' | 'cleanup'>,
  TDriver extends { close?: () => Promise<void>, getTelemetry: () => TTelemetry },
  TResult,
  TTelemetry,
>(params: {
  acquireTarget: () => Promise<TTarget>
  createDriver: (target: TTarget) => TDriver
  runMatch: (args: { target: TTarget, driver: TDriver }) => Promise<TResult>
  disposeInputChannel: () => void
}): Promise<DesktopMatchLifecycleResult<TResult, TTelemetry>> {
  let target: TTarget | undefined
  let driver: TDriver | undefined
  let result!: TResult
  let telemetry!: TTelemetry
  let isolationReceipt: IsolationGuardVerificationReceipt | undefined
  let matchErr: unknown
  let hasMatchErr = false

  try {
    target = await params.acquireTarget()
    driver = params.createDriver(target)
    result = await params.runMatch({ target, driver })
    telemetry = driver.getTelemetry()
  }
  catch (err) {
    matchErr = err
    hasMatchErr = true
  }
  finally {
    try {
      await driver?.close?.().catch(() => undefined)
      if (target) {
        if (hasMatchErr) {
          isolationReceipt = await target.cleanup().catch(() => undefined)
        }
        else {
          isolationReceipt = await target.cleanup()
        }
      }
    }
    finally {
      params.disposeInputChannel()
    }
  }

  if (hasMatchErr)
    throw matchErr

  return {
    result,
    telemetry,
    isolationReceipt,
  }
}

export async function acquireDesktopValidationTarget(params: {
  suite: DesktopGameSuiteConfig
  inputChannel: Win32BackgroundInputChannel
  explicitWindowId?: string
  explicitProcessId?: number
  repoRoot?: string
}): Promise<ManagedDesktopTargetHandle> {
  const { suite, inputChannel, explicitWindowId, explicitProcessId, repoRoot = process.cwd() } = params
  const sleep = (ms: number) => new Promise<void>(r => setTimeout(r, ms))

  if (explicitWindowId || explicitProcessId || (!suite.launch && suite.windowMatch)) {
    const inspected = await inputChannel.inspectWindow({
      windowId: explicitWindowId ?? suite.windowMatch?.windowId,
      processId: explicitProcessId ?? suite.windowMatch?.processId,
      titleIncludes: suite.windowMatch?.titleIncludes,
      restoreMinimizedNoActivate: true,
    })
    if (!inspected.ok || !inspected.windowId) {
      throw new Error(`Could not resolve existing Win32 target window: ${inspected.message ?? 'not_found'}`)
    }
    return {
      windowId: inspected.windowId,
      processId: inspected.processId,
      launchedByRunner: false,
      processMuted: false,
      mutedSessionCount: 0,
      cleanup: async () => undefined,
    }
  }

  if (!suite.launch)
    throw new Error('DesktopGameSuiteConfig requires either --window-id/--pid, windowMatch, or launch config.')

  const launch = suite.launch
  let isolationGuard: PreparedIsolationGuard | undefined
  let spawnedPid = 0
  let muteTimer: NodeJS.Timeout | undefined
  let mutedSessionCount = 0

  try {
    isolationGuard = launch.isolation
      ? prepareDesktopLaunchIsolation(launch.isolation, repoRoot)
      : undefined
    const expand = isolationGuard
      ? isolationGuard.expandTemplate
      : (raw = '') => expandWindowsEnvVars(raw)

    const exePath = resolve(repoRoot, expand(launch.executablePath))
    if (!existsSync(exePath))
      throw new Error(`Managed desktop executable does not exist: ${exePath}`)

    const workDir = launch.workingDirectory
      ? resolve(repoRoot, expand(launch.workingDirectory))
      : dirname(exePath)
    const args = launch.argsTemplate ? expand(launch.argsTemplate) : ''
    const expandedEnv: Record<string, string> = {}
    for (const [k, v] of Object.entries(launch.env ?? {}))
      expandedEnv[k] = expand(v)

    const launchRes = await inputChannel.launchProcessNoActivate({
      executablePath: exePath,
      args,
      workingDirectory: workDir,
      env: expandedEnv,
    })
    if (!launchRes.ok || !launchRes.launchedProcessId) {
      throw new Error(`Non-activating Win32 launch failed: ${launchRes.message ?? 'no_pid'}`)
    }
    spawnedPid = launchRes.launchedProcessId
    isolationGuard?.bindManagedProcessId(spawnedPid)

    if (launch.muteAudio !== false) {
      // Poll CoreAudio session muting aggressively during startup and keep periodic clamp active
      const firstMute = await inputChannel.muteProcessAudio({ processId: spawnedPid }).catch(() => undefined)
      mutedSessionCount += firstMute?.mutedSessions ?? 0
      muteTimer = setInterval(() => {
        inputChannel.muteProcessAudio({ processId: spawnedPid })
          .then((r) => {
            if ((r.mutedSessions ?? 0) > 0)
              mutedSessionCount += r.mutedSessions ?? 0
          })
          .catch(() => undefined)
      }, 450)
      muteTimer.unref?.()
    }

    const deadline = Date.now() + (launch.windowReadyTimeoutMs ?? 20000)
    let resolvedWindowId: string | undefined
    while (Date.now() < deadline) {
      if (launch.muteAudio !== false) {
        const m = await inputChannel.muteProcessAudio({ processId: spawnedPid }).catch(() => undefined)
        mutedSessionCount += m?.mutedSessions ?? 0
      }
      const probe = await inputChannel.inspectWindow({
        processId: spawnedPid,
        titleIncludes: launch.titleIncludes,
        restoreMinimizedNoActivate: true,
      })
      if (
        probe.ok
        && probe.windowId
        && probe.isVisible
        && !probe.isCloaked
        && (probe.clientScreenBounds?.width ?? 0) >= 120
        && (probe.clientScreenBounds?.height ?? 0) >= 90
      ) {
        resolvedWindowId = probe.windowId
        break
      }
      await sleep(220)
    }

    if (!resolvedWindowId)
      throw new Error(`Timed out waiting for visible uncloaked Win32 window for PID=${spawnedPid}.`)

    for (const cmd of launch.postLaunchMenuCommands ?? []) {
      if (cmd.waitBeforeMs && cmd.waitBeforeMs > 0)
        await sleep(cmd.waitBeforeMs)
      const cmdRes = await inputChannel.sendMenuCommand({
        windowId: resolvedWindowId,
        menuPath: cmd.menuPath,
        commandId: cmd.commandId,
      })
      if (!cmdRes.ok)
        throw new Error(`Post-launch Win32 menu command failed: ${cmdRes.message ?? 'unknown'}`)
      if (launch.muteAudio !== false) {
        const m = await inputChannel.muteProcessAudio({ processId: spawnedPid }).catch(() => undefined)
        mutedSessionCount += m?.mutedSessions ?? 0
      }
      if (cmd.waitAfterMs && cmd.waitAfterMs > 0)
        await sleep(cmd.waitAfterMs)
    }

    if (launch.initialSettleMs && launch.initialSettleMs > 0) {
      await sleep(launch.initialSettleMs)
      const refreshed = await inputChannel.inspectWindow({
        processId: spawnedPid,
        titleIncludes: launch.titleIncludes,
        restoreMinimizedNoActivate: true,
      })
      if (refreshed.ok && refreshed.windowId && refreshed.isVisible && !refreshed.isCloaked)
        resolvedWindowId = refreshed.windowId
    }

    if (launch.muteAudio !== false) {
      const m = await inputChannel.muteProcessAudio({ processId: spawnedPid }).catch(() => undefined)
      mutedSessionCount += m?.mutedSessions ?? 0
    }

    return {
      windowId: resolvedWindowId,
      processId: spawnedPid,
      launchedByRunner: true,
      processMuted: launch.muteAudio !== false,
      mutedSessionCount,
      cleanup: async () => {
        if (muteTimer) {
          clearInterval(muteTimer)
          muteTimer = undefined
        }
        if (spawnedPid > 0) {
          const stopped = await terminateOwnedProcessAndWait(spawnedPid, 4000)
          if (!stopped) {
            throw new Error(
              `Managed desktop target process PID=${spawnedPid} did not terminate within 4000ms; keeping WAL ACTIVE to prevent post-commit save corruption.`,
            )
          }
        }
        await sleep(launch.isolation?.externalDirBackupGuard ? 500 : 200)
        return isolationGuard?.rollbackAndVerify()
      },
    }
  }
  catch (err) {
    if (muteTimer) {
      clearInterval(muteTimer)
      muteTimer = undefined
    }
    let stoppedOnFailure = true
    if (spawnedPid > 0)
      stoppedOnFailure = await terminateOwnedProcessAndWait(spawnedPid, 4000)
    if (stoppedOnFailure) {
      try {
        isolationGuard?.rollbackAndVerify()
      }
      catch (rollbackErr) {
        throw new AggregateError([err, rollbackErr], `Desktop target launch failed and isolation rollback encountered an error: ${err instanceof Error ? err.message : String(err)}`)
      }
    }
    throw err
  }
}
