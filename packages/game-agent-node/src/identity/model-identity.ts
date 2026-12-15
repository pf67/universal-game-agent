import type { AgentModelIdentity } from '@proj-airi/game-agent-core'

import process from 'node:process'

import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs'
import { dirname, resolve } from 'node:path'

const DEFAULT_BASALT_CONFIG_PATH = 'G:/AI/llama-server/basalt-qwen4/work/basalt_config.json'
const FULL_HASH_MAX_BYTES = 64 * 1024 * 1024
const SAMPLED_CHUNK_BYTES = 2 * 1024 * 1024

function sha256HexPrefix(input: string | Uint8Array, prefixLen = 16): string {
  return createHash('sha256').update(input).digest('hex').slice(0, prefixLen)
}

function isLoopbackUrl(rawUrl: string): boolean {
  try {
    const host = new URL(rawUrl).hostname.toLowerCase()
    return host === '127.0.0.1' || host === 'localhost' || host === '::1'
  }
  catch {
    return false
  }
}

/**
 * Resolves a verified SHA-256 prefix for a local model weights file:
 * 1. Checks adjacent `.conversion.json` (`inspection.sha256`) when byte size matches on disk;
 * 2. Checks adjacent `.ok` sidecar (`<bytes>  <sha256>`) when byte size matches on disk;
 * 3. Checks `<dir>/ready_basalt.json` (`sha256`) when byte size matches on disk;
 * 4. Hashes full file when `<= 64 MiB`, or deterministic `(size + head 2 MiB + tail 2 MiB)` fingerprint otherwise.
 */
export function resolveWeightsSha256PrefixSync(weightsPath: string, prefixLen = 16): string | undefined {
  const absPath = resolve(weightsPath)
  if (!existsSync(absPath))
    return undefined

  const st = statSync(absPath)
  if (!st.isFile())
    return undefined
  const actualBytes = st.size

  const conversionPath = `${absPath}.conversion.json`
  if (existsSync(conversionPath)) {
    try {
      const manifest = JSON.parse(readFileSync(conversionPath, 'utf8')) as {
        inspection?: { bytes?: number, sha256?: string }
      }
      if (
        manifest.inspection?.bytes === actualBytes
        && typeof manifest.inspection.sha256 === 'string'
        && /^[0-9a-f]{16,64}$/i.test(manifest.inspection.sha256)
      ) {
        return manifest.inspection.sha256.toLowerCase().slice(0, prefixLen)
      }
    }
    catch {
      // Fall through to alternative sidecars.
    }
  }

  const okPath = `${absPath}.ok`
  if (existsSync(okPath)) {
    try {
      const okRaw = readFileSync(okPath, 'utf8').trim()
      const match = /^(\d+)\s+([0-9a-f]{16,64})$/i.exec(okRaw)
      if (match && Number(match[1]) === actualBytes)
        return match[2]!.toLowerCase().slice(0, prefixLen)
    }
    catch {
      // Fall through.
    }
  }

  const readyPath = resolve(dirname(absPath), 'ready_basalt.json')
  if (existsSync(readyPath)) {
    try {
      const ready = JSON.parse(readFileSync(readyPath, 'utf8')) as {
        bytes?: number
        sha256?: string
      }
      if (
        ready.bytes === actualBytes
        && typeof ready.sha256 === 'string'
        && /^[0-9a-f]{16,64}$/i.test(ready.sha256)
      ) {
        return ready.sha256.toLowerCase().slice(0, prefixLen)
      }
    }
    catch {
      // Fall through.
    }
  }

  if (actualBytes <= FULL_HASH_MAX_BYTES)
    return sha256HexPrefix(readFileSync(absPath), prefixLen)

  const fd = openSync(absPath, 'r')
  try {
    const hash = createHash('sha256')
    hash.update(`size:${actualBytes}\n`)
    const headBuf = new Uint8Array(Math.min(SAMPLED_CHUNK_BYTES, actualBytes))
    readSync(fd, headBuf, 0, headBuf.length, 0)
    hash.update(headBuf)
    if (actualBytes > SAMPLED_CHUNK_BYTES) {
      const tailLen = Math.min(SAMPLED_CHUNK_BYTES, actualBytes - SAMPLED_CHUNK_BYTES)
      const tailBuf = new Uint8Array(tailLen)
      readSync(fd, tailBuf, 0, tailLen, actualBytes - tailLen)
      hash.update(tailBuf)
    }
    return `sampled-${hash.digest('hex').slice(0, Math.max(8, prefixLen - 8))}`
  }
  finally {
    closeSync(fd)
  }
}

/**
 * Resolves the active model's runtime identity (endpoint URL, alias, provider owner,
 * local Basalt server config hash, weights file path, and verified SHA-256 prefix)
 * before starting an evaluation run so Base vs SFT checkpoints can never be conflated.
 */
export async function resolveActiveModelIdentity(params: {
  baseUrl: string
  modelAlias: string
  basaltConfigPath?: string
  timeoutMs?: number
}): Promise<AgentModelIdentity> {
  const cleanUrl = params.baseUrl.trim().replace(/\/+$/u, '')
  const identity: AgentModelIdentity = {
    baseUrl: cleanUrl,
    modelAlias: params.modelAlias,
  }

  const modelsEndpoint = cleanUrl.endsWith('/v1')
    ? `${cleanUrl}/models`
    : `${cleanUrl}/v1/models`

  try {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), params.timeoutMs ?? 4000)
    try {
      const res = await fetch(modelsEndpoint, { signal: controller.signal })
      if (res.ok) {
        const body = await res.json() as {
          data?: Array<{ id?: string, owned_by?: string }>
          models?: Array<{ id?: string, owned_by?: string }>
        }
        const entries = body.data ?? body.models ?? []
        const matched = entries.find(item => item.id === params.modelAlias) ?? entries[0]
        if (matched?.owned_by)
          identity.provider = matched.owned_by
      }
    }
    finally {
      clearTimeout(timer)
    }
  }
  catch {
    // Endpoint metadata is advisory if offline or non-OpenAI /models path.
  }

  const candidateConfigPath = params.basaltConfigPath
    ?? process.env.AIRI_BASALT_CONFIG_PATH
    ?? (isLoopbackUrl(cleanUrl) ? DEFAULT_BASALT_CONFIG_PATH : undefined)

  if (candidateConfigPath && existsSync(candidateConfigPath)) {
    try {
      const rawCfg = readFileSync(candidateConfigPath, 'utf8')
      identity.serverConfigHash = `cfg-${sha256HexPrefix(rawCfg.trim(), 12)}`
      const parsedCfg = JSON.parse(rawCfg) as {
        models?: Array<{ model?: string, alias?: string }>
      }
      const models = parsedCfg.models ?? []
      const entry = models.find(m => m.alias === params.modelAlias) ?? models[0]
      if (entry?.model) {
        identity.weightsPath = entry.model
        identity.weightsSha256Prefix = resolveWeightsSha256PrefixSync(entry.model, 16)
      }
    }
    catch {
      // Ignore malformed local config and preserve endpoint identity.
    }
  }

  return identity
}

export interface KernelGitCommitInfo {
  sha: string
  shortSha: string
  dirty: boolean
  worktreeDirty: boolean
  label: string
}

const DEFAULT_KERNEL_SCOPED_PATHS = [
  'packages/game-agent-core',
  'packages/game-agent-node',
  'scripts/generic-pixel-game-validation.ts',
  'scripts/generic-web-game-validation.ts',
  'scripts/render-prompts.ts',
  'scripts/rescore-runs.ts',
] as const

/**
 * Resolves the active git `HEAD` commit SHA and dirty state (`P1-3`) so every live
 * validation summary, raw-turn trace, and rescore report records exact kernel provenance.
 * `dirty` checks the game-agent kernel, node adapters, and runner scripts (`label = "<sha>-dirty"`
 * when modified); `worktreeDirty` additionally reports full-repo worktree status.
 */
export function resolveKernelGitCommitSync(options: {
  cwd?: string
  scopedPaths?: readonly string[]
} = {}): KernelGitCommitInfo {
  const cwd = options.cwd ?? process.cwd()
  const scopedPaths = options.scopedPaths ?? DEFAULT_KERNEL_SCOPED_PATHS
  try {
    const sha = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim()
    const scopedPorcelain = execFileSync('git', ['status', '--porcelain', '--', ...scopedPaths], {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim()
    const fullPorcelain = execFileSync('git', ['status', '--porcelain'], {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim()
    const dirty = scopedPorcelain.length > 0
    const worktreeDirty = fullPorcelain.length > 0
    const shortSha = sha.slice(0, 9)
    return {
      sha,
      shortSha,
      dirty,
      worktreeDirty,
      label: dirty ? `${sha}-dirty` : sha,
    }
  }
  catch {
    return {
      sha: 'unknown',
      shortSha: 'unknown',
      dirty: false,
      worktreeDirty: false,
      label: 'unknown',
    }
  }
}
