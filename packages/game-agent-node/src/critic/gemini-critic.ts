import type {
  CompletionCriticAdapter,
  CompletionCriticConfigSummary,
  CompletionCriticRequest,
  CompletionCriticResponse,
  CompletionFrameInput,
  CompletionVerdictStatus,
  CriticCalibrationLockManifest,
  CriticCalibrationModelMetrics,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { existsSync, readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { extname, resolve } from 'node:path'

import {
  buildCompletionCriticPrompts,
  COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
  FORBIDDEN_UNCALIBRATED_CRITIC_MODELS,
} from '@proj-airi/game-agent-core'

export const DEFAULT_GEMINI_CRITIC_MODEL = 'gemini-4-neon'
export const DEFAULT_GEMINI_API_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta'
export const DEFAULT_CRITIC_CALIBRATION_REPORT_PATH = 'services/game-data-flywheel/fixtures/critic-calibration-v2/calibration-report.json'
export const PROVISIONAL_V1_CRITIC_CALIBRATION_REPORT_PATH = 'services/game-data-flywheel/fixtures/critic-calibration-v1/calibration-report.json'

interface ModelTokenPricing {
  inputUsdPerMillion: number
  outputUsdPerMillion: number
}

const DEFAULT_MODEL_PRICING: Record<string, ModelTokenPricing> = {
  'gemini-4-neon': { inputUsdPerMillion: 0.5, outputUsdPerMillion: 3.0 },
  'gemini-4-hydrogen': { inputUsdPerMillion: 0.5, outputUsdPerMillion: 3.0 },
  'gemini-3-flash-preview': { inputUsdPerMillion: 0.3, outputUsdPerMillion: 2.5 },
  'gemini-3.8-flash': { inputUsdPerMillion: 0.5, outputUsdPerMillion: 3.0 },
  'gemini-3.1-pro-preview': { inputUsdPerMillion: 2.0, outputUsdPerMillion: 12.0 },
  'gemini-4-carbon': { inputUsdPerMillion: 2.0, outputUsdPerMillion: 12.0 },
}

export function isForbiddenUncalibratedCriticModel(model: string): boolean {
  const norm = model.trim().toLowerCase()
  return FORBIDDEN_UNCALIBRATED_CRITIC_MODELS.some(
    forbidden => norm === forbidden || norm.startsWith(`${forbidden}-`),
  )
}

export interface LoadedCriticCalibrationLock {
  calibrationRunId: string
  promptTemplateVersion: string
  provisionalCalibration?: boolean
  primaryModel?: string
  calibratedModels: string[]
  calibratedFallbackModels: string[]
}

/**
 * Loads and validates a committed `calibration-report.json` lock manifest, admitting
 * ONLY models that satisfied `falseAcceptRate === 0 && falseRejectRate <= maxFalseRejectRate`
 * (default `0.10`) and are not in `FORBIDDEN_UNCALIBRATED_CRITIC_MODELS`.
 */
export function parseCriticCalibrationLockManifest(
  manifest: CriticCalibrationLockManifest,
): LoadedCriticCalibrationLock {
  const maxFalseAccept = manifest.maxFalseAcceptRate ?? 0
  const maxFalseReject = manifest.maxFalseRejectRate ?? 0.1
  const modelEntries: CriticCalibrationModelMetrics[] = Array.isArray(manifest.models)
    ? manifest.models
    : (manifest.models && typeof manifest.models === 'object'
        ? Object.entries(manifest.models).map(([key, val]) => ({
            ...val,
            model: val.model || key,
          }))
        : [])

  const passedFromMetrics = modelEntries
    .filter((entry) => {
      if (!entry?.model || isForbiddenUncalibratedCriticModel(entry.model))
        return false
      const gateOk = entry.falseAcceptRate <= maxFalseAccept && entry.falseRejectRate <= maxFalseReject
      return entry.passedGate !== undefined ? (entry.passedGate && gateOk) : gateOk
    })
    .map(entry => entry.model.trim())

  const explicitCalibrated = (manifest.calibratedModels ?? [])
    .map(m => m.trim())
    .filter(m => Boolean(m) && !isForbiddenUncalibratedCriticModel(m))

  const hasMetrics = modelEntries.length > 0
  const calibratedSet = new Set<string>(
    hasMetrics ? passedFromMetrics : explicitCalibrated,
  )

  const primaryCandidate = manifest.primaryModel?.trim()
  const primaryModel = (primaryCandidate && calibratedSet.has(primaryCandidate))
    ? primaryCandidate
    : [...calibratedSet][0]

  const explicitFallbacks = (manifest.calibratedFallbackModels ?? [])
    .map(m => m.trim())
    .filter(m => Boolean(m) && m !== primaryModel && calibratedSet.has(m))

  const calibratedFallbackModels = explicitFallbacks.length > 0
    ? explicitFallbacks
    : [...calibratedSet].filter(m => m !== primaryModel)

  return {
    calibrationRunId: manifest.calibrationRunId,
    promptTemplateVersion: manifest.promptTemplateVersion,
    primaryModel,
    calibratedModels: [...calibratedSet],
    calibratedFallbackModels,
  }
}

export function loadCriticCalibrationLockSync(
  reportPath: string = DEFAULT_CRITIC_CALIBRATION_REPORT_PATH,
): LoadedCriticCalibrationLock | undefined {
  const absPath = resolve(reportPath)
  if (existsSync(absPath)) {
    try {
      const raw = JSON.parse(readFileSync(absPath, 'utf8')) as CriticCalibrationLockManifest
      if (raw && typeof raw.calibrationRunId === 'string' && typeof raw.promptTemplateVersion === 'string') {
        const parsed = parseCriticCalibrationLockManifest(raw)
        return {
          ...parsed,
          provisionalCalibration: parsed.promptTemplateVersion !== COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
        }
      }
    }
    catch {
      return undefined
    }
  }

  // Transitional governance rule (reviewer 45996f87): until critic-calibration-v2 lands on disk,
  // default runtime trial runs may inherit the v1 calibrated allowlist marked `provisionalCalibration: true`
  // so downstream M2-6 packers isolate provisional labels from production training bundles.
  if (resolve(reportPath) === resolve(DEFAULT_CRITIC_CALIBRATION_REPORT_PATH)) {
    const v1FallbackAbs = resolve(PROVISIONAL_V1_CRITIC_CALIBRATION_REPORT_PATH)
    if (existsSync(v1FallbackAbs)) {
      try {
        const rawV1 = JSON.parse(readFileSync(v1FallbackAbs, 'utf8')) as CriticCalibrationLockManifest
        if (rawV1 && typeof rawV1.calibrationRunId === 'string' && typeof rawV1.promptTemplateVersion === 'string') {
          const parsedV1 = parseCriticCalibrationLockManifest(rawV1)
          return {
            ...parsedV1,
            provisionalCalibration: true,
          }
        }
      }
      catch {
        return undefined
      }
    }
  }

  return undefined
}

export function estimateGeminiCriticCostUsd(
  model: string,
  inputTokens?: number,
  outputTokens?: number,
  overridePricing?: Partial<ModelTokenPricing>,
): number | undefined {
  if (inputTokens === undefined && outputTokens === undefined)
    return undefined
  const base = DEFAULT_MODEL_PRICING[model] ?? { inputUsdPerMillion: 0.5, outputUsdPerMillion: 3.0 }
  const inRate = overridePricing?.inputUsdPerMillion ?? base.inputUsdPerMillion
  const outRate = overridePricing?.outputUsdPerMillion ?? base.outputUsdPerMillion
  const cost = ((inputTokens ?? 0) * inRate + (outputTokens ?? 0) * outRate) / 1_000_000
  return Number(cost.toFixed(6))
}

function stripSurroundingQuotes(raw: string): string {
  const trimmed = raw.trim()
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"'))
    || (trimmed.startsWith('\'') && trimmed.endsWith('\''))
  ) {
    return trimmed.slice(1, -1).trim()
  }
  return trimmed
}

/**
 * Extracts the Gemini API key from `.env` text supporting both standard
 * `GEMINI_API_KEY=...` / `GOOGLE_API_KEY=...` assignments and `#GEMINI` section
 * blocks (`#GEMINI\nkey = ...`). Never logs or echoes secret values.
 */
export function parseGeminiApiKeyFromDotEnvText(dotEnvContent: string): string | undefined {
  const lines = dotEnvContent.split(/\r?\n/)

  for (const rawLine of lines) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#'))
      continue
    const eqIdx = line.indexOf('=')
    if (eqIdx <= 0)
      continue
    const keyName = line.slice(0, eqIdx).trim().toUpperCase()
    if (keyName === 'GEMINI_API_KEY' || keyName === 'GOOGLE_API_KEY') {
      const candidate = stripSurroundingQuotes(line.slice(eqIdx + 1))
      if (candidate)
        return candidate
    }
  }

  let inGeminiSection = false
  for (const rawLine of lines) {
    const line = rawLine.trim()
    if (!line)
      continue
    if (line.startsWith('#')) {
      const header = line.replace(/^#+/, '').trim().toUpperCase()
      inGeminiSection = header === 'GEMINI' || header.startsWith('GEMINI ')
      continue
    }
    if (inGeminiSection) {
      const eqIdx = line.indexOf('=')
      if (eqIdx <= 0)
        continue
      const keyName = line.slice(0, eqIdx).trim().toLowerCase()
      if (keyName === 'key' || keyName === 'api_key' || keyName === 'gemini_api_key') {
        const candidate = stripSurroundingQuotes(line.slice(eqIdx + 1))
        if (candidate)
          return candidate
      }
    }
  }

  return undefined
}

/**
 * Loads the Gemini API key from `process.env.GEMINI_API_KEY` / `GOOGLE_API_KEY`
 * or the workspace `.env` file. The key is kept strictly in memory and never serialized.
 */
export function loadGeminiApiKeyFromDotEnv(dotEnvPath?: string): string | undefined {
  const envDirect = process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim()
  if (envDirect)
    return envDirect

  const candidatePath = resolve(dotEnvPath ?? resolve(process.cwd(), '.env'))
  if (!existsSync(candidatePath))
    return undefined

  try {
    const content = readFileSync(candidatePath, 'utf8')
    return parseGeminiApiKeyFromDotEnvText(content)
  }
  catch {
    return undefined
  }
}

function inferMimeTypeFromPath(filePath?: string): string {
  const ext = filePath ? extname(filePath).toLowerCase() : ''
  if (ext === '.jpg' || ext === '.jpeg')
    return 'image/jpeg'
  if (ext === '.webp')
    return 'image/webp'
  return 'image/png'
}

async function resolveFrameInlineData(
  frame: CompletionFrameInput | undefined,
): Promise<{ mimeType: string, data: string } | undefined> {
  if (!frame)
    return undefined

  if (frame.base64 && !frame.base64.startsWith('replay-')) {
    const dataUrlMatch = /^data:(image\/[a-z0-9.+-]+);base64,(.+)$/i.exec(frame.base64.trim())
    if (dataUrlMatch) {
      return {
        mimeType: dataUrlMatch[1]!,
        data: dataUrlMatch[2]!,
      }
    }
    return {
      mimeType: inferMimeTypeFromPath(frame.path),
      data: frame.base64.trim(),
    }
  }

  if (frame.path && existsSync(frame.path)) {
    const buf = await readFile(frame.path)
    return {
      mimeType: inferMimeTypeFromPath(frame.path),
      data: buf.toString('base64'),
    }
  }

  return undefined
}

function parseCriticVerdictJson(rawText: string): {
  verdict: CompletionVerdictStatus
  evidence: string
} | undefined {
  const trimmed = rawText.trim()
  if (!trimmed)
    return undefined

  const candidates: string[] = [trimmed]
  const firstBrace = trimmed.indexOf('{')
  const lastBrace = trimmed.lastIndexOf('}')
  if (firstBrace >= 0 && lastBrace > firstBrace)
    candidates.push(trimmed.slice(firstBrace, lastBrace + 1))

  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate) as {
        verdict?: unknown
        evidence?: unknown
      }
      const verdict = typeof parsed.verdict === 'string' ? parsed.verdict.trim().toLowerCase() : ''
      if (verdict !== 'achieved' && verdict !== 'not_achieved' && verdict !== 'unverified')
        continue
      const cleanEvidence = typeof parsed.evidence === 'string'
        ? parsed.evidence.replace(/\s+/g, ' ').trim()
        : ''
      if (verdict === 'achieved' && cleanEvidence.length === 0) {
        return {
          verdict: 'unverified',
          evidence: 'Critic returned verdict="achieved" without non-empty evidence; downgraded to fail-closed unverified.',
        }
      }
      const evidence = cleanEvidence.length > 0
        ? cleanEvidence
        : `Critic returned verdict="${verdict}" without detailed evidence text.`
      return {
        verdict,
        evidence,
      }
    }
    catch {
      // Try next JSON extraction candidate.
    }
  }

  return undefined
}

function redactSecret(message: string, secret?: string): string {
  if (!secret || secret.length < 6)
    return message
  return message.split(secret).join('[REDACTED]')
}

function isRetryableProviderStatus(status: number): boolean {
  return status === 404 || status === 408 || status === 429 || status >= 500
}

export interface CreateGeminiCompletionCriticOptions {
  model?: string
  promptTemplateVersion?: string
  calibrationRunId?: string
  calibrationReportPath?: string | null
  calibratedModels?: readonly string[]
  calibratedFallbackModels?: readonly string[]
  enforceCalibrationLock?: boolean
  allowUncalibratedForEvaluation?: boolean
  apiKey?: string
  dotEnvPath?: string
  apiBaseUrl?: string
  timeoutMs?: number
  maxOutputTokens?: number
  inputUsdPerMillion?: number
  outputUsdPerMillion?: number
  fetchImpl?: typeof fetch
}

/**
 * Creates a fail-closed, calibration-locked multimodal Gemini `CompletionCriticAdapter` (`M2-4`).
 *
 * Governance & Reliability Guarantees:
 * - Stamps `model`, `promptTemplateVersion` (`"critic-goal-verifier.v1"`), and `calibrationRunId`
 *   (plus `fallbackFromModel` / `fallbackReason` on fallback) onto every verdict.
 * - Rejects disqualified models (e.g. `gemini-2.5-flash`) and uncalibrated models when a calibration
 *   lock manifest is active, returning `verdict: 'unverified'`.
 * - On rate-limit/5xx/timeout, falls back ONLY to models in `calibratedFallbackModels` that have also
 *   passed calibration; NEVER silently downgrades to an uncalibrated model.
 * - API key is sent strictly via `x-goog-api-key` header (never embedded in URLs or traces).
 */
export function createGeminiCompletionCriticAdapter(
  options: CreateGeminiCompletionCriticOptions = {},
): CompletionCriticAdapter {
  const loadedLock = options.calibrationReportPath === null
    ? undefined
    : loadCriticCalibrationLockSync(options.calibrationReportPath ?? DEFAULT_CRITIC_CALIBRATION_REPORT_PATH)

  const primaryModel = (options.model ?? loadedLock?.primaryModel ?? DEFAULT_GEMINI_CRITIC_MODEL).trim()
    || DEFAULT_GEMINI_CRITIC_MODEL
  const promptTemplateVersion = (options.promptTemplateVersion ?? COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION).trim()
  const calibrationRunId = options.calibrationRunId?.trim() || loadedLock?.calibrationRunId
  const apiBaseUrl = (options.apiBaseUrl ?? DEFAULT_GEMINI_API_BASE_URL).replace(/\/$/, '')
  const timeoutMs = Math.max(1000, options.timeoutMs ?? 25_000)
  const maxOutputTokens = Math.max(256, options.maxOutputTokens ?? 4096)
  const fetchFn = options.fetchImpl ?? fetch

  const rawCalibratedList = options.calibratedModels ?? loadedLock?.calibratedModels
  const calibratedSet = rawCalibratedList
    ? new Set(
        rawCalibratedList
          .map(m => m.trim())
          .filter(m => Boolean(m) && !isForbiddenUncalibratedCriticModel(m)),
      )
    : undefined

  const enforceLock = options.enforceCalibrationLock
    ?? !options.allowUncalibratedForEvaluation

  const rawFallbacks = options.calibratedFallbackModels ?? loadedLock?.calibratedFallbackModels ?? []
  const validCalibratedFallbacks = rawFallbacks
    .map(m => m.trim())
    .filter((m) => {
      if (!m || m === primaryModel || isForbiddenUncalibratedCriticModel(m))
        return false
      if (calibratedSet && !calibratedSet.has(m))
        return false
      // When no calibratedSet exists yet, refuse fallback unless explicitly listed in calibratedModels
      if (!calibratedSet)
        return false
      return true
    })

  const metadata: CompletionCriticConfigSummary = {
    model: primaryModel,
    promptTemplateVersion,
    ...(calibrationRunId ? { calibrationRunId } : {}),
    provisionalCalibration: Boolean(loadedLock?.provisionalCalibration),
    calibratedFallbackModels: [...validCalibratedFallbacks],
    maxOutputTokens,
  }

  return {
    metadata,
    verifyCompletion: async (
      request: CompletionCriticRequest,
      externalSignal?: AbortSignal,
    ): Promise<CompletionCriticResponse> => {
      const startedAt = Date.now()
      const isProvisionalLock = Boolean(loadedLock?.provisionalCalibration)
      const baseMeta = {
        promptTemplateVersion,
        ...(calibrationRunId ? { calibrationRunId } : {}),
        ...(isProvisionalLock ? { provisionalCalibration: true } : {}),
      }

      if (promptTemplateVersion !== COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION) {
        return {
          verdict: 'unverified',
          evidence: `Critic promptTemplateVersion "${promptTemplateVersion}" does not match runtime template "${COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION}"; re-calibration required.`,
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      if (
        loadedLock
        && !loadedLock.provisionalCalibration
        && loadedLock.promptTemplateVersion !== promptTemplateVersion
      ) {
        return {
          verdict: 'unverified',
          evidence: `Calibration report template "${loadedLock.promptTemplateVersion}" mismatches active "${promptTemplateVersion}"; re-calibration required.`,
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      if (isForbiddenUncalibratedCriticModel(primaryModel)) {
        return {
          verdict: 'unverified',
          evidence: `Critic model "${primaryModel}" is disqualified/uncalibrated and forbidden by governance policy.`,
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      if (enforceLock && (!calibratedSet || !calibratedSet.has(primaryModel))) {
        return {
          verdict: 'unverified',
          evidence: `Critic model "${primaryModel}" is not in the calibrated allowlist ([${calibratedSet ? [...calibratedSet].join(', ') : 'none'}]); refusing uncalibrated execution.`,
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      const apiKey = options.apiKey?.trim() || loadGeminiApiKeyFromDotEnv(options.dotEnvPath)
      if (!apiKey) {
        return {
          verdict: 'unverified',
          evidence: 'Gemini API key unavailable in environment or .env (#GEMINI); returning fail-closed unverified.',
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      const settledFrames = await Promise.allSettled([
        resolveFrameInlineData(request.startFrame),
        resolveFrameInlineData(request.previousFrame),
        resolveFrameInlineData(request.currentFrame),
      ])
      const startImg = settledFrames[0].status === 'fulfilled' ? settledFrames[0].value : undefined
      const prevImg = settledFrames[1].status === 'fulfilled' ? settledFrames[1].value : undefined
      const currImg = settledFrames[2].status === 'fulfilled' ? settledFrames[2].value : undefined

      if (!currImg) {
        return {
          verdict: 'unverified',
          evidence: 'CURRENT_FRAME image data is missing or unreadable; returning fail-closed unverified.',
          model: primaryModel,
          ...baseMeta,
          latencyMs: Date.now() - startedAt,
        }
      }

      const attachedFrames: Array<{ label: string, img: { mimeType: string, data: string } }> = []
      if (startImg && startImg.data !== currImg.data)
        attachedFrames.push({ label: 'START_FRAME', img: startImg })
      if (prevImg && prevImg.data !== currImg.data && (!startImg || prevImg.data !== startImg.data))
        attachedFrames.push({ label: 'PREV_FRAME', img: prevImg })
      attachedFrames.push({ label: 'CURRENT_FRAME', img: currImg })

      const prompts = buildCompletionCriticPrompts({
        gameId: request.gameId,
        goal: request.goal,
        stepIndex: request.stepIndex,
        trigger: request.trigger,
        frameLabels: attachedFrames.map(f => f.label),
        narrativeEvidence: request.narrativeEvidence,
        narrativeCollectionEnabled: request.narrativeCollectionEnabled,
      })

      const userParts: Array<Record<string, unknown>> = [{ text: prompts.user }]
      for (const frame of attachedFrames) {
        userParts.push({ text: `Frame [${frame.label}]:` })
        userParts.push({
          inline_data: {
            mime_type: frame.img.mimeType,
            data: frame.img.data,
          },
        })
      }

      const candidateChain = [primaryModel, ...validCalibratedFallbacks]
      let primaryFailureReason: string | undefined
      let lastFailureEvidence = 'Critic invocation did not complete.'
      let lastModelTried = primaryModel

      for (let idx = 0; idx < candidateChain.length; idx++) {
        const activeModel = candidateChain[idx]!
        lastModelTried = activeModel
        const isFallback = idx > 0
        const fallbackMeta = isFallback
          ? {
              fallbackFromModel: primaryModel,
              fallbackReason: primaryFailureReason ?? 'primary_unavailable',
            }
          : {}

        const endpoint = `${apiBaseUrl}/models/${encodeURIComponent(activeModel)}:generateContent`
        const tokenBudgetsToTry = maxOutputTokens < 8192
          ? [maxOutputTokens, Math.max(8192, maxOutputTokens * 2)]
          : [maxOutputTokens]

        try {
          let totalInputTokens = 0
          let totalOutputTokens = 0
          let hasTokenCounts = false
          let lastRawText = ''

          for (let budgetIdx = 0; budgetIdx < tokenBudgetsToTry.length; budgetIdx++) {
            const attemptMaxOutputTokens = tokenBudgetsToTry[budgetIdx]!
            const timeoutSignal = AbortSignal.timeout(timeoutMs)
            const signal = externalSignal
              ? AbortSignal.any([externalSignal, timeoutSignal])
              : timeoutSignal

            const res = await fetchFn(endpoint, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'x-goog-api-key': apiKey,
              },
              signal,
              body: JSON.stringify({
                systemInstruction: {
                  parts: [{ text: prompts.system }],
                },
                contents: [
                  {
                    role: 'user',
                    parts: userParts,
                  },
                ],
                generationConfig: {
                  temperature: 0,
                  maxOutputTokens: attemptMaxOutputTokens,
                  responseMimeType: 'application/json',
                },
              }),
            })

            if (!res.ok) {
              const errBody = redactSecret((await res.text().catch(() => '')).slice(0, 220), apiKey)
              lastFailureEvidence = `Gemini critic (${activeModel}) HTTP ${res.status}: ${errBody || res.statusText}`
              if (!isFallback)
                primaryFailureReason = `http_${res.status}`
              if (isRetryableProviderStatus(res.status) && idx < candidateChain.length - 1)
                break
              return {
                verdict: 'unverified',
                evidence: lastFailureEvidence,
                model: activeModel,
                ...baseMeta,
                ...fallbackMeta,
                latencyMs: Date.now() - startedAt,
              }
            }

            const payload = await res.json() as {
              candidates?: Array<{
                finishReason?: string
                content?: {
                  parts?: Array<{ text?: string, thought?: boolean }>
                }
              }>
              usageMetadata?: {
                promptTokenCount?: number
                candidatesTokenCount?: number
                thoughtsTokenCount?: number
              }
            }

            const candidate0 = payload.candidates?.[0]
            const finishReason = candidate0?.finishReason
            const parts = candidate0?.content?.parts ?? []
            const nonThoughtText = parts
              .filter(part => !part.thought && typeof part.text === 'string')
              .map(part => part.text!)
              .join('\n')
            const rawText = nonThoughtText.trim()
            lastRawText = rawText

            if (payload.usageMetadata?.promptTokenCount !== undefined) {
              totalInputTokens += payload.usageMetadata.promptTokenCount
              hasTokenCounts = true
            }
            const stepOutTokens = (payload.usageMetadata?.candidatesTokenCount ?? 0)
              + (payload.usageMetadata?.thoughtsTokenCount ?? 0)
            if (stepOutTokens > 0) {
              totalOutputTokens += stepOutTokens
              hasTokenCounts = true
            }

            const inputTokens = hasTokenCounts ? totalInputTokens : undefined
            const outputTokens = hasTokenCounts && totalOutputTokens > 0 ? totalOutputTokens : undefined
            const estimatedCostUsd = estimateGeminiCriticCostUsd(activeModel, inputTokens, outputTokens, {
              inputUsdPerMillion: options.inputUsdPerMillion,
              outputUsdPerMillion: options.outputUsdPerMillion,
            })

            const isTruncatedMaxTokens = finishReason === 'MAX_TOKENS'
            if (isTruncatedMaxTokens) {
              if (budgetIdx < tokenBudgetsToTry.length - 1)
                continue
              return {
                verdict: 'unverified',
                evidence: `Gemini critic (${activeModel}) hit finishReason=MAX_TOKENS before completing verdict JSON; returning fail-closed unverified.`,
                model: activeModel,
                ...baseMeta,
                ...fallbackMeta,
                latencyMs: Date.now() - startedAt,
                estimatedCostUsd,
                inputTokens,
                outputTokens,
              }
            }

            if (finishReason !== 'STOP') {
              return {
                verdict: 'unverified',
                evidence: `Gemini critic (${activeModel}) returned non-STOP finishReason=${finishReason ?? 'missing'}; returning fail-closed unverified.`,
                model: activeModel,
                ...baseMeta,
                ...fallbackMeta,
                latencyMs: Date.now() - startedAt,
                estimatedCostUsd,
                inputTokens,
                outputTokens,
              }
            }

            const parsed = parseCriticVerdictJson(rawText)
            if (parsed) {
              return {
                verdict: parsed.verdict,
                evidence: redactSecret(parsed.evidence, apiKey),
                model: activeModel,
                ...baseMeta,
                ...fallbackMeta,
                latencyMs: Date.now() - startedAt,
                estimatedCostUsd,
                inputTokens,
                outputTokens,
              }
            }

            const looksTruncated = rawText.length === 0
              || (rawText.includes('{') && !rawText.endsWith('}'))
            if (looksTruncated && budgetIdx < tokenBudgetsToTry.length - 1)
              continue

            return {
              verdict: 'unverified',
              evidence: `Gemini critic (${activeModel}) output was not valid verdict JSON: ${redactSecret(lastRawText.slice(0, 180), apiKey)}`,
              model: activeModel,
              ...baseMeta,
              ...fallbackMeta,
              latencyMs: Date.now() - startedAt,
              estimatedCostUsd,
              inputTokens,
              outputTokens,
            }
          }
        }
        catch (err) {
          const rawMsg = err instanceof Error ? err.message : String(err)
          lastFailureEvidence = `Gemini critic (${activeModel}) invocation error/timeout: ${redactSecret(rawMsg.slice(0, 220), apiKey)}`
          if (!isFallback)
            primaryFailureReason = 'timeout_or_network_error'
          if (idx < candidateChain.length - 1)
            continue
        }
      }

      return {
        verdict: 'unverified',
        evidence: lastFailureEvidence,
        model: lastModelTried,
        ...baseMeta,
        ...(primaryFailureReason && candidateChain.length > 1
          ? { fallbackFromModel: primaryModel, fallbackReason: primaryFailureReason }
          : {}),
        latencyMs: Date.now() - startedAt,
      }
    },
  }
}
