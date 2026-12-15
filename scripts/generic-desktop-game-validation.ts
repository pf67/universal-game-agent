import type {
  AgentModelAdapter,
  AgentModelIdentity,
  AtomicAgentArmId,
  AtomicAgentStepTrace,
  AtomicRawTurnRecord,
  CompletionCriticAdapter,
  GameKnowledgePack,
  HeartbeatMode,
  MetaRecoveryTrainingEvent,
  ReflectionMode,
  RunPolicy,
} from '@proj-airi/game-agent-core'
import type {
  DesktopGameSuiteConfig,
  IsolationGuardVerificationReceipt,
  Win32DriverTelemetry,
} from '@proj-airi/game-agent-node'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { appendFile, copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  computeTuningHash,
  isPromptModeV32OrNewer,
  resolvePersistentDomainKey,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import {
  acquireDesktopValidationTarget,
  createCampaignEpistemicSessionWiring,
  createGeminiCompletionCriticAdapter,
  createPersistentGameMemoryStore,
  createWin32BackgroundInputChannel,
  createWin32WindowAtomicSurfaceDriver,
  DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES,
  DEFAULT_GEMINI_CRITIC_MODEL,
  DEFAULT_LOCAL_OCR_URL,
  loadConsequenceLexiconSync,
  loadGameKnowledgePackSync,
  loadGeminiApiKeyFromDotEnv,
  parseNonNegativeIntegerCliOption,
  parsePositiveIntegerCliOption,
  parseRunPolicyCliFlags,
  parseStrictValidationCliArgs,
  resolveActiveModelIdentity,
  resolveEffectiveCliTuningAndGoalMode,
  resolveKernelGitCommitSync,
  runDesktopMatchWithIsolationLifecycle,
  verifyDesktopIsolationReceipts,
} from '@proj-airi/game-agent-node'

type ThinkingProtocol = 'auto' | 'qwen-local' | 'gemini-openai' | 'openai-reasoning' | 'none'

interface CliOptions {
  profilePath: string
  windowId?: string
  processId?: number
  arm: AtomicAgentArmId
  matches: number
  maxSteps?: number
  maxConsecutiveBlankFrames: number
  modelBaseUrl?: string
  model: string
  apiKeyEnv: string
  thinkingProtocol: ThinkingProtocol
  outDir: string
  noDashboard: boolean
  dumpTrainingTrace: boolean
  tuningArg?: string
  packPath: string
  criticModel: string
  noCritic: boolean
  ocrUrl?: string
  noOcr: boolean
  knowledgeMode?: string
  knowledgePackArg?: string
  checkpointMode?: string
  crossEpisodeMemoryMode?: string
  memoryStoreDir?: string
  campaignMode: boolean
  campaignBudget?: number
  epistemicMode?: string
  epistemicAllowTunFakeIp?: boolean
  mentorBaseUrl?: string
  mentorModel?: string
  mentorApiKeyEnv?: string
  goalModeArg?: string
  curatorModel?: string
  curatorBaseUrl?: string
  curatorApiKeyEnv: string
  curatorThinkingProtocol: ThinkingProtocol
  reflectorModel?: string
  reflectorBaseUrl?: string
  reflectorApiKeyEnv: string
  reflectorThinkingProtocol: ThinkingProtocol
  reflectionMode?: ReflectionMode
  heartbeatMode?: HeartbeatMode
  openVocabDinoUrl?: string
  openVocabSam3Url?: string
  openVocabApiKeyEnv: string
  openVocabPrompt?: string
  openVocabTimeoutMs?: number
}

const DESKTOP_CLI_VALUE_FLAGS = new Set([
  '--profile',
  '--window-id',
  '--pid',
  '--arm',
  '--matches',
  '--max-steps',
  '--max-consecutive-blank-frames',
  '--model-base-url',
  '--model',
  '--api-key-env',
  '--thinking-protocol',
  '--out-dir',
  '--tuning',
  '--pack',
  '--critic-model',
  '--ocr-url',
  '--knowledge',
  '--knowledge-pack',
  '--checkpoint',
  '--cross-episode-memory',
  '--memory-store-dir',
  '--campaign-budget',
  '--epistemic-mode',
  '--mentor-base-url',
  '--mentor-model',
  '--mentor-api-key-env',
  '--goal-mode',
  '--curator-model',
  '--curator-base-url',
  '--curator-api-key-env',
  '--curator-thinking-protocol',
  '--reflector-model',
  '--reflector-base-url',
  '--reflector-api-key-env',
  '--reflector-thinking-protocol',
  '--reflection-mode',
  '--reflection-heartbeat',
  '--open-vocab-dino-url',
  '--open-vocab-sam3-url',
  '--open-vocab-api-key-env',
  '--open-vocab-prompt',
  '--open-vocab-timeout-ms',
])

const DESKTOP_CLI_BOOLEAN_FLAGS = new Set([
  '--no-dashboard',
  '--dump-training-trace',
  '--no-critic',
  '--auto-ocr',
  '--no-ocr',
  '--campaign',
  '--epistemic-allow-tun-fake-ip',
])

export function parseCliArgs(argv: string[]): CliOptions {
  const { values: map, flags, booleanValues } = parseStrictValidationCliArgs(argv, {
    valueFlags: DESKTOP_CLI_VALUE_FLAGS,
    booleanFlags: DESKTOP_CLI_BOOLEAN_FLAGS,
  })

  const profilePath = resolve(map.get('--profile') ?? 'services/game-data-flywheel/config/leyline_desktop_avg_suite.json')
  const arm = (map.get('--arm') ?? 'airi-tiered-full') as AtomicAgentArmId
  if (!['heuristic-smoke', 'bare-think', 'airi-tiered-no-diag', 'airi-tiered-full'].includes(arm))
    throw new Error(`Unsupported --arm: ${arm}`)

  const rawProtocol = (map.get('--thinking-protocol') ?? 'auto') as ThinkingProtocol
  if (!['auto', 'qwen-local', 'gemini-openai', 'openai-reasoning', 'none'].includes(rawProtocol))
    throw new Error(`Unsupported --thinking-protocol: ${rawProtocol}`)

  const rawCuratorProtocol = (map.get('--curator-thinking-protocol') ?? 'auto') as ThinkingProtocol
  if (!['auto', 'qwen-local', 'gemini-openai', 'openai-reasoning', 'none'].includes(rawCuratorProtocol))
    throw new Error(`Unsupported --curator-thinking-protocol: ${rawCuratorProtocol}`)

  const rawReflectorProtocol = (map.get('--reflector-thinking-protocol') ?? 'auto') as ThinkingProtocol
  if (!['auto', 'qwen-local', 'gemini-openai', 'openai-reasoning', 'none'].includes(rawReflectorProtocol))
    throw new Error(`Unsupported --reflector-thinking-protocol: ${rawReflectorProtocol}`)

  const rawReflectionMode = map.get('--reflection-mode') as ReflectionMode | undefined
  if (rawReflectionMode !== undefined && !['off', 'shadow', 'active'].includes(rawReflectionMode))
    throw new Error(`Unsupported --reflection-mode: ${rawReflectionMode}`)

  const rawHeartbeatMode = map.get('--reflection-heartbeat') as HeartbeatMode | undefined
  if (rawHeartbeatMode !== undefined && !['strict-heartbeat', 'certified-progress'].includes(rawHeartbeatMode))
    throw new Error(`Unsupported --reflection-heartbeat: ${rawHeartbeatMode}`)

  const outDir = resolve(map.get('--out-dir') ?? `tmp/desktop-game-validation/${arm}-${Date.now()}`)
  const processId = parsePositiveIntegerCliOption('--pid', map.get('--pid'))
  const maxSteps = parsePositiveIntegerCliOption('--max-steps', map.get('--max-steps'))
  const maxConsecutiveBlankFrames = parseNonNegativeIntegerCliOption(
    '--max-consecutive-blank-frames',
    map.get('--max-consecutive-blank-frames'),
  ) ?? DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES
  const matches = parsePositiveIntegerCliOption('--matches', map.get('--matches')) ?? 1
  const campaignBudget = parsePositiveIntegerCliOption('--campaign-budget', map.get('--campaign-budget'))
  const openVocabTimeoutMs = parsePositiveIntegerCliOption('--open-vocab-timeout-ms', map.get('--open-vocab-timeout-ms'))

  return {
    profilePath,
    windowId: map.get('--window-id'),
    processId,
    arm,
    matches,
    maxSteps,
    maxConsecutiveBlankFrames,
    modelBaseUrl: map.get('--model-base-url'),
    model: map.get('--model') ?? 'qwen4-35b-a3b',
    apiKeyEnv: map.get('--api-key-env') ?? 'OPENAI_API_KEY',
    thinkingProtocol: rawProtocol,
    outDir,
    noDashboard: flags.has('--no-dashboard') || true,
    dumpTrainingTrace: flags.has('--dump-training-trace'),
    tuningArg: map.get('--tuning'),
    packPath: resolve(map.get('--pack') ?? 'services/game-data-flywheel/config/packs/common-ui.json'),
    criticModel: map.get('--critic-model') ?? DEFAULT_GEMINI_CRITIC_MODEL,
    noCritic: flags.has('--no-critic'),
    ocrUrl: map.get('--ocr-url') ?? (flags.has('--auto-ocr') ? DEFAULT_LOCAL_OCR_URL : undefined),
    noOcr: flags.has('--no-ocr'),
    knowledgeMode: map.get('--knowledge'),
    knowledgePackArg: map.get('--knowledge-pack'),
    checkpointMode: map.get('--checkpoint'),
    crossEpisodeMemoryMode: map.get('--cross-episode-memory'),
    memoryStoreDir: map.get('--memory-store-dir'),
    campaignMode: flags.has('--campaign'),
    campaignBudget,
    epistemicMode: map.get('--epistemic-mode'),
    epistemicAllowTunFakeIp: booleanValues.get('--epistemic-allow-tun-fake-ip'),
    mentorBaseUrl: map.get('--mentor-base-url'),
    mentorModel: map.get('--mentor-model'),
    mentorApiKeyEnv: map.get('--mentor-api-key-env'),
    goalModeArg: map.get('--goal-mode'),
    curatorModel: map.get('--curator-model'),
    curatorBaseUrl: map.get('--curator-base-url'),
    curatorApiKeyEnv: map.get('--curator-api-key-env') ?? 'GEMINI_API_KEY',
    curatorThinkingProtocol: rawCuratorProtocol,
    reflectorModel: map.get('--reflector-model'),
    reflectorBaseUrl: map.get('--reflector-base-url'),
    reflectorApiKeyEnv: map.get('--reflector-api-key-env') ?? 'GEMINI_API_KEY',
    reflectorThinkingProtocol: rawReflectorProtocol,
    reflectionMode: rawReflectionMode,
    heartbeatMode: rawHeartbeatMode,
    openVocabDinoUrl: map.get('--open-vocab-dino-url'),
    openVocabSam3Url: map.get('--open-vocab-sam3-url'),
    openVocabApiKeyEnv: map.get('--open-vocab-api-key-env') ?? 'AIRI_VISION_API_KEY',
    openVocabPrompt: map.get('--open-vocab-prompt'),
    openVocabTimeoutMs: openVocabTimeoutMs !== undefined ? Math.max(200, openVocabTimeoutMs) : undefined,
  }
}

function resolveChatCompletionsEndpoint(baseUrl: string): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, '')
  if (/\/chat\/completions$/i.test(trimmed))
    return trimmed
  if (/(?:\/v\d+(?:beta\d*)?(?:\/openai)?|\/openai)$/i.test(trimmed))
    return `${trimmed}/chat/completions`
  return `${trimmed}/v1/chat/completions`
}

function isLoopbackHost(baseUrl: string): boolean {
  try {
    const hostname = new URL(baseUrl).hostname.toLowerCase()
    return hostname === '127.0.0.1' || hostname === 'localhost' || hostname === '::1' || hostname === '[::1]'
  }
  catch {
    return false
  }
}

function resolveThinkingProtocol(
  baseUrl: string,
  configured?: ThinkingProtocol,
): Exclude<ThinkingProtocol, 'auto'> {
  if (configured && configured !== 'auto')
    return configured
  if (isLoopbackHost(baseUrl))
    return 'qwen-local'
  try {
    const hostname = new URL(baseUrl).hostname.toLowerCase()
    if (hostname === 'generativelanguage.googleapis.com')
      return 'gemini-openai'
  }
  catch {
    // ignore malformed URL
  }
  return 'none'
}

function normalizeModelThoughtTags(raw: string): string {
  return raw.replace(/<thought>([\s\S]*?)<\/thought>/gi, (_, inner: string) => `<think>${inner}</think>`)
}

function createOpenAiCompatibleAdapter(params: {
  baseUrl: string
  model: string
  apiKey?: string
  thinkingProtocol?: ThinkingProtocol
}): AgentModelAdapter {
  const endpoint = resolveChatCompletionsEndpoint(params.baseUrl)
  const thinkingProtocol = resolveThinkingProtocol(params.baseUrl, params.thinkingProtocol)
  return {
    invoke: async (invocation, signal) => {
      const started = Date.now()
      const input = invocation.input as { system: string, user: string, imageBase64?: string, imagesBase64?: string[] }
      const meta = (invocation.metadata ?? {}) as { enableThinking?: boolean }
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        'Connection': 'close',
      }
      if (params.apiKey)
        headers.Authorization = `Bearer ${params.apiKey}`

      const images = input.imagesBase64 && input.imagesBase64.length > 0
        ? input.imagesBase64
        : (input.imageBase64 ? [input.imageBase64] : [])
      const userContent = images.length > 0
        ? [
            { type: 'text', text: input.user },
            ...images.map(img => ({ type: 'image_url', image_url: { url: `data:image/png;base64,${img}` } })),
          ]
        : input.user

      const payload: Record<string, unknown> = {
        model: params.model,
        messages: [
          { role: 'system', content: input.system },
          { role: 'user', content: userContent },
        ],
        temperature: 0.2,
      }

      if (thinkingProtocol === 'qwen-local') {
        payload.max_tokens = meta.enableThinking ? 2048 : 512
        payload.chat_template_kwargs = { enable_thinking: Boolean(meta.enableThinking) }
        payload.enable_thinking = Boolean(meta.enableThinking)
      }
      else if (thinkingProtocol === 'gemini-openai') {
        payload.max_tokens = meta.enableThinking ? 4096 : 1024
        payload.extra_body = {
          google: {
            thinking_config: meta.enableThinking
              ? { include_thoughts: true, thinking_budget: 2048 }
              : { include_thoughts: false, thinking_budget: 0 },
          },
        }
      }
      else if (thinkingProtocol === 'openai-reasoning') {
        payload.max_completion_tokens = meta.enableThinking ? 4096 : 1024
        payload.reasoning_effort = meta.enableThinking ? 'medium' : 'low'
      }
      else {
        payload.max_tokens = meta.enableThinking ? 2048 : 768
      }

      const retryBackoffMs = [2000, 4000, 8000, 12000, 18000, 25000, 30000, 35000, 45000, 60000]
      let data: {
        model?: string
        choices?: Array<{
          message?: {
            content?: string | Array<{ type?: string, text?: string, thought?: boolean }>
            reasoning_content?: string
            reasoning?: string
          }
        }>
        usage?: { prompt_tokens?: number, completion_tokens?: number, total_tokens?: number }
      } | undefined
      let lastFetchErr: unknown
      for (let attempt = 0; attempt <= retryBackoffMs.length; attempt++) {
        try {
          const resp = await fetch(endpoint, {
            method: 'POST',
            headers,
            body: JSON.stringify(payload),
            signal: signal ?? AbortSignal.timeout(120000),
          })
          if (!resp.ok) {
            const body = await resp.text().catch(() => '')
            const retryableStatus = resp.status === 408 || resp.status === 429 || (resp.status >= 500 && resp.status <= 599)
            if (retryableStatus && attempt < retryBackoffMs.length && !signal?.aborted) {
              await new Promise<void>(r => setTimeout(r, retryBackoffMs[attempt]!))
              continue
            }
            throw new Error(`Model HTTP ${resp.status} (${endpoint}): ${body.slice(0, 300)}`)
          }
          data = await resp.json() as NonNullable<typeof data>
          break
        }
        catch (err) {
          lastFetchErr = err
          if (attempt >= retryBackoffMs.length || signal?.aborted)
            throw err
          await new Promise<void>(r => setTimeout(r, retryBackoffMs[attempt]!))
        }
      }
      if (!data)
        throw lastFetchErr instanceof Error ? lastFetchErr : new Error('Model fetch failed')
      const msg = data.choices?.[0]?.message
      let rawText = ''
      const thoughtChunks: string[] = []
      if (typeof msg?.reasoning_content === 'string' && msg.reasoning_content.trim())
        thoughtChunks.push(msg.reasoning_content.trim())
      else if (typeof msg?.reasoning === 'string' && msg.reasoning.trim())
        thoughtChunks.push(msg.reasoning.trim())

      if (typeof msg?.content === 'string') {
        rawText = msg.content
      }
      else if (Array.isArray(msg?.content)) {
        for (const part of msg.content) {
          if (!part || typeof part.text !== 'string')
            continue
          if (part.thought || part.type === 'thought' || part.type === 'thinking')
            thoughtChunks.push(part.text.trim())
          else
            rawText += part.text
        }
      }
      rawText = normalizeModelThoughtTags(rawText)
      const combinedOutput = thoughtChunks.length > 0 && !/<think>/i.test(rawText)
        ? `<think>\n${thoughtChunks.join('\n')}\n</think>\n${rawText}`
        : rawText

      return {
        requestId: invocation.requestId,
        adapterId: 'openai-compatible-http',
        model: data.model ?? params.model,
        output: combinedOutput,
        usage: data.usage
          ? {
              inputTokens: data.usage.prompt_tokens,
              outputTokens: data.usage.completion_tokens,
              totalTokens: data.usage.total_tokens,
            }
          : undefined,
        latencyMs: Date.now() - started,
      }
    },
  }
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2))
  const repoRoot = resolve(fileURLToPath(new URL('..', import.meta.url)))
  const rawSuite = JSON.parse(await readFile(opts.profilePath, 'utf8')) as DesktopGameSuiteConfig

  const mentorRequested = Boolean(opts.mentorBaseUrl?.trim())
  const runPolicy: RunPolicy = parseRunPolicyCliFlags({
    knowledge: opts.knowledgeMode,
    checkpoint: opts.checkpointMode,
    crossEpisodeMemory: opts.crossEpisodeMemoryMode,
    campaign: opts.campaignMode,
    campaignBudget: opts.campaignBudget,
    epistemicMode: opts.epistemicMode,
    mentorEnabled: mentorRequested,
    defaults: rawSuite.defaultRunPolicy,
  })
  const resolvedCli = resolveEffectiveCliTuningAndGoalMode({
    tuningArg: opts.tuningArg,
    cliGoalMode: opts.goalModeArg,
    profileGoalMode: rawSuite.goalMode,
    campaignEnabled: Boolean(runPolicy.campaign?.enabled),
  })
  const goalMode = resolvedCli.goalMode
  const runtimeTuning = rawSuite.perceptionTuning
    ? {
        ...resolvedCli.runtimeTuning,
        perception: {
          ...resolvedCli.runtimeTuning.perception,
          ...rawSuite.perceptionTuning,
        },
      }
    : resolvedCli.runtimeTuning
  const tuningHash = computeTuningHash(runtimeTuning)
  const consequenceLexicon = loadConsequenceLexiconSync(opts.packPath)
  const persistentMemoryStore = createPersistentGameMemoryStore({
    storeDir: opts.memoryStoreDir ?? resolve(dirname(opts.outDir), 'persistent-memory'),
  })

  const packCandidatePath = opts.knowledgePackArg ?? rawSuite.knowledgePackPath
  const knowledgePack: GameKnowledgePack | undefined = (runPolicy.knowledge === 'pack' && packCandidatePath)
    ? loadGameKnowledgePackSync(resolve(packCandidatePath))
    : undefined
  if (runPolicy.knowledge === 'pack' && !knowledgePack) {
    throw new Error('RunPolicy knowledge="pack" requires either --knowledge-pack <path> or profile.knowledgePackPath.')
  }

  let effectiveOcrUrl: string | undefined = opts.noOcr ? undefined : opts.ocrUrl
  if (!effectiveOcrUrl && !opts.noOcr) {
    try {
      const probeResp = await fetch(`${DEFAULT_LOCAL_OCR_URL}/health`, { signal: AbortSignal.timeout(1000) })
      if (probeResp.ok)
        effectiveOcrUrl = DEFAULT_LOCAL_OCR_URL
    }
    catch {
      // Optional RapidOCR service not running
    }
  }

  await mkdir(opts.outDir, { recursive: true })

  let modelAdapter: AgentModelAdapter | undefined
  let curatorAdapter: AgentModelAdapter | undefined
  let reflectorAdapter: AgentModelAdapter | undefined
  let modelIdentity: AgentModelIdentity | undefined
  if (opts.arm !== 'heuristic-smoke') {
    if (!opts.modelBaseUrl)
      throw new Error(`--model-base-url is required for LLM arm ${opts.arm}`)
    modelIdentity = await resolveActiveModelIdentity({
      baseUrl: opts.modelBaseUrl,
      modelAlias: opts.model,
    })
    modelAdapter = createOpenAiCompatibleAdapter({
      baseUrl: opts.modelBaseUrl,
      model: opts.model,
      apiKey: process.env[opts.apiKeyEnv]
        || (opts.apiKeyEnv === 'GEMINI_API_KEY' ? loadGeminiApiKeyFromDotEnv() : undefined),
      thinkingProtocol: opts.thinkingProtocol,
    })
    if (opts.curatorModel) {
      const effCuratorBaseUrl = opts.curatorBaseUrl
        ?? (/^gemini-/i.test(opts.curatorModel) ? 'https://generativelanguage.googleapis.com/v1beta/openai' : opts.modelBaseUrl)
      curatorAdapter = createOpenAiCompatibleAdapter({
        baseUrl: effCuratorBaseUrl,
        model: opts.curatorModel,
        apiKey: process.env[opts.curatorApiKeyEnv]
          || (opts.curatorApiKeyEnv === 'GEMINI_API_KEY' || /^gemini-/i.test(opts.curatorModel) ? loadGeminiApiKeyFromDotEnv() : undefined),
        thinkingProtocol: opts.curatorThinkingProtocol,
      })
    }
    if (opts.reflectorModel) {
      const effReflectorBaseUrl = opts.reflectorBaseUrl
        ?? (/^gemini-/i.test(opts.reflectorModel) ? 'https://generativelanguage.googleapis.com/v1beta/openai' : opts.modelBaseUrl)
      reflectorAdapter = createOpenAiCompatibleAdapter({
        baseUrl: effReflectorBaseUrl,
        model: opts.reflectorModel,
        apiKey: process.env[opts.reflectorApiKeyEnv]
          || (opts.reflectorApiKeyEnv === 'GEMINI_API_KEY' || /^gemini-/i.test(opts.reflectorModel) ? loadGeminiApiKeyFromDotEnv() : undefined),
        thinkingProtocol: opts.reflectorThinkingProtocol,
      })
    }
  }

  const criticAdapter: CompletionCriticAdapter | undefined = (!opts.noCritic && opts.arm !== 'heuristic-smoke')
    ? createGeminiCompletionCriticAdapter({ model: opts.criticModel })
    : undefined
  const kernelGitInfo = resolveKernelGitCommitSync()
  const maxSteps = opts.maxSteps ?? rawSuite.maxSteps ?? 50

  const matchResults: Array<{
    matchIndex: number
    result: Awaited<ReturnType<typeof runAtomicGameAgentSession>>
    telemetry: Win32DriverTelemetry
    isolationReceipt?: IsolationGuardVerificationReceipt
    initialScreenshot?: string
    finalScreenshot?: string
  }> = []

  for (let matchIndex = 1; matchIndex <= opts.matches; matchIndex++) {
    const matchDir = resolve(opts.outDir, `match-${String(matchIndex).padStart(2, '0')}`)
    const screensDir = resolve(matchDir, 'screens')
    await mkdir(screensDir, { recursive: true })

    const inputChannel = createWin32BackgroundInputChannel({ keyMap: rawSuite.keyMap })
    const initialShotPath = resolve(screensDir, 'initial.png')

    const { result, telemetry, isolationReceipt } = await runDesktopMatchWithIsolationLifecycle({
      acquireTarget: () => acquireDesktopValidationTarget({
        suite: rawSuite,
        inputChannel,
        explicitWindowId: opts.windowId,
        explicitProcessId: opts.processId,
        repoRoot,
      }),
      createDriver: targetHandle => createWin32WindowAtomicSurfaceDriver({
        windowId: targetHandle.windowId,
        screenshotDir: screensDir,
        ocrUrl: effectiveOcrUrl,
        surfaceMode: rawSuite.surfaceMode ?? 'mixed',
        inputModes: rawSuite.inputModes,
        declaredKeys: rawSuite.declaredKeys,
        keyMap: rawSuite.keyMap,
        defaultSettleMs: rawSuite.defaultSettleMs ?? 240,
        maxSettleWaitMs: rawSuite.maxSettleWaitMs ?? 1200,
        settleSliceMs: rawSuite.settleSliceMs ?? 140,
        settleDiffThreshold: rawSuite.settleDiffThreshold ?? 0.012,
        keyHoldMs: rawSuite.keyHoldMs ?? 70,
        keyGapMs: rawSuite.keyGapMs ?? 95,
        clickHoldMs: rawSuite.clickHoldMs ?? 45,
        enableGridSlots: isPromptModeV32OrNewer(runtimeTuning.promptMode),
        openVocabDinoUrl: opts.openVocabDinoUrl,
        openVocabSam3Url: opts.openVocabSam3Url,
        openVocabApiKey: process.env[opts.openVocabApiKeyEnv]?.trim() || undefined,
        openVocabPrompt: opts.openVocabPrompt,
        openVocabTimeoutMs: opts.openVocabTimeoutMs,
        perceptionTuning: {
          ...runtimeTuning.perception,
          ...rawSuite.perceptionTuning,
        },
        inputChannel,
        ownInputChannel: false,
      }),
      runMatch: async ({ target: targetHandle, driver }) => {
        const initialObs = await driver.observe({ includeScreenshot: true })
        if (initialObs.screenshotPath && existsSync(initialObs.screenshotPath))
          await copyFile(initialObs.screenshotPath, initialShotPath)

        const stepLogPath = resolve(matchDir, 'steps.jsonl')
        await writeFile(stepLogPath, '', 'utf8')
        const rawTurnLogPath = resolve(matchDir, 'sft_raw_turns.jsonl')
        if (opts.dumpTrainingTrace)
          await writeFile(rawTurnLogPath, '', 'utf8')
        const matchRecoveryLogPath = resolve(matchDir, 'meta-recovery-events.jsonl')
        const rootRecoveryLogPath = resolve(opts.outDir, 'meta-recovery-events.jsonl')

        const persistentDomainKey = resolvePersistentDomainKey(rawSuite.domainId, rawSuite.gameId, rawSuite.suiteId, rawSuite.profileId)
        const loadedPersistentMemory = await persistentMemoryStore.loadForPolicy(persistentDomainKey, runPolicy)
        const epistemicWiring = createCampaignEpistemicSessionWiring({
          runPolicy,
          mentorBaseUrl: opts.mentorBaseUrl,
          mentorModel: opts.mentorModel,
          mentorApiKeyEnv: opts.mentorApiKeyEnv,
          ...(opts.epistemicAllowTunFakeIp !== undefined ? { allowTunFakeIp: opts.epistemicAllowTunFakeIp } : {}),
        })
        if (epistemicWiring.mentorConfigError) {
          console.warn(`[epistemic] mentor disabled cleanly: ${epistemicWiring.mentorConfigError}`)
        }
        const { mentorConfigError: _ignoredMentorErr, ...sessionEpistemicWiring } = epistemicWiring
        const sessionResult = await runAtomicGameAgentSession({
          profile: {
            ...rawSuite,
            entryUrl: `win32://window/${targetHandle.windowId}`,
            goalMode,
          },
          driver,
          modelAdapter,
          curatorAdapter,
          reflectorAdapter,
          criticAdapter,
          kernelCommit: kernelGitInfo.label,
          modelIdentity,
          criticConfig: criticAdapter?.metadata,
          arm: opts.arm,
          maxSteps,
          maxConsecutiveBlankFrames: opts.maxConsecutiveBlankFrames,
          sessionId: `${rawSuite.gameId}-${opts.arm}-m${matchIndex}`,
          tuning: runtimeTuning,
          runPolicy,
          campaignMode: Boolean(runPolicy.campaign?.enabled),
          autoInitialRecoveryCheckpoint: Boolean(runPolicy.campaign?.enabled && runPolicy.checkpoint === 'recovery'),
          ...(runPolicy.campaign?.maxActions !== undefined ? { maxCampaignActions: runPolicy.campaign.maxActions } : {}),
          ...sessionEpistemicWiring,
          goalMode,
          reflectionMode: opts.reflectionMode,
          heartbeatMode: opts.heartbeatMode,
          knowledgePack,
          persistentDomainId: persistentDomainKey,
          persistentMemory: loadedPersistentMemory,
          persistentMemoryVerifier: persistentMemoryStore.verifier,
          consequenceLexicon,
          enableModelGoalCompletion: opts.arm !== 'heuristic-smoke',
          dumpTrainingTrace: opts.dumpTrainingTrace,
          onStepCompleted: async (stepTrace: AtomicAgentStepTrace) => {
            await appendFile(stepLogPath, `${JSON.stringify(stepTrace)}\n`, 'utf8')
          },
          onRawTurn: opts.dumpTrainingTrace
            ? async (rawTurn: AtomicRawTurnRecord) => {
              await appendFile(rawTurnLogPath, `${JSON.stringify(rawTurn)}\n`, 'utf8')
            }
            : undefined,
          onRecoveryEvent: async (ev: MetaRecoveryTrainingEvent) => {
            const line = `${JSON.stringify(ev)}\n`
            await appendFile(matchRecoveryLogPath, line, 'utf8')
            await appendFile(rootRecoveryLogPath, line, 'utf8')
          },
        })

        if (sessionResult.recoveryCapabilityDegradedReason) {
          console.warn(`[campaign] recovery capability degraded: ${sessionResult.recoveryCapabilityDegradedReason}`)
        }
        if (sessionResult.outcome === 'capture_blank_unsupported') {
          console.warn(
            `[capture-guard] match ${matchIndex} terminated early after ${sessionResult.steps} step(s): outcome=${sessionResult.outcome} abortReason=${sessionResult.abortReason ?? 'sustained_blank_capture_circuit_breaker'}`,
          )
        }
        await persistentMemoryStore.persistSessionForPolicy({
          gameId: persistentDomainKey,
          runPolicy,
          result: sessionResult,
        })
        return sessionResult
      },
      disposeInputChannel: () => inputChannel.dispose(),
    })

    await writeFile(resolve(matchDir, 'match-summary.json'), JSON.stringify({
      ...result,
      win32Telemetry: telemetry,
      isolationReceipt,
    }, null, 2), 'utf8')

    matchResults.push({
      matchIndex,
      result,
      telemetry,
      isolationReceipt,
      initialScreenshot: existsSync(initialShotPath) ? initialShotPath : undefined,
      finalScreenshot: result.trace.at(-1)?.screenshotPath,
    })
  }

  const totalSteps = matchResults.reduce((s, r) => s + r.result.steps, 0)
  const totalLlmCalls = matchResults.reduce((s, r) => s + r.result.llmCalls, 0)
  const totalDynamicToolCalls = matchResults.reduce((s, r) => s + r.result.dynamicToolCalls, 0)
  const totalShortCircuits = matchResults.reduce((s, r) => s + r.result.shortCircuitCount, 0)
  const totalTier1 = matchResults.reduce((s, r) => s + r.result.tier1Count, 0)
  const totalTier2 = matchResults.reduce((s, r) => s + r.result.tier2Count, 0)
  const totalThinkingCalls = matchResults.reduce((s, r) => s + r.result.thinkingCalls, 0)
  const totalParseFailures = matchResults.reduce((s, r) => s + r.result.parseFailures, 0)
  const totalIllegalLoops = matchResults.reduce((s, r) => s + r.result.illegalActionLoops, 0)
  const totalDesyncs = matchResults.reduce((s, r) => s + r.result.stateDesyncs, 0)
  const totalAuditRej = matchResults.reduce((s, r) => s + r.result.auditRejections, 0)
  const totalMacros = matchResults.reduce((s, r) => s + r.result.macroCount, 0)
  const totalCuratorCalls = matchResults.reduce((s, r) => s + (r.result.curatorCalls ?? 0), 0)
  const totalReflectorCalls = matchResults.reduce((s, r) => s + (r.result.reflectorCalls ?? 0), 0)
  const totalRecoveryEvents = matchResults.reduce((s, r) => s + (r.result.metaRecoveryEvents?.length ?? 0), 0)
  const avgReceiptClosure = matchResults.length > 0
    ? Number((matchResults.reduce((s, r) => s + r.result.receiptClosureRate, 0) / matchResults.length).toFixed(4))
    : 1
  const completedCount = matchResults.filter(r => r.result.outcome === 'win' || r.result.outcome === 'completed').length
  const completedProvisionalCount = matchResults.filter(r => r.result.outcome === 'completed_provisional').length
  const captureBlankUnsupportedCount = matchResults.filter(r => r.result.outcome === 'capture_blank_unsupported').length
  const totalLatencyMs = matchResults.reduce((s, r) => s + r.result.totalLatencyMs, 0)

  const foregroundStealCount = matchResults.reduce((s, r) => s + r.telemetry.foregroundStealCount, 0)
  const cursorDriftCount = matchResults.reduce((s, r) => s + r.telemetry.cursorDriftCount, 0)
  const clientCropAppliedCount = matchResults.reduce((s, r) => s + r.telemetry.clientCropAppliedCount, 0)
  const settleLoopsTriggered = matchResults.reduce((s, r) => s + r.telemetry.settleLoopsTriggered, 0)
  const totalSettleWaitMs = matchResults.reduce((s, r) => s + r.telemetry.totalSettleWaitMs, 0)

  const criticRecords = matchResults
    .flatMap(m => m.result.trace)
    .map(step => step.completionVerification)
    .filter((rec): rec is NonNullable<typeof rec> => rec?.verifier.kind === 'critic')
  const criticByTrigger: Record<string, number> = {}
  const criticByVerdict: Record<string, number> = {}
  for (const rec of criticRecords) {
    criticByTrigger[rec.trigger] = (criticByTrigger[rec.trigger] ?? 0) + 1
    criticByVerdict[rec.verdict] = (criticByVerdict[rec.verdict] ?? 0) + 1
  }
  const criticUnverifiedCount = criticByVerdict.unverified ?? 0
  const totalCriticCalls = matchResults.reduce((s, r) => s + (r.result.criticCalls ?? 0), 0)

  const isolationReceipts = matchResults
    .map(m => m.isolationReceipt)
    .filter((r): r is IsolationGuardVerificationReceipt => Boolean(r))
  const isAttachModeOverride = Boolean(opts.windowId || opts.processId || !rawSuite.launch)
  const isolationVerification = verifyDesktopIsolationReceipts({
    isolation: isAttachModeOverride ? undefined : rawSuite.launch?.isolation,
    receipts: matchResults.map(m => m.isolationReceipt),
    expectedReceiptCount: isAttachModeOverride ? 0 : opts.matches,
  })
  const allSourcesReadOnlyVerified = isolationVerification.allSourcesReadOnlyVerified
  const allIniRestoredExact = isolationVerification.allIniRestoredExact
  const allDirRestoredExact = isolationVerification.allDirRestoredExact

  const summary = {
    schemaVersion: 1,
    runId: `${rawSuite.gameId}-${opts.arm}`,
    suiteId: rawSuite.suiteId ?? rawSuite.profileId,
    profileId: rawSuite.profileId,
    gameId: rawSuite.gameId,
    displayName: rawSuite.displayName,
    driver: 'desktop-win32',
    surfaceMode: rawSuite.surfaceMode ?? 'mixed',
    goalMode,
    armId: opts.arm,
    promptMode: runtimeTuning.promptMode,
    promptFormatVersion: runtimeTuning.promptMode,
    runPolicy,
    knowledgePackId: runPolicy.knowledge === 'pack' ? (knowledgePack?.packId ?? null) : null,
    usedKnowledgeRuleIds: [...new Set(matchResults.flatMap(m => m.result.usedKnowledgeRuleIds ?? []))],
    assistedByRestore: matchResults.some(m => Boolean(m.result.assistedByRestore)),
    tuningHash,
    kernelCommit: kernelGitInfo.label,
    kernelGitInfo,
    ocrUrl: effectiveOcrUrl ?? null,
    ...(modelIdentity ? { modelIdentity } : {}),
    curatorModel: opts.curatorModel ?? null,
    reflectorModel: opts.reflectorModel ?? null,
    reflectorCalls: totalReflectorCalls,
    metaRecoveryEventCount: totalRecoveryEvents,
    criticModel: opts.noCritic ? null : (criticAdapter?.metadata?.model ?? opts.criticModel),
    criticConfig: criticAdapter?.metadata ?? null,
    criticCalls: totalCriticCalls,
    criticStats: {
      totalCalls: criticRecords.length,
      byTrigger: criticByTrigger,
      byVerdict: criticByVerdict,
      unverifiedCount: criticUnverifiedCount,
      unverifiedRate: criticRecords.length > 0 ? Number((criticUnverifiedCount / criticRecords.length).toFixed(4)) : 0,
    },
    packPath: opts.packPath,
    matches: opts.matches,
    maxConsecutiveBlankFrames: opts.maxConsecutiveBlankFrames,
    completedCount,
    completedProvisionalCount,
    captureBlankUnsupportedCount,
    steps: totalSteps,
    llmCalls: totalLlmCalls,
    curatorCalls: totalCuratorCalls,
    dynamicToolCalls: totalDynamicToolCalls,
    shortCircuitCount: totalShortCircuits,
    tier1Count: totalTier1,
    tier2Count: totalTier2,
    thinkingCalls: totalThinkingCalls,
    parseFailures: totalParseFailures,
    illegalActionLoops: totalIllegalLoops,
    stateDesyncs: totalDesyncs,
    auditRejections: totalAuditRej,
    macroCount: totalMacros,
    receiptClosureRate: avgReceiptClosure,
    meanStepLatencyMs: totalSteps > 0 ? Number((totalLatencyMs / totalSteps).toFixed(1)) : 0,
    totalLatencyMs,
    foregroundStealCount,
    cursorDriftCount,
    clientCropAppliedCount,
    settleLoopsTriggered,
    totalSettleWaitMs,
    sourceReadOnlyVerified: allSourcesReadOnlyVerified,
    iniRestoredExact: allIniRestoredExact,
    dirRestoredExact: allDirRestoredExact,
    isolationVerification,
    isolationReceipts,
    diagnosticTriggers: matchResults.flatMap(r => r.result.diagnosticTriggers),
    outDir: opts.outDir,
    matchSummaries: matchResults.map(m => ({
      matchIndex: m.matchIndex,
      outcome: m.result.outcome,
      ...(m.result.abortReason ? { abortReason: m.result.abortReason } : {}),
      steps: m.result.steps,
      llmCalls: m.result.llmCalls,
      curatorCalls: m.result.curatorCalls ?? 0,
      dynamicToolCalls: m.result.dynamicToolCalls,
      shortCircuitCount: m.result.shortCircuitCount,
      tier1Count: m.result.tier1Count,
      tier2Count: m.result.tier2Count,
      parseFailures: m.result.parseFailures,
      illegalActionLoops: m.result.illegalActionLoops,
      stateDesyncs: m.result.stateDesyncs,
      receiptClosureRate: m.result.receiptClosureRate,
      foregroundStealCount: m.telemetry.foregroundStealCount,
      clientCropAppliedCount: m.telemetry.clientCropAppliedCount,
      narrativeArchiveLines: m.result.timelineMemorySnapshot?.narrativeArchive.length ?? 0,
      episodicBeatsCount: m.result.timelineMemorySnapshot?.episodicBeats.length ?? 0,
      entitiesCount: Object.keys(
        m.result.entityTableSnapshot?.entities
        ?? m.result.timelineMemorySnapshot?.entityTable?.entities
        ?? {},
      ).length,
      leadsCount: Object.keys(
        m.result.leadLedgerSnapshot?.leads
        ?? m.result.timelineMemorySnapshot?.leadLedger?.leads
        ?? {},
      ).length,
      knownPlacesCount: m.result.placeMemorySnapshot?.anchors?.length ?? 0,
      stateGraphScenesCount: Object.keys(m.result.stateGraphSnapshot?.nodes ?? {}).length,
      initialScreenshot: m.initialScreenshot,
      finalScreenshot: m.finalScreenshot,
      memoryDigest: m.result.memoryDigest,
    })),
  }

  await writeFile(resolve(opts.outDir, 'summary.json'), JSON.stringify(summary, null, 2), 'utf8')
  process.stdout.write(`DESKTOP_GAME_VALIDATION_RESULT ${JSON.stringify(summary)}\n`)

  if (foregroundStealCount > 0) {
    throw new Error(`Guardrail D2 violation: foregroundStealCount=${foregroundStealCount} (must be 0).`)
  }
  if (!allSourcesReadOnlyVerified) {
    const violations = [
      ...isolationVerification.failureReasons,
      ...isolationVerification.sourceViolations,
    ].join('; ')
    throw new Error(`Guardrail D5 violation: protected source verification failed (${violations || 'unknown'}).`)
  }
  if (!allIniRestoredExact) {
    const reasons = isolationVerification.failureReasons.join('; ')
    throw new Error(`Guardrail D5 violation: external INI SHA-256 post-run verification failed (${reasons || 'hash_mismatch'}).`)
  }
  if (!allDirRestoredExact) {
    const dirViolations = [
      ...isolationVerification.failureReasons,
      ...isolationVerification.dirViolations,
    ].join('; ')
    throw new Error(`Guardrail D5 violation: protected external save directory SHA-256 post-run verification failed (${dirViolations || 'unknown'}).`)
  }
}

const isDirectRun = Boolean(process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url)))
if (isDirectRun) {
  main().catch((err) => {
    console.error(err)
    process.exit(1)
  })
}
