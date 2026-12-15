import type {
  AgentModelAdapter,
  AgentModelIdentity,
  AtomicAgentArmId,
  AtomicAgentStepTrace,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  CompletionCriticAdapter,
  GameKnowledgePack,
  GameValidationProfile,
  HeartbeatMode,
  MetaRecoveryTrainingEvent,
  ReflectionMode,
  RunPolicy,
} from '@proj-airi/game-agent-core'
import type {
  PixelGameSuiteConfig,
  PixelScenarioSpec,
} from '@proj-airi/game-agent-node'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  computeTuningHash,
  resolvePersistentDomainKey,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import {
  buildPixelObservationFromNativePng,
  createCampaignEpistemicSessionWiring,
  createGeminiCompletionCriticAdapter,
  createHeadlessPixelGamepadDriver,
  createPersistentGameMemoryStore,
  DEFAULT_GEMINI_CRITIC_MODEL,
  DEFAULT_LOCAL_OCR_URL,
  loadConsequenceLexiconSync,
  loadGameKnowledgePackSync,
  loadGeminiApiKeyFromDotEnv,
  parsePositiveIntegerCliOption,
  parseRunPolicyCliFlags,
  parseStrictValidationCliArgs,
  prepareIsolatedPixelSessionWorkDir,
  resolveActiveModelIdentity,
  resolveEffectiveCliTuningAndGoalMode,
  resolveKernelGitCommitSync,
  VbamHeadlessProtocolClient,
  winToWslPath,
} from '@proj-airi/game-agent-node'

export {
  buildPixelObservationFromNativePng,
  createHeadlessPixelGamepadDriver,
  VbamHeadlessProtocolClient,
  winToWslPath,
}
export type {
  PixelGameSuiteConfig,
  PixelScenarioSpec,
}

type ThinkingProtocol = 'auto' | 'qwen-local' | 'gemini-openai' | 'openai-reasoning' | 'none'

interface CliOptions {
  profilePath: string
  scenario: string
  arm: AtomicAgentArmId
  maxStepsOverride?: number
  modelBaseUrl?: string
  model: string
  apiKeyEnv: string
  thinkingProtocol: ThinkingProtocol
  ocrUrl?: string
  outDir: string
  dashboardDir?: string
  noDashboard: boolean
  dumpTrainingTrace: boolean
  tuningArg?: string
  packPath: string
  criticModel: string
  noCritic: boolean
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
    // ignore malformed URL and fall back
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
  const localHost = isLoopbackHost(params.baseUrl)
  return {
    invoke: async (invocation, signal) => {
      const started = Date.now()
      const input = invocation.input as { system: string, user: string, imageBase64?: string, imagesBase64?: string[] }
      const meta = (invocation.metadata ?? {}) as { enableThinking?: boolean }
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      }
      if (localHost)
        headers.Connection = 'close'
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
        payload.max_tokens = meta.enableThinking ? 4096 : 1024
        payload.chat_template_kwargs = { enable_thinking: Boolean(meta.enableThinking) }
      }
      else if (thinkingProtocol === 'gemini-openai') {
        if (meta.enableThinking) {
          payload.max_tokens = 8192
          payload.extra_body = { google: { thinking_config: { include_thoughts: true } } }
        }
        else {
          payload.max_tokens = 2048
          payload.reasoning_effort = 'low'
        }
      }
      else if (thinkingProtocol === 'openai-reasoning') {
        payload.max_tokens = meta.enableThinking ? 4096 : 1024
        payload.reasoning_effort = meta.enableThinking ? 'medium' : 'low'
      }
      else {
        payload.max_tokens = meta.enableThinking ? 4096 : 1024
      }
      const payloadBody = JSON.stringify(payload)

      const retryDelaysMs = [1000, 2000]
      const rateLimitDelaysMs = [2000, 5000, 10000]
      let transientAttempt = 0
      let rateLimitAttempt = 0
      let res: Response | undefined
      while (true) {
        try {
          res = await fetch(endpoint, {
            method: 'POST',
            headers,
            signal,
            body: payloadBody,
          })
          if (res.status === 429 && rateLimitAttempt < rateLimitDelaysMs.length && !signal?.aborted) {
            const retryAfterRaw = res.headers.get('retry-after')
            const retryAfterSecs = retryAfterRaw !== null ? Number(retryAfterRaw) : Number.NaN
            const delayMs = Number.isFinite(retryAfterSecs)
              ? Math.max(1000, Math.min(30000, Math.round(retryAfterSecs * 1000)))
              : rateLimitDelaysMs[rateLimitAttempt]!
            rateLimitAttempt += 1
            await new Promise(resolveDelay => setTimeout(resolveDelay, delayMs))
            continue
          }
          if ((res.status === 502 || res.status === 503 || res.status === 504) && transientAttempt < retryDelaysMs.length && !signal?.aborted) {
            const delayMs = retryDelaysMs[transientAttempt]!
            transientAttempt += 1
            await new Promise(resolveDelay => setTimeout(resolveDelay, delayMs))
            continue
          }
          break
        }
        catch (err) {
          const causeCode = (err as { cause?: { code?: string }, code?: string })?.cause?.code ?? (err as { code?: string })?.code ?? ''
          const msg = err instanceof Error ? err.message : String(err)
          const isTransientTransport = err instanceof TypeError
            || /UND_ERR_SOCKET|ECONNRESET|other side closed|socket/i.test(`${causeCode} ${msg}`)
          if (!isTransientTransport || transientAttempt >= retryDelaysMs.length || signal?.aborted)
            throw err
          const delayMs = retryDelaysMs[transientAttempt]!
          transientAttempt += 1
          await new Promise(resolveDelay => setTimeout(resolveDelay, delayMs))
        }
      }
      if (!res)
        throw new Error('Model HTTP request did not produce a response.')
      if (!res.ok)
        throw new Error(`Model HTTP ${res.status}: ${await res.text()}`)

      const data = await res.json() as {
        choices?: Array<{ message?: { content?: string, reasoning_content?: string } }>
        usage?: { prompt_tokens?: number, completion_tokens?: number }
      }
      const msg = data.choices?.[0]?.message
      const normalizedContent = normalizeModelThoughtTags(msg?.content ?? '')
      const sanitizedReasoning = msg?.reasoning_content
        ? msg.reasoning_content.replaceAll('</think>', '<\\/think>')
        : ''
      return {
        requestId: invocation.requestId,
        adapterId: 'openai-compatible-http',
        model: params.model,
        output: sanitizedReasoning
          ? `<think>${sanitizedReasoning}</think>\n${normalizedContent}`
          : normalizedContent,
        latencyMs: Date.now() - started,
        usage: {
          inputTokens: data.usage?.prompt_tokens,
          outputTokens: data.usage?.completion_tokens,
        },
      }
    },
  }
}

const PIXEL_CLI_VALUE_FLAGS = new Set([
  '--profile',
  '--scenario',
  '--arm',
  '--max-steps',
  '--model-base-url',
  '--model',
  '--api-key-env',
  '--thinking-protocol',
  '--ocr-url',
  '--out-dir',
  '--dashboard-dir',
  '--tuning',
  '--pack',
  '--critic-model',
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
])

const PIXEL_CLI_BOOLEAN_FLAGS = new Set([
  '--auto-ocr',
  '--no-dashboard',
  '--dump-training-trace',
  '--no-critic',
  '--campaign',
  '--epistemic-allow-tun-fake-ip',
])

function parseCliArgs(argv: string[]): CliOptions {
  const { values: map, flags, booleanValues } = parseStrictValidationCliArgs(argv, {
    valueFlags: PIXEL_CLI_VALUE_FLAGS,
    booleanFlags: PIXEL_CLI_BOOLEAN_FLAGS,
  })

  const profilePathRaw = map.get('--profile')
  if (!profilePathRaw)
    throw new Error('Missing required --profile <path-to-pixel-suite.json>')

  const arm = (map.get('--arm') ?? 'heuristic-smoke') as AtomicAgentArmId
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

  const maxStepsOverride = parsePositiveIntegerCliOption('--max-steps', map.get('--max-steps'))
  const campaignBudget = parsePositiveIntegerCliOption('--campaign-budget', map.get('--campaign-budget'))

  return {
    profilePath: resolve(profilePathRaw),
    scenario: map.get('--scenario') ?? 'all',
    arm,
    maxStepsOverride,
    modelBaseUrl: map.get('--model-base-url'),
    model: map.get('--model') ?? 'qwen4-35b-a3b',
    apiKeyEnv: map.get('--api-key-env') ?? 'OPENAI_API_KEY',
    thinkingProtocol: rawProtocol,
    ocrUrl: map.get('--ocr-url')
      ?? (flags.has('--auto-ocr') ? (process.env.AIRI_OCR_URL?.trim() || DEFAULT_LOCAL_OCR_URL) : undefined),
    outDir: resolve(map.get('--out-dir') ?? `tmp/pixel-game-validation/${arm}-${Date.now()}`),
    dashboardDir: map.get('--dashboard-dir') ? resolve(map.get('--dashboard-dir')!) : undefined,
    noDashboard: flags.has('--no-dashboard'),
    dumpTrainingTrace: flags.has('--dump-training-trace'),
    tuningArg: map.get('--tuning'),
    packPath: resolve(map.get('--pack') ?? 'services/game-data-flywheel/config/packs/common-ui.json'),
    criticModel: map.get('--critic-model') ?? DEFAULT_GEMINI_CRITIC_MODEL,
    noCritic: flags.has('--no-critic'),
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
  }
}

async function writeDashboardBundle(params: {
  dashboardDir: string
  suite: PixelGameSuiteConfig
  arm: AtomicAgentArmId
  results: Array<{ scenario: PixelScenarioSpec, result: Awaited<ReturnType<typeof runAtomicGameAgentSession>> }>
}) {
  await mkdir(params.dashboardDir, { recursive: true })
  const screensOutDir = resolve(params.dashboardDir, 'screens')
  await mkdir(screensOutDir, { recursive: true })

  const lines: string[] = []
  let seq = 0
  for (const entry of params.results) {
    for (const step of entry.result.trace) {
      seq += 1
      let relImage: string | undefined
      if (step.screenshotPath && existsSync(step.screenshotPath)) {
        const dstName = `${entry.scenario.scenarioId}_s${String(step.stepIndex).padStart(3, '0')}.png`
        await writeFile(resolve(screensOutDir, dstName), await readFile(step.screenshotPath))
        relImage = `screens/${dstName}`
      }
      lines.push(JSON.stringify({
        id: `${entry.scenario.scenarioId}:step-${step.stepIndex}`,
        sequence: seq,
        title: `[${params.arm}] ${entry.scenario.scenarioId} · step ${step.stepIndex} (${step.executedTier})`,
        taskKind: 'gameplay',
        lane: `${params.suite.suiteId}:${entry.scenario.scenarioId}:${params.arm}`,
        timestampMs: seq * 200,
        observation: {
          summary: `tier=${step.executedTier}, hash ${step.surfaceHashBefore} -> ${step.surfaceHashAfter}, uiChanged=${step.uiChanged}`,
          progression: entry.scenario.goal,
          facts: [
            `action=[${step.actionOp}] ${step.actionSummary}`,
            `inspectMutated=${step.inspectMutated}, receiptClosed=${step.toolReceiptClosed}`,
          ],
          uncertainties: step.unexpectedEffects,
          forbiddenClaims: [],
        },
        output: {
          kind: 'action',
          label: step.enableThinking ? 'Tier2 Deep Thinking' : 'Tier1 Direct',
          text: step.thought || step.rationale,
          action: { name: step.actionOp, arguments: { summary: step.actionSummary }, expectedResult: 'Advance framebuffer state' },
        },
        outcome: {
          status: step.dispatched && step.unexpectedEffects.length === 0 ? 'complete' : 'partial',
          expected: entry.scenario.goal,
          observed: `dispatched=${step.dispatched}, latencyMs=${step.latencyMs}`,
        },
        evidence: relImage
          ? [{
              id: 'after',
              kind: 'anchor-frame',
              label: 'Executed Framebuffer',
              summary: step.actionSummary,
              timestampMs: seq * 200,
              image: { relativePath: relImage, mimeType: 'image/png' },
              metadata: {},
            }]
          : [],
        anchorEvidenceId: relImage ? 'after' : undefined,
        tags: [params.arm, entry.scenario.scenarioId, step.executedTier, step.actionOp],
      }))
    }
  }

  await writeFile(resolve(params.dashboardDir, 'visual-evaluation-cases.jsonl'), `${lines.join('\n')}\n`, 'utf8')
  await writeFile(resolve(params.dashboardDir, 'manifest.json'), JSON.stringify({
    schemaVersion: 1,
    title: `${params.suite.displayName} · ${params.arm}`,
    taskKind: 'gameplay',
    state: 'complete',
    sourceLabel: `pixel-game:${params.suite.suiteId}:${params.arm}`,
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    casesFile: 'visual-evaluation-cases.jsonl',
  }, null, 2), 'utf8')
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2))
  const suite = JSON.parse(await readFile(opts.profilePath, 'utf8')) as PixelGameSuiteConfig
  const mentorRequested = Boolean(opts.mentorBaseUrl?.trim())
  const runPolicy: RunPolicy = parseRunPolicyCliFlags({
    knowledge: opts.knowledgeMode,
    checkpoint: opts.checkpointMode,
    crossEpisodeMemory: opts.crossEpisodeMemoryMode,
    campaign: opts.campaignMode,
    campaignBudget: opts.campaignBudget,
    epistemicMode: opts.epistemicMode,
    mentorEnabled: mentorRequested,
    defaults: suite.defaultRunPolicy,
  })
  const { runtimeTuning, goalMode: suiteGoalMode } = resolveEffectiveCliTuningAndGoalMode({
    tuningArg: opts.tuningArg,
    cliGoalMode: opts.goalModeArg,
    profileGoalMode: suite.goalMode,
    campaignEnabled: Boolean(runPolicy.campaign?.enabled),
  })
  const consequenceLexicon = loadConsequenceLexiconSync(opts.packPath)
  const tuningHash = computeTuningHash(runtimeTuning)
  const resolvedKnowledgePackPath = opts.knowledgePackArg
    ? resolve(opts.knowledgePackArg)
    : (suite.knowledgePackPath ? resolve(suite.knowledgePackPath) : undefined)
  const knowledgePack: GameKnowledgePack | undefined
    = (runPolicy.knowledge === 'pack' && resolvedKnowledgePackPath && existsSync(resolvedKnowledgePackPath))
      ? loadGameKnowledgePackSync(resolvedKnowledgePackPath)
      : undefined
  const wslDistro = suite.wslDistro ?? 'Ubuntu-24.04'

  const scenarios = opts.scenario === 'all'
    ? suite.scenarios
    : suite.scenarios.filter(s => s.scenarioId === opts.scenario)
  if (scenarios.length === 0)
    throw new Error(`No scenario matching "${opts.scenario}" in ${opts.profilePath}`)

  const persistentMemoryStore = createPersistentGameMemoryStore(
    opts.memoryStoreDir ? { storeDir: opts.memoryStoreDir } : undefined,
  )
  await mkdir(opts.outDir, { recursive: true })

  if (opts.ocrUrl) {
    const healthUrl = `${opts.ocrUrl.replace(/\/$/, '')}/health`
    const healthRes = await fetch(healthUrl, { signal: AbortSignal.timeout(8000) }).catch((err) => {
      throw new Error(`OCR service health check failed (${healthUrl}): ${err instanceof Error ? err.message : String(err)}`)
    })
    if (!healthRes.ok)
      throw new Error(`OCR service ${healthUrl} returned HTTP ${healthRes.status}`)
  }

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
      apiKey: process.env[opts.apiKeyEnv] || (opts.apiKeyEnv === 'GEMINI_API_KEY' ? loadGeminiApiKeyFromDotEnv() : undefined),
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

  const results: Array<{ scenario: PixelScenarioSpec, result: Awaited<ReturnType<typeof runAtomicGameAgentSession>> }> = []
  for (const scenario of scenarios) {
    const isolatedWork = await prepareIsolatedPixelSessionWorkDir({
      outDir: opts.outDir,
      scenarioId: scenario.scenarioId,
      statePath: scenario.statePath,
      romPath: suite.romPath,
    })
    const scenarioDir = isolatedWork.scenarioOutDir
    const screensDir = resolve(scenarioDir, 'screens')
    const client = new VbamHeadlessProtocolClient({
      wslDistro,
      vbamBinary: suite.vbamBinary,
      romPath: suite.romPath,
      statePath: scenario.statePath,
      workDir: isolatedWork.vbamSessionWorkDir,
    })

    let driver: AtomicSurfaceDriver | undefined
    try {
      await client.start()
      driver = await createHeadlessPixelGamepadDriver({
        client,
        screenshotDir: screensDir,
        upscaleFactor: suite.upscaleFactor ?? 2,
        ocrUrl: opts.ocrUrl,
        perceptionTuning: runtimeTuning.perception,
      })

      const initialObs = await driver.observe({ includeScreenshot: true })
      if (initialObs.screenshotPath && existsSync(initialObs.screenshotPath))
        await writeFile(resolve(screensDir, 'initial.png'), await readFile(initialObs.screenshotPath))

      const stepLogPath = resolve(scenarioDir, 'steps.jsonl')
      await writeFile(stepLogPath, '', 'utf8')
      const rawTurnLogPath = resolve(scenarioDir, 'sft_raw_turns.jsonl')
      if (opts.dumpTrainingTrace)
        await writeFile(rawTurnLogPath, '', 'utf8')
      const scenarioRecoveryLogPath = resolve(scenarioDir, 'meta-recovery-events.jsonl')
      const rootRecoveryLogPath = resolve(opts.outDir, 'meta-recovery-events.jsonl')

      const effectiveScenarioGoalMode = opts.goalModeArg
        ? suiteGoalMode
        : (scenario.goalMode ?? suiteGoalMode)
      const persistentGameKey = resolvePersistentDomainKey(suite.domainId, suite.suiteId)
      const profile: GameValidationProfile = {
        profileId: `${suite.suiteId}:${scenario.scenarioId}`,
        domainId: persistentGameKey,
        gameId: `${suite.suiteId}_${scenario.scenarioId}`,
        scenarioId: scenario.scenarioId,
        displayName: scenario.title,
        entryUrl: `headless://${suite.driver}/${scenario.scenarioId}`,
        goal: scenario.goal,
        ...(scenario.intent ? { intent: scenario.intent } : {}),
        goalMode: effectiveScenarioGoalMode,
        safetyPolicy: {
          forbiddenTextPatterns: [
            ...(suite.safetyPolicy?.forbiddenTextPatterns ?? []),
            ...(scenario.forbiddenTextPatterns ?? []),
          ],
        },
        ...(scenario.successCriteria ? { successCriteria: scenario.successCriteria } : {}),
      }

      const loadedPersistentMemory = await persistentMemoryStore.loadForPolicy(persistentGameKey, runPolicy)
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
      const result = await runAtomicGameAgentSession({
        profile,
        driver,
        modelAdapter,
        curatorAdapter,
        reflectorAdapter,
        criticAdapter,
        kernelCommit: kernelGitInfo.label,
        modelIdentity,
        criticConfig: criticAdapter?.metadata,
        arm: opts.arm,
        maxSteps: opts.maxStepsOverride ?? scenario.maxSteps ?? 20,
        sessionId: `${scenario.scenarioId}-${opts.arm}`,
        tuning: runtimeTuning,
        runPolicy,
        campaignMode: Boolean(runPolicy.campaign?.enabled),
        autoInitialRecoveryCheckpoint: Boolean(runPolicy.campaign?.enabled && runPolicy.checkpoint === 'recovery'),
        ...(runPolicy.campaign?.maxActions !== undefined ? { maxCampaignActions: runPolicy.campaign.maxActions } : {}),
        ...sessionEpistemicWiring,
        goalMode: effectiveScenarioGoalMode,
        reflectionMode: opts.reflectionMode,
        heartbeatMode: opts.heartbeatMode,
        knowledgePack,
        persistentDomainId: persistentGameKey,
        persistentMemory: loadedPersistentMemory,
        persistentMemoryVerifier: persistentMemoryStore.verifier,
        consequenceLexicon,
        enableModelGoalCompletion: opts.arm !== 'heuristic-smoke',
        dumpTrainingTrace: opts.dumpTrainingTrace,
        onStepCompleted: async (stepTrace: AtomicAgentStepTrace) => {
          const prev = await readFile(stepLogPath, 'utf8').catch(() => '')
          await writeFile(stepLogPath, `${prev}${JSON.stringify(stepTrace)}\n`, 'utf8')
        },
        onRawTurn: opts.dumpTrainingTrace
          ? async (rawTurn: AtomicRawTurnRecord) => {
            await appendFile(rawTurnLogPath, `${JSON.stringify(rawTurn)}\n`, 'utf8')
          }
          : undefined,
        onRecoveryEvent: async (ev: MetaRecoveryTrainingEvent) => {
          const line = `${JSON.stringify(ev)}\n`
          await appendFile(scenarioRecoveryLogPath, line, 'utf8')
          await appendFile(rootRecoveryLogPath, line, 'utf8')
        },
      })
      await persistentMemoryStore.persistSessionForPolicy({
        gameId: persistentGameKey,
        runPolicy,
        result,
      })

      await writeFile(resolve(scenarioDir, 'match-summary.json'), JSON.stringify(result, null, 2), 'utf8')
      results.push({ scenario, result })
    }
    finally {
      await driver?.close?.().catch(() => undefined)
      await client.close().catch(() => undefined)
    }
  }

  const totalSteps = results.reduce((s, r) => s + r.result.steps, 0)
  const totalLlmCalls = results.reduce((s, r) => s + r.result.llmCalls, 0)
  const totalDynamicToolCalls = results.reduce((s, r) => s + r.result.dynamicToolCalls, 0)
  const totalTier1 = results.reduce((s, r) => s + r.result.tier1Count, 0)
  const totalTier2 = results.reduce((s, r) => s + r.result.tier2Count, 0)
  const totalThinkingCalls = results.reduce((s, r) => s + r.result.thinkingCalls, 0)
  const totalParseFailures = results.reduce((s, r) => s + r.result.parseFailures, 0)
  const totalIllegalLoops = results.reduce((s, r) => s + r.result.illegalActionLoops, 0)
  const totalDesyncs = results.reduce((s, r) => s + r.result.stateDesyncs, 0)
  const totalAuditRej = results.reduce((s, r) => s + r.result.auditRejections, 0)
  const totalMacros = results.reduce((s, r) => s + r.result.macroCount, 0)
  const avgReceiptClosure = results.length > 0
    ? Number((results.reduce((s, r) => s + r.result.receiptClosureRate, 0) / results.length).toFixed(4))
    : 1
  const totalLatencyMs = results.reduce((s, r) => s + r.result.totalLatencyMs, 0)
  const totalCriticCalls = results.reduce((s, r) => s + (r.result.criticCalls ?? 0), 0)
  const totalCriticLatencyMs = results.reduce((s, r) => s + (r.result.criticTotalLatencyMs ?? 0), 0)
  const totalCriticCostUsd = Number(results.reduce((s, r) => s + (r.result.criticEstimatedCostUsd ?? 0), 0).toFixed(6))
  const criticRecords = results
    .flatMap(r => r.result.trace)
    .map(step => step.completionVerification)
    .filter((rec): rec is NonNullable<typeof rec> => rec?.verifier.kind === 'critic')
  const criticByTrigger: Record<string, number> = {}
  const criticByVerdict: Record<string, number> = {}
  for (const rec of criticRecords) {
    criticByTrigger[rec.trigger] = (criticByTrigger[rec.trigger] ?? 0) + 1
    criticByVerdict[rec.verdict] = (criticByVerdict[rec.verdict] ?? 0) + 1
  }
  const criticUnverifiedCount = criticByVerdict.unverified ?? 0

  const summary = {
    schemaVersion: 1,
    runId: `${suite.suiteId}-${opts.arm}`,
    suiteId: suite.suiteId,
    displayName: suite.displayName,
    armId: opts.arm,
    promptMode: runtimeTuning.promptMode,
    promptFormatVersion: runtimeTuning.promptMode,
    runPolicy,
    knowledgePackId: runPolicy.knowledge === 'pack' ? (knowledgePack?.packId ?? null) : null,
    usedKnowledgeRuleIds: [...new Set(results.flatMap(r => r.result.usedKnowledgeRuleIds ?? []))],
    assistedByRestore: results.some(r => Boolean(r.result.assistedByRestore)),
    tuningHash,
    kernelCommit: kernelGitInfo.label,
    kernelGitInfo,
    ocrUrl: opts.ocrUrl ?? null,
    ...(modelIdentity ? { modelIdentity } : {}),
    reflectorModel: opts.reflectorModel ?? null,
    reflectorCalls: results.reduce((s, r) => s + (r.result.reflectorCalls ?? 0), 0),
    metaRecoveryEventCount: results.reduce((s, r) => s + (r.result.metaRecoveryEvents?.length ?? 0), 0),
    criticModel: opts.noCritic ? null : (criticAdapter?.metadata?.model ?? opts.criticModel),
    criticConfig: criticAdapter?.metadata ?? null,
    criticCalls: totalCriticCalls,
    criticTotalLatencyMs: totalCriticLatencyMs,
    criticEstimatedCostUsd: totalCriticCostUsd,
    criticStats: {
      totalCalls: criticRecords.length,
      byTrigger: criticByTrigger,
      byVerdict: criticByVerdict,
      unverifiedCount: criticUnverifiedCount,
      unverifiedRate: criticRecords.length > 0 ? Number((criticUnverifiedCount / criticRecords.length).toFixed(4)) : 0,
    },
    packPath: opts.packPath,
    scenarioFilter: opts.scenario,
    scenariosRun: results.length,
    completedCount: results.filter(r => r.result.outcome === 'completed' || r.result.outcome === 'win').length,
    completedProvisionalCount: results.filter(r => r.result.outcome === 'completed_provisional').length,
    steps: totalSteps,
    llmCalls: totalLlmCalls,
    dynamicToolCalls: totalDynamicToolCalls,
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
    diagnosticTriggers: results.flatMap(r => r.result.diagnosticTriggers),
    outDir: opts.outDir,
    scenarioSummaries: results.map(r => ({
      scenarioId: r.scenario.scenarioId,
      outcome: r.result.outcome,
      ...(r.result.completionSource ? { completionSource: r.result.completionSource } : {}),
      criticCalls: r.result.criticCalls ?? 0,
      steps: r.result.steps,
      llmCalls: r.result.llmCalls,
      dynamicToolCalls: r.result.dynamicToolCalls,
      tier1Count: r.result.tier1Count,
      tier2Count: r.result.tier2Count,
      thinkingCalls: r.result.thinkingCalls,
      parseFailures: r.result.parseFailures,
      illegalActionLoops: r.result.illegalActionLoops,
      stateDesyncs: r.result.stateDesyncs,
      diagnosticTriggers: r.result.diagnosticTriggers,
      receiptClosureRate: r.result.receiptClosureRate,
      initialScreenshot: resolve(opts.outDir, r.scenario.scenarioId, 'screens', 'initial.png'),
      finalScreenshot: r.result.trace.at(-1)?.screenshotPath,
    })),
  }

  if (!opts.noDashboard) {
    const dashDir = opts.dashboardDir ?? resolve(dirname(opts.outDir), 'dashboard', `${suite.suiteId}-${opts.arm}`)
    await writeDashboardBundle({
      dashboardDir: dashDir,
      suite,
      arm: opts.arm,
      results,
    })
  }

  await writeFile(resolve(opts.outDir, 'summary.json'), JSON.stringify(summary, null, 2), 'utf8')
  process.stdout.write(`PIXEL_GAME_VALIDATION_RESULT ${JSON.stringify(summary)}\n`)
}

const isDirectRun = Boolean(process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url)))
if (isDirectRun) {
  main().catch((err) => {
    console.error(err)
    process.exit(1)
  })
}
