import type {
  AgentModelAdapter,
  AgentModelIdentity,
  AtomicAgentArmId,
  AtomicAgentStepTrace,
  AtomicRawTurnRecord,
  CompletionCriticAdapter,
  GameKnowledgePack,
  GameValidationProfile,
  HeartbeatMode,
  MetaRecoveryTrainingEvent,
  ReflectionMode,
  RunPolicy,
} from '@proj-airi/game-agent-core'
import type {
  WebBrowser,
  WebBrowserContext,
  WebPage,
} from '@proj-airi/game-agent-node'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import {
  computeTuningHash,
  resolvePersistentDomainKey,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import {
  createCampaignEpistemicSessionWiring,
  createGeminiCompletionCriticAdapter,
  createPersistentGameMemoryStore,
  createPlaywrightAtomicSurfaceDriver,
  DEFAULT_GEMINI_CRITIC_MODEL,
  loadConsequenceLexiconSync,
  loadGameKnowledgePackSync,
  loadGeminiApiKeyFromDotEnv,
  loadPlaywrightChromium,
  parsePositiveIntegerCliOption,
  parseRunPolicyCliFlags,
  parseStrictValidationCliArgs,
  resolveActiveModelIdentity,
  resolveEffectiveCliTuningAndGoalMode,
  resolveKernelGitCommitSync,
  waitForWebPageHydrationSettle,
} from '@proj-airi/game-agent-node'

export {
  createPlaywrightAtomicSurfaceDriver,
  loadPlaywrightChromium,
}
export type {
  WebBrowser,
  WebBrowserContext,
  WebPage,
}

type ThinkingProtocol = 'auto' | 'qwen-local' | 'gemini-openai' | 'openai-reasoning' | 'none'

interface CliOptions {
  profilePath: string
  arm: AtomicAgentArmId
  matches: number
  maxSteps: number
  modelBaseUrl?: string
  model?: string
  apiKeyEnv: string
  thinkingProtocol: ThinkingProtocol
  outDir: string
  dashboardDir?: string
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
}

const WEB_CLI_VALUE_FLAGS = new Set([
  '--profile',
  '--arm',
  '--matches',
  '--max-steps',
  '--model-base-url',
  '--model',
  '--api-key-env',
  '--thinking-protocol',
  '--out-dir',
  '--dashboard-dir',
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
])

const WEB_CLI_BOOLEAN_FLAGS = new Set([
  '--no-dashboard',
  '--dump-training-trace',
  '--no-critic',
  '--no-ocr',
  '--campaign',
  '--epistemic-allow-tun-fake-ip',
])

function parseCliArgs(argv: string[]): CliOptions {
  const { values: map, flags, booleanValues } = parseStrictValidationCliArgs(argv, {
    valueFlags: WEB_CLI_VALUE_FLAGS,
    booleanFlags: WEB_CLI_BOOLEAN_FLAGS,
  })

  const profilePath = resolve(map.get('--profile') ?? 'services/game-data-flywheel/config/hegemony_validation_suite.json')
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

  const outDir = resolve(map.get('--out-dir') ?? `tmp/web-game-validation/${arm}-${Date.now()}`)
  const matches = parsePositiveIntegerCliOption('--matches', map.get('--matches')) ?? 1
  const maxSteps = parsePositiveIntegerCliOption('--max-steps', map.get('--max-steps')) ?? 12
  const campaignBudget = parsePositiveIntegerCliOption('--campaign-budget', map.get('--campaign-budget'))

  return {
    profilePath,
    arm,
    matches,
    maxSteps,
    modelBaseUrl: map.get('--model-base-url'),
    model: map.get('--model') ?? 'qwen4-35b-a3b',
    apiKeyEnv: map.get('--api-key-env') ?? 'OPENAI_API_KEY',
    thinkingProtocol: rawProtocol,
    outDir,
    dashboardDir: map.get('--dashboard-dir') ? resolve(map.get('--dashboard-dir')!) : undefined,
    noDashboard: flags.has('--no-dashboard'),
    dumpTrainingTrace: flags.has('--dump-training-trace'),
    tuningArg: map.get('--tuning'),
    packPath: resolve(map.get('--pack') ?? 'services/game-data-flywheel/config/packs/common-ui.json'),
    criticModel: map.get('--critic-model') ?? DEFAULT_GEMINI_CRITIC_MODEL,
    noCritic: flags.has('--no-critic'),
    ocrUrl: map.get('--ocr-url'),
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

async function writeDashboardBundle(params: {
  dashboardDir: string
  profile: GameValidationProfile
  arm: AtomicAgentArmId
  results: Array<{ matchIndex: number, result: Awaited<ReturnType<typeof runAtomicGameAgentSession>> }>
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
        const dstName = `m${entry.matchIndex}_s${String(step.stepIndex).padStart(3, '0')}.png`
        await writeFile(resolve(screensOutDir, dstName), await readFile(step.screenshotPath))
        relImage = `screens/${dstName}`
      }
      lines.push(JSON.stringify({
        id: `match-${entry.matchIndex}:step-${step.stepIndex}`,
        sequence: seq,
        title: `[${params.arm}] m${entry.matchIndex} · step ${step.stepIndex} (${step.executedTier})`,
        taskKind: 'gameplay',
        lane: `${params.profile.gameId}:${params.arm}`,
        timestampMs: seq * 200,
        observation: {
          summary: `tier=${step.executedTier}, hash ${step.surfaceHashBefore} -> ${step.surfaceHashAfter}, uiChanged=${step.uiChanged}, score=${step.objectiveScoreAfter ?? '?'}`,
          progression: params.profile.goal,
          facts: [
            `action=[${step.actionOp}] ${step.actionSummary}`,
            `elements=${step.enabledElementCount}, inspectMutated=${step.inspectMutated}, receiptClosed=${step.toolReceiptClosed}`,
          ],
          uncertainties: step.unexpectedEffects,
          forbiddenClaims: [],
        },
        output: {
          kind: 'action',
          label: step.enableThinking ? 'Tier2 Deep Thinking' : (step.executedTier === 'short_circuit' ? 'Short Circuit (0 LLM)' : 'Tier1 Direct'),
          text: step.thought || step.rationale,
          action: { name: step.actionOp, arguments: { summary: step.actionSummary }, expectedResult: 'Advance surface state' },
        },
        outcome: {
          status: step.dispatched && step.unexpectedEffects.length === 0 ? 'complete' : 'partial',
          expected: params.profile.goal,
          observed: `dispatched=${step.dispatched}, latencyMs=${step.latencyMs}`,
        },
        evidence: relImage
          ? [{
              id: 'after',
              kind: 'anchor-frame',
              label: 'Executed Surface',
              summary: step.actionSummary,
              timestampMs: seq * 200,
              image: { relativePath: relImage, mimeType: 'image/png' },
              metadata: {},
            }]
          : [],
        anchorEvidenceId: relImage ? 'after' : undefined,
        tags: [params.arm, step.executedTier, step.actionOp],
      }))
    }
  }

  await writeFile(resolve(params.dashboardDir, 'visual-evaluation-cases.jsonl'), `${lines.join('\n')}\n`, 'utf8')
  await writeFile(resolve(params.dashboardDir, 'manifest.json'), JSON.stringify({
    schemaVersion: 1,
    title: `${params.profile.displayName} · ${params.arm}`,
    taskKind: 'gameplay',
    state: 'complete',
    sourceLabel: `web-game:${params.profile.gameId}:${params.arm}`,
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    casesFile: 'visual-evaluation-cases.jsonl',
  }, null, 2), 'utf8')
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2))
  const rawSuite = JSON.parse(await readFile(opts.profilePath, 'utf8')) as GameValidationProfile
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
  const { runtimeTuning, goalMode } = resolveEffectiveCliTuningAndGoalMode({
    tuningArg: opts.tuningArg,
    cliGoalMode: opts.goalModeArg,
    profileGoalMode: rawSuite.goalMode,
    campaignEnabled: Boolean(runPolicy.campaign?.enabled),
  })
  const consequenceLexicon = loadConsequenceLexiconSync(opts.packPath)
  const tuningHash = computeTuningHash(runtimeTuning)
  const resolvedKnowledgePackPath = opts.knowledgePackArg
    ? resolve(opts.knowledgePackArg)
    : (rawSuite.knowledgePackPath ? resolve(rawSuite.knowledgePackPath) : undefined)
  const knowledgePack: GameKnowledgePack | undefined
    = (runPolicy.knowledge === 'pack' && resolvedKnowledgePackPath && existsSync(resolvedKnowledgePackPath))
      ? loadGameKnowledgePackSync(resolvedKnowledgePackPath)
      : undefined
  const persistentMemoryStore = createPersistentGameMemoryStore(
    opts.memoryStoreDir ? { storeDir: opts.memoryStoreDir } : undefined,
  )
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
      modelAlias: opts.model ?? 'qwen4-35b-a3b',
    })
    modelAdapter = createOpenAiCompatibleAdapter({
      baseUrl: opts.modelBaseUrl,
      model: opts.model ?? 'qwen4-35b-a3b',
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

  let effectiveOcrUrl: string | undefined = opts.noOcr ? undefined : opts.ocrUrl
  if (!effectiveOcrUrl && !opts.noOcr) {
    try {
      const probeResp = await fetch('http://127.0.0.1:18082/health', { signal: AbortSignal.timeout(800) })
      if (probeResp.ok)
        effectiveOcrUrl = 'http://127.0.0.1:18082'
    }
    catch {
      // Optional RapidOCR daemon not running; DOM games continue without OCR
    }
  }

  const repoRoot = resolve(fileURLToPath(new URL('..', import.meta.url)))
  const targetEntryUrl = /^(?:https?|file):\/\//i.test(rawSuite.entryUrl)
    ? rawSuite.entryUrl
    : pathToFileURL(resolve(repoRoot, rawSuite.entryUrl)).href

  let browser: WebBrowser | undefined
  const matchResults: Array<{ matchIndex: number, result: Awaited<ReturnType<typeof runAtomicGameAgentSession>> }> = []
  try {
    const chromium = loadPlaywrightChromium()
    browser = await chromium.launch({ headless: true })
    for (let matchIndex = 1; matchIndex <= opts.matches; matchIndex++) {
      const context = await browser.newContext({
        viewport: rawSuite.viewport ?? { width: 1600, height: 1000 },
      })
      const page = await context.newPage()
      await page.addInitScript('window.__name = window.__name || function(t) { return t; };')
      const matchDir = resolve(opts.outDir, `match-${String(matchIndex).padStart(2, '0')}`)
      const screensDir = resolve(matchDir, 'screens')
      await mkdir(matchDir, { recursive: true })

      await page.goto(targetEntryUrl, { waitUntil: 'domcontentloaded', timeout: 45000 })
      const readyDeadline = Date.now() + 15000
      while (Date.now() < readyDeadline) {
        const ready = await page.evaluate(() => {
          const textLen = (document.body?.textContent ?? '').trim().length
          const hasCanvas = Boolean(document.querySelector('canvas'))
          return textLen > 0 || hasCanvas
        }).catch(() => false)
        if (ready)
          break
        await page.waitForTimeout(250)
      }
      await waitForWebPageHydrationSettle(page, {
        initialSettleMs: 600,
        maxExtraWaitMs: 2400,
        pollIntervalMs: 300,
      })

      const driver = await createPlaywrightAtomicSurfaceDriver({
        page,
        profile: rawSuite,
        screenshotDir: screensDir,
        consequenceLexicon,
        ocrUrl: effectiveOcrUrl,
      })

      const stepLogPath = resolve(matchDir, 'steps.jsonl')
      await writeFile(stepLogPath, '', 'utf8')
      const rawTurnLogPath = resolve(matchDir, 'sft_raw_turns.jsonl')
      if (opts.dumpTrainingTrace)
        await writeFile(rawTurnLogPath, '', 'utf8')
      const matchRecoveryLogPath = resolve(matchDir, 'meta-recovery-events.jsonl')
      const rootRecoveryLogPath = resolve(opts.outDir, 'meta-recovery-events.jsonl')

      const persistentDomainKey = resolvePersistentDomainKey(rawSuite.domainId, rawSuite.gameId, rawSuite.profileId)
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
      const result = await runAtomicGameAgentSession({
        profile: rawSuite,
        driver,
        modelAdapter,
        curatorAdapter,
        reflectorAdapter,
        criticAdapter,
        kernelCommit: kernelGitInfo.label,
        modelIdentity,
        criticConfig: criticAdapter?.metadata,
        arm: opts.arm,
        maxSteps: opts.maxSteps,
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
          await appendFile(matchRecoveryLogPath, line, 'utf8')
          await appendFile(rootRecoveryLogPath, line, 'utf8')
        },
      })
      await persistentMemoryStore.persistSessionForPolicy({
        gameId: persistentDomainKey,
        runPolicy,
        result,
      })
      await writeFile(resolve(matchDir, 'match-summary.json'), JSON.stringify(result, null, 2), 'utf8')
      matchResults.push({ matchIndex, result })
      await context.close()
    }
  }
  finally {
    await browser?.close().catch(() => undefined)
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
  const avgReceiptClosure = matchResults.length > 0
    ? Number((matchResults.reduce((s, r) => s + r.result.receiptClosureRate, 0) / matchResults.length).toFixed(4))
    : 1
  const wins = matchResults.filter(r => r.result.outcome === 'win').length
  const completedProvisionalCount = matchResults.filter(r => r.result.outcome === 'completed_provisional').length
  const totalLatencyMs = matchResults.reduce((s, r) => s + r.result.totalLatencyMs, 0)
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
  const refReboundCount = matchResults
    .flatMap(m => m.result.trace)
    .filter(step => step.refRebound !== undefined)
    .length

  const summary = {
    schemaVersion: 1,
    runId: `${rawSuite.gameId}-${opts.arm}`,
    profileId: rawSuite.profileId,
    gameId: rawSuite.gameId,
    displayName: rawSuite.displayName,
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
    ...(modelIdentity ? { modelIdentity } : {}),
    reflectorModel: opts.reflectorModel ?? null,
    reflectorCalls: matchResults.reduce((s, r) => s + (r.result.reflectorCalls ?? 0), 0),
    metaRecoveryEventCount: matchResults.reduce((s, r) => s + (r.result.metaRecoveryEvents?.length ?? 0), 0),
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
    refReboundCount,
    packPath: opts.packPath,
    matches: opts.matches,
    wins,
    completedProvisionalCount,
    winRate: Number((wins / Math.max(1, matchResults.length)).toFixed(4)),
    steps: totalSteps,
    llmCalls: totalLlmCalls,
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
    diagnosticTriggers: matchResults.flatMap(r => r.result.diagnosticTriggers),
    outDir: opts.outDir,
    matchSummaries: matchResults.map(m => ({
      matchIndex: m.matchIndex,
      outcome: m.result.outcome,
      objectiveScore: m.result.objectiveScore,
      opponentObjectiveScore: m.result.opponentObjectiveScore,
      steps: m.result.steps,
      llmCalls: m.result.llmCalls,
      shortCircuitCount: m.result.shortCircuitCount,
      tier1Count: m.result.tier1Count,
      tier2Count: m.result.tier2Count,
      parseFailures: m.result.parseFailures,
      illegalActionLoops: m.result.illegalActionLoops,
      stateDesyncs: m.result.stateDesyncs,
      macroCount: m.result.macroCount,
      receiptClosureRate: m.result.receiptClosureRate,
      memoryDigest: m.result.memoryDigest,
    })),
  }

  if (!opts.noDashboard) {
    const dashDir = opts.dashboardDir ?? resolve(dirname(opts.outDir), 'dashboard', `${rawSuite.gameId}-${opts.arm}`)
    await writeDashboardBundle({
      dashboardDir: dashDir,
      profile: rawSuite,
      arm: opts.arm,
      results: matchResults,
    })
  }

  await writeFile(resolve(opts.outDir, 'summary.json'), JSON.stringify(summary, null, 2), 'utf8')
  process.stdout.write(`WEB_GAME_VALIDATION_RESULT ${JSON.stringify(summary)}\n`)
}

const isDirectRun = Boolean(process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url)))
if (isDirectRun) {
  main().catch((err) => {
    console.error(err)
    process.exit(1)
  })
}
