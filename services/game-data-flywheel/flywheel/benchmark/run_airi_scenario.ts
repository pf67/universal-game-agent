import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { appendFile, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import process from 'node:process'

function parseCliFlags(argv: string[]) {
  const map = new Map<string, string>()
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i]
    const val = argv[i + 1]
    if (!key?.startsWith('--') || val === undefined) {
      throw new Error(`Invalid CLI argument pair at index ${i}: ${key ?? ''}`)
    }
    map.set(key, val)
  }
  const req = (k: string) => {
    const v = map.get(k)
    if (!v) throw new Error(`Missing required option ${k}`)
    return v
  }
  return {
    repoRoot: resolve(map.get('--repo-root') ?? process.cwd()),
    mode: req('--mode') as 'regional' | 'battle',
    specPath: resolve(req('--spec')),
    romPath: resolve(req('--rom-path')),
    statePath: resolve(req('--state-path')),
    emulatorBinary: resolve(req('--emulator-binary')),
    outputDir: resolve(req('--output-dir')),
    mapLibrary: map.get('--map-library') ? resolve(map.get('--map-library')!) : undefined,
    ocrUrl: req('--map-ocr-url'),
    modelBaseUrl: req('--model-base-url'),
    model: req('--model'),
    apiKeyEnv: req('--api-key-env'),
    batchInputs: Number(map.get('--batch-inputs') ?? 24),
    maxInputs: Number(map.get('--max-inputs') ?? 35),
  }
}

async function runRegionalMode(opts: ReturnType<typeof parseCliFlags>) {
  assert(opts.mapLibrary, 'Regional mode requires --map-library')
  await mkdir(opts.mapLibrary, { recursive: true })
  await mkdir(dirname(opts.outputDir), { recursive: true })

  const mod = await import(
    pathToFileURL(resolve(opts.repoRoot, 'scripts/headless-regional-task.ts')).href
  )
  const forwardArgs = [
    '--regional-task',
    opts.specPath,
    '--map-library',
    opts.mapLibrary,
    '--map-ocr-url',
    opts.ocrUrl,
    '--batch-inputs',
    String(opts.batchInputs),
    '--host',
    'vbam-headless',
    '--rom-path',
    opts.romPath,
    '--state-path',
    opts.statePath,
    '--emulator-binary',
    opts.emulatorBinary,
    '--output-dir',
    opts.outputDir,
    '--model-base-url',
    opts.modelBaseUrl,
    '--model',
    opts.model,
    '--api-key-env',
    opts.apiKeyEnv,
    '--response-format',
    'none',
    '--reasoning-effort',
    'none',
    '--legacy-pixel-overrides',
    'off',
    '--model-feedback-retries',
    '2',
    '--escalation-reasoning-effort',
    'medium',
    '--model-request-timeout-ms',
    '90000',
    '--encounter-recovery',
    'wild-combat',
    '--game-id',
    'pokemon',
    '--memo-mode',
    'ephemeral',
    '--microtool-sandbox',
    'on',
    '--escalation-human-mode',
    'off',
  ]
  const result = await mod.runRegionalCli(forwardArgs)
  return {
    mode: 'regional',
    status: result.status,
    failure: result.failure ?? null,
    phase: result.regionalState?.phase ?? null,
    location: result.regionalState?.location ?? null,
    crossing: result.regionalState?.crossing ?? false,
    metrics: result.metrics ?? {},
  }
}

async function runBattleMode(opts: ReturnType<typeof parseCliFlags>) {
  await mkdir(opts.outputDir, { recursive: true })
  const runtimeDir = resolve(opts.outputDir, 'runtime')
  const requireFromRepo = createRequire(resolve(opts.repoRoot, 'package.json'))
  const sharp = requireFromRepo('sharp')

  const importRepo = (rel: string) =>
    import(pathToFileURL(resolve(opts.repoRoot, rel)).href)

  const [
    { createVbamHeadlessHost },
    { createVbamGameInputProfile },
    { createHostGameRegistration },
    { imageDigest },
    { parseHeadlessArgs, createHeadlessPerception },
    { attachGameplayTools, restoreGameplayTools },
    { createAdventureExecution, runAdventureExecution },
    { readPrintedStatement },
    { isPokemonBlackout },
    { tryLocalBattleFastPath },
  ] = await Promise.all([
    importRepo(
      'apps/stage-tamagotchi/src/main/services/electron/visual-grounding-agent/game-execution-agent/adapters/vbam-headless.ts',
    ),
    importRepo(
      'apps/stage-tamagotchi/src/main/services/electron/visual-grounding-agent/game-execution-agent/adapters/vbam.ts',
    ),
    importRepo(
      'apps/stage-tamagotchi/src/main/services/electron/visual-grounding-agent/game-execution-agent/game-registry.ts',
    ),
    importRepo(
      'apps/stage-tamagotchi/src/main/services/electron/visual-grounding-agent/game-execution-agent/visual-archive.ts',
    ),
    importRepo('scripts/headless-agent-cli.ts'),
    importRepo('scripts/headless-gameplay-tools.ts'),
    importRepo('scripts/pokemon-adventure-execution.ts'),
    importRepo('scripts/pokemon-dialogue-pane.ts'),
    importRepo('scripts/headless-scene-transition.ts'),
    importRepo('scripts/pokemon-battle-fastpath.ts'),
  ])

  const task = JSON.parse(await readFile(opts.specPath, 'utf8'))
  const romHash = imageDigest(await readFile(opts.romPath))
  const parsedOpts = parseHeadlessArgs([
    '--host',
    'vbam-headless',
    '--rom-path',
    opts.romPath,
    '--state-path',
    opts.statePath,
    '--emulator-binary',
    opts.emulatorBinary,
    '--output-dir',
    opts.outputDir,
    '--visual-displacement-goal',
    JSON.stringify({ x: 16, y: 0, unit: 'analysis_pixel', tolerance: 3 }),
    '--model-base-url',
    opts.modelBaseUrl,
    '--model',
    opts.model,
    '--api-key-env',
    opts.apiKeyEnv,
    '--response-format',
    'none',
    '--reasoning-effort',
    'none',
    '--legacy-pixel-overrides',
    'off',
    '--model-feedback-retries',
    '2',
    '--escalation-reasoning-effort',
    'medium',
    '--model-request-timeout-ms',
    '90000',
    '--encounter-recovery',
    'wild-combat',
    '--game-id',
    'pokemon',
    '--memo-mode',
    'ephemeral',
    '--microtool-sandbox',
    'on',
    '--escalation-human-mode',
    'off',
  ])

  const budget = { calls: 0, usedTokens: 0, exhausted: false }
  const gameplay = await restoreGameplayTools(`pokemon:${romHash}`, opts.statePath)
  const rawClient = await createHeadlessPerception(
    {
      ...parsedOpts,
      callBudget: 160,
      tokenBudget: 500000,
      ocrBaseUrl: opts.ocrUrl,
    },
    budget,
  )
  const client = attachGameplayTools(rawClient, gameplay)

  const profile = createVbamGameInputProfile()
  const binding = createHostGameRegistration({
    inputProfile: profile,
    binding: {
      experimentRunId: String(task.id ?? 'ab-t3-wild-battle'),
      gameId: 'pokemon',
      adapterId: 'vbam-headless',
      adapterVersion: '1',
      transportId: 'owned-core-pipes',
      transportVersion: '1',
      processEpoch: 'unstarted',
      windowEpoch: 'unstarted',
      inputProfileId: profile.profileId,
    },
  }).binding

  const host = await createVbamHeadlessHost({
    binary: opts.emulatorBinary,
    romPath: opts.romPath,
    statePath: opts.statePath,
    outputRoot: runtimeDir,
    binding,
    maxActions: Math.max(1, Math.min(80, opts.maxInputs + 4)),
    maxFrames: 36000,
    runTimeoutMs: 420000,
  })

  let serial = 0
  let currentFrame: any = null
  let executionState = createAdventureExecution(task)
  let capturedAfterLastInput = true

  const logEvent = async (kind: string, data: Record<string, unknown>) => {
    await appendFile(
      resolve(opts.outputDir, 'battle-events.jsonl'),
      JSON.stringify({ at: new Date().toISOString(), kind, ...data }) + '\n',
    )
  }

  const captureFrame = async (label: string) => {
    const raw = await host.observation.observe({
      binding: host.binding,
      bindingHash: host.bindingHash,
      reason: label,
    })
    const image = await sharp(await readFile(raw.capture.imageRef!))
      .resize(480, 320, { kernel: 'nearest' })
      .png()
      .toBuffer()
    const imageRef = resolve(opts.outputDir, `observation-${++serial}.png`)
    await writeFile(imageRef, image)
    capturedAfterLastInput = true
    return {
      image,
      stable: true,
      binding: {
        epoch: host.binding.processEpoch,
        bindingHash: host.bindingHash,
        captureId: `${host.binding.processEpoch}:${raw.capture.captureId}`,
        capturedAt: raw.capture.capturedAt,
        imageHash: imageDigest(image),
      },
    }
  }

  try {
    let finalState = executionState
    try {
      finalState = await runAdventureExecution(
        task,
        {
          observe: async (context: any) => {
            currentFrame = await captureFrame('gameplay-adventure')
            for (let fade = 0; fade < 6 && (await isPokemonBlackout(currentFrame.image)); fade++) {
              await host.transport.wait({ durationMs: 300 })
              currentFrame = await captureFrame('gameplay-adventure-fade')
            }
            const fastPath =
              parsedOpts.legacyPixelOverrides === 'on'
                ? await tryLocalBattleFastPath(currentFrame, executionState, {
                    strategy: context?.strategy,
                    ocrBaseUrl: opts.ocrUrl,
                  })
                : undefined
            const visual = fastPath
              ? fastPath.visual
              : await client.adventure(currentFrame, task, context)
            const printedStatement =
              !visual.rows.length &&
              [
                'message',
                'battle_message',
                'learn_result',
                'evolution_result',
                'capture_result',
                'field_result',
              ].includes(visual.scene) &&
              executionState.menuRuntime?.wait
                ? await readPrintedStatement(currentFrame.image, visual, opts.ocrUrl).catch(
                    () => undefined,
                  )
                : undefined
            return { source: currentFrame.binding, visual, printedStatement }
          },
          press: async (control: any, holdMs = 55) => {
            capturedAfterLastInput = false
            const receipt = await host.transport.press({
              binding: host.binding,
              input: { kind: 'press', control, holdMs, gapMs: 40 },
            })
            return receipt
          },
          wait: (durationMs: number) => host.transport.wait({ durationMs }),
          persist: async (value: any) => {
            executionState = structuredClone(value)
            const p = resolve(opts.outputDir, 'gameplay-battle-state.json')
            await writeFile(`${p}.tmp`, JSON.stringify({ state: value }, null, 2))
            await rename(`${p}.tmp`, p)
          },
          record: async (event: Record<string, unknown>) => {
            const { kind, ...rest } = event
            await logEvent(String(kind ?? 'adventure'), rest)
          },
        },
        { state: executionState, maxInputs: opts.maxInputs },
      )
    } finally {
      if (!capturedAfterLastInput) {
        await captureFrame('battle-final').catch(() => undefined)
      }
      await host.close().catch(() => undefined)
    }

    return {
      mode: 'battle',
      status: finalState.status,
      failure: finalState.reason ?? null,
      battleOutcome: finalState.battleOutcome ?? null,
      turns: finalState.turns ?? 0,
      inputs: finalState.inputs ?? 0,
      metrics: {
        inputs: finalState.inputs ?? 0,
        observations: finalState.observations ?? 0,
        modelCalls: budget.calls,
        usedTokens: budget.usedTokens,
      },
    }
  } finally {
    await rawClient?.serviceRetryAt?.toString?.() // no-op reference check
  }
}

async function main() {
  const opts = parseCliFlags(process.argv.slice(2))
  const res =
    opts.mode === 'battle'
      ? await runBattleMode(opts)
      : await runRegionalMode(opts)
  console.log(`AIRI_SCENARIO_RESULT ${JSON.stringify(res)}`)
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
