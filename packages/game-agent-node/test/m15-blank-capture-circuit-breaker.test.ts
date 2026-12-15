import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  EpistemicMentorToolAdapter,
  EpistemicSearchToolAdapter,
  GameValidationProfile,
} from '@proj-airi/game-agent-core'

import type { DesktopLaunchIsolationConfig } from '../src'

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  createAutonomousCampaignRunPolicy,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import { describe, expect, it, vi } from 'vitest'

import { parseCliArgs as parseDesktopValidationCliArgs } from '../../../scripts/generic-desktop-game-validation'
import {
  DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES,
  parseNonNegativeIntegerCliOption,
  prepareDesktopLaunchIsolation,
  runDesktopMatchWithIsolationLifecycle,
  verifyDesktopIsolationReceipts,
} from '../src'

function makeSolidWhiteDesktopObs(step: number, useLegacyHash = false): AtomicSurfaceObservation {
  const surfaceHash = useLegacyHash ? 'win32-000000' : 'win32-00000000-ffffffff'
  return {
    observationId: `win32-obs-${step}-${surfaceHash}`,
    surfaceHash,
    surfaceMode: 'mixed',
    title: 'Blank Capture Test Window',
    viewport: { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: false,
    frameMetrics: {
      frameNumber: step,
      meanLuminance: 255,
      isDarkFrame: false,
      isBlankFrame: !useLegacyHash,
      perceptualHash: '0000000000000000',
      diffFromStart: 0,
    },
    visibleTextBlocks: [],
    elements: [],
    diffFromPrevious: {
      changed: false,
      addedElements: [],
      removedElements: [],
      changedElements: [],
      addedTextSnippets: [],
      removedTextSnippets: [],
      screenshotChanged: false,
      pixelDiffRatio: 0,
    },
    capturedAt: `2026-12-15T00:00:${String(step).padStart(2, '0')}.000Z`,
    evidenceRefs: useLegacyHash
      ? [`win32:0x100:${surfaceHash}`, 'win32:capture_backend:printwindow']
      : [`win32:0x100:${surfaceHash}`, 'win32:capture_backend:printwindow', 'win32:capture_solid_white_blank'],
  }
}

describe('m15-blank-circuit (node): CLI options & desktop sustained-blank early-abort with full WAL cleanup', () => {
  it('parses --max-consecutive-blank-frames cleanly (default 6, 0 disables, rejects negative/non-integer)', () => {
    expect(DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES).toBe(6)
    expect(parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', undefined)).toBeUndefined()
    expect(parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', '0')).toBe(0)
    expect(parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', '6')).toBe(6)
    expect(() => parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', '-1')).toThrow()
    expect(() => parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', '2.5')).toThrow()
    expect(() => parseNonNegativeIntegerCliOption('--max-consecutive-blank-frames', 'abc')).toThrow()

    const defaultOpts = parseDesktopValidationCliArgs(['--arm', 'heuristic-smoke'])
    expect(defaultOpts.maxConsecutiveBlankFrames).toBe(6)

    const disabledOpts = parseDesktopValidationCliArgs([
      '--arm',
      'heuristic-smoke',
      '--max-consecutive-blank-frames',
      '0',
    ])
    expect(disabledOpts.maxConsecutiveBlankFrames).toBe(0)

    const customOpts = parseDesktopValidationCliArgs([
      '--arm',
      'heuristic-smoke',
      '--max-consecutive-blank-frames',
      '4',
    ])
    expect(customOpts.maxConsecutiveBlankFrames).toBe(4)

    expect(() =>
      parseDesktopValidationCliArgs([
        '--arm',
        'heuristic-smoke',
        '--max-consecutive-blank-frames',
        '-3',
      ]),
    ).toThrow()
  })

  it('early-aborts a desktop blank-capture match at N steps while running finally process stop, real WAL rollback, and non-empty isolationReceipts verification', async () => {
    const tempRoot = mkdtempSync(join(tmpdir(), 'm15-blank-wal-'))
    const sourceDir = join(tempRoot, 'source-readonly')
    const workDir = join(tempRoot, 'work')
    const walDir = join(tempRoot, 'wal')
    const lockRootDir = join(tempRoot, 'locks')
    const iniPath = join(tempRoot, 'external', 'settings.ini')
    const saveDir = join(tempRoot, 'external', 'saves')

    try {
      mkdirSync(sourceDir, { recursive: true })
      mkdirSync(join(tempRoot, 'external'), { recursive: true })
      mkdirSync(saveDir, { recursive: true })

      writeFileSync(join(sourceDir, 'data.bin'), 'immutable-source-content', 'utf8')
      const originalIni = '[Video]\nFullscreen=1\n'
      writeFileSync(iniPath, originalIni, 'utf8')
      const originalSave = JSON.stringify({ slot: 1, progress: 42 })
      writeFileSync(join(saveDir, 'slot1.json'), originalSave, 'utf8')

      const isolationConfig: DesktopLaunchIsolationConfig = {
        workDir,
        walDir,
        cleanWorkDirOnStart: true,
        sourceReadOnlyPaths: [sourceDir],
        externalIniGuard: {
          iniPath,
          patchInPlace: true,
          patches: [{ section: 'Video', settings: { Fullscreen: '0' } }],
        },
        externalDirBackupGuard: {
          dirPath: saveDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
        },
      }

      const events: string[] = []
      const mentorSpy = vi.fn<EpistemicMentorToolAdapter['consult']>()
      const searchSpy = vi.fn<EpistemicSearchToolAdapter['search']>()
      let obsSeq = 0

      const profile: GameValidationProfile = {
        profileId: 'desktop-blank-wal-test',
        gameId: 'desktop-blank-wal-game',
        displayName: 'Desktop Blank WAL Test',
        entryUrl: 'win32://window/0xBEEF',
        goal: 'Start the game',
        safetyPolicy: { forbiddenTextPatterns: [] },
      }

      let turnNo = 0
      const modelAdapter: AgentModelAdapter = {
        invoke: async (inv) => {
          turnNo += 1
          if (turnNo === 4) {
            return {
              requestId: inv.requestId,
              adapterId: 'stub',
              model: 'stub',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.consult',
                input: { question: 'Why is capture solid white?' },
                rationale: 'Consult mentor',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'stub',
            model: 'stub',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'press_key', key: 'Enter' },
              goalStatus: 'in_progress',
              rationale: 'Try pressing Enter',
              memoryNotes: [],
            }),
            latencyMs: 1,
          }
        },
      }

      const lifecycle = await runDesktopMatchWithIsolationLifecycle({
        acquireTarget: async () => {
          const guard = prepareDesktopLaunchIsolation(isolationConfig, tempRoot, {
            sharedLockRootDir: lockRootDir,
            isProcessAliveImpl: () => false,
          })
          // Confirm INI was patched in-place and simulate game writing an extra temp save during run
          expect(readFileSync(iniPath, 'utf8')).toContain('Fullscreen=0')
          writeFileSync(join(saveDir, 'autosave_tmp.json'), '{"dirty":true}', 'utf8')
          events.push('target_acquired')
          return {
            windowId: '0xBEEF',
            cleanup: async () => {
              events.push('process_stopped')
              const receipt = guard.rollbackAndVerify()
              events.push('wal_rolled_back')
              return receipt
            },
          }
        },
        createDriver: () => {
          const driver: AtomicSurfaceDriver & { getTelemetry: () => { foregroundStealCount: number } } = {
            observe: async () => {
              obsSeq += 1
              return makeSolidWhiteDesktopObs(obsSeq, obsSeq % 2 === 0)
            },
            executeAction: async () => {
              obsSeq += 1
              const afterObservation = makeSolidWhiteDesktopObs(obsSeq, obsSeq % 2 === 0)
              return {
                dispatched: true,
                actionSummary: 'press_key Enter',
                afterObservation,
                evidenceRefs: [...afterObservation.evidenceRefs],
              }
            },
            close: async () => {
              events.push('driver_closed')
            },
            getTelemetry: () => ({ foregroundStealCount: 0 }),
          }
          return driver
        },
        runMatch: async ({ driver }) => {
          const runPolicy = createAutonomousCampaignRunPolicy({
            epistemic: {
              mode: 'on_impasse',
              capabilities: ['epistemic.search', 'epistemic.consult'],
              maxConcurrentRequests: 1,
              allowVisualEvidence: true,
              persistVerifiedKnowledge: true,
            },
          })
          return runAtomicGameAgentSession({
            profile,
            driver,
            modelAdapter,
            arm: 'airi-tiered-full',
            maxSteps: 20,
            maxConsecutiveBlankFrames: DEFAULT_DESKTOP_MAX_CONSECUTIVE_BLANK_FRAMES,
            tuning: { promptMode: 'v3.2' },
            runPolicy,
            campaignMode: true,
            epistemicMentorAdapter: { consult: mentorSpy },
            epistemicSearchAdapter: { search: searchSpy },
          })
        },
        disposeInputChannel: () => {
          events.push('input_channel_disposed')
        },
      })

      // 1. Sustained blank-capture early-abort triggered cleanly at step 6 (not step 20)
      expect(lifecycle.result.outcome).toBe('capture_blank_unsupported')
      expect(lifecycle.result.abortReason).toBe('sustained_blank_capture_circuit_breaker')
      expect(lifecycle.result.steps).toBe(6)
      expect(mentorSpy).not.toHaveBeenCalled()
      expect(searchSpy).not.toHaveBeenCalled()

      // 2. Cleanup order in `finally`: driver closed -> process stopped -> WAL rolled back -> input channel disposed
      expect(events).toEqual([
        'target_acquired',
        'driver_closed',
        'process_stopped',
        'wal_rolled_back',
        'input_channel_disposed',
      ])

      // 3. Non-empty `isolationReceipt` verified fail-closed via `verifyDesktopIsolationReceipts` (cefdf76)
      expect(lifecycle.isolationReceipt).toBeDefined()
      const verification = verifyDesktopIsolationReceipts({
        isolation: isolationConfig,
        receipts: [lifecycle.isolationReceipt],
        expectedReceiptCount: 1,
      })
      expect(verification.receivedReceiptCount).toBe(1)
      expect(verification.allGuardsPassed).toBe(true)
      expect(verification.allSourcesReadOnlyVerified).toBe(true)
      expect(verification.allIniRestoredExact).toBe(true)
      expect(verification.allDirRestoredExact).toBe(true)
      expect(verification.failureReasons).toEqual([])

      // 4. Verify external INI & save directory were restored byte-for-byte
      expect(readFileSync(iniPath, 'utf8')).toBe(originalIni)
      expect(readFileSync(join(saveDir, 'slot1.json'), 'utf8')).toBe(originalSave)
    }
    finally {
      rmSync(tempRoot, { recursive: true, force: true })
    }
  })

  it('still executes driver close, WAL rollback, and inputChannel dispose in finally if runMatch throws', async () => {
    const tempRoot = mkdtempSync(join(tmpdir(), 'm15-blank-err-'))
    const workDir = join(tempRoot, 'work')
    const walDir = join(tempRoot, 'wal')
    const lockRootDir = join(tempRoot, 'locks')
    const iniPath = join(tempRoot, 'settings.ini')

    try {
      const originalIni = '[Video]\nWindowed=0\n'
      writeFileSync(iniPath, originalIni, 'utf8')
      const isolationConfig: DesktopLaunchIsolationConfig = {
        workDir,
        walDir,
        externalIniGuard: {
          iniPath,
          patchInPlace: true,
          patches: [{ section: 'Video', settings: { Windowed: '1' } }],
        },
      }
      const cleanedEvents: string[] = []

      await expect(
        runDesktopMatchWithIsolationLifecycle({
          acquireTarget: async () => {
            const guard = prepareDesktopLaunchIsolation(isolationConfig, tempRoot, {
              sharedLockRootDir: lockRootDir,
              isProcessAliveImpl: () => false,
            })
            return {
              windowId: '0xDEAD',
              cleanup: async () => {
                cleanedEvents.push('cleanup_ran')
                return guard.rollbackAndVerify()
              },
            }
          },
          createDriver: () => ({
            close: async () => {
              cleanedEvents.push('driver_closed')
            },
            getTelemetry: () => ({ foregroundStealCount: 0 }),
          }),
          runMatch: async () => {
            throw new Error('simulated_driver_crash')
          },
          disposeInputChannel: () => {
            cleanedEvents.push('input_disposed')
          },
        }),
      ).rejects.toThrow('simulated_driver_crash')

      expect(cleanedEvents).toEqual(['driver_closed', 'cleanup_ran', 'input_disposed'])
      expect(readFileSync(iniPath, 'utf8')).toBe(originalIni)
    }
    finally {
      rmSync(tempRoot, { recursive: true, force: true })
    }
  })
})
