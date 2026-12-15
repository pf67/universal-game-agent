import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync, gzipSync } from 'node:zlib'

import { DEFAULT_RUNTIME_TUNING } from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  applyEncodingPreservingTextReplacements,
  patchIniDocumentText,
  prepareDesktopLaunchIsolation,
  resolveEffectiveCliTuningAndGoalMode,
  zeroInt32InGzipPayload,
} from '../src/index'

describe('m5-2 desktop validation runner isolation, UTF-16LE/INI preservation, and atomic rollback (D5)', () => {
  it('preserves UTF-16LE BOM (FF FE) and UTF-8 BOM when clamping fullscreen and audio volumes in staged save files', () => {
    const originalBody = '(const) %[\r\n "fullScreen" => 1,\r\n "bgm" => (const) %[\r\n  "globalVolume" => 50000\r\n ],\r\n "voicevolume" => 50,\r\n "sevolume" => 80\r\n]\r\n'
    const utf16WithBom = Buffer.concat([
      Buffer.from([0xFF, 0xFE]),
      Buffer.from(originalBody, 'utf16le'),
    ])

    const patched = applyEncodingPreservingTextReplacements(utf16WithBom, [
      { pattern: '("fullScreen"\\s*=>\\s*)\\d+', replacement: '$10' },
      { pattern: '("globalVolume"\\s*=>\\s*)\\d+', replacement: '$10' },
      { pattern: '("(?:voicevolume|sevolume|bgmvolume)"\\s*=>\\s*)\\d+', replacement: '$10' },
    ])

    expect(patched[0]).toBe(0xFF)
    expect(patched[1]).toBe(0xFE)
    const decoded = patched.subarray(2).toString('utf16le')
    expect(decoded).toContain('"fullScreen" => 0')
    expect(decoded).toContain('"globalVolume" => 0')
    expect(decoded).toContain('"voicevolume" => 0')
    expect(decoded).toContain('"sevolume" => 0')
  })

  it('backs up external INI, applies runtime silent/background patches, and atomically restores exact SHA-256 bytes while keeping source dir 0-byte untouched', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m5-2-iso-'))
    try {
      const sourceDir = join(rootTmp, 'protected-user-game')
      const workDir = join(rootTmp, 'isolated-sandbox')
      const iniPath = join(rootTmp, 'emulator-user.ini')

      // Create protected source directory with UTF-16LE config and gzipped binary save state
      const rawPayload = Buffer.alloc(1024, 0)
      rawPayload.writeInt32LE(10, 0) // version 10
      rawPayload.writeInt32LE(0x3F, 512) // enabled sound channels mask
      const compressedSgm = gzipSync(rawPayload)

      rmSync(sourceDir, { recursive: true, force: true })
      const guardPrepTmp = mkdtempSync(join(rootTmp, 'src-'))
      const srcSaveFile = join(guardPrepTmp, 'datasc.ksd')
      const srcSgmFile = join(guardPrepTmp, 'slot-01.sgm')
      writeFileSync(
        srcSaveFile,
        Buffer.concat([Buffer.from([0xFF, 0xFE]), Buffer.from('"fullScreen" => 1\r\n"globalVolume" => 100000\r\n', 'utf16le')]),
      )
      writeFileSync(srcSgmFile, compressedSgm)

      const originalIniText = [
        '[Display]',
        'Scale=2',
        '[Sound]',
        'Enable=1',
        'Volume=100',
        '[preferences]',
        'pauseWhenInactive=1',
      ].join('\r\n')
      writeFileSync(iniPath, originalIniText, 'utf8')
      const preIniSha = createHash('sha256').update(readFileSync(iniPath)).digest('hex')
      const preSaveSha = createHash('sha256').update(readFileSync(srcSaveFile)).digest('hex')
      const preSgmSha = createHash('sha256').update(readFileSync(srcSgmFile)).digest('hex')

      const isolation = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        sourceReadOnlyPaths: [guardPrepTmp],
        stagedFiles: [
          {
            sourcePath: srcSaveFile,
            destRelativePath: 'datasc.ksd',
            textReplacements: [
              { pattern: '("fullScreen"\\s*=>\\s*)\\d+', replacement: '$10' },
              { pattern: '("globalVolume"\\s*=>\\s*)\\d+', replacement: '$10' },
            ],
          },
          {
            sourcePath: srcSgmFile,
            destRelativePath: 'isolated-01.sgm',
            zeroGzipPayloadInt32AtOffset: {
              offset: 512,
              expectedVersionInt32AtZero: 10,
              maxAllowedBitmask: 0x3FF,
            },
          },
        ],
        externalIniGuard: {
          iniPath,
          patchInPlace: true,
          writeIsolatedCopyToRelativePath: 'isolated.ini',
          patches: [
            { section: 'Sound', settings: { Enable: '0', Volume: '0', AudioDevice: 'No Output' } },
            { section: 'preferences', settings: { pauseWhenInactive: '0' } },
            { section: 'General', settings: { StateDir: '{{workDirEscaped}}' } },
          ],
        },
      })

      // During run: in-place INI and isolated INI have silent + pauseWhenInactive=0 settings
      const midIniText = readFileSync(iniPath, 'utf8')
      expect(midIniText).toContain('Enable=0')
      expect(midIniText).toContain('Volume=0')
      expect(midIniText).toContain('pauseWhenInactive=0')

      // Staged isolated `.sgm` has sound mask cleared to 0 while original `.sgm` is untouched
      const stagedSgmPayload = gunzipSync(readFileSync(join(workDir, 'isolated-01.sgm')))
      expect(stagedSgmPayload.readInt32LE(512)).toBe(0)
      expect(gunzipSync(readFileSync(srcSgmFile)).readInt32LE(512)).toBe(0x3F)

      // Rollback & verify atomic restoration
      const receipt = isolation.rollbackAndVerify()
      expect(receipt.iniRestoredExact).toBe(true)
      expect(receipt.iniOriginalSha256).toBe(preIniSha)
      expect(receipt.iniRestoredSha256).toBe(preIniSha)
      expect(receipt.sourceReadOnlyVerified).toBe(true)
      expect(receipt.sourceViolations).toEqual([])

      expect(createHash('sha256').update(readFileSync(srcSaveFile)).digest('hex')).toBe(preSaveSha)
      expect(createHash('sha256').update(readFileSync(srcSgmFile)).digest('hex')).toBe(preSgmSha)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('patches INI sections deterministically and enforces G3-B autonomous -> v3.2 resolution (while preserving explicit v3.1) for desktop runner CLI', () => {
    const patched = patchIniDocumentText('[Sound]\nEnable=1\n', [
      { section: 'Sound', settings: { Enable: '0', Volume: '0' } },
      { section: 'Joypad/1', settings: { Up: 'KP_UP', A: 'KP_HOME' } },
    ])
    expect(patched).toContain('Enable=0')
    expect(patched).toContain('Volume=0')
    expect(patched).toContain('[Joypad/1]')
    expect(patched).toContain('A=KP_HOME')

    const autoResolved = resolveEffectiveCliTuningAndGoalMode({
      profileGoalMode: 'autonomous',
    })
    expect(autoResolved.goalMode).toBe('autonomous')
    expect(autoResolved.runtimeTuning.promptMode).toBe('v3.2')

    const explicitV31 = resolveEffectiveCliTuningAndGoalMode({
      profileGoalMode: 'autonomous',
      tuningArg: '{"promptMode":"v3.1"}',
    })
    expect(explicitV31.runtimeTuning.promptMode).toBe('v3.1')

    expect(() =>
      resolveEffectiveCliTuningAndGoalMode({
        tuningArg: '{"promptMode":"v3.0"}',
        profileGoalMode: 'autonomous',
        loadTuning: () => ({ ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.0' }),
      }),
    ).toThrow(/G3-B/)

    const raw = zeroInt32InGzipPayload(
      gzipSync((() => {
        const b = Buffer.alloc(64, 0)
        b.writeInt32LE(10, 0)
        b.writeInt32LE(7, 24)
        return b
      })()),
      { offset: 24, expectedVersionInt32AtZero: 10 },
    )
    expect(gunzipSync(raw).readInt32LE(24)).toBe(0)
  })

  it('backs up an external user save directory (e.g. Naninovel Saves), zeroes escaped audio volumes during run, deletes temp autosaves, and restores 100% SHA-256 byte-exact originals on rollback', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m6-4-dir-iso-'))
    try {
      const savesDir = join(rootTmp, 'NaninovelData-Saves')
      const workDir = join(rootTmp, 'work-sandbox')
      rmSync(savesDir, { recursive: true, force: true })
      const userSaves = mkdtempSync(join(rootTmp, 'saves-'))

      const save001 = join(userSaves, 'TI_Save001.nson')
      const auto001 = join(userSaves, 'TI_AutoSave001.nson')
      const settingsPath = join(userSaves, 'Settings.json')
      const settingsRaw = '{"objectJsonMap":{"keys":["Naninovel.AudioManager+Settings"],"values":["{\\"MasterVolume\\":1.0,\\"BgmVolume\\":0.5438892245292664,\\"SfxVolume\\":1.0,\\"VoiceVolume\\":1.0,\\"VoiceLocale\\":\\"ja\\"}"]}}'

      writeFileSync(save001, Buffer.from('USER_PRECIOUS_SAVE_001_BYTES', 'utf8'))
      writeFileSync(auto001, Buffer.from('USER_PRECIOUS_AUTOSAVE_001_BYTES', 'utf8'))
      writeFileSync(settingsPath, settingsRaw, 'utf8')

      const preShaSave001 = createHash('sha256').update(readFileSync(save001)).digest('hex')
      const preShaAuto001 = createHash('sha256').update(readFileSync(auto001)).digest('hex')
      const preShaSettings = createHash('sha256').update(readFileSync(settingsPath)).digest('hex')

      const guard = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: userSaves,
          filePatches: [
            {
              relativePath: 'Settings.json',
              textReplacements: [
                {
                  pattern: '(\\\\"(?:MasterVolume|BgmVolume|SfxVolume|VoiceVolume)\\\\"\\s*:\\s*)[0-9.]+',
                  replacement: '$10.0',
                },
              ],
            },
          ],
        },
      })

      // During run: Settings.json has all 4 volumes set to 0.0, and crash-safe disk backup exists
      const midSettings = readFileSync(settingsPath, 'utf8')
      expect(midSettings).toContain('\\"MasterVolume\\":0.0')
      expect(midSettings).toContain('\\"BgmVolume\\":0.0')
      expect(midSettings).toContain('\\"SfxVolume\\":0.0')
      expect(midSettings).toContain('\\"VoiceVolume\\":0.0')
      expect(existsSync(join(workDir, '.external-dir-manifest.json'))).toBe(true)

      // Simulate game mutating AutoSave001 and creating a brand-new AutoSave004 during gameplay
      writeFileSync(auto001, Buffer.from('MUTATED_BY_TEST_RUN_AUTOSAVE', 'utf8'))
      const newTempAutoSave = join(userSaves, 'TI_AutoSave004.nson')
      writeFileSync(newTempAutoSave, Buffer.from('TEMP_NEW_AUTOSAVE_004', 'utf8'))

      const receipt = guard.rollbackAndVerify()
      expect(receipt.dirRestoredExact).toBe(true)
      expect(receipt.dirOriginalFileCount).toBe(3)
      expect(receipt.dirRestoredFileCount).toBe(3)
      expect(receipt.dirDeletedNewFileCount).toBe(1)
      expect(receipt.dirViolations).toEqual([])
      expect(existsSync(newTempAutoSave)).toBe(false)

      expect(createHash('sha256').update(readFileSync(save001)).digest('hex')).toBe(preShaSave001)
      expect(createHash('sha256').update(readFileSync(auto001)).digest('hex')).toBe(preShaAuto001)
      expect(createHash('sha256').update(readFileSync(settingsPath)).digest('hex')).toBe(preShaSettings)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })
})
