import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  resolveActiveModelIdentity,
  resolveKernelGitCommitSync,
  resolveWeightsSha256PrefixSync,
} from '../src'

describe('m2-0 model identity sidecar & Basalt config resolution', () => {
  it('distinguishes Base (.ok sidecar) from SFT (.conversion.json sidecar) weights SHA-256 prefixes and hashes server config', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'airi-model-id-'))
    try {
      const baseWeights = join(dir, 'Qwen4-35B-A3B-NVFP4.basalt')
      writeFileSync(baseWeights, 'base-weights-stub', 'utf8')
      writeFileSync(
        `${baseWeights}.ok`,
        '17  82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371\n',
        'utf8',
      )

      const v42Weights = join(dir, 'Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt')
      writeFileSync(v42Weights, 'v42-weights-stub!', 'utf8')
      writeFileSync(
        `${v42Weights}.conversion.json`,
        JSON.stringify({
          inspection: {
            bytes: 17,
            sha256: 'fd4fd31436f6d819dbc40039e5259d1c51f8c854e6aa1046ed0b10dc522b7a21',
          },
        }),
        'utf8',
      )

      expect(resolveWeightsSha256PrefixSync(baseWeights)).toBe('82d6bdee6ec49ecf')
      expect(resolveWeightsSha256PrefixSync(v42Weights)).toBe('fd4fd31436f6d819')

      const cfgPath = join(dir, 'basalt_config.json')
      writeFileSync(
        cfgPath,
        JSON.stringify({
          version: 2,
          models: [{ model: v42Weights, alias: 'qwen4-35b-a3b' }],
        }),
        'utf8',
      )

      const identity = await resolveActiveModelIdentity({
        baseUrl: 'http://127.0.0.1:59999/v1',
        modelAlias: 'qwen4-35b-a3b',
        basaltConfigPath: cfgPath,
        timeoutMs: 150,
      })

      expect(identity.baseUrl).toBe('http://127.0.0.1:59999/v1')
      expect(identity.modelAlias).toBe('qwen4-35b-a3b')
      expect(identity.weightsPath).toBe(v42Weights)
      expect(identity.weightsSha256Prefix).toBe('fd4fd31436f6d819')
      expect(identity.serverConfigHash).toMatch(/^cfg-[0-9a-f]{12}$/)

      const gitInfo = resolveKernelGitCommitSync()
      expect(gitInfo.sha).toMatch(/^[0-9a-f]{40}$/)
      expect(gitInfo.shortSha).toHaveLength(9)
      expect(gitInfo.label).toBe(gitInfo.dirty ? `${gitInfo.sha}-dirty` : gitInfo.sha)
    }
    finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
