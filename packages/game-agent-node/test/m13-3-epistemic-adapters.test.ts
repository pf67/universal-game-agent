import type { ClientRequest, IncomingMessage } from 'node:http'
import type { RequestOptions } from 'node:https'

import type {
  EpistemicPolicy,
  RegisteredObstacleAffordance,
} from '../../game-agent-core/src/epistemic/epistemic-contracts'
import type { LocalProbeAttemptRecord } from '../../game-agent-core/src/epistemic/epistemic-supervisor'
import type {
  EpistemicDnsLookupFn,
  PinnedHttpsLowLevelResponse,
  PinnedHttpsRequestParams,
  PinnedHttpsTransportFn,
  TrustedVisualFrameRegistry,
} from '../src/epistemic/epistemic-web-and-mentor'

import { Buffer } from 'node:buffer'
import { EventEmitter } from 'node:events'
import { deflateSync, inflateSync } from 'node:zlib'

import { createAgentToolAdapterRegistry } from '@proj-airi/game-agent-core'
import { describe, expect, it, vi } from 'vitest'

import * as v from 'valibot'

import {
  MAX_SKIPPED_REASON_CHARS,
  OpaqueEpistemicToolReceiptSchema,
  resolveEpistemicPolicy,
} from '../../game-agent-core/src/epistemic/epistemic-contracts'
import {
  createEpistemicSupervisorWithAuditor,
  createTrustedObservedEvidenceFromSurface,
} from '../../game-agent-core/src/epistemic/epistemic-supervisor'
import {
  computePngChunkCrc32,
  computeVisualCropBindingDigestFromPng,
  createAutonomousWebEpistemicSearchAdapter,
  createNodePinnedHttpsTransport,
  createOpenAiCompatibleEpistemicMentorAdapter,
  createTrustedVisualFrameRegistry,
  detectAntiBotOrCaptchaGate,
  EPISTEMIC_HARD_MAX_RESPONSE_BYTES,
  extractCleanReadableBodyTextFromHtml,
  IPV4_GLOBAL_UNICAST_POSITIVE_RANGES,
  IPV6_GLOBAL_UNICAST_POSITIVE_RANGES,
  isPublicHttpsEpistemicUrl,
  isPublicRoutableIpAddress,
  parseHtmlTagAttributes,
  parsePublicWebSearchHtmlResults,
  readBoundedUtf8Stream,
  resolveAndValidateAllPublicDnsAddresses,
  sanitizeAndValidateCroppedGamePng,
  sanitizeUrlForTelemetry,
  validatePublicHttpsEpistemicUrl,
} from '../src/epistemic/epistemic-web-and-mentor'

function u32ToIpv4String(u32: number): string {
  return `${(u32 >>> 24) & 0xFF}.${(u32 >>> 16) & 0xFF}.${(u32 >>> 8) & 0xFF}.${u32 & 0xFF}`
}

function bigIntToIpv6String(val: bigint): string {
  const parts: string[] = []
  let cur = val
  for (let i = 0; i < 8; i++) {
    parts.unshift((cur & 0xFFFFn).toString(16))
    cur >>= 16n
  }
  return parts.join(':')
}

function makeLowLevelStreamResponse(
  chunks: readonly (string | Uint8Array)[],
  init: { status?: number, headers?: Record<string, string> } = {},
): { response: PinnedHttpsLowLevelResponse, wasCancelled: () => boolean } {
  let cancelled = false
  let idx = 0
  const normalizedHeaders = new Map<string, string>()
  for (const [k, val] of Object.entries(init.headers ?? {}))
    normalizedHeaders.set(k.toLowerCase(), val)

  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx >= chunks.length) {
        controller.close()
        return
      }
      const next = chunks[idx++]!
      const bytes = typeof next === 'string' ? Buffer.from(next, 'utf8') : next
      controller.enqueue(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength))
    },
    cancel() {
      cancelled = true
    },
  })

  return {
    response: {
      status: init.status ?? 200,
      headers: {
        get: name => normalizedHeaders.get(name.toLowerCase()) ?? null,
      },
      body: stream,
    },
    wasCancelled: () => cancelled,
  }
}

function buildValidCrcPngChunk(typeAscii: string, data: Buffer, crcOverride?: number): Buffer {
  const buf = Buffer.alloc(12 + data.length)
  buf.writeUInt32BE(data.length, 0)
  buf.write(typeAscii, 4, 4, 'ascii')
  data.copy(buf, 8)
  const crc = crcOverride ?? computePngChunkCrc32(typeAscii, data)
  buf.writeUInt32BE(crc >>> 0, 8 + data.length)
  return buf
}

function buildDeterministicRgbScanlines(
  width: number,
  height: number,
  options: { filterByte?: number, pixelSeedOffset?: number } = {},
): Buffer {
  const filterByte = options.filterByte ?? 0
  const seed = options.pixelSeedOffset ?? 0
  const rowStride = 1 + width * 3
  const raw = Buffer.alloc(height * rowStride)
  for (let y = 0; y < height; y++) {
    const rowOffset = y * rowStride
    raw[rowOffset] = filterByte
    for (let x = 0; x < width; x++) {
      const px = rowOffset + 1 + x * 3
      raw[px] = (x * 7 + y * 3 + seed) & 0xFF
      raw[px + 1] = (x * 5 + y * 11 + seed) & 0xFF
      raw[px + 2] = (x * 13 + y * 17 + seed) & 0xFF
    }
  }
  return raw
}

function buildDeterministicRgbaScanlinesFromSeed(
  width: number,
  height: number,
  seed = 0,
): Buffer {
  const rowStride = 1 + width * 4
  const raw = Buffer.alloc(height * rowStride)
  for (let y = 0; y < height; y++) {
    const rowOffset = y * rowStride
    raw[rowOffset] = 0
    for (let x = 0; x < width; x++) {
      const px = rowOffset + 1 + x * 4
      raw[px] = (x * 7 + y * 3 + seed) & 0xFF
      raw[px + 1] = (x * 5 + y * 11 + seed) & 0xFF
      raw[px + 2] = (x * 13 + y * 17 + seed) & 0xFF
      raw[px + 3] = 255
    }
  }
  return raw
}

function buildIndexedPngWithCustomUnusedPalette(params: {
  width: number
  height: number
  unusedPlteTail6Bytes: readonly [number, number, number, number, number, number]
  unusedTrnsTail2Bytes: readonly [number, number]
}): Buffer {
  const sig = Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(params.width, 0)
  ihdr.writeUInt32BE(params.height, 4)
  ihdr[8] = 8 // 8-bit indexed
  ihdr[9] = 3 // colorType 3 (Indexed-color)
  ihdr[10] = 0
  ihdr[11] = 0
  ihdr[12] = 0

  // 4 palette entries: ONLY indices 0 and 1 are referenced by pixels; indices 2 and 3 are unused!
  const plte = Buffer.from([20, 140, 220, 240, 80, 40, ...params.unusedPlteTail6Bytes])
  const trns = Buffer.from([255, 200, ...params.unusedTrnsTail2Bytes])

  const scanlines = Buffer.alloc(params.height * (1 + params.width))
  for (let y = 0; y < params.height; y++) {
    const rowOff = y * (1 + params.width)
    scanlines[rowOff] = 0
    for (let x = 0; x < params.width; x++)
      scanlines[rowOff + 1 + x] = (x + y) & 1 // references ONLY palette indices 0 and 1!
  }

  return Buffer.concat([
    sig,
    buildValidCrcPngChunk('IHDR', ihdr),
    buildValidCrcPngChunk('PLTE', plte),
    buildValidCrcPngChunk('tRNS', trns),
    buildValidCrcPngChunk('IDAT', deflateSync(scanlines, { level: 6 })),
    buildValidCrcPngChunk('IEND', Buffer.alloc(0)),
  ])
}

function buildAuthenticRgbPngWithMetadata(params: {
  width: number
  height: number
  secretAuthorText: string
  colorTypeOverride?: number
  pixelSeedOffset?: number
  idatPayloadOverride?: Buffer
  filterByteOverride?: number
  corruptChunkCrc?: 'tEXt' | 'IDAT'
  extraCriticalChunkBeforeIdat?: { typeAscii: string, data: Buffer }
  extraPlteChunk?: Buffer
  splitNonContiguousIdat?: boolean
}): { pngBuffer: Buffer, expectedScanlines: Buffer, expectedCanonicalRgbaScanlines: Buffer } {
  const sig = Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
  const colorType = params.colorTypeOverride ?? 2
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(params.width, 0)
  ihdr.writeUInt32BE(params.height, 4)
  ihdr[8] = 8
  ihdr[9] = colorType
  ihdr[10] = 0
  ihdr[11] = 0
  ihdr[12] = 0

  const channels = colorType === 0 ? 1 : 3
  const expectedScanlines = channels === 3
    ? buildDeterministicRgbScanlines(params.width, params.height, {
        filterByte: params.filterByteOverride ?? 0,
        pixelSeedOffset: params.pixelSeedOffset ?? 0,
      })
    : Buffer.alloc(params.height * (1 + params.width), 0)

  const compressedIdat = params.idatPayloadOverride ?? deflateSync(expectedScanlines, { level: 6 })
  const textPayload = Buffer.from(`Author\0${params.secretAuthorText}`, 'utf8')
  const exifPayload = Buffer.from('ExifHostMetadataPayload', 'utf8')

  const chunks: Buffer[] = [
    sig,
    buildValidCrcPngChunk('IHDR', ihdr),
  ]

  if (params.extraPlteChunk)
    chunks.push(buildValidCrcPngChunk('PLTE', params.extraPlteChunk))

  if (params.extraCriticalChunkBeforeIdat) {
    chunks.push(
      buildValidCrcPngChunk(
        params.extraCriticalChunkBeforeIdat.typeAscii,
        params.extraCriticalChunkBeforeIdat.data,
      ),
    )
  }

  chunks.push(
    buildValidCrcPngChunk(
      'tEXt',
      textPayload,
      params.corruptChunkCrc === 'tEXt' ? 0xDEADBEEF : undefined,
    ),
  )
  chunks.push(buildValidCrcPngChunk('eXIf', exifPayload))

  if (params.splitNonContiguousIdat && compressedIdat.length >= 4) {
    const mid = Math.floor(compressedIdat.length / 2)
    chunks.push(buildValidCrcPngChunk('IDAT', compressedIdat.subarray(0, mid)))
    chunks.push(buildValidCrcPngChunk('tEXt', Buffer.from('Comment\0InterleavedBetweenIdat', 'utf8')))
    chunks.push(buildValidCrcPngChunk('IDAT', compressedIdat.subarray(mid)))
  }
  else {
    chunks.push(
      buildValidCrcPngChunk(
        'IDAT',
        compressedIdat,
        params.corruptChunkCrc === 'IDAT' ? 0xBADF00D5 : undefined,
      ),
    )
  }

  chunks.push(buildValidCrcPngChunk('IEND', Buffer.alloc(0)))

  const expectedCanonicalRgbaScanlines = buildDeterministicRgbaScanlinesFromSeed(
    params.width,
    params.height,
    params.pixelSeedOffset ?? 0,
  )

  return {
    pngBuffer: Buffer.concat(chunks),
    expectedScanlines,
    expectedCanonicalRgbaScanlines,
  }
}

function extractIdatAndVerifyOutputPngCrcs(pngBuf: Buffer): {
  chunkTypes: string[]
  ihdrColorType: number
  inflatedScanlines: Buffer
} {
  const chunkTypes: string[] = []
  const idatParts: Buffer[] = []
  let ihdrColorType = -1
  let offset = 8
  while (offset < pngBuf.length) {
    const len = pngBuf.readUInt32BE(offset)
    const type = pngBuf.toString('ascii', offset + 4, offset + 8)
    const data = pngBuf.subarray(offset + 8, offset + 8 + len)
    const actualCrc = pngBuf.readUInt32BE(offset + 8 + len)
    expect(actualCrc).toBe(computePngChunkCrc32(type, data))
    chunkTypes.push(type)
    if (type === 'IHDR' && data.length === 13)
      ihdrColorType = data[9]!
    if (type === 'IDAT')
      idatParts.push(data)
    offset += 12 + len
  }
  return {
    chunkTypes,
    ihdrColorType,
    inflatedScanlines: inflateSync(Buffer.concat(idatParts)),
  }
}

const ACTIVE_NODE_POLICY: EpistemicPolicy = resolveEpistemicPolicy({
  mode: 'on_impasse',
  capabilities: ['epistemic.search', 'epistemic.consult'],
  maxConcurrentRequests: 1,
  maxRequestsPerCampaign: 24,
  escalationCooldownSteps: 1,
  permitTtlSteps: 4,
  allowVisualEvidence: true,
  persistVerifiedKnowledge: true,
})

function buildDoorRegisteredAffordances(
  blockedGoalId: string,
  normalizedArgs?: Readonly<Record<string, string | number | boolean>>,
): readonly RegisteredObstacleAffordance[] {
  return [
    {
      affordanceId: 'aff_unseal_door_b',
      blockedGoalId,
      probeContract: {
        actionOp: 'click',
        targetNameIncludes: 'DoorMechanismB',
        ...(normalizedArgs ? { normalizedArgs } : {}),
      },
      preconditions: [{ kind: 'element_present', nameIncludes: 'DoorMechanismB' }],
      expectedObservableSignal: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
      ],
      estimatedStepsToVerificationPoint: 4,
      maximumProbes: 2,
    },
  ]
}

function buildExhaustedProbeRecords(
  supervisor: ReturnType<typeof createEpistemicSupervisorWithAuditor>['supervisor'],
  goalId: string,
  stepIndex: number,
  tlId: string,
  epoch: number,
): LocalProbeAttemptRecord[] {
  const s0 = Math.max(supervisor.sandbox.getWorldlineStep(), Math.max(0, stepIndex - 1))
  const records: LocalProbeAttemptRecord[] = [
    {
      attemptId: `att-1-${goalId}-${stepIndex}`,
      probeSignature: 'click:DoorMechanismB:handle',
      targetObstacleId: goalId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex: s0,
      outcome: 'contradicted',
    },
    {
      attemptId: `att-2-${goalId}-${stepIndex}`,
      probeSignature: 'push:DoorMechanismB:frame',
      targetObstacleId: goalId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex,
      outcome: 'contradicted',
    },
  ]
  return records.map(r => supervisor.sandbox.recordTrustedLocalProbeAttempt(r))
}

function issueTestPermit(params: {
  supervisor: ReturnType<typeof createEpistemicSupervisorWithAuditor>['supervisor']
  requestId: string
  stepIndex: number
  goalId?: string
  capability?: 'epistemic.search' | 'epistemic.consult'
  policy?: EpistemicPolicy
  withRegisteredAffordances?: boolean
  affordanceNormalizedArgs?: Readonly<Record<string, string | number | boolean>>
  visualCropDigest?: string
}) {
  const goalId = params.goalId ?? `goal_${params.requestId}`
  const obsId = `obs:step-${params.stepIndex}-${params.requestId}`
  const tlId = params.supervisor.sandbox.getTimelineId()
  const epoch = params.supervisor.sandbox.getTimelineEpoch()
  const obsRecord = createTrustedObservedEvidenceFromSurface(
    {
      observationId: `raw-${params.stepIndex}-${params.requestId}`,
      surfaceHash: `hash-${params.stepIndex}-${params.requestId}`,
      title: 'GameAlpha',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'DoorMechanismB',
          disabled: false,
          bbox: { x: 40, y: 40, width: 120, height: 48 },
        },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [obsId],
    },
    {
      evidenceId: obsId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex: params.stepIndex,
      obstacleContextTag: goalId,
    },
  )

  const wantsConsult = params.capability === 'epistemic.consult'
  const issued = params.supervisor.authorizeAndIssuePermit({
    requestId: params.requestId,
    escalation: {
      stepIndex: params.stepIndex,
      policy: params.policy ?? ACTIVE_NODE_POLICY,
      blockedGoalId: goalId,
      isGoalBlocked: true,
      category: wantsConsult ? 'perception_failure' : 'unknown_mechanic',
      requiresVisualConsultation: wantsConsult,
      hasMentorAdapter: wantsConsult,
      unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
      evidenceRefs: [obsId],
      observedEvidenceById: { [obsId]: obsRecord },
      attemptedLocalProbes: buildExhaustedProbeRecords(params.supervisor, goalId, params.stepIndex, tlId, epoch),
      registeredAffordances: params.withRegisteredAffordances !== false
        ? buildDoorRegisteredAffordances(goalId, params.affordanceNormalizedArgs)
        : [],
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
      localMrsExhausted: true,
    },
    candidateTerms: [
      { text: 'GameAlpha', origin: 'observed_title', evidenceRefs: [obsId], confidence: 0.99 },
      { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [obsId], confidence: 0.96 },
      { text: 'EmblemKey', origin: 'observed_dialogue', evidenceRefs: [obsId], confidence: 0.93 },
    ],
    currentObservationRefs: [obsId],
    ...(params.visualCropDigest ? { visualCropDigest: params.visualCropDigest } : {}),
  })

  if (!issued.queryResult?.ok || !issued.queryResult.permit || !issued.queryResult.request) {
    throw new Error(
      `Failed to issue test permit: ${issued.escalationDecision.rejectionReason ?? issued.queryResult?.failureReason}`,
    )
  }

  return {
    permit: issued.queryResult.permit,
    request: issued.queryResult.request,
    obsId,
    goalId,
  }
}

describe('m13-3-r4 node positive-allowlist IP/DNS transport, cross-step async slot settlement, balanced DOM anti-bot, SHA-256 pixel provenance, and mentor affordance isolation', () => {
  it('enforces P0-03 positive-allowlist Global Unicast IPv4/IPv6 interval tables with exhaustive boundary checks across all IANA special ranges', async () => {
    // 1. Audit EVERY positive IPv4 interval: strictly sorted, disjoint, interior endpoints accepted, exterior neighbor (`min - 1`, `max + 1`) rejected!
    expect(IPV4_GLOBAL_UNICAST_POSITIVE_RANGES.length).toBeGreaterThanOrEqual(16)
    for (let i = 0; i < IPV4_GLOBAL_UNICAST_POSITIVE_RANGES.length; i++) {
      const [minU32, maxU32] = IPV4_GLOBAL_UNICAST_POSITIVE_RANGES[i]!
      expect(minU32).toBeLessThanOrEqual(maxU32)
      if (i > 0)
        expect(minU32).toBeGreaterThan(IPV4_GLOBAL_UNICAST_POSITIVE_RANGES[i - 1]![1] + 1)

      expect(isPublicRoutableIpAddress(u32ToIpv4String(minU32), 4)).toBe(true)
      expect(isPublicRoutableIpAddress(u32ToIpv4String(maxU32), 4)).toBe(true)
      if (minU32 > 0)
        expect(isPublicRoutableIpAddress(u32ToIpv4String(minU32 - 1), 4)).toBe(false)
      if (maxU32 < 0xFFFFFFFF)
        expect(isPublicRoutableIpAddress(u32ToIpv4String((maxU32 + 1) >>> 0), 4)).toBe(false)
    }

    // 2. Audit EVERY positive IPv6 RIR Global Unicast interval: strictly sorted, disjoint, interior endpoints accepted, exterior neighbors rejected!
    expect(IPV6_GLOBAL_UNICAST_POSITIVE_RANGES).toHaveLength(14)
    for (let i = 0; i < IPV6_GLOBAL_UNICAST_POSITIVE_RANGES.length; i++) {
      const [minBig, maxBig] = IPV6_GLOBAL_UNICAST_POSITIVE_RANGES[i]!
      expect(minBig <= maxBig).toBe(true)
      if (i > 0)
        expect(minBig > IPV6_GLOBAL_UNICAST_POSITIVE_RANGES[i - 1]![1] + 1n).toBe(true)

      expect(isPublicRoutableIpAddress(bigIntToIpv6String(minBig), 6)).toBe(true)
      expect(isPublicRoutableIpAddress(bigIntToIpv6String(maxBig), 6)).toBe(true)
      expect(isPublicRoutableIpAddress(bigIntToIpv6String(minBig - 1n), 6)).toBe(false)
      expect(isPublicRoutableIpAddress(bigIntToIpv6String(maxBig + 1n), 6)).toBe(false)
    }

    // 3. Production-independent hardcoded IPv6 test vectors covering EVERY unassigned internal hole between RIR blocks (`P0-03`)!
    const independentUnassignedIpv6Holes = [
      '2001:1000::1',
      '2001:11ff:ffff::1',
      '2001:3c00::1',
      '2001:6000::1',
      '2001:c000::1',
      '2003:4000::1',
      '2100::1',
      '2200::1',
      '23ff:ffff::1',
      '2410::1',
      '2500::1',
      '2610:200::1',
      '2620:200::1',
      '2640::1',
      '2700::1',
      '2810::1',
      '2900::1',
      '2a20::1',
      '2b00::1',
      '2c10::1',
      '2d00::1',
      '2f00::1',
    ]
    for (const unassignedV6 of independentUnassignedIpv6Holes) {
      expect(isPublicRoutableIpAddress(unassignedV6, 6), `Expected default-deny on unassigned hole ${unassignedV6}`).toBe(false)
      expect(isPublicHttpsEpistemicUrl(`https://[${unassignedV6}]/guide`), `Expected URL block on [${unassignedV6}]`).toBe(false)
    }

    const independentAllocatedRirIpv6Vectors = [
      '2001:200::1',
      '2001:4860:4860::8888',
      '2003:100::1',
      '2400:cb00::1',
      '2606:2800:220:1:248:1893:25c8:1946',
      '2610:100::1',
      '2620:fe::fe',
      '2630:10::1',
      '2800:3f0::1',
      '2a00:1450:4001::1',
      '2a10:100::1',
      '2c0f:f248::1',
    ]
    for (const allocatedV6 of independentAllocatedRirIpv6Vectors)
      expect(isPublicRoutableIpAddress(allocatedV6, 6), `Expected allow on allocated RIR ${allocatedV6}`).toBe(true)

    const disallowedUrls = [
      'http://guides.example.org/walkthrough',
      'file:///etc/passwd',
      'ftp://guides.example.org/file.txt',
      'https://user:secret@guides.example.org/guide',
      'https://localhost/guide',
      'https://sub.localhost/guide',
      'https://intranet/guide',
      'https://service.local/guide',
      'https://nas.home.arpa/guide',
      'https://127.0.0.1/guide',
      'https://10.0.0.1/guide',
      'https://172.16.0.1/guide',
      'https://172.31.255.255/guide',
      'https://192.168.1.1/guide',
      'https://169.254.169.254/latest/meta-data',
      'https://100.64.0.1/cgnat',
      'https://0.0.0.0/this-net',
      'https://192.0.0.1/ietf-proto',
      'https://192.0.2.10/doc-net-1',
      'https://192.88.99.1/6to4-relay',
      'https://198.18.0.1/benchmark',
      'https://198.19.255.254/benchmark-end',
      'https://198.51.100.5/doc-net-2',
      'https://203.0.113.9/doc-net-3',
      'https://224.0.0.1/multicast',
      'https://240.0.0.1/reserved',
      'https://255.255.255.255/broadcast',
      'https://[::]/unspecified',
      'https://[::1]/loopback',
      'https://[::127.0.0.1]/deprecated-v4-compat-loopback',
      'https://[::93.184.216.34]/deprecated-v4-compat-public',
      'https://[fe80::1]/link-local',
      'https://[fe80::1%25eth0]/zone-index',
      'https://[fc00::1]/ula-fc',
      'https://[fd12:3456:789a::1]/ula-fd',
      'https://[ff02::1]/multicast-v6',
      'https://[100::1]/discard-only',
      'https://[5f00::1]/srv6-sid',
      'https://[64:ff9b::127.0.0.1]/nat64-well-known',
      'https://[64:ff9b:1::1]/nat64-local',
      'https://[::ffff:127.0.0.1]/v4-mapped-loopback',
      'https://[::ffff:93.184.216.34]/v4-mapped-public',
      'https://[2000::1]/ietf-unallocated-reserved',
      'https://[2001::1]/teredo',
      'https://[2001:2::1]/benchmarking-v6',
      'https://[2001:3::1]/amt-v6',
      'https://[2001:4:112::1]/as112-v6',
      'https://[2001:10::1]/orchid-v1',
      'https://[2001:20::1]/orchid-v2',
      'https://[2001:30::1]/drip-v6',
      'https://[2001:1ff::1]/ietf-protocol-assignments',
      'https://[2001:db8::1]/rfc3849-doc',
      'https://[2002:5db8:d822::1]/6to4-public-embed',
      'https://[2620:4f:8000::1]/direct-as112',
      'https://[2e00::1]/ietf-reserved-2e00',
      'https://[3ffe::1]/deprecated-6bone',
      'https://[3fff::1]/rfc9637-doc-start',
      'https://[3fff:0fff::1]/rfc9637-doc-end',
    ]

    for (const badUrl of disallowedUrls)
      expect(isPublicHttpsEpistemicUrl(badUrl), `Expected SSRF block on ${badUrl}`).toBe(false)

    expect(isPublicRoutableIpAddress('93.184.216.34', 4)).toBe(true)
    expect(isPublicRoutableIpAddress('2606:2800:220:1:248:1893:25c8:1946', 6)).toBe(true)
    expect(isPublicRoutableIpAddress('2001:4860:4860::8888', 6)).toBe(true)
    expect(validatePublicHttpsEpistemicUrl('https://html.duckduckgo.com/html/?q=GameAlpha').ok).toBe(true)

    // `P2-C` (`N:832, 867, 1208-1215`): DNS validation canonicalizes compressed IPv6 literals BEFORE freezing & passing to injected `pinnedTransportImpl`!
    const validDnsTarget = validatePublicHttpsEpistemicUrl('https://guide.example.org/door')
    expect(validDnsTarget.ok).toBe(true)
    if (validDnsTarget.ok) {
      const dnsCanon = await resolveAndValidateAllPublicDnsAddresses(
        validDnsTarget,
        async () => [{ address: '2001:4860:4860::8888', family: 6 }],
      )
      expect(dnsCanon.ok).toBe(true)
      if (dnsCanon.ok) {
        expect(dnsCanon.pinnedAddress.address).toBe('2001:4860:4860:0000:0000:0000:0000:8888')
        expect(dnsCanon.approvedAddresses[0]?.address).toBe('2001:4860:4860:0000:0000:0000:0000:8888')
      }
    }
    const literalV6Url = validatePublicHttpsEpistemicUrl('https://[2001:4860:4860::8888]/door')
    expect(literalV6Url.ok).toBe(true)
    if (literalV6Url.ok)
      expect(literalV6Url.literalIp?.address).toBe('2001:4860:4860:0000:0000:0000:0000:8888')
  })

  it('verifies createNodePinnedHttpsTransport enforces URL/hostname/IP-literal consistency, pinned lookup, SNI, and checkServerIdentity', async () => {
    let capturedOptions: RequestOptions | undefined

    const mockHttpsRequest = vi.fn((options: RequestOptions, callback?: (res: IncomingMessage) => void) => {
      capturedOptions = options
      const reqEmitter = new EventEmitter() as ClientRequest
      reqEmitter.write = vi.fn(() => true)
      reqEmitter.destroy = vi.fn(() => reqEmitter)
      reqEmitter.end = vi.fn(() => {
        const resEmitter = new EventEmitter() as IncomingMessage
        resEmitter.statusCode = 200
        resEmitter.headers = { 'content-type': 'text/html; charset=utf-8' }
        resEmitter.destroy = vi.fn(() => resEmitter)
        callback?.(resEmitter)
        resEmitter.emit('data', Buffer.from('<html><body>Pinned TLS OK</body></html>', 'utf8'))
        resEmitter.emit('end')
        return reqEmitter
      })
      return reqEmitter
    }) as unknown as typeof import('node:https').request

    const transport = createNodePinnedHttpsTransport({
      httpsRequestImpl: mockHttpsRequest,
    })

    // 1. Mismatched `url.hostname` vs `originalHostname` MUST reject before `https.request`!
    await expect(
      transport({
        url: new URL('https://clean-guide.example.org/door-b'),
        originalHostname: 'different-host.example.org',
        pinnedAddress: { address: '93.184.216.35', family: 4 },
        approvedAddresses: [{ address: '93.184.216.35', family: 4 }],
        method: 'GET',
        headers: { accept: 'text/html' },
        timeoutMs: 5_000,
      }),
    ).rejects.toThrow('transport_hostname_mismatch')
    expect(mockHttpsRequest).not.toHaveBeenCalled()

    // 2. IP literal URL (`https://93.184.216.34/door-b` or IPv6 literal) with a DIFFERENT public `pinnedAddress` MUST reject!
    await expect(
      transport({
        url: new URL('https://93.184.216.34/door-b'),
        originalHostname: '93.184.216.34',
        pinnedAddress: { address: '93.184.216.35', family: 4 },
        approvedAddresses: [{ address: '93.184.216.35', family: 4 }],
        method: 'GET',
        headers: { accept: 'text/html' },
        timeoutMs: 5_000,
      }),
    ).rejects.toThrow('transport_ip_literal_pin_mismatch')
    expect(mockHttpsRequest).not.toHaveBeenCalled()

    await expect(
      transport({
        url: new URL('https://[2606:2800:220:1:248:1893:25c8:1946]/door-b'),
        originalHostname: '2606:2800:220:1:248:1893:25c8:1946',
        pinnedAddress: { address: '2001:4860:4860::8888', family: 6 },
        approvedAddresses: [{ address: '2001:4860:4860::8888', family: 6 }],
        method: 'GET',
        headers: { accept: 'text/html' },
        timeoutMs: 5_000,
      }),
    ).rejects.toThrow('transport_ip_literal_pin_mismatch')
    expect(mockHttpsRequest).not.toHaveBeenCalled()

    // 3. Pinned IP outside `approvedAddresses` or non-public IP MUST reject before `https.request`!
    await expect(
      transport({
        url: new URL('https://clean-guide.example.org/door-b'),
        originalHostname: 'clean-guide.example.org',
        pinnedAddress: { address: '93.184.216.99', family: 4 },
        approvedAddresses: [{ address: '93.184.216.35', family: 4 }],
        method: 'GET',
        headers: { accept: 'text/html' },
        timeoutMs: 5_000,
      }),
    ).rejects.toThrow('pinned_address_not_in_approved_public_set')
    expect(mockHttpsRequest).not.toHaveBeenCalled()

    // 4. Domain request passes SNI `servername`, `checkServerIdentity`, `agent: false`, and pinned `lookup`
    const res = await transport({
      url: new URL('https://clean-guide.example.org/door-b?part=1'),
      originalHostname: 'clean-guide.example.org',
      pinnedAddress: { address: '93.184.216.35', family: 4 },
      approvedAddresses: [
        { address: '93.184.216.35', family: 4 },
        { address: '2606:2800:220:1:248:1893:25c8:1946', family: 6 },
      ],
      method: 'GET',
      headers: { accept: 'text/html' },
      timeoutMs: 5_000,
    })

    expect(mockHttpsRequest).toHaveBeenCalledTimes(1)
    expect(capturedOptions!.agent).toBe(false)
    expect(capturedOptions!.rejectUnauthorized).toBe(true)
    expect(capturedOptions!.hostname).toBe('clean-guide.example.org')
    expect((capturedOptions as RequestOptions & { servername?: string }).servername).toBe('clean-guide.example.org')
    expect(typeof (capturedOptions as RequestOptions & { checkServerIdentity?: unknown }).checkServerIdentity).toBe('function')

    let allModeResult: unknown
    capturedOptions!.lookup!('attacker-rebind.example.org', { all: true }, (_err, addresses) => {
      allModeResult = addresses
    })
    expect(allModeResult).toEqual([{ address: '93.184.216.35', family: 4 }])

    let singleAddr = ''
    let singleFamily = 0
    capturedOptions!.lookup!('attacker-rebind.example.org', {}, (_err, address, family) => {
      singleAddr = address as string
      singleFamily = family as number
    })
    expect(singleAddr).toBe('93.184.216.35')
    expect(singleFamily).toBe(4)

    const bodyRead = await readBoundedUtf8Stream(res, 4096)
    expect(bodyRead.ok).toBe(true)

    // 5. Consistent public IPv4 literal URL also enforces `checkServerIdentity` (without invalid IP SNI `servername`)
    await transport({
      url: new URL('https://93.184.216.34/literal-ok'),
      originalHostname: '93.184.216.34',
      pinnedAddress: { address: '93.184.216.34', family: 4 },
      approvedAddresses: [{ address: '93.184.216.34', family: 4 }],
      method: 'GET',
      headers: { accept: 'text/html' },
      timeoutMs: 5_000,
    })
    expect(mockHttpsRequest).toHaveBeenCalledTimes(2)
    expect((capturedOptions as RequestOptions & { servername?: string }).servername).toBeUndefined()
    expect(typeof (capturedOptions as RequestOptions & { checkServerIdentity?: unknown }).checkServerIdentity).toBe('function')
  })

  it('enforces P0-03 DNS all-address validation, hop-by-hop redirect re-pinning, and registeredAffordances candidate compilation', async () => {
    const { supervisor } = createEpistemicSupervisorWithAuditor({ initialTimelineEpoch: 1, initialStep: 10 })
    const transportCalls: Array<{ hostname: string, pinnedIp: string, path: string }> = []

    const poisonedDns: EpistemicDnsLookupFn = vi.fn<EpistemicDnsLookupFn>(async () => [
      { address: '2606:2800:220:1:248:1893:25c8:1946', family: 6 },
      { address: '3fff::1', family: 6 },
    ])
    const zeroCallTransport: PinnedHttpsTransportFn = vi.fn(async () => {
      throw new Error('Transport must NEVER be called when any DNS address is non-public!')
    })

    const poisonedAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: poisonedDns,
      pinnedTransportImpl: zeroCallTransport,
    })

    const p1 = issueTestPermit({ supervisor, requestId: 'req-dns-poison', stepIndex: 10 })
    const poisonedRes = await poisonedAdapter.search({
      permit: p1.permit,
      request: p1.request,
      currentStep: 10,
    })
    expect(v.safeParse(OpaqueEpistemicToolReceiptSchema, poisonedRes.receipt).success).toBe(true)
    expect(poisonedRes.receipt.status).toBe('skipped')
    expect(poisonedRes.receipt.skippedReason).toContain('ssrf_dns_blocked:dns_resolved_non_public_ip')
    expect(zeroCallTransport).not.toHaveBeenCalled()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const hopDns: EpistemicDnsLookupFn = vi.fn<EpistemicDnsLookupFn>(async (hostname: string) => {
      if (hostname === 'html.duckduckgo.com')
        return [{ address: '40.114.177.156', family: 4 }]
      if (hostname === 'jump.example.org')
        return [{ address: '93.184.216.34', family: 4 }]
      if (hostname === 'rebinding-target.example.org')
        return [{ address: '10.0.0.8', family: 4 }]
      if (hostname === 'clean-guide.example.org')
        return [{ address: '93.184.216.35', family: 4 }]
      throw new Error(`Unexpected DNS lookup: ${hostname}`)
    })

    const mockPinnedTransport: PinnedHttpsTransportFn = vi.fn(async (reqParams: PinnedHttpsRequestParams) => {
      transportCalls.push({
        hostname: reqParams.originalHostname,
        pinnedIp: reqParams.pinnedAddress.address,
        path: reqParams.url.pathname,
      })

      if (reqParams.originalHostname === 'html.duckduckgo.com') {
        const html = `
          <html><body><div class="results">
            <div class="result">
              <a class="result__a" href="https://jump.example.org/step1">Redirecting Guide</a>
            </div>
            <div class="result">
              <a class="result__a" href="https://clean-guide.example.org/door-b">Clean Guide</a>
              <div class="result__snippet">Use EmblemKey on DoorMechanismB.</div>
            </div>
          </div></body></html>
        `
        return makeLowLevelStreamResponse([html]).response
      }

      if (reqParams.originalHostname === 'jump.example.org') {
        return makeLowLevelStreamResponse([], {
          status: 302,
          headers: { location: 'https://rebinding-target.example.org/internal' },
        }).response
      }

      if (reqParams.originalHostname === 'clean-guide.example.org') {
        return makeLowLevelStreamResponse([
          '<html><body><p>Use EmblemKey on DoorMechanismB in GameAlpha to unseal the lock.</p></body></html>',
        ]).response
      }

      throw new Error(`Unexpected transport call to ${reqParams.originalHostname}`)
    })

    const pinnedAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: hopDns,
      pinnedTransportImpl: mockPinnedTransport,
    })

    const p3 = issueTestPermit({
      supervisor,
      requestId: 'req-hop-pin',
      stepIndex: 15,
      withRegisteredAffordances: true,
    })
    const hopOutcome = await pinnedAdapter.search({
      permit: p3.permit,
      request: p3.request,
      currentStep: 15,
    })

    expect(transportCalls).toEqual([
      { hostname: 'html.duckduckgo.com', pinnedIp: '40.114.177.156', path: '/html/' },
      { hostname: 'jump.example.org', pinnedIp: '93.184.216.34', path: '/step1' },
      { hostname: 'clean-guide.example.org', pinnedIp: '93.184.216.35', path: '/door-b' },
    ])
    expect(hopOutcome.telemetry.skippedUrls[0]!.reason).toContain('ssrf_redirect_dns_blocked:dns_resolved_non_public_ip')
    expect(hopOutcome.telemetry.sanitizedSearchEndpointUrl).toBe('https://html.duckduckgo.com/html/')
    expect(JSON.stringify(hopOutcome.telemetry)).not.toContain('EmblemKey')
    expect(hopOutcome.receipt.status).toBe('hypothesis_available')
    expect(hopOutcome.receipt.hypothesisIds).toHaveLength(1)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces P1-06 & P0-01 zero concurrency-slot leak when trustedStep advances during async Web & Mentor wait, blocks mid-flight replay interference, cleans up malformed tool inputs, and blocks replay across search/consult/execute/inspect', async () => {
    const { supervisor } = createEpistemicSupervisorWithAuditor({ initialTimelineEpoch: 1, initialStep: 20 })

    // 1. Cross-step async Web wait: `trustedStep` advances 20 -> 22 while HTTP is in flight -> delivers cleanly & slot drops to 0!
    const crossStepWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          // Runtime advances authoritative step clock during network wait!
          supervisor.sandbox.advanceTrustedStep(supervisor.sandbox.getTrustedStep() + 1)
          const html = `
            <html><body>
              <div class="result">
                <a class="result__a" href="https://clean-guide.example.org/door-b">Door B Guide</a>
                <div class="result__snippet">Use EmblemKey on DoorMechanismB in GameAlpha.</div>
              </div>
            </body></html>
          `
          return makeLowLevelStreamResponse([html]).response
        }
        supervisor.sandbox.advanceTrustedStep(supervisor.sandbox.getTrustedStep() + 1)
        return makeLowLevelStreamResponse([
          '<html><body><p>Use EmblemKey on DoorMechanismB in GameAlpha to open it.</p></body></html>',
        ]).response
      }),
    })

    const pCrossWeb = issueTestPermit({
      supervisor,
      requestId: 'req-cross-step-web',
      stepIndex: 20,
      withRegisteredAffordances: true,
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    const crossWebRes = await crossStepWeb.search({
      permit: pCrossWeb.permit,
      request: pCrossWeb.request,
      currentStep: 20,
    })
    expect(crossWebRes.receipt.status).toBe('hypothesis_available')
    expect(crossWebRes.receipt.hypothesisIds).toHaveLength(1)
    expect(supervisor.sandbox.getHypothesis(crossWebRes.receipt.hypothesisIds[0]!)?.createdAtStep).toBe(22)
    // Concurrency slot MUST be 0 so subsequent requests under `maxConcurrentRequests: 1` are NOT wedged!
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 2. Cross-step async Mentor wait + concurrent mid-flight replay attempt (`executionToken` prevents replay from killing in-flight owner!)
    let concurrentReplayResult: Awaited<ReturnType<NonNullable<ReturnType<typeof createOpenAiCompatibleEpistemicMentorAdapter>>['consult']>> | undefined
    const mentorHolder: { current?: NonNullable<ReturnType<typeof createOpenAiCompatibleEpistemicMentorAdapter>> } = {}
    const pCrossMentor = issueTestPermit({
      supervisor,
      requestId: 'req-cross-step-mentor',
      stepIndex: 24,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })

    const mentorRef = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-mentor-cross-step-123456',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        // Runtime advances clock (+2 steps) AND a duplicate replay call fires mid-flight!
        supervisor.sandbox.advanceTrustedStep(supervisor.sandbox.getTrustedStep() + 2)
        if (mentorHolder.current && !concurrentReplayResult) {
          concurrentReplayResult = await mentorHolder.current.consult({
            permit: pCrossMentor.permit,
            request: pCrossMentor.request,
          })
        }

        return makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    hypotheses: [
                      {
                        claim: 'Use EmblemKey on DoorMechanismB.',
                        proposedProbe: 'Click DoorMechanismB',
                        probeContract: { actionOp: 'click', targetNameIncludes: 'DoorMechanismB' },
                        preconditions: [{ kind: 'element_present', nameIncludes: 'DoorMechanismB' }],
                        expectedObservableSignal: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
                        ],
                        falsificationSignals: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
                        ],
                        estimatedStepsToVerificationPoint: 4,
                        maximumProbes: 2,
                      },
                    ],
                  }),
                },
              },
            ],
          }),
        ]).response
      }),
    })!
    mentorHolder.current = mentorRef

    const crossMentorRes = await mentorRef.consult({
      permit: pCrossMentor.permit,
      request: pCrossMentor.request,
      currentStep: 24,
    })
    // Mid-flight replay was rejected WITHOUT disrupting the legitimate in-flight owner!
    expect(concurrentReplayResult?.receipt.status).toBe('skipped')
    expect(concurrentReplayResult?.skippedReason).toBe('permit_rejected:permit_already_consumed_or_revoked')
    // Legitimate owner delivered its hypothesis at step 26 AND released concurrency slot to 0!
    expect(crossMentorRes.receipt.status).toBe('hypothesis_available')
    expect(crossMentorRes.receipt.hypothesisIds).toHaveLength(1)
    expect(supervisor.sandbox.getHypothesis(crossMentorRes.receipt.hypothesisIds[0]!)?.createdAtStep).toBe(26)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3. Malformed tool input (INCLUDING corrupt/mismatched `requestId`!) across ALL 4 entry points:
    // Web `.execute()`, Web `.inspect()`, Mentor `.execute()`, and Mentor `.inspect()` MUST ALL release the unconsumed permit slot (`P1-06`, `P2-B` `NT L862`)!
    const pMalWebExec = issueTestPermit({ supervisor, requestId: 'req-malformed-web-exec', stepIndex: 27 })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    const malformedWebPrepared = crossStepWeb.prepare({
      transactionId: 'tx-malformed-web',
      capability: 'tool.execute:epistemic.search',
      input: {
        permit: pMalWebExec.permit,
        request: { requestId: 'WRONG_CORRUPT_REQ_ID_1', invalidFieldOnly: true },
      },
      evidenceRefs: [pMalWebExec.obsId],
    })
    await expect(crossStepWeb.execute(malformedWebPrepared)).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pMalWebInsp = issueTestPermit({ supervisor, requestId: 'req-malformed-web-insp', stepIndex: 28 })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      crossStepWeb.inspect({
        requestId: 'insp-malformed-web',
        capability: 'tool.inspect:epistemic.search',
        input: {
          permit: pMalWebInsp.permit,
          request: { requestId: 'WRONG_CORRUPT_REQ_ID_2', invalidFieldOnly: true },
        },
        evidenceRefs: [pMalWebInsp.obsId],
      }),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pMalMentorExec = issueTestPermit({
      supervisor,
      requestId: 'req-malformed-mentor-exec',
      stepIndex: 29,
      capability: 'epistemic.consult',
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    const malformedMentorPrepared = mentorRef.prepare({
      transactionId: 'tx-malformed-mentor',
      capability: 'tool.execute:epistemic.consult',
      input: {
        permit: pMalMentorExec.permit,
        request: { requestId: 'WRONG_CORRUPT_REQ_ID_3', invalidFieldOnly: true },
      },
      evidenceRefs: [pMalMentorExec.obsId],
    })
    await expect(mentorRef.execute(malformedMentorPrepared)).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pMalMentorInsp = issueTestPermit({
      supervisor,
      requestId: 'req-malformed-mentor-insp',
      stepIndex: 30,
      capability: 'epistemic.consult',
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      mentorRef.inspect({
        requestId: 'insp-malformed-mentor',
        capability: 'tool.inspect:epistemic.consult',
        input: {
          permit: pMalMentorInsp.permit,
          request: { requestId: 'WRONG_CORRUPT_REQ_ID_4', invalidFieldOnly: true },
        },
        evidenceRefs: [pMalMentorInsp.obsId],
      }),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3b. `P1-06` R6 (`N:1966-1976`): Malformed/missing outer `permit` object (`{}` or `{ permitId: 'CORRUPT_ID' }`)
    // while `request` retains valid `{ permitId, requestId }` MUST ALSO release the unconsumed concurrency slot to `0`!
    const pMissingOuterWeb = issueTestPermit({ supervisor, requestId: 'req-missing-outer-permit-web', stepIndex: 30 })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      crossStepWeb.execute(
        crossStepWeb.prepare({
          transactionId: 'tx-missing-outer-permit-web',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: {},
            request: pMissingOuterWeb.request,
          },
          evidenceRefs: [pMissingOuterWeb.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pCorruptOuterMentor = issueTestPermit({
      supervisor,
      requestId: 'req-corrupt-outer-permit-mentor',
      stepIndex: 30,
      capability: 'epistemic.consult',
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      mentorRef.inspect({
        requestId: 'insp-corrupt-outer-permit-mentor',
        capability: 'tool.inspect:epistemic.consult',
        input: {
          permit: { permitId: 'CORRUPT_OUTER_PERMIT_ID' },
          request: pCorruptOuterMentor.request,
        },
        evidenceRefs: [pCorruptOuterMentor.obsId],
      }),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3c. `P1-06` R7 Cross-Slot Protection in Node Adapters (`N2022-2038, 2586-2604, 4134-4152`):
    // When two real unconsumed permits `pSlotA` & `pSlotB` coexist (`maxConcurrentRequests: 2`),
    // a malformed tool call on `pSlotB.request` whose outer `permit.permitId` was corrupted to `pSlotA.permit.permitId`
    // MUST release `pSlotB` ONLY while keeping `pSlotA` 100% intact and executable!
    const twoSlotNodePolicy: EpistemicPolicy = { ...ACTIVE_NODE_POLICY, maxConcurrentRequests: 2 }
    const pSlotA = issueTestPermit({
      supervisor,
      requestId: 'req-r7-cross-slot-a',
      stepIndex: 30,
      policy: twoSlotNodePolicy,
    })
    const pSlotB = issueTestPermit({
      supervisor,
      requestId: 'req-r7-cross-slot-b',
      stepIndex: 30,
      policy: twoSlotNodePolicy,
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(2)

    await expect(
      crossStepWeb.execute(
        crossStepWeb.prepare({
          transactionId: 'tx-r7-cross-slot-b-corrupt-outer',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: { permitId: pSlotA.permit.permitId },
            request: pSlotB.request,
          },
          evidenceRefs: [pSlotB.obsId],
        }),
      ),
    ).rejects.toThrow()
    // `pSlotB` was cleaned up while `pSlotA` is STILL alive (`activeConcurrencyCount === 1`)!
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    const pSlotADispatch = await crossStepWeb.execute(
      crossStepWeb.prepare({
        transactionId: 'tx-r7-cross-slot-a-valid',
        capability: 'tool.execute:epistemic.search',
        input: {
          permit: pSlotA.permit,
          request: pSlotA.request,
          currentStep: 30,
        },
        evidenceRefs: [pSlotA.obsId],
      }),
    )
    expect(pSlotADispatch.status).toBe('dispatched')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Referencing already-settled `pSlotA.permit.permitId` on a new unconsumed `pSlotC` also cleans up `pSlotC` to `0`!
    const pSlotC = issueTestPermit({
      supervisor,
      requestId: 'req-r7-cross-slot-c',
      stepIndex: 32,
      capability: 'epistemic.consult',
      policy: twoSlotNodePolicy,
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      mentorRef.inspect({
        requestId: 'insp-r7-settled-outer-c',
        capability: 'tool.inspect:epistemic.consult',
        input: {
          permit: { permitId: pSlotA.permit.permitId },
          request: pSlotC.request,
        },
        evidenceRefs: [pSlotC.obsId],
      }),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3d. `P1-06` R8 (`S3961-3990, 4047-4123`):
    // - Intact outer Permit D + `request.permitId === D.permitId` + single corrupted `request.requestId = 'unknown'`
    //   on malformed `.execute()` / `.inspect()` MUST release D's slot cleanly to `0`!
    // - Cross-slot `{ ...permitE, permitId: permitVictim.permitId }` with BOTH request IDs corrupted MUST NOT evict `permitVictim`!
    const pSingleFieldCorrupt = issueTestPermit({
      supervisor,
      requestId: 'req-r8-single-field-corrupt',
      stepIndex: 32,
      policy: twoSlotNodePolicy,
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)
    await expect(
      crossStepWeb.execute(
        crossStepWeb.prepare({
          transactionId: 'tx-r8-single-field-corrupt',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: pSingleFieldCorrupt.permit,
            request: {
              permitId: pSingleFieldCorrupt.request.permitId,
              requestId: 'unknown-corrupt-request-id-r8',
              brokenSchemaField: true,
            },
          },
          evidenceRefs: [pSingleFieldCorrupt.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pVictimA = issueTestPermit({
      supervisor,
      requestId: 'req-r8-victim-a',
      stepIndex: 32,
      policy: twoSlotNodePolicy,
    })
    const pAttackerB = issueTestPermit({
      supervisor,
      requestId: 'req-r8-attacker-b',
      stepIndex: 32,
      policy: twoSlotNodePolicy,
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(2)
    const crossTamperedRes = await crossStepWeb.search({
      permit: {
        ...pAttackerB.permit,
        permitId: pVictimA.permit.permitId,
      },
      request: {
        ...pAttackerB.request,
        permitId: 'corrupt-both-perm-id',
        requestId: 'corrupt-both-req-id',
      },
      currentStep: 32,
    })
    expect(crossTamperedRes.receipt.status).toBe('skipped')
    expect(crossTamperedRes.receipt.skippedReason).toBe('permit_rejected:permit_field_tampered')
    // `pVictimA` was NOT revoked (`concurrency === 2`), and `pVictimA` still executes cleanly!
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(2)
    expect(
      supervisor.permitGate.abandonUnconsumedPermit({
        permit: pAttackerB.permit,
        reason: 'cleanup_r8_attacker_b',
      }),
    ).toBe(true)
    expect(
      supervisor.permitGate.abandonUnconsumedPermit({
        permit: pVictimA.permit,
        reason: 'cleanup_r8_victim_a',
      }),
    ).toBe(true)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 4. Trusted clock expiry when caller omits `currentStep`, plus `.execute()` and `.inspect()` single-use replay blocking
    const pClock = issueTestPermit({ supervisor, requestId: 'req-clock-expiry', stepIndex: 33 })
    supervisor.sandbox.advanceTrustedStep(38)
    const expiredWithoutCallerStep = await crossStepWeb.search({
      permit: pClock.permit,
      request: pClock.request,
    })
    expect(expiredWithoutCallerStep.receipt.status).toBe('skipped')
    expect(expiredWithoutCallerStep.receipt.skippedReason).toBe('permit_rejected:permit_expired')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const pExec = issueTestPermit({ supervisor, requestId: 'req-web-execute', stepIndex: 38 })
    const preparedExec = crossStepWeb.prepare({
      transactionId: 'tx-web-exec-1',
      capability: 'tool.execute:epistemic.search',
      input: { permit: pExec.permit, request: pExec.request, currentStep: 38 },
      evidenceRefs: [pExec.obsId],
    })
    const firstExec = await crossStepWeb.execute(preparedExec)
    expect(firstExec.status).toBe('dispatched')
    const replayExec = await crossStepWeb.execute(preparedExec)
    expect(replayExec.status).toBe('failed')

    const pWebInspect = issueTestPermit({ supervisor, requestId: 'req-web-inspect', stepIndex: 42 })
    const firstWebInspect = await crossStepWeb.inspect({
      requestId: 'insp-web-1',
      capability: 'tool.inspect:epistemic.search',
      input: { permit: pWebInspect.permit, request: pWebInspect.request, currentStep: 42 },
      evidenceRefs: [pWebInspect.obsId],
    })
    expect(firstWebInspect.stateMutated).toBe(false)
    expect(firstWebInspect.data.status).toBe('hypothesis_available')
    const replayWebInspect = await crossStepWeb.inspect({
      requestId: 'insp-web-2',
      capability: 'tool.inspect:epistemic.search',
      input: { permit: pWebInspect.permit, request: pWebInspect.request, currentStep: 42 },
      evidenceRefs: [pWebInspect.obsId],
    })
    expect(replayWebInspect.data.status).toBe('skipped')
    expect(replayWebInspect.data.skippedReason).toBe('permit_rejected:permit_already_consumed_or_revoked')

    const pMentorInspect = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-inspect',
      stepIndex: 46,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })
    const firstMentorInspect = await mentorRef.inspect({
      requestId: 'insp-mentor-1',
      capability: 'tool.inspect:epistemic.consult',
      input: { permit: pMentorInspect.permit, request: pMentorInspect.request, currentStep: 46 },
      evidenceRefs: [pMentorInspect.obsId],
    })
    expect(firstMentorInspect.stateMutated).toBe(false)
    expect(firstMentorInspect.data.status).toBe('hypothesis_available')

    const replayMentorInspect = await mentorRef.inspect({
      requestId: 'insp-mentor-2',
      capability: 'tool.inspect:epistemic.consult',
      input: { permit: pMentorInspect.permit, request: pMentorInspect.request, currentStep: 46 },
      evidenceRefs: [pMentorInspect.obsId],
    })
    expect(replayMentorInspect.data.status).toBe('skipped')
    expect(replayMentorInspect.data.skippedReason).toBe('permit_rejected:permit_already_consumed_or_revoked')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces P1-09 stack-balanced DOM result containers (zero bleed from titleless containers or orphan snippets), 302 body challenges, HTTP 503 challenges, and whole-source discard', async () => {
    // 1. Stack-balanced container isolation: titleless result card + orphan snippet outside cards + dropped card + `<article><h2><a>` card!
    const complexContainersHtml = `
      <html><body>
        <div class="results">
          <div class="result results_links web-result">
            <div class="result__body">
              <a class="result__a" href="https://clean-without-snippet.example.org/guide">Clean Hit Without Snippet</a>
            </div>
          </div>
          <div class="result results_links web-result">
            <div class="result__body">
              <div class="result__snippet">TITLELESS_CONTAINER_POISON_SNIPPET</div>
              <a class="result__url" href="https://url-breadcrumb-not-title.example.org/crumb">url-breadcrumb-not-title.example.org</a>
              <a class="cache-link" href="https://auxiliary-cache-link.example.org/cached">Cached Snapshot</a>
            </div>
          </div>
          <div class="result__snippet">ORPHAN_OUTSIDE_ALL_CONTAINERS_POISON</div>
          <div class="result">
            <a class="result__a" href="http://insecure-dropped.example.org/bad">Dropped Non-HTTPS Hit</a>
            <div class="result__snippet">SHIFT_POISON_FROM_DROPPED_HIT</div>
          </div>
          <div class="result">
            <a class="result__a" href="https://clean-without-snippet.example.org/guide">Duplicate Clean Hit</a>
            <div class="result__snippet">SHIFT_POISON_FROM_DUPLICATE_HIT</div>
          </div>
          <article class="search-result">
            <h2><a href="https://second-valid.example.org/door">Article Heading Hit</a></h2>
            <p class="snippet">Exact paired snippet inside article container.</p>
          </article>
        </div>
      </body></html>
    `
    const parsedHits = parsePublicWebSearchHtmlResults(
      complexContainersHtml,
      'https://html.duckduckgo.com/html/',
      5,
    )
    expect(parsedHits).toEqual([
      {
        url: 'https://clean-without-snippet.example.org/guide',
        title: 'Clean Hit Without Snippet',
        snippet: '',
      },
      {
        url: 'https://second-valid.example.org/door',
        title: 'Article Heading Hit',
        snippet: 'Exact paired snippet inside article container.',
      },
    ])

    // 1b. `P1-09` R6 (`N:1692-1731, 1782-1802`):
    // - Auxiliary `<a>` whose `href` / `data-track` contains `result__a` / `result-title` while `class="aux-link"` MUST NOT match as title!
    // - Closed `<h2>Unlinked Heading</h2>` followed later by a sibling `<a href="...">Read More</a>` MUST NOT cross `</h2>`!
    // - Uncontainerized `<a class="nav" href=".../result__a">Nav</a>` MUST NOT match fallback!
    const spoofedAttrAndClosedHeadingHtml = `
      <html><body>
        <div class="results">
          <div class="result">
            <a class="aux-link" href="https://spoofed-attr.example.org/item?ref=result__a" data-track="result-title">Auxiliary Spoofed Link</a>
            <div class="result__snippet">SPOOFED_ATTR_POISON_SNIPPET</div>
          </div>
          <article class="search-result">
            <h2>Unlinked Static Heading</h2>
            <p class="snippet">CLOSED_HEADING_POISON_SNIPPET</p>
            <a class="footer-more" href="https://closed-heading-sibling.example.org/more">Read More</a>
          </article>
          <div class="result">
            <a class="organic result-title primary" href="https://real-class-token.example.org/valid">Real Class Token Hit</a>
            <div class="result__snippet">Valid paired snippet.</div>
          </div>
        </div>
      </body></html>
    `
    expect(
      parsePublicWebSearchHtmlResults(spoofedAttrAndClosedHeadingHtml, 'https://html.duckduckgo.com/html/', 5),
    ).toEqual([
      {
        url: 'https://real-class-token.example.org/valid',
        title: 'Real Class Token Hit',
        snippet: 'Valid paired snippet.',
      },
    ])
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><a class="nav-item" href="https://uncontainerized-aux.example.org/?tag=result__a" data-kind="result__a">Aux Nav</a></body></html>',
        'https://html.duckduckgo.com/html/',
        5,
      ),
    ).toEqual([])

    // 1c. `P1-09` R7 (`N1712-1784, 1837-1858`):
    // - `data-class="result__a"` and `data-href="https://..."` MUST NEVER be parsed as `class` or `href`!
    // - Cross-level / multi-heading blocks (`<h2>...</h3><a>...</h2>` and `<a><h2>A</h2><h2>B</h2></a>`) MUST be dropped!
    // - Uncontainerized fallback MUST strip HTML comments, `<script>`, `<style>`, `<template>`, and `<noscript>`!
    const attrMapSample = parseHtmlTagAttributes(' data-class="result__a" data-href="https://poison.example.org/x" class="aux" ')
    expect(attrMapSample.get('class')).toBe('aux')
    expect(attrMapSample.get('href')).toBeUndefined()

    const r7AttrAndHeadingBoundaryHtml = `
      <html><body>
        <div class="results">
          <div class="result">
            <a data-class="result__a" href="https://data-class-spoof.example.org/a">Data-Class Spoof</a>
            <div class="result__snippet">DATA_CLASS_POISON</div>
          </div>
          <div class="result">
            <a class="result__a" data-href="https://data-href-spoof.example.org/b">Missing Real Href</a>
            <div class="result__snippet">DATA_HREF_POISON</div>
          </div>
          <article class="search-result">
            <h2>Cross Level Broken</h3>
            <a href="https://cross-heading-level.example.org/c">Cross Heading Poison</a>
            </h2>
          </article>
          <article class="search-result">
            <a href="https://multi-heading-wrap.example.org/d"><h2>First</h2><h2>Second</h2></a>
          </article>
          <article class="search-result">
            <a href="https://single-wrapped-heading.example.org/valid"><h3>Single Wrapped Heading</h3></a>
            <p class="snippet">Clean single wrapped heading.</p>
          </article>
        </div>
      </body></html>
    `
    expect(
      parsePublicWebSearchHtmlResults(r7AttrAndHeadingBoundaryHtml, 'https://html.duckduckgo.com/html/', 5),
    ).toEqual([
      {
        url: 'https://single-wrapped-heading.example.org/valid',
        title: 'Single Wrapped Heading',
        snippet: 'Clean single wrapped heading.',
      },
    ])

    expect(
      parsePublicWebSearchHtmlResults(
        `<html><body>
          <!-- <a class="result__a" href="https://comment-poison.example.org/x">Comment Ghost</a> -->
          <script>const s = '<a class="result__a" href="https://script-poison.example.org/y">Script Ghost</a>';</script>
          <template><a class="result__a" href="https://template-poison.example.org/z">Template Ghost</a></template>
          <a data-class="result__a" href="https://fallback-data-class.example.org/w">Fallback Data Class</a>
        </body></html>`,
        'https://html.duckduckgo.com/html/',
        5,
      ),
    ).toEqual([])

    // 1d. `P1-09` R8 (`N1535-1550, 1670-1674, 1868-1904, 1975-1994`):
    // - `<a class="result__a"><h2>One</h2><h2>Two</h2></a>` MUST be rejected in BOTH container and uncontainerized fallback!
    // - Nested `<template><template>...</template><a class="result__a">Hidden</a></template>`,
    //   `<template><script>/* </template> */</script><a class="result__a">Hidden</a></template>`, and
    //   cross-nested `<noscript><template></noscript><a class="result__a">Hidden</a></template>` MUST leak ZERO links!
    // - Full `h1-h6` (`<h5>`, `<h6>`) single-heading anchors are supported!
    expect(
      parsePublicWebSearchHtmlResults(
        `<html><body>
          <div class="result">
            <a class="result__a" href="https://multi-heading-class.example.org/bad"><h2>One</h2><h2>Two</h2></a>
            <div class="result__snippet">Multi-heading class bypass attempt.</div>
          </div>
          <div class="result">
            <template><template>inner</template><a class="result__a" href="https://nested-template.example.org/bad">Nested Template Ghost</a></template>
            <template><script>const x = "</template>";</script><a class="result__a" href="https://script-in-template.example.org/bad">Script In Template Ghost</a></template>
            <noscript><template></noscript><a class="result__a" href="https://cross-nested.example.org/bad">Cross Nested Ghost</a></template>
          </div>
          <article class="search-result">
            <h5 data-note="x > y"><a href="https://h5-valid.example.org/guide">Valid H5 Heading Guide</a></h5>
            <p class="snippet">Quoted > inside h5 attribute.</p>
          </article>
          <article class="search-result">
            <a href="https://h6-valid.example.org/guide"><h6>Valid H6 Wrapped Guide</h6></a>
          </article>
        </body></html>`,
        'https://html.duckduckgo.com/html/',
        5,
      ),
    ).toEqual([
      {
        url: 'https://h5-valid.example.org/guide',
        title: 'Valid H5 Heading Guide',
        snippet: 'Quoted > inside h5 attribute.',
      },
      {
        url: 'https://h6-valid.example.org/guide',
        title: 'Valid H6 Wrapped Guide',
        snippet: '',
      },
    ])

    // Uncontainerized fallback ALSO rejects `<a class="result__a"><h2>One</h2><h2>Two</h2></a>` and nested `<template>`!
    expect(
      parsePublicWebSearchHtmlResults(
        `<html><body>
          <a class="result__a" href="https://fallback-multi-h.example.org/bad"><h2>One</h2><h2>Two</h2></a>
          <template><template>x</template><a class="result__a" href="https://fallback-nested-tpl.example.org/bad">Hidden</a></template>
        </body></html>`,
        'https://html.duckduckgo.com/html/',
        5,
      ),
    ).toEqual([])

    // 2. 80 KiB body challenge + HTTP 503 challenge body + HTTP 302 redirect carrying HTML challenge body -> 100% whole-source discard!
    const padding80KiB = 'A'.repeat(80 * 1024)
    expect(
      detectAntiBotOrCaptchaGate({
        status: 200,
        bodyText: `<html><body>${padding80KiB}<div class="cf-turnstile"></div></body></html>`,
      }),
    ).toBe(true)

    const { supervisor, quarantineAuditor } = createEpistemicSupervisorWithAuditor({
      initialTimelineEpoch: 1,
      initialStep: 25,
    })

    const adapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      maxPageFetchAttempts: 3,
      maxPagesToRead: 3,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          const html = `
            <html><body>
              <div class="result">
                <a class="result__a" href="https://gated-200.example.org/door-b">Gated 200 DoorMechanismB</a>
                <div class="result__snippet">Use EmblemKey on DoorMechanismB.</div>
              </div>
              <div class="result">
                <a class="result__a" href="https://gated-503.example.org/door-b">Gated 503 DoorMechanismB</a>
                <div class="result__snippet">Use EmblemKey on DoorMechanismB.</div>
              </div>
              <div class="result">
                <a class="result__a" href="https://redirect-body-captcha.example.org/guide">302 Body Challenge Guide</a>
                <div class="result__snippet">Use EmblemKey on DoorMechanismB.</div>
              </div>
            </body></html>
          `
          return makeLowLevelStreamResponse([html]).response
        }

        if (reqParams.originalHostname === 'gated-200.example.org') {
          const filler = '<p>Normal layout filler.</p>'.repeat(3000)
          return makeLowLevelStreamResponse([
            `<html><body>${filler}`,
            '<p>Please verify you are human to continue reading.</p></body></html>',
          ]).response
        }

        if (reqParams.originalHostname === 'gated-503.example.org') {
          return makeLowLevelStreamResponse(
            ['<html><body><h1>Attention Required! | Cloudflare</h1><div class="cf-turnstile"></div></body></html>'],
            { status: 503 },
          ).response
        }

        if (reqParams.originalHostname === 'redirect-body-captcha.example.org') {
          // 302 redirect WITHOUT WAF headers, but carrying a CAPTCHA challenge inside the 302 HTML body!
          return makeLowLevelStreamResponse(
            ['<html><body><div class="h-captcha"></div></body></html>'],
            {
              status: 302,
              headers: {
                location: 'https://clean-looking-next-hop.example.org/page',
              },
            },
          ).response
        }

        throw new Error(`Unexpected host: ${reqParams.originalHostname}`)
      }),
    })

    const issued = issueTestPermit({
      supervisor,
      requestId: 'req-whole-source-captcha',
      stepIndex: 25,
      withRegisteredAffordances: true,
    })
    const outcome = await adapter.search({
      permit: issued.permit,
      request: issued.request,
      currentStep: 25,
    })

    expect(outcome.receipt.status).toBe('skipped')
    expect(outcome.receipt.skippedReason).toBe('anti_bot_gated')
    expect(outcome.receipt.hypothesisIds).toEqual([])
    expect(outcome.telemetry.skippedUrls).toEqual([
      { sanitizedUrl: 'https://gated-200.example.org/door-b', reason: 'anti_bot_gated' },
      { sanitizedUrl: 'https://gated-503.example.org/door-b', reason: 'anti_bot_gated' },
      { sanitizedUrl: 'https://redirect-body-captcha.example.org/guide', reason: 'anti_bot_gated' },
    ])
    expect(quarantineAuditor.listQuarantineAuditRecords()).toHaveLength(0)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3. Abnormal 302 redirect whose body exceeds the 16 KiB redirect inspection cap MUST stop without following `Location`,
    // AND `readResultPages: false` MUST refuse to mark unverified destinations clean (`P1-09` `N:1193-1218, 2234`)!
    let followedNextHop = false
    const redirectStopAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            '<html><body><div class="result"><a class="result__a" href="https://oversized-302.example.org/start">Oversized 302</a><div class="result__snippet">Use EmblemKey on DoorMechanismB.</div></div></body></html>',
          ]).response
        }
        if (reqParams.originalHostname === 'oversized-302.example.org') {
          return makeLowLevelStreamResponse(
            [new Uint8Array(24 * 1024).fill(0x61)],
            { status: 302, headers: { location: 'https://next-hop-should-not-run.example.org/final' } },
          ).response
        }
        followedNextHop = true
        return makeLowLevelStreamResponse(['<html><body>Should never reach</body></html>']).response
      }),
    })
    const pOversized302 = issueTestPermit({
      supervisor,
      requestId: 'req-oversized-302-stop',
      stepIndex: 27,
      withRegisteredAffordances: true,
    })
    const oversized302Res = await redirectStopAdapter.search({
      permit: pOversized302.permit,
      request: pOversized302.request,
      currentStep: 27,
    })
    expect(followedNextHop).toBe(false)
    expect(oversized302Res.receipt.hypothesisIds).toEqual([])
    expect(oversized302Res.telemetry.skippedUrls).toEqual([
      { sanitizedUrl: 'https://oversized-302.example.org/start', reason: 'response_too_large' },
    ])

    const pagelessAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      readResultPages: false,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () =>
        makeLowLevelStreamResponse([
          '<html><body><div class="result"><a class="result__a" href="https://unverified-dest.example.org/door">Door Guide</a><div class="result__snippet">Use EmblemKey on DoorMechanismB in GameAlpha.</div></div></body></html>',
        ]).response,
      ),
    })
    const pPageless = issueTestPermit({
      supervisor,
      requestId: 'req-pageless-unverified',
      stepIndex: 29,
      withRegisteredAffordances: true,
    })
    const pagelessRes = await pagelessAdapter.search({
      permit: pPageless.permit,
      request: pPageless.request,
      currentStep: 29,
    })
    expect(pagelessRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(pagelessRes.receipt.hypothesisIds).toEqual([])
    expect(pagelessRes.telemetry.skippedUrls).toEqual([
      { sanitizedUrl: 'https://unverified-dest.example.org/door', reason: 'destination_page_unverified' },
    ])

    // 4. `P1-09` R6 + R7 (`N1510-1527, 2443-2469`) & `P2-C`:
    // HTTP 200 empty `""`, whitespace/tag-only `"<html>   </html>"`, AND `<head><title>Non-empty Title</title></head><body>   </body>`
    // MUST ALL yield empty `<body>` prose (`extractCleanReadableBodyTextFromHtml === ''`), MUST NOT increment `pagesFetched`,
    // MUST NOT mark `pageVerifiedClean`, and MUST discard unverified titles/snippets (`0` hypotheses)!
    // Also asserts `pinnedTransportImpl` receives canonicalized IPv6 (`P2-C`)!
    expect(
      extractCleanReadableBodyTextFromHtml('<html><head><title>DoorMechanismB Complete Guide</title></head><body>   \n  </body></html>').trim(),
    ).toBe('')
    // `P1-09` R8 (`N1535-1550, 2587-2592`): Quoted `>` inside `<body data-note="a > b"></body>` MUST yield `""` (never `"b\">"`)!
    expect(
      extractCleanReadableBodyTextFromHtml('<html><head><title>Guide</title></head>\n<body data-note="a > b"></body></html>').trim(),
    ).toBe('')

    const receivedTransportPinnedIps: string[] = []
    const emptyBodyAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      maxPageFetchAttempts: 4,
      maxPagesToRead: 4,
      dnsLookupImpl: async () => [{ address: '2001:4860:4860::8888', family: 6 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        receivedTransportPinnedIps.push(reqParams.pinnedAddress.address)
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            `<html><body>
              <div class="result"><a class="result__a" href="https://empty-200.example.org/door">DoorMechanismB Guide 1</a><div class="result__snippet">Click DoorMechanismB to unseal DoorMechanismB.</div></div>
              <div class="result"><a class="result__a" href="https://whitespace-200.example.org/door">DoorMechanismB Guide 2</a><div class="result__snippet">Click DoorMechanismB to unseal DoorMechanismB.</div></div>
              <div class="result"><a class="result__a" href="https://title-only-200.example.org/door">DoorMechanismB Guide 3</a><div class="result__snippet">Click DoorMechanismB to unseal DoorMechanismB in GameAlpha.</div></div>
              <div class="result"><a class="result__a" href="https://quoted-gt-empty-body.example.org/door">DoorMechanismB Guide 4</a><div class="result__snippet">Click DoorMechanismB with EmblemKey in GameAlpha.</div></div>
            </body></html>`,
          ]).response
        }
        if (reqParams.originalHostname === 'empty-200.example.org')
          return makeLowLevelStreamResponse(['']).response
        if (reqParams.originalHostname === 'whitespace-200.example.org')
          return makeLowLevelStreamResponse(['<html><head><style>.a{}</style></head><body>   \n\t  </body></html>']).response
        if (reqParams.originalHostname === 'quoted-gt-empty-body.example.org')
          return makeLowLevelStreamResponse(['<html><head><title>Guide</title></head><body data-note="a > b"></body></html>']).response
        return makeLowLevelStreamResponse(['<html><head><title>DoorMechanismB Complete Guide</title></head><body>   \n  </body></html>']).response
      }),
    })
    const pEmpty200 = issueTestPermit({
      supervisor,
      requestId: 'req-empty-200-unverified',
      stepIndex: 31,
      withRegisteredAffordances: true,
    })
    const empty200Res = await emptyBodyAdapter.search({
      permit: pEmpty200.permit,
      request: pEmpty200.request,
      currentStep: 31,
    })
    expect(receivedTransportPinnedIps.every(ip => ip === '2001:4860:4860:0000:0000:0000:0000:8888')).toBe(true)
    expect(empty200Res.telemetry.pageFetchAttempts).toBe(4)
    expect(empty200Res.telemetry.pagesFetched).toBe(0)
    expect(empty200Res.telemetry.skippedUrls).toEqual([
      { sanitizedUrl: 'https://empty-200.example.org/door', reason: 'empty_or_unreadable_page_body' },
      { sanitizedUrl: 'https://whitespace-200.example.org/door', reason: 'empty_or_unreadable_page_body' },
      { sanitizedUrl: 'https://title-only-200.example.org/door', reason: 'empty_or_unreadable_page_body' },
      { sanitizedUrl: 'https://quoted-gt-empty-body.example.org/door', reason: 'empty_or_unreadable_page_body' },
    ])
    expect(empty200Res.receipt.status).toBe('no_actionable_hypothesis')
    expect(empty200Res.receipt.hypothesisIds).toEqual([])

    // Independent `text/plain` response body support (`P1-09` R8): valid `content-type: text/plain` guide prose verifies clean!
    const plainTextAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      maxPageFetchAttempts: 1,
      maxPagesToRead: 1,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            '<html><body><div class="result"><a class="result__a" href="https://plain.example.org/guide.txt">DoorMechanismB TXT Guide</a></div></body></html>',
          ]).response
        }
        return makeLowLevelStreamResponse(
          ['Use EmblemKey on DoorMechanismB in GameAlpha to unseal it.'],
          { status: 200, headers: { 'content-type': 'text/plain; charset=utf-8' } },
        ).response
      }),
    })
    const pPlain200 = issueTestPermit({
      supervisor,
      requestId: 'req-plain-200-verified',
      stepIndex: 31,
      withRegisteredAffordances: true,
    })
    const plain200Res = await plainTextAdapter.search({
      permit: pPlain200.permit,
      request: pPlain200.request,
      currentStep: 31,
    })
    expect(plain200Res.telemetry.pagesFetched).toBe(1)
    expect(plain200Res.receipt.status).toBe('hypothesis_available')
  })

  it('enforces P2-02 standalone DNS timeout without signal, post-compile cancellation blocking delivery, stream read deadline, and strict maxPageFetchAttempts cap', async () => {
    expect(sanitizeUrlForTelemetry('https://html.duckduckgo.com/html/?q=SecretToken#frag')).toBe(
      'https://html.duckduckgo.com/html/',
    )

    // 1. Standalone `resolveAndValidateAllPublicDnsAddresses` enforces `timeoutMs` EVEN WHEN `signal` is omitted!
    const urlChecked = validatePublicHttpsEpistemicUrl('https://hanging-dns.example.org/guide')
    expect(urlChecked.ok).toBe(true)
    if (urlChecked.ok) {
      const dnsTimeoutRes = await resolveAndValidateAllPublicDnsAddresses(
        urlChecked,
        () => new Promise(() => {}),
        { timeoutMs: 70 },
      )
      expect(dnsTimeoutRes).toEqual({ ok: false, reason: 'timeout_or_aborted' })
    }

    // 2. `readBoundedUtf8Stream` enforces both 256 KiB ceiling AND `chunkTimeoutMs` when stream stalls!
    const chunk120KiB = new Uint8Array(120 * 1024).fill(0x61)
    const { response, wasCancelled } = makeLowLevelStreamResponse([
      chunk120KiB,
      chunk120KiB,
      chunk120KiB,
      chunk120KiB,
      chunk120KiB,
    ])
    const streamed = await readBoundedUtf8Stream(response, EPISTEMIC_HARD_MAX_RESPONSE_BYTES * 2)
    expect(streamed.ok).toBe(false)
    if (!streamed.ok)
      expect(streamed.reason).toBe('response_too_large')
    expect(wasCancelled()).toBe(true)

    const stalledStream = new ReadableStream<Uint8Array>({
      pull() {
        return new Promise(() => {})
      },
      cancel() {
        // Even a broken/hanging `cancel()` promise MUST be bounded (`P1-06` `N:883-890, 942-963`)!
        return new Promise(() => {})
      },
    })
    const cancelStartedMs = Date.now()
    const stalledRead = await readBoundedUtf8Stream(
      { headers: { get: () => null }, body: stalledStream },
      4096,
      { chunkTimeoutMs: 60 },
    )
    expect(stalledRead).toEqual({ ok: false, reason: 'timeout_or_aborted', bytesRead: 0 })
    expect(Date.now() - cancelStartedMs).toBeLessThan(600)

    const { supervisor, quarantineAuditor } = createEpistemicSupervisorWithAuditor({
      initialTimelineEpoch: 1,
      initialStep: 30,
    })

    // 3. Post-compile cancellation: aborting INSIDE `compileStructuredCandidates` AFTER drafts are built MUST block mailbox delivery!
    const postCompileController = new AbortController()
    const postCompileAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/d">Door Guide</a></div></body></html>',
          ]).response
        }
        return makeLowLevelStreamResponse([
          '<html><body><p>Use EmblemKey on DoorMechanismB in GameAlpha.</p></body></html>',
        ]).response
      }),
      compileStructuredCandidates: ({ request }) => {
        const aff = request.registeredAffordances[0]!
        postCompileController.abort()
        return [
          {
            claim: 'Compiled right before abort on DoorMechanismB.',
            proposedProbe: 'Click DoorMechanismB',
            probeContract: aff.probeContract,
            preconditions: aff.preconditions,
            expectedObservableSignal: aff.expectedObservableSignal,
            falsificationSignals: aff.falsificationSignals,
          },
        ]
      },
    })

    const pPostCompile = issueTestPermit({
      supervisor,
      requestId: 'req-post-compile-abort',
      stepIndex: 30,
      withRegisteredAffordances: true,
    })
    const postCompileRes = await postCompileAdapter.search(
      { permit: pPostCompile.permit, request: pPostCompile.request, currentStep: 30 },
      postCompileController.signal,
    )
    expect(postCompileRes.receipt.status).toBe('skipped')
    expect(postCompileRes.receipt.skippedReason).toBe('timeout_or_aborted')
    expect(quarantineAuditor.listQuarantineAuditRecords()).toHaveLength(0)
    expect(supervisor.sandbox.listWorldlineHypotheses()).toHaveLength(0)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 4. `maxPageFetchAttempts: 2` stops at 2 failed page attempts, discards unverified hit #3, and reports `'observed'` on `verify()`
    const attemptedPageHosts: string[] = []
    const adapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      maxPageFetchAttempts: 2,
      maxPagesToRead: 2,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          const html = `
            <html><body>
              <div class="result"><a class="result__a" href="https://fail1.example.org/a">Hit 1</a><div class="result__snippet">Use EmblemKey on DoorMechanismB.</div></div>
              <div class="result"><a class="result__a" href="https://fail2.example.org/b">Hit 2</a><div class="result__snippet">Use EmblemKey on DoorMechanismB.</div></div>
              <div class="result"><a class="result__a" href="https://never-reached.example.org/c">Hit 3</a><div class="result__snippet">Use EmblemKey on DoorMechanismB.</div></div>
            </body></html>
          `
          return makeLowLevelStreamResponse([html]).response
        }
        attemptedPageHosts.push(reqParams.originalHostname)
        return makeLowLevelStreamResponse(['Server error'], { status: 500 }).response
      }),
    })

    const registry = createAgentToolAdapterRegistry([adapter.toRegistration()])
    expect(registry.resolveCapability('epistemic.search')).toHaveLength(1)

    const pAttempts = issueTestPermit({ supervisor, requestId: 'req-attempt-cap', stepIndex: 32 })
    const attemptSearchRes = await adapter.search({
      permit: pAttempts.permit,
      request: pAttempts.request,
      currentStep: 32,
    })
    expect(attemptSearchRes.telemetry.hitsFound).toBe(3)
    expect(attemptSearchRes.telemetry.pageFetchAttempts).toBe(2)
    expect(attemptSearchRes.telemetry.pagesFetched).toBe(0)
    expect(attemptedPageHosts).toEqual(['fail1.example.org', 'fail2.example.org'])
    expect(attemptedPageHosts).not.toContain('never-reached.example.org')
    // Unverified snippets from failed/unfetched hits were NOT ingested into quarantine!
    expect(attemptSearchRes.receipt.status).toBe('no_actionable_hypothesis')

    const pVerify = issueTestPermit({ supervisor, requestId: 'req-verify-status', stepIndex: 34 })
    const prepared = adapter.prepare({
      transactionId: 'tx-attempt-cap',
      capability: 'tool.execute:epistemic.search',
      input: { permit: pVerify.permit, request: pVerify.request, currentStep: 34 },
      evidenceRefs: [pVerify.obsId],
    })
    const dispatch = await adapter.execute(prepared)
    const verified = adapter.verify({
      prepared,
      dispatch,
      observation: {},
      evidenceRefs: [pVerify.obsId],
    })
    expect(verified.status).toBe('observed')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 5. Mentor post-parse cancellation (`P2-02` Section 6.2): aborting AFTER full response payload is parsed right before mailbox delivery blocks admission!
    let streamClosed = false
    let postCloseAbortChecks = 0
    const postParseSyntheticSignal = {
      get aborted() {
        if (!streamClosed)
          return false
        postCloseAbortChecks += 1
        // Check #1 after stream close: `consult` post-fetch check (`false`, enters structured Mentor JSON & Valibot parse);
        // Check #2 after stream close: `consult` post-parse gate (`true`, blocks `quarantine.ingestExternalEvidenceWithSettlement`)!
        return postCloseAbortChecks >= 2
      },
      addEventListener() {},
      removeEventListener() {},
    } as unknown as AbortSignal

    const quarantineDeliverySpy = vi.spyOn(supervisor.quarantine, 'ingestExternalEvidenceWithSettlement')
    const postParseMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-mentor-post-parse-cancel',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        const bodyJson = JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  hypotheses: [
                    {
                      claim: 'Use EmblemKey on DoorMechanismB.',
                      proposedProbe: 'Click DoorMechanismB',
                      probeContract: { actionOp: 'click', targetNameIncludes: 'DoorMechanismB' },
                      preconditions: [{ kind: 'element_present', nameIncludes: 'DoorMechanismB' }],
                      expectedObservableSignal: [
                        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
                      ],
                      falsificationSignals: [
                        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
                      ],
                    },
                  ],
                }),
              },
            },
          ],
        })
        let sent = false
        const closeTrackingStream = new ReadableStream<Uint8Array>({
          pull(controller) {
            if (!sent) {
              sent = true
              controller.enqueue(new Uint8Array(Buffer.from(bodyJson, 'utf8')))
            }
            else {
              streamClosed = true
              controller.close()
            }
          },
        })
        return {
          status: 200,
          headers: { get: (name: string) => (name.toLowerCase() === 'content-type' ? 'application/json' : null) },
          body: closeTrackingStream,
        }
      }),
    })!
    const pMentorCancel = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-post-parse-cancel',
      stepIndex: 36,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })
    quarantineDeliverySpy.mockClear()
    const mentorCancelRes = await postParseMentor.consult({
      permit: pMentorCancel.permit,
      request: pMentorCancel.request,
      currentStep: 36,
      signal: postParseSyntheticSignal,
    })
    expect(postCloseAbortChecks).toBe(2)
    expect(quarantineDeliverySpy).not.toHaveBeenCalled()
    expect(mentorCancelRes.receipt.status).toBe('skipped')
    expect(mentorCancelRes.skippedReason).toBe('timeout_or_aborted')
    expect(supervisor.sandbox.listWorldlineHypotheses()).toHaveLength(0)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    quarantineDeliverySpy.mockRestore()
  })

  it('enforces P1-03, P1-04, & P2-05 SHA-256 decoded pixel provenance (rejecting same cropRect with different pixels), strict PNG chunk grammar, unregistered Mentor/custom-compiler affordance rejection, >3 cap, 200-body CAPTCHA, and API-key redaction', async () => {
    const { supervisor } = createEpistemicSupervisorWithAuditor({ initialTimelineEpoch: 1, initialStep: 40 })
    expect(createOpenAiCompatibleEpistemicMentorAdapter()).toBeUndefined()

    const trustedVisualRegistry: TrustedVisualFrameRegistry = createTrustedVisualFrameRegistry({
      sandbox: supervisor.sandbox,
    })

    const { pngBuffer: validCroppedPng, expectedCanonicalRgbaScanlines } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'C:\\Users\\secret_host_alice\\Desktop',
      pixelSeedOffset: 0,
    })
    const { pngBuffer: differentPixelsSameRectPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      pixelSeedOffset: 17, // Exact same 64x48 geometry, valid CRC32 & zlib, DIFFERENT pixels!
    })

    const obsIdForVisual = 'obs:step-40-req-png-test'
    const capturedRecord = trustedVisualRegistry.registerCapturedCrop({
      sourceObservationId: obsIdForVisual,
      timelineId: supervisor.sandbox.getTimelineId(),
      timelineEpoch: supervisor.sandbox.getTimelineEpoch(),
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: validCroppedPng,
    })
    expect(capturedRecord.visualCropDigest).toMatch(/^vcrop-sha256:[0-9a-f]{64}$/)

    const pVisual = issueTestPermit({
      supervisor,
      requestId: 'req-png-test',
      stepIndex: 40,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
      visualCropDigest: capturedRecord.visualCropDigest,
    })

    // 1. Omitted `trustedVisualFrames` registry MUST fail closed (`missing_trusted_visual_frame_registry`, `P1-03`)!
    expect(
      sanitizeAndValidateCroppedGamePng({
        request: pVisual.request,
        visual: {
          sourceObservationId: pVisual.obsId,
          timelineId: pVisual.request.timelineId,
          timelineEpoch: pVisual.request.timelineEpoch,
          fullViewport: { width: 1280, height: 720 },
          cropRect: { x: 100, y: 100, width: 64, height: 48 },
          pngBuffer: validCroppedPng,
        },
      }),
    ).toEqual({ ok: false, reason: 'missing_trusted_visual_frame_registry' })

    // 1b. SAME `cropRect` (`100, 100, 64, 48`) and `sourceObservationId`, valid PNG, but DIFFERENT pixel content MUST fail closed (`P1-03`)!
    const tamperedPixelsCheck = sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: differentPixelsSameRectPng,
      },
    })
    expect(tamperedPixelsCheck).toEqual({ ok: false, reason: 'visual_crop_digest_mismatch' })

    // 2. Omitted `visualCropDigest` on `request` when attaching visual evidence MUST fail closed (`visual_crop_digest_missing`)!
    const missingDigestCheck = sanitizeAndValidateCroppedGamePng({
      request: { ...pVisual.request, visualCropDigest: undefined },
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: validCroppedPng,
      },
    })
    expect(missingDigestCheck).toEqual({ ok: false, reason: 'visual_crop_digest_missing' })

    // 3. Strict ISO/IEC 15948 PNG chunk grammar & indexed palette range checks (`unknown_critical_png_chunk`, `non_contiguous_png_idat_chunks`, `forbidden_png_plte_for_grayscale`, `png_palette_index_out_of_bounds`)
    const indexedScanlinesWithOutOfRangeIdx = Buffer.alloc(48 * (1 + 64), 0)
    indexedScanlinesWithOutOfRangeIdx[10] = 2 // PLTE below has only 2 entries (indices 0 and 1); index 2 is OUT OF BOUNDS!
    const { pngBuffer: outOfRangeIndexedPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      colorTypeOverride: 3,
      extraPlteChunk: Buffer.from([255, 0, 0, 0, 255, 0]), // 2 palette entries
      idatPayloadOverride: deflateSync(indexedScanlinesWithOutOfRangeIdx, { level: 6 }),
    })
    expect(
      computeVisualCropBindingDigestFromPng({
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: outOfRangeIndexedPng,
      }),
    ).toEqual({ ok: false, reason: 'png_palette_index_out_of_bounds' })
    const { pngBuffer: unknownCriticalPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      extraCriticalChunkBeforeIdat: { typeAscii: 'FOOB', data: Buffer.from('bad-critical', 'ascii') },
    })
    expect(computeVisualCropBindingDigestFromPng({
      sourceObservationId: pVisual.obsId,
      timelineId: pVisual.request.timelineId,
      timelineEpoch: pVisual.request.timelineEpoch,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: unknownCriticalPng,
    })).toEqual({ ok: false, reason: 'unknown_critical_png_chunk' })

    const { pngBuffer: nonContiguousIdatPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      splitNonContiguousIdat: true,
    })
    expect(computeVisualCropBindingDigestFromPng({
      sourceObservationId: pVisual.obsId,
      timelineId: pVisual.request.timelineId,
      timelineEpoch: pVisual.request.timelineEpoch,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: nonContiguousIdatPng,
    })).toEqual({ ok: false, reason: 'non_contiguous_png_idat_chunks' })

    const { pngBuffer: grayscaleWithPltePng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      colorTypeOverride: 0,
      extraPlteChunk: Buffer.from([255, 0, 0]),
    })
    expect(computeVisualCropBindingDigestFromPng({
      sourceObservationId: pVisual.obsId,
      timelineId: pVisual.request.timelineId,
      timelineEpoch: pVisual.request.timelineEpoch,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: grayscaleWithPltePng,
    })).toEqual({ ok: false, reason: 'forbidden_png_plte_for_grayscale' })

    // 4. Corrupted CRC32, corrupted zlib, short scanlines (`png_scanline_length_mismatch`), and invalid filter byte `9 > 4` (`invalid_png_scanline_filter`) all fail closed (`P2-B` `NT L1362`)!
    const { pngBuffer: badCrcPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      corruptChunkCrc: 'IDAT',
    })
    expect(sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: badCrcPng,
      },
    })).toEqual({ ok: false, reason: 'invalid_png_chunk_crc' })

    const { pngBuffer: badZlibPng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      idatPayloadOverride: Buffer.from([0x78, 0x9C, 0xFF, 0xEE, 0xDD, 0xCC, 0xBB]),
    })
    expect(sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: badZlibPng,
      },
    })).toEqual({ ok: false, reason: 'corrupt_png_zlib_stream' })

    const { pngBuffer: shortScanlinePng } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      idatPayloadOverride: deflateSync(Buffer.alloc(32, 0), { level: 6 }),
    })
    expect(sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: shortScanlinePng,
      },
    })).toEqual({ ok: false, reason: 'png_scanline_length_mismatch' })

    const { pngBuffer: illegalFilterByte9Png } = buildAuthenticRgbPngWithMetadata({
      width: 64,
      height: 48,
      secretAuthorText: 'host',
      filterByteOverride: 9,
    })
    expect(sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: illegalFilterByte9Png,
      },
    })).toEqual({ ok: false, reason: 'invalid_png_scanline_filter' })

    // 5. Authentic registered PNG strips `tEXt` & `eXIf`, verifies pixel SHA-256, and re-encodes minimal `IHDR + IDAT + IEND`!
    const cleanPngCheck = sanitizeAndValidateCroppedGamePng({
      request: pVisual.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: validCroppedPng,
      },
    })
    expect(cleanPngCheck.ok).toBe(true)
    if (cleanPngCheck.ok) {
      expect(cleanPngCheck.strippedAncillaryChunks).toEqual(['tEXt', 'eXIf'])
      expect(cleanPngCheck.pixelSha256).toBe(capturedRecord.pixelSha256)
      expect(cleanPngCheck.cleanPngBuffer.toString('utf8')).not.toContain('secret_host_alice')
      const verifiedOut = extractIdatAndVerifyOutputPngCrcs(cleanPngCheck.cleanPngBuffer)
      expect(verifiedOut.chunkTypes).toEqual(['IHDR', 'IDAT', 'IEND'])
      expect(verifiedOut.ihdrColorType).toBe(6)
      expect(verifiedOut.inflatedScanlines.equals(expectedCanonicalRgbaScanlines)).toBe(true)
    }

    const secretApiKey = 'sk-mentor-super-secret-key-99887766'
    let capturedPinnedIp = ''
    let capturedOutboundImageBase64 = ''

    const mentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      trustedVisualFrames: trustedVisualRegistry,
      baseUrl: 'https://mentor.example.org/v1',
      model: 'vision-mentor-v4',
      apiKey: secretApiKey,
      allowVisualEvidence: true,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        capturedPinnedIp = reqParams.pinnedAddress.address
        expect(reqParams.headers.authorization).toBe(`Bearer ${secretApiKey}`)
        const parsedBody = JSON.parse(reqParams.body ?? '{}') as {
          messages: Array<{ role: string, content: unknown }>
        }
        const userParts = parsedBody.messages[1]?.content as Array<{
          type: string
          text?: string
          image_url?: { url: string }
        }>
        const sentPayloadObj = JSON.parse(userParts[0]?.text ?? '{}') as {
          registeredAffordances?: Array<Record<string, unknown>>
        }
        // Minimal outbound affordance payload strips internal `affordanceId` and `blockedGoalId` (New `P1` `N:3533-3549`)!
        expect(sentPayloadObj.registeredAffordances).toHaveLength(1)
        expect(sentPayloadObj.registeredAffordances![0]).not.toHaveProperty('affordanceId')
        expect(sentPayloadObj.registeredAffordances![0]).not.toHaveProperty('blockedGoalId')
        capturedOutboundImageBase64 = userParts[1]?.image_url?.url ?? ''

        return makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    hypotheses: [
                      {
                        claim: 'Align EmblemKey notch with DoorMechanismB top groove.',
                        proposedProbe: 'Click DoorMechanismB',
                        probeContract: {
                          actionOp: 'click',
                          targetNameIncludes: 'DoorMechanismB',
                        },
                        preconditions: [{ kind: 'element_present', nameIncludes: 'DoorMechanismB' }],
                        expectedObservableSignal: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
                        ],
                        falsificationSignals: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
                        ],
                        estimatedStepsToVerificationPoint: 4,
                        maximumProbes: 2,
                      },
                    ],
                  }),
                },
              },
            ],
          }),
        ]).response
      }),
    })!

    // 6. Valid mentor roundtrip with SHA-256 verified & stripped PNG
    const consultOutcome = await mentor.consult({
      permit: pVisual.permit,
      request: pVisual.request,
      currentStep: 40,
      visualEvidence: {
        sourceObservationId: pVisual.obsId,
        timelineId: pVisual.request.timelineId,
        timelineEpoch: pVisual.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: validCroppedPng,
      },
    })
    expect(capturedPinnedIp).toBe('93.184.216.34')
    expect(consultOutcome.strippedPngChunks).toEqual(['tEXt', 'eXIf'])
    const sentBytes = Buffer.from(capturedOutboundImageBase64.replace('data:image/png;base64,', ''), 'base64')
    expect(sentBytes.toString('utf8')).not.toContain('secret_host_alice')
    expect(consultOutcome.receipt.status).toBe('hypothesis_available')
    expect(consultOutcome.receipt.hypothesisIds).toHaveLength(1)
    expect(JSON.stringify(consultOutcome)).not.toContain(secretApiKey)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 6b. `P1-03` R6 (`N:2782-2899, 3149-3178, 3396-3444`):
    // Two indexed-color (`colorType = 3`) PNGs with IDENTICAL visible pixels (same canonical RGBA SHA-256)
    // but DIFFERENT unused `PLTE` & `tRNS` entries MUST re-encode to BYTE-FOR-BYTE IDENTICAL canonical RGBA PNGs!
    const indexedPngA = buildIndexedPngWithCustomUnusedPalette({
      width: 64,
      height: 48,
      unusedPlteTail6Bytes: [11, 22, 33, 44, 55, 66],
      unusedTrnsTail2Bytes: [77, 88],
    })
    const indexedPngB = buildIndexedPngWithCustomUnusedPalette({
      width: 64,
      height: 48,
      unusedPlteTail6Bytes: [251, 252, 253, 191, 192, 193],
      unusedTrnsTail2Bytes: [9, 17],
    })
    expect(indexedPngA.equals(indexedPngB)).toBe(false)

    const obsIdIdx = 'obs:step-41-req-indexed-rgba'
    const capturedIndexed = trustedVisualRegistry.registerCapturedCrop({
      sourceObservationId: obsIdIdx,
      timelineId: supervisor.sandbox.getTimelineId(),
      timelineEpoch: supervisor.sandbox.getTimelineEpoch(),
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: indexedPngA,
    })
    const pIndexed = issueTestPermit({
      supervisor,
      requestId: 'req-indexed-rgba',
      stepIndex: 41,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
      visualCropDigest: capturedIndexed.visualCropDigest,
    })
    const cleanIdxA = sanitizeAndValidateCroppedGamePng({
      request: pIndexed.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pIndexed.obsId,
        timelineId: pIndexed.request.timelineId,
        timelineEpoch: pIndexed.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: indexedPngA,
      },
    })
    const cleanIdxB = sanitizeAndValidateCroppedGamePng({
      request: pIndexed.request,
      trustedVisualFrames: trustedVisualRegistry,
      visual: {
        sourceObservationId: pIndexed.obsId,
        timelineId: pIndexed.request.timelineId,
        timelineEpoch: pIndexed.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: indexedPngB,
      },
    })
    supervisor.permitGate.abandonUnconsumedPermit({
      permitId: pIndexed.permit.permitId,
      requestId: pIndexed.request.requestId,
      reason: 'test_cleanup_indexed_png_verification',
    })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    expect(cleanIdxA.ok).toBe(true)
    expect(cleanIdxB.ok).toBe(true)
    if (cleanIdxA.ok && cleanIdxB.ok) {
      expect(cleanIdxA.pixelSha256).toBe(cleanIdxB.pixelSha256)
      expect(cleanIdxA.cleanPngBuffer.equals(cleanIdxB.cleanPngBuffer)).toBe(true)
      const parsedIdxOut = extractIdatAndVerifyOutputPngCrcs(cleanIdxA.cleanPngBuffer)
      expect(parsedIdxOut.chunkTypes).toEqual(['IHDR', 'IDAT', 'IEND'])
      expect(parsedIdxOut.ihdrColorType).toBe(6)
    }

    // 7. `P1-04`: Mentor AND custom Web compiler proposing an UNREGISTERED affordance (`UnregisteredSwitchZ`) MUST be rejected!
    const unregisteredMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () =>
        makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    hypotheses: [
                      {
                        claim: 'Use unregistered UnregisteredSwitchZ on DoorMechanismB.',
                        proposedProbe: 'Click UnregisteredSwitchZ',
                        probeContract: { actionOp: 'click', targetNameIncludes: 'UnregisteredSwitchZ' },
                        preconditions: [],
                        expectedObservableSignal: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
                        ],
                        falsificationSignals: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
                        ],
                      },
                    ],
                  }),
                },
              },
            ],
          }),
        ]).response,
      ),
    })!

    const pUnregMentor = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-unreg-affordance',
      stepIndex: 42,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })
    const unregMentorRes = await unregisteredMentor.consult({
      permit: pUnregMentor.permit,
      request: pUnregMentor.request,
      currentStep: 42,
    })
    expect(unregMentorRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(unregMentorRes.receipt.hypothesisIds).toEqual([])
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const customCompilerUnregWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/u">Guide</a></div></body></html>',
          ]).response
        }
        return makeLowLevelStreamResponse(['<html><body><p>DoorMechanismB</p></body></html>']).response
      }),
      compileStructuredCandidates: () => [
        {
          claim: 'Custom compiler forged unregistered probe on DoorMechanismB.',
          proposedProbe: 'Press SecretKeyF9',
          probeContract: { actionOp: 'press_key', key: 'F9' },
          preconditions: [],
          expectedObservableSignal: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
          ],
        },
      ],
    })
    const pUnregWeb = issueTestPermit({
      supervisor,
      requestId: 'req-web-custom-unreg',
      stepIndex: 44,
      withRegisteredAffordances: true,
    })
    const unregWebRes = await customCompilerUnregWeb.search({
      permit: pUnregWeb.permit,
      request: pUnregWeb.request,
      currentStep: 44,
    })
    expect(unregWebRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(unregWebRes.receipt.hypothesisIds).toEqual([])
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 8. `P2-05` schema-valid skip receipt (`<= 64` chars), New `P1` Mentor `registeredAffordances` egress privacy block, Mentor without `trustedVisualFrames` block, Mentor >3 hypotheses rejection, Mentor 200-body CAPTCHA, and API-key redaction
    let mentorPrivacyHttpCalled = false
    const privacyMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        mentorPrivacyHttpCalled = true
        return makeLowLevelStreamResponse(['{}']).response
      }),
    })!

    const pAffordanceLeak = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-affordance-leak',
      stepIndex: 45,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })
    const leakedAffordanceRes = await privacyMentor.consult({
      permit: pAffordanceLeak.permit,
      request: {
        ...pAffordanceLeak.request,
        registeredAffordances: [
          {
            ...pAffordanceLeak.request.registeredAffordances[0]!,
            probeContract: {
              ...pAffordanceLeak.request.registeredAffordances[0]!.probeContract,
              normalizedArgs: { dumpPath: '/Users/operator_alice/private_save.dat' },
            },
          },
        ],
      },
      currentStep: 45,
    })
    expect(mentorPrivacyHttpCalled).toBe(false)
    expect(leakedAffordanceRes.receipt.status).toBe('skipped')
    expect(leakedAffordanceRes.skippedReason).toBe('egress_privacy:filesystem_or_user_path')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 8b. R6 Key-Value Privacy + `P2-B` #5 (`NT:1982-2001`):
    // Directly prove Node's FINAL recursive egress privacy check (`N:3819`, post-`consumeOutboundPermit`)
    // catches `{ password: 'ordinaryplainword' }` / `{ apiKey: 'plainvalue123' }` injected past earlier checks,
    // blocks the outbound HTTP call, AND releases the acquired `in_flight_outbound` slot via `executionToken`!
    let finalGuardHttpCalled = false
    const wrappedPermitGateForFinalPrivacyTest = {
      ...supervisor.permitGate,
      consumeOutboundPermit(consumeParams: Parameters<typeof supervisor.permitGate.consumeOutboundPermit>[0]) {
        const res = supervisor.permitGate.consumeOutboundPermit(consumeParams)
        if (!res.ok)
          return res
        // Clean `validatedReq` already passed pre-permit checks and transitioned slot to `in_flight_outbound`;
        // now inject a key-value credential into `canonicalRequest.registeredAffordances` to isolate Node's final recursive guard!
        return {
          ...res,
          canonicalRequest: {
            ...res.canonicalRequest,
            registeredAffordances: res.canonicalRequest.registeredAffordances.map(aff => ({
              ...aff,
              probeContract: {
                ...aff.probeContract,
                normalizedArgs: {
                  apiKey: 'plainvalue123',
                  password: 'ordinaryplainword',
                },
              },
            })),
          },
        }
      },
    }
    const finalGuardMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: wrappedPermitGateForFinalPrivacyTest,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        finalGuardHttpCalled = true
        return makeLowLevelStreamResponse(['{}']).response
      }),
    })!
    const pFinalPrivacy = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-final-kv-privacy',
      stepIndex: 45,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
    })
    const finalPrivacyRes = await finalGuardMentor.consult({
      permit: pFinalPrivacy.permit,
      request: pFinalPrivacy.request,
      currentStep: 45,
    })
    expect(finalGuardHttpCalled).toBe(false)
    expect(finalPrivacyRes.receipt.status).toBe('skipped')
    expect(finalPrivacyRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 8c. R7 Business-Prefixed Compound Credential Keys (`serviceApiKey`, `providerPrivateKey`, `clientAccessKey`)
    // caught by Node's final recursive egress check, PLUS negative control allowing benign game `key` fields (`doorKey`, `sceneKey`, `keyCount`)!
    const prefixedArgCases: ReadonlyArray<Readonly<Record<string, string>>> = [
      { serviceApiKey: 'plainserviceval' },
      { providerPrivateKey: 'plainproviderval' },
      { clientAccessKey: 'plainclientval' },
      { serviceapiKey: 'mixedcasepartialsplitval' },
    ]
    for (const [idx, prefixedArg] of prefixedArgCases.entries()) {
      let compoundHttpCalled = false
      const compoundWrappedGate = {
        ...supervisor.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof supervisor.permitGate.consumeOutboundPermit>[0]) {
          const res = supervisor.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              registeredAffordances: res.canonicalRequest.registeredAffordances.map(aff => ({
                ...aff,
                probeContract: {
                  ...aff.probeContract,
                  normalizedArgs: prefixedArg,
                },
              })),
            },
          }
        },
      }
      const compoundGuardMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: supervisor.quarantine,
        permitGate: compoundWrappedGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: secretApiKey,
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          compoundHttpCalled = true
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pCompound = issueTestPermit({
        supervisor,
        requestId: `req-mentor-r7-compound-kv-${idx}`,
        stepIndex: 45,
        capability: 'epistemic.consult',
        withRegisteredAffordances: true,
      })
      const compoundRes = await compoundGuardMentor.consult({
        permit: pCompound.permit,
        request: pCompound.request,
        currentStep: 45,
      })
      expect(compoundHttpCalled).toBe(false)
      expect(compoundRes.receipt.status).toBe('skipped')
      expect(compoundRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign game keys (`doorKey`, `sceneKey`, `keyCount`) pass BOTH Core query building AND Node's final recursive egress check without false positive!
    let benignGameKeyHttpCalled = false
    const benignKeyMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignGameKeyHttpCalled = true
        return makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    hypotheses: [
                      {
                        claim: 'Use EmblemKey on UnregisteredBenignCheck.',
                        proposedProbe: 'Click UnregisteredBenignCheck',
                        probeContract: { actionOp: 'click', targetNameIncludes: 'UnregisteredBenignCheck' },
                        preconditions: [{ kind: 'element_present', nameIncludes: 'UnregisteredBenignCheck' }],
                        expectedObservableSignal: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
                        ],
                        falsificationSignals: [
                          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
                        ],
                        estimatedStepsToVerificationPoint: 4,
                        maximumProbes: 2,
                      },
                    ],
                  }),
                },
              },
            ],
          }),
        ]).response
      }),
    })!
    const pBenignKey = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-r7-benign-game-key',
      stepIndex: 45,
      capability: 'epistemic.consult',
      withRegisteredAffordances: true,
      affordanceNormalizedArgs: { doorKey: 'EmblemKey', sceneKey: 'chamber_b', keyCount: 1 },
    })
    const benignKeyRes = await benignKeyMentor.consult({
      permit: pBenignKey.permit,
      request: pBenignKey.request,
      currentStep: 45,
    })
    expect(benignGameKeyHttpCalled).toBe(true)
    expect(benignKeyRes.skippedReason).toBeUndefined()
    expect(benignKeyRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 8d. `P1-Mentor Privacy` R8 (`N4013, 4017-4045`): Inline `key=value` / `key: value` credential expressions
    // inside `knownConstraints` MUST be blocked by Node's final outbound egress guard with ZERO HTTP calls (`0`),
    // while benign `sceneKey=chamber_b` / `doorKey=EmblemKey` constraints pass cleanly!
    for (const [cIdx, inlineSecretConstraint] of [
      'serviceApiKey=plainserviceval',
      'serviceapiKey: plainserviceval',
    ].entries()) {
      let inlineConstraintHttpCalls = 0
      const inlineWrappedGate = {
        ...supervisor.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof supervisor.permitGate.consumeOutboundPermit>[0]) {
          const res = supervisor.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [inlineSecretConstraint],
            },
          }
        },
      }
      const inlineConstraintMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: supervisor.quarantine,
        permitGate: inlineWrappedGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: secretApiKey,
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          inlineConstraintHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pInlineConstraint = issueTestPermit({
        supervisor,
        requestId: `req-mentor-r8-inline-constraint-${cIdx}`,
        stepIndex: 45,
        capability: 'epistemic.consult',
      })
      const inlineConstraintRes = await inlineConstraintMentor.consult({
        permit: pInlineConstraint.permit,
        request: pInlineConstraint.request,
        currentStep: 45,
      })
      expect(inlineConstraintHttpCalls).toBe(0)
      expect(inlineConstraintRes.receipt.status).toBe('skipped')
      expect(inlineConstraintRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Mentor configured WITHOUT `trustedVisualFrames` MUST reject attached visual evidence!
    const registrylessVisualMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      allowVisualEvidence: true,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => makeLowLevelStreamResponse(['{}']).response),
    })!
    const obsId46Missing = 'obs:step-46-req-missing-vreg'
    const capturedRecord46Missing = trustedVisualRegistry.registerCapturedCrop({
      sourceObservationId: obsId46Missing,
      timelineId: supervisor.sandbox.getTimelineId(),
      timelineEpoch: supervisor.sandbox.getTimelineEpoch(),
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: validCroppedPng,
    })
    const pMissingVReg = issueTestPermit({
      supervisor,
      requestId: 'req-missing-vreg',
      stepIndex: 46,
      capability: 'epistemic.consult',
      visualCropDigest: capturedRecord46Missing.visualCropDigest,
    })
    const missingVRegConsult = await registrylessVisualMentor.consult({
      permit: pMissingVReg.permit,
      request: pMissingVReg.request,
      currentStep: 46,
      visualEvidence: {
        sourceObservationId: pMissingVReg.obsId,
        timelineId: pMissingVReg.request.timelineId,
        timelineEpoch: pMissingVReg.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: validCroppedPng,
      },
    })
    expect(missingVRegConsult.receipt.status).toBe('skipped')
    expect(missingVRegConsult.skippedReason).toBe('visual_rejected:missing_trusted_visual_frame_registry')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const obsId47 = 'obs:step-47-req-bad-visual-prov'
    const capturedRecord47 = trustedVisualRegistry.registerCapturedCrop({
      sourceObservationId: obsId47,
      timelineId: supervisor.sandbox.getTimelineId(),
      timelineEpoch: supervisor.sandbox.getTimelineEpoch(),
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 100, y: 100, width: 64, height: 48 },
      pngBuffer: validCroppedPng,
    })
    const pBadProv = issueTestPermit({
      supervisor,
      requestId: 'req-bad-visual-prov',
      stepIndex: 47,
      capability: 'epistemic.consult',
      visualCropDigest: capturedRecord47.visualCropDigest,
    })
    const badProvConsult = await mentor.consult({
      permit: pBadProv.permit,
      request: pBadProv.request,
      currentStep: 47,
      visualEvidence: {
        sourceObservationId: 'obs:unverified-frame-999',
        timelineId: pBadProv.request.timelineId,
        timelineEpoch: pBadProv.request.timelineEpoch,
        fullViewport: { width: 1280, height: 720 },
        cropRect: { x: 100, y: 100, width: 64, height: 48 },
        pngBuffer: validCroppedPng,
      },
    })
    expect(v.safeParse(OpaqueEpistemicToolReceiptSchema, badProvConsult.receipt).success).toBe(true)
    expect(badProvConsult.receipt.status).toBe('skipped')
    expect(badProvConsult.receipt.skippedReason).toBe('visual_rejected:visual_provenance_mismatch')
    expect(badProvConsult.receipt.skippedReason!.length).toBeLessThanOrEqual(MAX_SKIPPED_REASON_CHARS)

    const overCapMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        const singleDraft = {
          claim: 'Try EmblemKey on DoorMechanismB.',
          proposedProbe: 'Click DoorMechanismB',
          probeContract: { actionOp: 'click', targetNameIncludes: 'DoorMechanismB' },
          preconditions: [{ kind: 'element_present', nameIncludes: 'DoorMechanismB' }],
          expectedObservableSignal: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB locked' } },
          ],
        }
        return makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [{ message: { content: JSON.stringify({ hypotheses: [singleDraft, singleDraft, singleDraft, singleDraft] }) } }],
          }),
        ]).response
      }),
    })!

    const pOverCap = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-over-3',
      stepIndex: 48,
      capability: 'epistemic.consult',
    })
    const overCapRes = await overCapMentor.consult({
      permit: pOverCap.permit,
      request: pOverCap.request,
      currentStep: 48,
    })
    expect(overCapRes.receipt.status).toBe('skipped')
    expect(overCapRes.skippedReason).toBe('invalid_mentor_hypothesis_schema')

    const bodyCaptchaMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () =>
        makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [{ message: { content: 'Please verify you are human and complete the security check to continue.' } }],
          }),
        ]).response,
      ),
    })!

    const p200Captcha = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-200-captcha',
      stepIndex: 50,
      capability: 'epistemic.consult',
    })
    const bodyCaptchaRes = await bodyCaptchaMentor.consult({
      permit: p200Captcha.permit,
      request: p200Captcha.request,
      currentStep: 50,
    })
    expect(bodyCaptchaRes.receipt.status).toBe('skipped')
    expect(bodyCaptchaRes.skippedReason).toBe('anti_bot_gated')

    const throwingMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: supervisor.quarantine,
      permitGate: supervisor.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: secretApiKey,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        throw new Error(`Upstream TLS failure with header Bearer ${secretApiKey}`)
      }),
    })!

    const pThrow = issueTestPermit({
      supervisor,
      requestId: 'req-mentor-throw',
      stepIndex: 52,
      capability: 'epistemic.consult',
    })
    const preparedConsult = throwingMentor.prepare({
      transactionId: 'tx-mentor-throw',
      capability: 'tool.execute:epistemic.consult',
      input: { permit: pThrow.permit, request: pThrow.request, currentStep: 52 },
      evidenceRefs: [pThrow.obsId],
    })
    const failedDispatch = await throwingMentor.execute(preparedConsult)
    expect(failedDispatch.status).toBe('failed')
    expect(JSON.stringify(failedDispatch)).not.toContain(secretApiKey)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-R9 single-read visualEvidence getter, cross-level permit splice & whitespace non-eviction, explicit <body> HTML scope & void-only self-closing & anchor heading rules, and nested LHS credential egress blocking', async () => {
    const r9TwoSlotPolicy: EpistemicPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 32,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
      persistVerifiedKnowledge: true,
    })

    // =========================================================================
    // 1. P1-03: Single-Read `consult({ get visualEvidence() ... })` When `allowVisualEvidence: false`
    // =========================================================================
    const { supervisor: visSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const visualRegistry = createTrustedVisualFrameRegistry()
    const { pngBuffer } = buildAuthenticRgbPngWithMetadata({
      width: 32,
      height: 32,
      secretAuthorText: 'OperatorLocalMachine',
    })

    let outboundBodiesSent: string[] = []
    const disabledVisualMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: visSup.quarantine,
      permitGate: visSup.permitGate,
      trustedVisualFrames: visualRegistry,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r9-visual-test-secret',
      allowVisualEvidence: false,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        outboundBodiesSent.push(reqParams.body ?? '')
        return makeLowLevelStreamResponse([
          JSON.stringify({
            choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }],
          }),
        ]).response
      }),
    })!

    // Case A: Dynamic getter returns `undefined` on Read #1 and valid visual evidence on Read #2 ->
    // `consult()` MUST read `visualEvidence` ONLY ONCE, consume with `attachingVisualEvidence: false`, and send ZERO `image_url`!
    const obsIdVisA = 'obs:step-10-req-r9-vis-flip-a'
    const cropCapA = visualRegistry.registerCapturedCrop({
      sourceObservationId: obsIdVisA,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 0, y: 0, width: 32, height: 32 },
      pngBuffer,
    })
    visSup.sandbox.recordTrustedVisualCapture(cropCapA)
    const pVisFlipA = issueTestPermit({
      supervisor: visSup,
      requestId: 'req-r9-vis-flip-a',
      stepIndex: 10,
      capability: 'epistemic.consult',
      policy: r9TwoSlotPolicy,
      withRegisteredAffordances: true,
      visualCropDigest: cropCapA.visualCropDigest,
    })

    let visualGetterReadsA = 0
    const consultParamsFlipA = {
      permit: pVisFlipA.permit,
      request: pVisFlipA.request,
      currentStep: 10,
    } as Parameters<typeof disabledVisualMentor.consult>[0]
    Object.defineProperty(consultParamsFlipA, 'visualEvidence', {
      enumerable: true,
      get() {
        visualGetterReadsA += 1
        return visualGetterReadsA === 1
          ? undefined
          : {
              sourceObservationId: obsIdVisA,
              timelineId: 'tl-primary',
              timelineEpoch: 1,
              fullViewport: { width: 1280, height: 720 },
              cropRect: { x: 0, y: 0, width: 32, height: 32 },
              pngBuffer,
            }
      },
    })

    const resFlipA = await disabledVisualMentor.consult(consultParamsFlipA)
    expect(visualGetterReadsA).toBe(1)
    expect(resFlipA.receipt.status).toBe('no_actionable_hypothesis')
    expect(outboundBodiesSent).toHaveLength(1)
    expect(outboundBodiesSent[0]).not.toContain('image_url')
    expect(outboundBodiesSent[0]).not.toContain('data:image/png')

    // Case B: Dynamic getter returns visual evidence on Read #1 (and `undefined` on Read #2) ->
    // `consult()` reads `visualEvidence` ONLY ONCE, immediately rejects with `visual_evidence_disabled_on_mentor`, `0` HTTP calls!
    outboundBodiesSent = []
    const pVisFlipB = issueTestPermit({
      supervisor: visSup,
      requestId: 'req-r9-vis-flip-b',
      stepIndex: 12,
      capability: 'epistemic.consult',
      policy: r9TwoSlotPolicy,
      withRegisteredAffordances: true,
    })
    let visualGetterReadsB = 0
    let nestedCropGetterReadsB = 0
    const visualObjWithNestedGetter = {
      sourceObservationId: pVisFlipB.obsId,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      fullViewport: { width: 1280, height: 720 },
      pngBuffer,
    } as NonNullable<Parameters<typeof disabledVisualMentor.consult>[0]['visualEvidence']>
    Object.defineProperty(visualObjWithNestedGetter, 'cropRect', {
      enumerable: true,
      get() {
        nestedCropGetterReadsB += 1
        return { x: 0, y: 0, width: 32, height: 32 }
      },
    })
    const consultParamsFlipB = {
      permit: pVisFlipB.permit,
      request: pVisFlipB.request,
      currentStep: 12,
    } as Parameters<typeof disabledVisualMentor.consult>[0]
    Object.defineProperty(consultParamsFlipB, 'visualEvidence', {
      enumerable: true,
      get() {
        visualGetterReadsB += 1
        return visualGetterReadsB === 1 ? visualObjWithNestedGetter : undefined
      },
    })

    const resFlipB = await disabledVisualMentor.consult(consultParamsFlipB)
    expect(visualGetterReadsB).toBe(1)
    expect(nestedCropGetterReadsB).toBe(1)
    expect(resFlipB.receipt.status).toBe('skipped')
    expect(resFlipB.skippedReason).toBe('visual_evidence_disabled_on_mentor')
    expect(outboundBodiesSent).toHaveLength(0)
    expect(visSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // =========================================================================
    // 2. P1-06: Node `.execute()` / `.inspect()` Cross-Level Splice & Whitespace Non-Eviction
    // =========================================================================
    const { supervisor: slotSup } = createEpistemicSupervisorWithAuditor({ initialStep: 15 })
    const slotWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: slotSup.quarantine,
      permitGate: slotSup.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => makeLowLevelStreamResponse(['<html><body>Clean</body></html>']).response),
    })
    const slotMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: slotSup.quarantine,
      permitGate: slotSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r9-slot-secret',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => makeLowLevelStreamResponse(['{}']).response),
    })!

    const nodeA = issueTestPermit({
      supervisor: slotSup,
      requestId: 'req-r9-node-a',
      stepIndex: 15,
      policy: r9TwoSlotPolicy,
    })
    const nodeB = issueTestPermit({
      supervisor: slotSup,
      requestId: 'req-r9-node-b',
      stepIndex: 15,
      policy: r9TwoSlotPolicy,
    })
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (a) Incomplete outer `{ permitId: A }` + incomplete request `{ requestId: A }` (cross-level splicing) MUST NOT release A!
    await expect(
      slotWeb.execute(
        slotWeb.prepare({
          transactionId: 'tx-r9-cross-level-splice',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: { permitId: nodeA.permit.permitId },
            request: { requestId: nodeA.request.requestId },
          },
          evidenceRefs: [nodeA.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    await expect(
      slotMentor.inspect({
        requestId: 'insp-r9-cross-level-splice',
        capability: 'tool.inspect:epistemic.consult',
        input: {
          permit: { permitId: nodeA.permit.permitId },
          request: { requestId: nodeA.request.requestId },
        },
        evidenceRefs: [nodeA.obsId],
      }),
    ).rejects.toThrow()
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (b) Whitespace-padded outer `permitId: "${A} "` + corrupt request IDs MUST NOT release A!
    await expect(
      slotWeb.execute(
        slotWeb.prepare({
          transactionId: 'tx-r9-padded-outer',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: { ...nodeA.permit, permitId: `${nodeA.permit.permitId} ` },
            request: { requestId: 'corrupt-id' },
          },
          evidenceRefs: [nodeA.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (c) Full intact outer `nodeA.permit` paired with conflicting `nodeB.request.requestId` MUST NOT release A!
    await expect(
      slotWeb.execute(
        slotWeb.prepare({
          transactionId: 'tx-r9-cross-ticket-full',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: nodeA.permit,
            request: { requestId: nodeB.request.requestId },
          },
          evidenceRefs: [nodeA.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (d) Full intact outer `nodeB.permit` + non-conflicting `request.permitId = nodeB.permit.permitId` + corrupt `request.requestId`
    //     cleanly releases B (leaving A intact at concurrency count = 1)!
    await expect(
      slotWeb.execute(
        slotWeb.prepare({
          transactionId: 'tx-r9-clean-release-b',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: nodeB.permit,
            request: { permitId: nodeB.permit.permitId, requestId: 'corrupt-req-id' },
          },
          evidenceRefs: [nodeB.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // And `nodeA` executes cleanly!
    const cleanExecA = await slotWeb.execute(
      slotWeb.prepare({
        transactionId: 'tx-r9-exec-a-clean',
        capability: 'tool.execute:epistemic.search',
        input: { permit: nodeA.permit, request: nodeA.request, currentStep: 15 },
        evidenceRefs: [nodeA.obsId],
      }),
    )
    expect(cleanExecA.status).toBe('dispatched')
    expect(slotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // =========================================================================
    // 3. P1-09: Explicit `<body>` Scope for `text/html`, Void-Only Self-Closing `<template data-path=/docs/>`,
    //           Ambiguous Nested `<script>`, & `<a class="result__a"><h5></h5>OutsideTitle</a>`
    // =========================================================================
    // (a) `text/html` without explicit `<body>...</body>` MUST yield empty verified body (`""`)!
    expect(extractCleanReadableBodyTextFromHtml('<p>Click DoorMechanismB with EmblemKey.</p>')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('<html><head><title>Guide</title></head><p>Outside body</p></html>')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('<html><body><p>Inside explicit body</p></body></html>')).toBe('Inside explicit body')

    // (b) `<template data-path=/docs/>` MUST NOT self-close (unquoted attribute trailing `/` + non-void `<template>`)!
    expect(parseHtmlTagAttributes('<template data-path=/docs/>').get('data-path')).toBe('/docs/')
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><template data-path=/docs/>Ghost hidden text</template></body></html>'),
    ).toBe('')
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><template data-path=/docs/><div class="result"><a class="result__a" href="https://guide.example.org/ghost">Ghost Link</a><div class="result__snippet">Snippet</div></div></template></body></html>',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])

    // (c) Ambiguous nested `<script>` or unclosed `<script>` / `<style>` fails closed to `""`!
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><script>const x = "<script>";</script><p>DoorMechanismB</p></body></html>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><p>Before</p><script>unterminated()</body></html>'),
    ).toBe('')

    // (d) `<a class="result__a"><h5></h5>OutsideTitle</a>` (containerized) AND true uncontainerized fallback
    //     mixed inside/outside heading text MUST BOTH be rejected separately (`R9 L200`)!
    const containerizedEmptyInnerHeadingHtml = [
      '<html><body>',
      '<div class="result">',
      '  <a class="result__a" href="https://guide.example.org/empty-h5"><h5></h5>OutsideTitle</a>',
      '  <div class="result__snippet">Valid snippet text</div>',
      '</div>',
      '</body></html>',
    ].join('\n')
    expect(parsePublicWebSearchHtmlResults(containerizedEmptyInnerHeadingHtml, 'https://search.example.org/html', 5)).toEqual([])

    const uncontainerizedMixedHeadingHtml = [
      '<html><body>',
      '<a class="result__a" href="https://guide.example.org/mixed-h5"><h5>Inside</h5>OutsideTail</a>',
      '<a class="result__a" href="https://guide.example.org/empty-h5-fb"><h5></h5>FallbackOutside</a>',
      '</body></html>',
    ].join('\n')
    expect(parsePublicWebSearchHtmlResults(uncontainerizedMixedHeadingHtml, 'https://search.example.org/html', 5)).toEqual([])

    // End-to-end Web Search test: `text/html` destination returning `<p>...</p>` WITHOUT `<body>` -> `pagesFetched === 0`, `0` hypotheses!
    const { supervisor: htmlSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    const bodylessHtmlWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: htmlSup.quarantine,
      permitGate: htmlSup.permitGate,
      searchUrlTemplate: 'https://search.example.org/q?q={query}',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'search.example.org') {
          return makeLowLevelStreamResponse(
            [
              '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/bodyless">DoorMechanismB Guide</a><div class="result__snippet">Click DoorMechanismB with EmblemKey and NpcElder</div></div></body></html>',
            ],
            { headers: { 'content-type': 'text/html; charset=utf-8' } },
          ).response
        }
        // Returns `text/html` fragment WITHOUT `<body>...</body>`!
        return makeLowLevelStreamResponse(
          ['<p>Click DoorMechanismB after NpcElder gives EmblemKey to unseal DoorMechanismB.</p>'],
          { headers: { 'content-type': 'text/html; charset=utf-8' } },
        ).response
      }),
    })
    const pBodyless = issueTestPermit({
      supervisor: htmlSup,
      requestId: 'req-r9-bodyless-html',
      stepIndex: 20,
      policy: r9TwoSlotPolicy,
      withRegisteredAffordances: true,
    })
    const bodylessRes = await bodylessHtmlWeb.search({
      permit: pBodyless.permit,
      request: pBodyless.request,
      currentStep: 20,
    })
    expect(bodylessRes.telemetry.pagesFetched).toBe(0)
    expect(bodylessRes.telemetry.skippedUrls.some(s => s.reason === 'empty_or_unreadable_page_body')).toBe(true)
    expect(bodylessRes.receipt.hypothesisIds).toEqual([])
    expect(bodylessRes.receipt.status).toBe('no_actionable_hypothesis')

    // =========================================================================
    // 4. P1-Mentor Privacy: Overlapping / Chained / Quoted LHS Credential Assignments (`0` HTTP calls!)
    // =========================================================================
    const { supervisor: privSup } = createEpistemicSupervisorWithAuditor({ initialStep: 25 })
    for (const [idx, badConstraint] of [
      'note: serviceApiKey=plainserviceval',
      'sceneKey=room&serviceApiKey=plainserviceval',
      'cfg={"note":"x","serviceapiKey":"plainval"}',
    ].entries()) {
      let httpCalls = 0
      const postPermitInjectingGate = {
        ...privSup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof privSup.permitGate.consumeOutboundPermit>[0]) {
          const res = privSup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [badConstraint],
            },
          }
        },
      }
      const chainedPrivMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: privSup.quarantine,
        permitGate: postPermitInjectingGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-r9-priv-secret',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          httpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pChained = issueTestPermit({
        supervisor: privSup,
        requestId: `req-r9-chained-priv-${idx}`,
        stepIndex: 25 + idx,
        capability: 'epistemic.consult',
        policy: r9TwoSlotPolicy,
        withRegisteredAffordances: true,
      })
      const chainedRes = await chainedPrivMentor.consult({
        permit: pChained.permit,
        request: pChained.request,
        currentStep: 25 + idx,
      })
      expect(httpCalls).toBe(0)
      expect(chainedRes.receipt.status).toBe('skipped')
      expect(chainedRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(privSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Positive benign control: `"note: sceneKey=room&doorKey=brass"` in `knownConstraints` + `{ doorKey: 'brass', sceneKey: 'room' }`
    // in `registeredAffordances` passes Core query building, pre-permit check, AND Node's final recursive egress check (`1` HTTP call)!
    let benignHttpCalls = 0
    const benignChainedMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: privSup.quarantine,
      permitGate: privSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r9-priv-secret',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benignObsId = 'obs:step-30-req-r9-benign-chained'
    const benignGoalId = 'goal_req-r9-benign-chained'
    buildExhaustedProbeRecords(privSup, benignGoalId, 30, 'tl-primary', 1)
    const benignObsRec = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-30-benign-chained',
        surfaceHash: 'hash-30-benign-chained',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [benignObsId],
      },
      {
        evidenceId: benignObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 30,
        obstacleContextTag: benignGoalId,
      },
    )
    const issuedBenignChained = privSup.authorizeAndIssuePermit({
      requestId: 'req-r9-benign-chained',
      escalation: {
        stepIndex: 30,
        policy: r9TwoSlotPolicy,
        blockedGoalId: benignGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benignObsId],
        observedEvidenceById: { [benignObsId]: benignObsRec },
        registeredAffordances: buildDoorRegisteredAffordances(benignGoalId, {
          doorKey: 'brass',
          sceneKey: 'room',
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benignObsId], confidence: 0.96 },
      ],
      knownConstraints: ['note: sceneKey=room&doorKey=brass&keyCount=2'],
    })
    const benignChainedRes = await benignChainedMentor.consult({
      permit: issuedBenignChained.queryResult!.permit!,
      request: issuedBenignChained.queryResult!.request!,
      currentStep: 30,
    })
    expect(benignHttpCalls).toBe(1)
    expect(benignChainedRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(privSup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-R10 closures: HTML literal > tag close, 3-state single <body> FSM, ASCII HTML5 raw-text end tags, search ambiguity propagation & sibling empty-heading rejection, single-read Node permit/request getters, and spaced/escaped quoted LHS credential keys', async () => {
    const r10TwoSlotPolicy: EpistemicPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 16,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
    })

    // =========================================================================
    // 1. P1-09 (R9 L175-201): Literal `>` Close, 3-State `<body>` FSM, HTML5 ASCII Whitespace,
    //    Search Ambiguity Propagation, & Sibling Empty-Heading Rejection
    // =========================================================================
    // (a) Truncated EOF tag without literal `>` (`<body>Guide</body`) MUST fail closed (`""`)!
    expect(extractCleanReadableBodyTextFromHtml('<body>Guide</body')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('<html><body>Guide</body   ')).toBe('')

    // (b) 3-state `<body>` FSM: reject duplicate `<body></body><body>Guide`, unclosed 2nd `<body>`, and nested `<body>`!
    expect(extractCleanReadableBodyTextFromHtml('<body></body><body>Guide')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('<body></body><body>Guide</body>')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('<body>First<body>Nested</body></body>')).toBe('')
    expect(extractCleanReadableBodyTextFromHtml('</body><body>Guide</body>')).toBe('')

    // (c) Raw-text `</script` and `</style` end tags MUST require strict HTML5 ASCII whitespace (`\t\n\f\r `) or `/` or `>`!
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><script>const s = "</script\u00A0>";</script><p>After</p></body></html>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><style>.a::after{content:"</style\u2028>"}</style><p>After</p></body></html>'),
    ).toBe('')

    // (d) Search HTML parser inherits ambiguity & truncated-EOF fail-closed diagnostics (`N2060`)!
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><script>const x = "<script>";</script><div class="result"><a class="result__a" href="https://guide.example.org/a">Hit</a></div></body></html>',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/a">Hit</a',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])

    // (e) Empty or disconnected sibling heading before `result__a` in both containerized AND uncontainerized scopes MUST reject!
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result"><h4></h4><a class="result__a" href="https://guide.example.org/sib">Sibling Title</a><div class="result__snippet">Snippet</div></div></body></html>',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result"><h4>Disconnected Heading</h4><a class="result__a" href="https://guide.example.org/sib2">Separate Link</a></div></body></html>',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><h4></h4><a class="result__a" href="https://guide.example.org/fb-sib">Fallback Sibling</a></body></html>',
        'https://search.example.org/html',
        5,
      ),
    ).toEqual([])

    // End-to-end Web Search: duplicate `<body></body><body>...</body>` destination -> `pagesFetched === 0`, `0` hypotheses!
    const { supervisor: r10HtmlSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const dupBodyWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: r10HtmlSup.quarantine,
      permitGate: r10HtmlSup.permitGate,
      searchUrlTemplate: 'https://search.example.org/q?q={query}',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (reqParams) => {
        if (reqParams.originalHostname === 'search.example.org') {
          return makeLowLevelStreamResponse(
            [
              '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/dup-body">DoorMechanismB Guide</a><div class="result__snippet">DoorMechanismB EmblemKey NpcElder</div></div></body></html>',
            ],
            { headers: { 'content-type': 'text/html; charset=utf-8' } },
          ).response
        }
        return makeLowLevelStreamResponse(
          ['<html><body></body><body>Click DoorMechanismB with EmblemKey after NpcElder</body></html>'],
          { headers: { 'content-type': 'text/html; charset=utf-8' } },
        ).response
      }),
    })
    const pDupBody = issueTestPermit({
      supervisor: r10HtmlSup,
      requestId: 'req-r10-dup-body',
      stepIndex: 10,
      policy: r10TwoSlotPolicy,
      withRegisteredAffordances: true,
    })
    const dupBodyRes = await dupBodyWeb.search({
      permit: pDupBody.permit,
      request: pDupBody.request,
      currentStep: 10,
    })
    expect(dupBodyRes.telemetry.pagesFetched).toBe(0)
    expect(dupBodyRes.telemetry.skippedUrls.some(s => s.reason === 'empty_or_unreadable_page_body')).toBe(true)
    expect(dupBodyRes.receipt.hypothesisIds).toEqual([])

    // =========================================================================
    // 2. P1-06 (R9 L95-127): Node Single-Read Stateful Permit Getter & Throwing `groundedTerms` Cleanup
    // =========================================================================
    const { supervisor: r10SlotSup } = createEpistemicSupervisorWithAuditor({ initialStep: 15 })
    const r10SlotWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: r10SlotSup.quarantine,
      permitGate: r10SlotSup.permitGate,
      searchUrlTemplate: 'https://search.example.org/q?q={query}',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () =>
        makeLowLevelStreamResponse(['<html><body></body></html>'], { headers: { 'content-type': 'text/html' } }).response,
      ),
    })

    const nodeSlotA = issueTestPermit({
      supervisor: r10SlotSup,
      requestId: 'req-r10-node-a',
      stepIndex: 15,
      policy: r10TwoSlotPolicy,
    })
    const nodeSlotB = issueTestPermit({
      supervisor: r10SlotSup,
      requestId: 'req-r10-node-b',
      stepIndex: 16,
      policy: r10TwoSlotPolicy,
    })
    expect(r10SlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (a) Stateful `permit.permitId` getter (Read #1 `"${nodeSlotA.permit.permitId} "` -> Read #2 valid):
    //     Node `execute` reads `permit.permitId` ONLY ONCE and NEVER evicts `nodeSlotA`!
    let nodeFlipReads = 0
    const nodeFlipPermitA = { ...nodeSlotA.permit }
    Object.defineProperty(nodeFlipPermitA, 'permitId', {
      enumerable: true,
      get() {
        nodeFlipReads += 1
        return nodeFlipReads === 1 ? `${nodeSlotA.permit.permitId} ` : nodeSlotA.permit.permitId
      },
    })
    await expect(
      r10SlotWeb.execute(
        r10SlotWeb.prepare({
          transactionId: 'tx-r10-node-flip-a',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: nodeFlipPermitA,
            request: { ...nodeSlotA.request, permitId: 'bad-p', requestId: 'bad-r' },
            currentStep: 16,
          },
          evidenceRefs: [nodeSlotA.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(nodeFlipReads).toBe(1)
    expect(r10SlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (b) Throwing `request.groundedTerms` getter on `nodeSlotB` -> single-read `request.permitId` + `request.requestId`
    //     captured FIRST, `nodeSlotB` cleaned up in `finally`, and `nodeSlotA` remains intact (`active === 1`)!
    let nodeThrowingTermsReads = 0
    const nodeThrowingReqB = { ...nodeSlotB.request }
    Object.defineProperty(nodeThrowingReqB, 'groundedTerms', {
      enumerable: true,
      get() {
        nodeThrowingTermsReads += 1
        throw new Error('Synthetic Node groundedTerms getter crash')
      },
    })
    await expect(
      r10SlotWeb.execute(
        r10SlotWeb.prepare({
          transactionId: 'tx-r10-node-throw-terms-b',
          capability: 'tool.execute:epistemic.search',
          input: {
            permit: nodeSlotB.permit,
            request: nodeThrowingReqB,
            currentStep: 16,
          },
          evidenceRefs: [nodeSlotB.obsId],
        }),
      ),
    ).rejects.toThrow(/Synthetic Node groundedTerms getter crash/)
    expect(nodeThrowingTermsReads).toBe(1)
    expect(r10SlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    const settleRemainingNodeA = await r10SlotWeb.execute(
      r10SlotWeb.prepare({
        transactionId: 'tx-r10-node-settle-a',
        capability: 'tool.execute:epistemic.search',
        input: { permit: nodeSlotA.permit, request: nodeSlotA.request, currentStep: 16 },
        evidenceRefs: [nodeSlotA.obsId],
      }),
    )
    expect(settleRemainingNodeA.status).toBe('dispatched')
    expect(r10SlotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // =========================================================================
    // 3. P1-Mentor Privacy (R9 L204-230): Spaced & Escaped Quoted LHS Credential Keys (`0` HTTP calls!)
    // =========================================================================
    const { supervisor: r10PrivSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    for (const [idx, spacedSecret] of [
      'cfg={"service API Key":"plainserviceval"}',
      '{"provider Private Key":"plainproviderval"}',
      '{"client\\u0020secret":"plainclientval"}',
    ].entries()) {
      let httpCalls = 0
      const injectingGate = {
        ...r10PrivSup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof r10PrivSup.permitGate.consumeOutboundPermit>[0]) {
          const res = r10PrivSup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [spacedSecret],
            },
          }
        },
      }
      const spacedPrivMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: r10PrivSup.quarantine,
        permitGate: injectingGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-r10-priv-secret',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          httpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pSpaced = issueTestPermit({
        supervisor: r10PrivSup,
        requestId: `req-r10-spaced-priv-${idx}`,
        stepIndex: 20 + idx,
        capability: 'epistemic.consult',
        policy: r10TwoSlotPolicy,
        withRegisteredAffordances: true,
      })
      const spacedRes = await spacedPrivMentor.consult({
        permit: pSpaced.permit,
        request: pSpaced.request,
        currentStep: 20 + idx,
      })
      expect(httpCalls).toBe(0)
      expect(spacedRes.receipt.status).toBe('skipped')
      expect(spacedRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(r10PrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign spaced game keys (`"scene Key"`, `"door Key"`) pass end-to-end (`1` HTTP call):
    let benignSpacedHttpCalls = 0
    const benignSpacedMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r10PrivSup.quarantine,
      permitGate: r10PrivSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r10-priv-secret',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignSpacedHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benignSpacedObsId = 'obs:step-25-req-r10-benign-spaced'
    const benignSpacedGoalId = 'goal_req-r10-benign-spaced'
    buildExhaustedProbeRecords(r10PrivSup, benignSpacedGoalId, 25, 'tl-primary', 1)
    const benignSpacedObs = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-25-benign-spaced',
        surfaceHash: 'hash-25-benign-spaced',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [benignSpacedObsId],
      },
      {
        evidenceId: benignSpacedObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 25,
        obstacleContextTag: benignSpacedGoalId,
      },
    )
    const issuedBenignSpaced = r10PrivSup.authorizeAndIssuePermit({
      requestId: 'req-r10-benign-spaced',
      escalation: {
        stepIndex: 25,
        policy: r10TwoSlotPolicy,
        blockedGoalId: benignSpacedGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benignSpacedObsId],
        observedEvidenceById: { [benignSpacedObsId]: benignSpacedObs },
        registeredAffordances: buildDoorRegisteredAffordances(benignSpacedGoalId),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benignSpacedObsId], confidence: 0.96 },
      ],
      knownConstraints: ['cfg={"scene Key":"town","door Key":"brass"}'],
    })
    const benignSpacedRes = await benignSpacedMentor.consult({
      permit: issuedBenignSpaced.queryResult!.permit!,
      request: issuedBenignSpaced.queryResult!.request!,
      currentStep: 25,
    })
    expect(benignSpacedHttpCalls).toBe(1)
    expect(benignSpacedRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(r10PrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-R11 Node boundaries: <body> 3-state FSM inside ignored subtrees & unquoted < tag rejection (P1-09), independent rec.request cleanup when outer rec.permit getter throws (P1-06), and single-pass escaped quoted credential LHS blocking (P1-Mentor)', async () => {
    // 1. P1-09 (R10 L164-179): `<body>` 3-state FSM enforced even inside `<nav>` / `<header>` / `<template>` ignored subtrees + unquoted `<` inside open tags!
    expect(
      extractCleanReadableBodyTextFromHtml('<body>Guide<nav><body>Nested</body></nav></body>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<body>Guide<header></body></header>Trailing</body>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<body>Guide<template><body>TemplateNestedBody</body></template></body>'),
    ).toBe('')

    // Unquoted `<` inside an open tag before `>` fails closed across BOTH reader and search parser:
    expect(
      extractCleanReadableBodyTextFromHtml(
        '<html><body><div title=a<b class="guide"><p>Click DoorMechanismB to unseal.</p></div></body></html>',
      ),
    ).toBe('')
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result" data-cmp=1<2><a class="result__a" href="https://guide.example.org/walkthrough">Walkthrough</a></div></body></html>',
        'https://html.duckduckgo.com/html/',
      ),
    ).toEqual([])
    // Quoted `<` inside attribute value remains valid HTML and parses cleanly:
    expect(
      extractCleanReadableBodyTextFromHtml(
        '<html><body><div data-note="1 < 2"><p>Click DoorMechanismB to unseal.</p></div></body></html>',
      ),
    ).toBe('Click DoorMechanismB to unseal.')

    // End-to-end Web Search Adapter: nested `<body>` inside `<nav>` fails `pageVerifiedClean` (`pagesFetched === 0`, `0` hypotheses)!
    const r11TwoSlotPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 24,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
    })
    const { supervisor: r11WebSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const pNestedBody = issueTestPermit({
      supervisor: r11WebSup,
      requestId: 'req-r11-nested-body-in-nav',
      stepIndex: 10,
      capability: 'epistemic.search',
      policy: r11TwoSlotPolicy,
      withRegisteredAffordances: true,
    })
    const nestedBodyWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: r11WebSup.quarantine,
      permitGate: r11WebSup.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
        if (req.url.hostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse(
            [
              '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/nested-body">Guide</a></div></body></html>',
            ],
            { status: 200, headers: { 'content-type': 'text/html' } },
          ).response
        }
        return makeLowLevelStreamResponse(
          ['<html><body>Click DoorMechanismB to open.<nav><body>Nested</body></nav></body></html>'],
          { status: 200, headers: { 'content-type': 'text/html' } },
        ).response
      }),
    })
    const nestedBodyRes = await nestedBodyWeb.search({
      permit: pNestedBody.permit,
      request: pNestedBody.request,
      currentStep: 10,
    })
    expect(nestedBodyRes.telemetry.pagesFetched).toBe(0)
    expect(nestedBodyRes.telemetry.skippedUrls.some(s => s.reason === 'empty_or_unreadable_page_body')).toBe(true)
    expect(nestedBodyRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(r11WebSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
    expect(r11WebSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 2. P1-06 (R10 L124, L129-131): Throwing outer `rec.permit` getter MUST NOT abort `rec.request` dual-ID capture or leak the slot!
    const { supervisor: r11CleanupSup } = createEpistemicSupervisorWithAuditor({ initialStep: 12 })
    const pSlotA = issueTestPermit({
      supervisor: r11CleanupSup,
      requestId: 'req-r11-node-slot-a',
      stepIndex: 12,
      capability: 'epistemic.search',
      policy: r11TwoSlotPolicy,
    })
    const pSlotB = issueTestPermit({
      supervisor: r11CleanupSup,
      requestId: 'req-r11-node-slot-b',
      stepIndex: 12,
      capability: 'epistemic.search',
      policy: r11TwoSlotPolicy,
    })
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    let cleanupHttpCalls = 0
    const cleanupWebAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: r11CleanupSup.quarantine,
      permitGate: r11CleanupSup.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        cleanupHttpCalls += 1
        return makeLowLevelStreamResponse(
          ['<html><body><div>No results</div></body></html>'],
          { status: 200, headers: { 'content-type': 'text/html' } },
        ).response
      }),
    })

    let webOuterPermitGetterReads = 0
    const throwingOuterPermitPayload: Record<string, unknown> = {
      request: pSlotB.request,
      currentStep: 12,
    }
    Object.defineProperty(throwingOuterPermitPayload, 'permit', {
      enumerable: true,
      get() {
        webOuterPermitGetterReads += 1
        throw new Error('Outer rec.permit getter exploded before Valibot parse')
      },
    })

    await expect(
      cleanupWebAdapter.execute(
        cleanupWebAdapter.prepare({
          transactionId: 'tx-r11-web-outer-permit-throw-b',
          capability: 'tool.execute:epistemic.search',
          input: throwingOuterPermitPayload,
          evidenceRefs: [pSlotB.obsId],
        }),
      ),
    ).rejects.toThrow(/Outer rec\.permit getter exploded/)
    expect(webOuterPermitGetterReads).toBe(1)
    expect(cleanupHttpCalls).toBe(0)
    // `pSlotB` was cleanly released via independent `rec.request` dual-ID capture, while `pSlotA` remained untouched!
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    const slotASettle = await cleanupWebAdapter.search({
      permit: pSlotA.permit,
      request: pSlotA.request,
      currentStep: 12,
    })
    expect(cleanupHttpCalls).toBe(1)
    expect(slotASettle.receipt.status).toBe('no_actionable_hypothesis')
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Mirror test on Mentor adapter (`rec.permit` getter throws while `rec.request` is valid):
    const pMentorSlotA = issueTestPermit({
      supervisor: r11CleanupSup,
      requestId: 'req-r11-mentor-slot-a',
      stepIndex: 14,
      capability: 'epistemic.consult',
      policy: r11TwoSlotPolicy,
    })
    const pMentorSlotB = issueTestPermit({
      supervisor: r11CleanupSup,
      requestId: 'req-r11-mentor-slot-b',
      stepIndex: 14,
      capability: 'epistemic.consult',
      policy: r11TwoSlotPolicy,
    })
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    let mentorCleanupHttpCalls = 0
    const cleanupMentorAdapter = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r11CleanupSup.quarantine,
      permitGate: r11CleanupSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r11-cleanup',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        mentorCleanupHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!

    let mentorOuterPermitGetterReads = 0
    const throwingMentorArgs: Record<string, unknown> = {
      request: pMentorSlotB.request,
      currentStep: 14,
    }
    Object.defineProperty(throwingMentorArgs, 'permit', {
      enumerable: true,
      get() {
        mentorOuterPermitGetterReads += 1
        throw new Error('Outer mentor rec.permit getter exploded')
      },
    })
    await expect(
      cleanupMentorAdapter.execute(
        cleanupMentorAdapter.prepare({
          transactionId: 'tx-r11-mentor-outer-permit-throw-b',
          capability: 'tool.execute:epistemic.consult',
          input: throwingMentorArgs,
          evidenceRefs: [pMentorSlotB.obsId],
        }),
      ),
    ).rejects.toThrow(/Outer mentor rec\.permit getter exploded/)
    expect(mentorOuterPermitGetterReads).toBe(1)
    expect(mentorCleanupHttpCalls).toBe(0)
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    await cleanupMentorAdapter.consult({
      permit: pMentorSlotA.permit,
      request: pMentorSlotA.request,
      currentStep: 14,
    })
    expect(mentorCleanupHttpCalls).toBe(1)
    expect(r11CleanupSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3. P1-Mentor Privacy (R10 L180-203): Single-pass escaped quoted LHS keys (`"service\\token"`) blocked at BOTH Core issuance AND Node final mentor egress guard (`0` HTTP calls)!
    const { supervisor: r11EscPrivSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    for (const [idx, escapedSecret] of [
      'cfg={"service\\\\token":"plainserviceval"}',
      '{"provider\\\\api_key":"plainproviderval"}',
      '{"oauth\\\\u0020refresh\\\\token":"plainrefreshval"}',
    ].entries()) {
      let escHttpCalls = 0
      const injectingEscGate = {
        ...r11EscPrivSup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof r11EscPrivSup.permitGate.consumeOutboundPermit>[0]) {
          const res = r11EscPrivSup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [escapedSecret],
            },
          }
        },
      }
      const escMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: r11EscPrivSup.quarantine,
        permitGate: injectingEscGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-r11-esc-priv',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          escHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pEsc = issueTestPermit({
        supervisor: r11EscPrivSup,
        requestId: `req-r11-esc-priv-${idx}`,
        stepIndex: 20 + idx,
        capability: 'epistemic.consult',
        policy: r11TwoSlotPolicy,
        withRegisteredAffordances: true,
      })
      const escRes = await escMentor.consult({
        permit: pEsc.permit,
        request: pEsc.request,
        currentStep: 20 + idx,
      })
      expect(escHttpCalls).toBe(0)
      expect(escRes.receipt.status).toBe('skipped')
      expect(escRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(r11EscPrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign double-backslash game keys (`"scene\\Key"`, `"door\\Key"`) succeed (`1` HTTP call):
    let benignEscHttpCalls = 0
    const benignEscMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r11EscPrivSup.quarantine,
      permitGate: r11EscPrivSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r11-esc-benign',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignEscHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benignEscObsId = 'obs:step-26-r11-benign-esc'
    const benignEscGoalId = 'goal_r11_benign_esc'
    buildExhaustedProbeRecords(r11EscPrivSup, benignEscGoalId, 26, 'tl-primary', 1)
    const benignEscObs = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-26-benign-esc',
        surfaceHash: 'hash-26-benign-esc',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [benignEscObsId],
      },
      {
        evidenceId: benignEscObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 26,
        obstacleContextTag: benignEscGoalId,
      },
    )
    const issuedBenignEsc = r11EscPrivSup.authorizeAndIssuePermit({
      requestId: 'req-r11-benign-esc',
      escalation: {
        stepIndex: 26,
        policy: r11TwoSlotPolicy,
        blockedGoalId: benignEscGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benignEscObsId],
        observedEvidenceById: { [benignEscObsId]: benignEscObs },
        registeredAffordances: buildDoorRegisteredAffordances(benignEscGoalId),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benignEscObsId], confidence: 0.96 },
      ],
      knownConstraints: ['cfg={"scene\\\\Key":"town","door\\\\Key":"brass"}'],
    })
    const benignEscRes = await benignEscMentor.consult({
      permit: issuedBenignEsc.queryResult!.permit!,
      request: issuedBenignEsc.queryResult!.request!,
      currentStep: 26,
    })
    expect(benignEscHttpCalls).toBe(1)
    expect(benignEscRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(r11EscPrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-R12 Node boundaries: <template><body> & <div</body> HTML structural closure (P1-09), throw-undefined & reverse-request throw cleanup (P1-06-B), wrapper & registry single-read input/visual capture (P1-03), and 79/80/81/240-char quoted LHS credential blocking (P1-Mentor)', async () => {
    const r12Policy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 3,
      maxRequestsPerCampaign: 40,
      maxCampaignCost: 40,
      escalationCooldownSteps: 1,
      allowVisualEvidence: true,
    })

    // 1. P1-09 (R11 L223-245): Reject `<body>` opened/closed inside ignored subtrees (`<template><body></template>Guide</body>`),
    //    bare `<` immediately following a recognized tag name (`<body>Guide<div</body>`), and unquoted `<` inside declarations (`<!DOCTYPE html <body>...`):
    expect(
      extractCleanReadableBodyTextFromHtml('<template><body></template>Guide</body>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<body>Guide<template></body></template>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<body>Guide<div</body>'),
    ).toBe('')
    expect(
      extractCleanReadableBodyTextFromHtml('<!DOCTYPE html <body>Guide</body>'),
    ).toBe('')
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/item">Walkthrough</a><div</body></html>',
        'https://html.duckduckgo.com/html/',
      ),
    ).toEqual([])

    // End-to-end Web Search Adapter verification on BOTH `<template><body></template>Guide</body>` AND `<body>Guide<div</body>`:
    const { supervisor: r12HtmlSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    for (const [idx, malformedBodyHtml] of [
      '<html><template><body></template>Click DoorMechanismB to unseal.</body></html>',
      '<html><body>Click DoorMechanismB to unseal.<div</body></html>',
    ].entries()) {
      const pHtml = issueTestPermit({
        supervisor: r12HtmlSup,
        requestId: `req-r12-html-malformed-${idx}`,
        stepIndex: 10 + idx,
        capability: 'epistemic.search',
        policy: r12Policy,
        withRegisteredAffordances: true,
      })
      const htmlWeb = createAutonomousWebEpistemicSearchAdapter({
        quarantine: r12HtmlSup.quarantine,
        permitGate: r12HtmlSup.permitGate,
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
          if (req.url.hostname === 'html.duckduckgo.com') {
            return makeLowLevelStreamResponse(
              [
                `<html><body><div class="result"><a class="result__a" href="https://guide.example.org/p-${idx}">Guide</a></div></body></html>`,
              ],
              { status: 200, headers: { 'content-type': 'text/html' } },
            ).response
          }
          return makeLowLevelStreamResponse(
            [malformedBodyHtml],
            { status: 200, headers: { 'content-type': 'text/html' } },
          ).response
        }),
      })
      const htmlRes = await htmlWeb.search({
        permit: pHtml.permit,
        request: pHtml.request,
        currentStep: 10 + idx,
      })
      expect(htmlRes.telemetry.pagesFetched).toBe(0)
      expect(htmlRes.telemetry.skippedUrls.some(s => s.reason === 'empty_or_unreadable_page_body')).toBe(true)
      expect(htmlRes.receipt.status).toBe('no_actionable_hypothesis')
      expect(r12HtmlSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
      expect(r12HtmlSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // 2. P1-06-B (R11 L184-193, L414): `throw undefined` sentinel & reverse-request throw (valid outer `permit` + throwing outer `request` getter)
    //    MUST stop outbound dispatch (`0` HTTP calls) AND release ONLY the verified owner's unconsumed slot!
    const { supervisor: r12ThrowSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    let r12WebHttpCalls = 0
    const r12ThrowWeb = createAutonomousWebEpistemicSearchAdapter({
      quarantine: r12ThrowSup.quarantine,
      permitGate: r12ThrowSup.permitGate,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        r12WebHttpCalls += 1
        return makeLowLevelStreamResponse(
          ['<html><body><div>No results</div></body></html>'],
          { status: 200, headers: { 'content-type': 'text/html' } },
        ).response
      }),
    })
    let r12MentorHttpCalls = 0
    const r12ThrowMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r12ThrowSup.quarantine,
      permitGate: r12ThrowSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r12-throw-undef',
      allowVisualEvidence: false,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        r12MentorHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!

    const pKeepSibling = issueTestPermit({
      supervisor: r12ThrowSup,
      requestId: 'req-r12-keep-sibling',
      stepIndex: 20,
      capability: 'epistemic.search',
      policy: r12Policy,
    })

    // (a) Reverse-request exception (`permit` intact, `request` getter throws `undefined`):
    const pRevWeb = issueTestPermit({
      supervisor: r12ThrowSup,
      requestId: 'req-r12-rev-web',
      stepIndex: 20,
      capability: 'epistemic.search',
      policy: r12Policy,
    })
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const revWebInput: Record<string, unknown> = {
      permit: pRevWeb.permit,
      currentStep: 20,
    }
    Object.defineProperty(revWebInput, 'request', {
      enumerable: true,
      get() {
        // eslint-disable-next-line no-throw-literal
        throw undefined
      },
    })
    await expect(
      r12ThrowWeb.execute(
        r12ThrowWeb.prepare({
          transactionId: 'tx-r12-rev-web',
          capability: 'tool.execute:epistemic.search',
          input: revWebInput,
          evidenceRefs: [pRevWeb.obsId],
        }),
      ),
    ).rejects.toThrow()
    expect(r12WebHttpCalls).toBe(0)
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (b) `currentStep` getter throws `undefined` on direct `.search()` (MUST NOT treat as omitted `currentStep: undefined`!):
    const pStepUndefWeb = issueTestPermit({
      supervisor: r12ThrowSup,
      requestId: 'req-r12-step-undef-web',
      stepIndex: 21,
      capability: 'epistemic.search',
      policy: r12Policy,
    })
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const stepUndefParams = {
      permit: pStepUndefWeb.permit,
      request: pStepUndefWeb.request,
    } as Parameters<typeof r12ThrowWeb.search>[0]
    Object.defineProperty(stepUndefParams, 'currentStep', {
      enumerable: true,
      get() {
        // eslint-disable-next-line no-throw-literal
        throw undefined
      },
    })
    await expect(r12ThrowWeb.search(stepUndefParams)).rejects.toThrow()
    expect(r12WebHttpCalls).toBe(0)
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (c) `visualEvidence` getter throws `undefined` on Mentor `.consult()` & `.inspect()` even when `allowVisualEvidence: false`:
    const pVisUndefMentor = issueTestPermit({
      supervisor: r12ThrowSup,
      requestId: 'req-r12-vis-undef-mentor',
      stepIndex: 22,
      capability: 'epistemic.consult',
      policy: r12Policy,
      withRegisteredAffordances: true,
    })
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const visUndefConsultParams = {
      permit: pVisUndefMentor.permit,
      request: pVisUndefMentor.request,
      currentStep: 22,
    } as Parameters<typeof r12ThrowMentor.consult>[0]
    Object.defineProperty(visUndefConsultParams, 'visualEvidence', {
      enumerable: true,
      get() {
        // eslint-disable-next-line no-throw-literal
        throw undefined
      },
    })
    await expect(r12ThrowMentor.consult(visUndefConsultParams)).rejects.toThrow()
    expect(r12MentorHttpCalls).toBe(0)
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Reverse-request `Error` throw on Mentor `.inspect()`:
    const pRevMentorInspect = issueTestPermit({
      supervisor: r12ThrowSup,
      requestId: 'req-r12-rev-mentor-inspect',
      stepIndex: 23,
      capability: 'epistemic.consult',
      policy: r12Policy,
      withRegisteredAffordances: true,
    })
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const revMentorInspectInput: Record<string, unknown> = {
      permit: pRevMentorInspect.permit,
      currentStep: 23,
    }
    Object.defineProperty(revMentorInspectInput, 'request', {
      enumerable: true,
      get() {
        throw new Error('Reverse mentor request getter exploded')
      },
    })
    await expect(
      r12ThrowMentor.inspect({
        requestId: 'insp-r12-rev-mentor',
        capability: 'tool.inspect:epistemic.consult',
        input: revMentorInspectInput,
        evidenceRefs: [pRevMentorInspect.obsId],
      }),
    ).rejects.toThrow(/Reverse mentor request getter exploded/)
    expect(r12MentorHttpCalls).toBe(0)
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Sibling `pKeepSibling` remained untouched through all 4 failures and settles cleanly!
    const settledSib = await r12ThrowWeb.search({
      permit: pKeepSibling.permit,
      request: pKeepSibling.request,
      currentStep: 23,
    })
    expect(r12WebHttpCalls).toBe(1)
    expect(settledSib.receipt.status).toBe('no_actionable_hypothesis')
    expect(r12ThrowSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3. P1-03 Wrapper & Registry Single-Read (`N4425-4465, N5409-5462`):
    //    `registerCapturedCrop`, Web `.execute`/`.inspect`, and Mentor `.execute`/`.inspect` read `input` & `visualEvidence` getters AT MOST ONCE!
    const { supervisor: r12WrapSup } = createEpistemicSupervisorWithAuditor({ initialStep: 30 })
    const r12VisRegistry = createTrustedVisualFrameRegistry({ sandbox: r12WrapSup.sandbox })
    const { pngBuffer: r12Png } = buildAuthenticRgbPngWithMetadata({
      width: 32,
      height: 32,
      secretAuthorText: 'LocalHostMeta',
    })

    const regGetterReads: Record<string, number> = {}
    const bumpReg = (k: string) => {
      regGetterReads[k] = (regGetterReads[k] ?? 0) + 1
    }
    const bumpAndReturn = <T>(k: string, val: T): T => {
      bumpReg(k)
      return val
    }
    const obsIdWrapExec = 'obs:step-30-req-r12-wrap-exec'
    const obsIdWrapInsp = 'obs:step-31-req-r12-wrap-insp'
    const singleReadCropObj = {} as Parameters<typeof r12VisRegistry.registerCapturedCrop>[0]
    Object.defineProperties(singleReadCropObj, {
      sourceObservationId: { enumerable: true, get: () => bumpAndReturn('sourceObservationId', obsIdWrapExec) },
      timelineId: { enumerable: true, get: () => bumpAndReturn('timelineId', 'tl-primary') },
      timelineEpoch: { enumerable: true, get: () => bumpAndReturn('timelineEpoch', 1) },
      fullViewport: { enumerable: true, get: () => bumpAndReturn('fullViewport', { width: 1280, height: 720 }) },
      cropRect: { enumerable: true, get: () => bumpAndReturn('cropRect', { x: 0, y: 0, width: 32, height: 32 }) },
      pngBuffer: { enumerable: true, get: () => bumpAndReturn('pngBuffer', r12Png) },
    })
    const regCapExec = r12VisRegistry.registerCapturedCrop(singleReadCropObj)
    for (const k of ['sourceObservationId', 'timelineId', 'timelineEpoch', 'fullViewport', 'cropRect', 'pngBuffer'])
      expect(regGetterReads[k]).toBe(1)

    const regCapInsp = r12VisRegistry.registerCapturedCrop({
      sourceObservationId: obsIdWrapInsp,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 0, y: 0, width: 32, height: 32 },
      pngBuffer: r12Png,
    })

    const r12WrapMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r12WrapSup.quarantine,
      permitGate: r12WrapSup.permitGate,
      trustedVisualFrames: r12VisRegistry,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r12-wrap',
      allowVisualEvidence: true,
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () =>
        makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response,
      ),
    })!

    const pWrapExec = issueTestPermit({
      supervisor: r12WrapSup,
      requestId: 'req-r12-wrap-exec',
      stepIndex: 30,
      capability: 'epistemic.consult',
      policy: r12Policy,
      withRegisteredAffordances: true,
      visualCropDigest: regCapExec.visualCropDigest,
    })
    let mentorExecPreparedInputReads = 0
    let mentorExecVisualReads = 0
    const rawMentorExecInput: Record<string, unknown> = {
      permit: pWrapExec.permit,
      request: pWrapExec.request,
      currentStep: 30,
    }
    Object.defineProperty(rawMentorExecInput, 'visualEvidence', {
      enumerable: true,
      get() {
        mentorExecVisualReads += 1
        return {
          sourceObservationId: obsIdWrapExec,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          fullViewport: { width: 1280, height: 720 },
          cropRect: { x: 0, y: 0, width: 32, height: 32 },
          pngBuffer: r12Png,
        }
      },
    })
    const basePreparedExec = r12WrapMentor.prepare({
      transactionId: 'tx-r12-wrap-exec',
      capability: 'tool.execute:epistemic.consult',
      input: {},
      evidenceRefs: [pWrapExec.obsId],
    })
    Object.defineProperty(basePreparedExec, 'input', {
      enumerable: true,
      get() {
        mentorExecPreparedInputReads += 1
        return rawMentorExecInput
      },
    })
    const execReceipt = await r12WrapMentor.execute(basePreparedExec)
    expect(execReceipt.status).toBe('dispatched')
    expect(mentorExecPreparedInputReads).toBe(1)
    expect(mentorExecVisualReads).toBe(1)

    const pWrapInsp = issueTestPermit({
      supervisor: r12WrapSup,
      requestId: 'req-r12-wrap-insp',
      stepIndex: 31,
      capability: 'epistemic.consult',
      policy: r12Policy,
      withRegisteredAffordances: true,
      visualCropDigest: regCapInsp.visualCropDigest,
    })
    let mentorInspectInputReads = 0
    let mentorInspectVisualReads = 0
    const rawMentorInspectInput: Record<string, unknown> = {
      permit: pWrapInsp.permit,
      request: pWrapInsp.request,
      currentStep: 31,
    }
    Object.defineProperty(rawMentorInspectInput, 'visualEvidence', {
      enumerable: true,
      get() {
        mentorInspectVisualReads += 1
        return {
          sourceObservationId: obsIdWrapInsp,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          fullViewport: { width: 1280, height: 720 },
          cropRect: { x: 0, y: 0, width: 32, height: 32 },
          pngBuffer: r12Png,
        }
      },
    })
    const inspectParamsObj = {
      requestId: 'insp-r12-wrap',
      capability: 'tool.inspect:epistemic.consult',
      evidenceRefs: [pWrapInsp.obsId],
    } as Parameters<typeof r12WrapMentor.inspect>[0]
    Object.defineProperty(inspectParamsObj, 'input', {
      enumerable: true,
      get() {
        mentorInspectInputReads += 1
        return rawMentorInspectInput
      },
    })
    const inspRes = await r12WrapMentor.inspect(inspectParamsObj)
    expect(inspRes.data.status).toBe('no_actionable_hypothesis')
    expect(mentorInspectInputReads).toBe(1)
    expect(mentorInspectVisualReads).toBe(1)

    // 4. P1-Mentor Privacy (R11 L248-263): 79, 80, 81, and 240-char quoted LHS credential keys (non-hex `'g'` prefix) blocked at Node final egress check (`0` HTTP calls)!
    const { supervisor: r12LongKeySup } = createEpistemicSupervisorWithAuditor({ initialStep: 40 })
    for (const [idx, keyLen] of [79, 80, 81, 240].entries()) {
      const longCredKey = `${'g'.repeat(keyLen - 6)} token`
      expect(longCredKey).toHaveLength(keyLen)
      let longHttpCalls = 0
      const injectingLongKeyGate = {
        ...r12LongKeySup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof r12LongKeySup.permitGate.consumeOutboundPermit>[0]) {
          const res = r12LongKeySup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [`cfg={"${longCredKey}":"plainserviceval"}`],
            },
          }
        },
      }
      const longKeyMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: r12LongKeySup.quarantine,
        permitGate: injectingLongKeyGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-r12-long-lhs',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          longHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pLong = issueTestPermit({
        supervisor: r12LongKeySup,
        requestId: `req-r12-long-lhs-${keyLen}`,
        stepIndex: 40 + idx,
        capability: 'epistemic.consult',
        policy: r12Policy,
        withRegisteredAffordances: true,
      })
      const longRes = await longKeyMentor.consult({
        permit: pLong.permit,
        request: pLong.request,
        currentStep: 40 + idx,
      })
      expect(longHttpCalls).toBe(0)
      expect(longRes.receipt.status).toBe('skipped')
      expect(longRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(r12LongKeySup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign 80-char game key + 90-char benign non-hex RHS value succeeds (`1` HTTP call):
    const exact80GameKey = `${'g'.repeat(70)} scene Key`
    expect(exact80GameKey).toHaveLength(80)
    let benign80HttpCalls = 0
    const benign80Mentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r12LongKeySup.quarantine,
      permitGate: r12LongKeySup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r12-benign-80',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benign80HttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benign80ObsId = 'obs:step-46-r12-benign-80'
    const benign80GoalId = 'goal_r12_benign_80'
    buildExhaustedProbeRecords(r12LongKeySup, benign80GoalId, 46, 'tl-primary', 1)
    const benign80Obs = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-46-benign-80',
        surfaceHash: 'hash-46-benign-80',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [benign80ObsId],
      },
      {
        evidenceId: benign80ObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 46,
        obstacleContextTag: benign80GoalId,
      },
    )
    const issuedBenign80 = r12LongKeySup.authorizeAndIssuePermit({
      requestId: 'req-r12-benign-80',
      escalation: {
        stepIndex: 46,
        policy: r12Policy,
        blockedGoalId: benign80GoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benign80ObsId],
        observedEvidenceById: { [benign80ObsId]: benign80Obs },
        registeredAffordances: buildDoorRegisteredAffordances(benign80GoalId),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benign80ObsId], confidence: 0.96 },
      ],
      knownConstraints: [`cfg={"${exact80GameKey}":"${'w'.repeat(90)}"}`],
    })
    const benign80Res = await benign80Mentor.consult({
      permit: issuedBenign80.queryResult!.permit!,
      request: issuedBenign80.queryResult!.request!,
      currentStep: 46,
    })
    expect(benign80HttpCalls).toBe(1)
    expect(benign80Res.receipt.status).toBe('no_actionable_hypothesis')
    expect(r12LongKeySup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-R13 Node boundaries: invalid tag boundary <div=, HTML5 RCDATA/RAWTEXT (<textarea>/<title>/<xmp>/<plaintext>), LIFO crossed ignored tags (P1-09), mandatory own preconditions in Node request capture (P1-04), and nested serialized config privacy blocking (P1-Mentor)', async () => {
    const r13Policy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 3,
      maxRequestsPerCampaign: 40,
      maxCampaignCost: 40,
      escalationCooldownSteps: 1,
      allowVisualEvidence: true,
    })

    // 1. Row 10 (P1-09): Invalid character boundary after tag name (`<div=`), HTML5 RCDATA/RAWTEXT (`<textarea>`, `<title>`, `<xmp>`, `<plaintext>`),
    //    and crossed closing tags (`<template><nav></template></nav>`) ALL return `''` (`pageVerifiedClean === false`)!
    const malformedOrRcdataCases = [
      '<html><body>Click DoorMechanismB<div=</body></html>',
      '<html><body>Click DoorMechanismB<span:foo>ok</span:foo></body></html>',
      '<html><head><title><body>Click DoorMechanismB to unseal.</body></title></head></html>',
      '<html><textarea><body>Click DoorMechanismB to unseal.</body></textarea></html>',
      '<html><body><textarea>Click DoorMechanismB to unseal.</textarea></body></html>',
      '<html><iframe src="https://example.org"><body>Click DoorMechanismB to unseal.</body></iframe></html>',
      '<html><noembed><body>Click DoorMechanismB to unseal.</body></noembed></html>',
      '<html><noframes><body>Click DoorMechanismB to unseal.</body></noframes></html>',
      '<html><noscript><body>Click DoorMechanismB to unseal.</body></noscript></html>',
      '<html><xmp><body>Click DoorMechanismB to unseal.</body></xmp></html>',
      '<html><body><plaintext>Click DoorMechanismB to unseal.</body></html>',
      '<html><body><template><nav></template></nav>Click DoorMechanismB to unseal.</body></html>',
      '<html><body><nav><aside></nav></aside>Click DoorMechanismB to unseal.</body></html>',
    ]
    for (const badHtml of malformedOrRcdataCases)
      expect(extractCleanReadableBodyTextFromHtml(badHtml)).toBe('')

    // SERP parser also fails closed on `<div=` malformed boundary:
    expect(
      parsePublicWebSearchHtmlResults(
        '<html><body><div class="result"><a class="result__a" href="https://guide.example.org/item">Walkthrough</a><div=</div></body></html>',
        'https://html.duckduckgo.com/html/',
      ),
    ).toEqual([])

    // Proper LIFO nesting (`<template><nav></nav></template>`) before clean body prose STILL extracts cleanly:
    expect(
      extractCleanReadableBodyTextFromHtml('<html><body><template><nav>HiddenNav</nav></template>Click DoorMechanismB to unseal.</body></html>'),
    ).toContain('Click DoorMechanismB to unseal.')

    // End-to-end `AutonomousWebEpistemicSearchAdapter.search()` across all 3 R13 HTML categories:
    const { supervisor: r13HtmlSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    for (const [idx, adversarialPageHtml] of [
      '<html><body>Click DoorMechanismB<div=</body></html>',
      '<html><textarea><body>Click DoorMechanismB to unseal.</body></textarea></html>',
      '<html><body><template><nav></template></nav>Click DoorMechanismB to unseal.</body></html>',
    ].entries()) {
      const pHtml = issueTestPermit({
        supervisor: r13HtmlSup,
        requestId: `req-r13-html-e2e-${idx}`,
        stepIndex: 10 + idx,
        capability: 'epistemic.search',
        policy: r13Policy,
        withRegisteredAffordances: true,
      })
      let extractorCalls = 0
      const htmlWeb = createAutonomousWebEpistemicSearchAdapter({
        quarantine: r13HtmlSup.quarantine,
        permitGate: r13HtmlSup.permitGate,
        compileStructuredCandidates: () => {
          extractorCalls += 1
          return []
        },
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
          if (req.url.hostname === 'html.duckduckgo.com') {
            return makeLowLevelStreamResponse(
              [
                `<html><body><div class="result"><a class="result__a" href="https://guide.example.org/r13-${idx}">Guide</a></div></body></html>`,
              ],
              { status: 200, headers: { 'content-type': 'text/html' } },
            ).response
          }
          return makeLowLevelStreamResponse(
            [adversarialPageHtml],
            { status: 200, headers: { 'content-type': 'text/html' } },
          ).response
        }),
      })
      const htmlRes = await htmlWeb.search({
        permit: pHtml.permit,
        request: pHtml.request,
        currentStep: 10 + idx,
      })
      expect(htmlRes.telemetry.pagesFetched).toBe(0)
      expect(extractorCalls).toBe(0)
      expect(htmlRes.telemetry.skippedUrls.some(s => s.reason === 'empty_or_unreadable_page_body')).toBe(true)
      expect(htmlRes.receipt.status).toBe('no_actionable_hypothesis')
      expect(htmlRes.receipt.hypothesisIds).toEqual([])
      expect(r13HtmlSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
      expect(r13HtmlSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // 2. Row 9 (P1-04): Node `.consult()` rejects tampered `registeredAffordances` missing own `preconditions`
    //    with `0` HTTP calls and releases ONLY the verified owner's unconsumed slot!
    const { supervisor: r13AffNodeSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    let affNodeHttpCalls = 0
    const r13AffMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r13AffNodeSup.quarantine,
      permitGate: r13AffNodeSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r13-aff-pre',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        affNodeHttpCalls += 1
        return makeLowLevelStreamResponse(['{}']).response
      }),
    })!
    const pSiblingKeep = issueTestPermit({
      supervisor: r13AffNodeSup,
      requestId: 'req-r13-aff-sib-keep',
      stepIndex: 20,
      capability: 'epistemic.consult',
      policy: r13Policy,
      withRegisteredAffordances: true,
    })
    const pMissingPre = issueTestPermit({
      supervisor: r13AffNodeSup,
      requestId: 'req-r13-aff-missing-pre',
      stepIndex: 21,
      capability: 'epistemic.consult',
      policy: r13Policy,
      withRegisteredAffordances: true,
    })
    expect(r13AffNodeSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    const origAff = pMissingPre.request.registeredAffordances![0]!
    const { preconditions: _droppedPre, ...affNoOwnPre } = origAff
    const protoAff = Object.assign(Object.create({ preconditions: [] }), affNoOwnPre)
    await expect(
      r13AffMentor.consult({
        permit: pMissingPre.permit,
        request: {
          ...pMissingPre.request,
          registeredAffordances: [protoAff as unknown as RegisteredObstacleAffordance],
        },
        currentStep: 21,
      }),
    ).rejects.toThrow()
    expect(affNodeHttpCalls).toBe(0)
    // Owner `pMissingPre` was cleaned up while `pSiblingKeep` remains intact (`1`):
    expect(r13AffNodeSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(
      r13AffNodeSup.permitGate.abandonUnconsumedPermit({
        permitId: pSiblingKeep.permit.permitId,
        requestId: pSiblingKeep.request.requestId,
        reason: 'r13_test_cleanup',
      }),
    ).toBe(true)
    expect(r13AffNodeSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 3. Row 11 (P1-Mentor Privacy): Nested serialized config strings (`cfg="{\"service token\":\"plainval\"}"`)
    //    blocked at Node Mentor final outbound payload guard with `0` HTTP calls!
    const { supervisor: r13NestedPrivSup } = createEpistemicSupervisorWithAuditor({ initialStep: 30 })
    for (const [idx, nestedSecretConstraint] of [
      'cfg="{\\"service token\\":\\"plainserviceval\\"}"',
      'outer="inner=\\"{\\\\\\"client secret\\\\\\":\\\\\\"plainsecretval\\\\\\"}\\""',
      `cfg="{\\"${'g'.repeat(75)} token\\":\\"plainval\\"}"`,
      `cfg="{\\"${'g'.repeat(71)} scene Key\\":\\"town\\"}"`,
      '{\\"provider api key\\":\\"plainval\\"}',
    ].entries()) {
      let nestedHttpCalls = 0
      const injectingNestedGate = {
        ...r13NestedPrivSup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof r13NestedPrivSup.permitGate.consumeOutboundPermit>[0]) {
          const res = r13NestedPrivSup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [nestedSecretConstraint],
            },
          }
        },
      }
      const nestedMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: r13NestedPrivSup.quarantine,
        permitGate: injectingNestedGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-r13-nested-priv',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          nestedHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pNested = issueTestPermit({
        supervisor: r13NestedPrivSup,
        requestId: `req-r13-nested-priv-${idx}`,
        stepIndex: 30 + idx,
        capability: 'epistemic.consult',
        policy: r13Policy,
        withRegisteredAffordances: true,
      })
      const nestedRes = await nestedMentor.consult({
        permit: pNested.permit,
        request: pNested.request,
        currentStep: 30 + idx,
      })
      expect(nestedHttpCalls).toBe(0)
      expect(nestedRes.receipt.status).toBe('skipped')
      expect(nestedRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(r13NestedPrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign nested serialized game keys (`cfg="{\"scene Key\":\"town\",\"door Key\":\"brass\"}"`) succeed (`1` HTTP call):
    let benignNestedHttpCalls = 0
    const benignNestedMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: r13NestedPrivSup.quarantine,
      permitGate: r13NestedPrivSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-r13-benign-nested',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignNestedHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benignNestedObsId = 'obs:step-38-r13-benign-nested'
    const benignNestedGoalId = 'goal_r13_benign_nested'
    buildExhaustedProbeRecords(r13NestedPrivSup, benignNestedGoalId, 38, 'tl-primary', 1)
    const benignNestedObs = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-38-benign-nested',
        surfaceHash: 'hash-38-benign-nested',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder says EmblemKey fits DoorMechanismB.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [benignNestedObsId],
      },
      {
        evidenceId: benignNestedObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 38,
        obstacleContextTag: benignNestedGoalId,
      },
    )
    const issuedBenignNested = r13NestedPrivSup.authorizeAndIssuePermit({
      requestId: 'req-r13-benign-nested',
      escalation: {
        stepIndex: 38,
        policy: r13Policy,
        blockedGoalId: benignNestedGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benignNestedObsId],
        observedEvidenceById: { [benignNestedObsId]: benignNestedObs },
        registeredAffordances: buildDoorRegisteredAffordances(benignNestedGoalId),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benignNestedObsId], confidence: 0.96 },
      ],
      knownConstraints: ['cfg="{\\"scene Key\\":\\"town\\",\\"door Key\\":\\"brass\\"}"'],
    })
    const benignNestedRes = await benignNestedMentor.consult({
      permit: issuedBenignNested.queryResult!.permit!,
      request: issuedBenignNested.queryResult!.request!,
      currentStep: 38,
    })
    expect(benignNestedHttpCalls).toBe(1)
    expect(benignNestedRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(r13NestedPrivSup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('enforces M13-3-FINAL Node closures: worldline restore & watchdog expiry stop post-DNS HTTP/redirects/pages with 0 HTTP calls (P0-R13-01), post-decode/pre-truncation CAPTCHA circuit-break (P1-R13-01), plain-text multi-word credentials (P1-R13-02), and linearized bounded SERP HTML parser (P1-R13-05)', async () => {
    const finalNodePolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 3,
      maxRequestsPerCampaign: 40,
      maxCampaignCost: 40,
      escalationCooldownSteps: 1,
      permitTtlSteps: 4,
      inFlightWatchdogSteps: 4,
      inFlightWatchdogMs: 30_000,
      allowVisualEvidence: true,
    })

    // -------------------------------------------------------------------------
    // 1. P0-R13-01: Worldline restore (`onCheckpointRestore`) & watchdog expiry during DNS wait
    //    MUST stop Mentor POST, Web redirect hops, and Web result-page fetches with `0` post-revocation HTTP calls!
    // -------------------------------------------------------------------------
    // (1a) Mentor POST: `onCheckpointRestore` fires during DNS lookup -> `0` HTTP POST calls!
    const { supervisor: mentorRestoreSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    let mentorRestoreHttpCalls = 0
    const mentorRestoreAdapter = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: mentorRestoreSup.quarantine,
      permitGate: mentorRestoreSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-final-restore-test',
      dnsLookupImpl: async () => {
        mentorRestoreSup.sandbox.onCheckpointRestore(2, 'tl-restored-during-dns', 10)
        return [{ address: '93.184.216.34', family: 4 }]
      },
      pinnedTransportImpl: vi.fn(async () => {
        mentorRestoreHttpCalls += 1
        return makeLowLevelStreamResponse(['{}']).response
      }),
    })!
    const pMentorRestore = issueTestPermit({
      supervisor: mentorRestoreSup,
      requestId: 'req-final-mentor-restore-dns',
      stepIndex: 10,
      capability: 'epistemic.consult',
      policy: finalNodePolicy,
      withRegisteredAffordances: true,
    })
    const mentorRestoreRes = await mentorRestoreAdapter.consult({
      permit: pMentorRestore.permit,
      request: pMentorRestore.request,
      currentStep: 10,
    })
    expect(mentorRestoreHttpCalls).toBe(0)
    expect(mentorRestoreRes.receipt.status).toBe('skipped')
    expect(mentorRestoreRes.skippedReason).toBe('execution_token_revoked')
    expect(mentorRestoreSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (1b) Mentor POST: Watchdog expires (both step watchdog AND passive wall-clock watchdog) during DNS wait -> `0` HTTP POST calls!
    let wdNodeWallMs = 1_000_000
    const { supervisor: mentorWdSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 12,
      clockMs: () => wdNodeWallMs,
    })
    for (const mode of ['step_watchdog', 'wall_watchdog'] as const) {
      let wdHttpCalls = 0
      const stepIdx = mode === 'step_watchdog' ? 12 : 20
      const mentorWdAdapter = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: mentorWdSup.quarantine,
        permitGate: mentorWdSup.permitGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-final-wd-test',
        dnsLookupImpl: async () => {
          if (mode === 'step_watchdog')
            mentorWdSup.sandbox.advanceTrustedStep(stepIdx + 6)
          else
            wdNodeWallMs += 40_000
          return [{ address: '93.184.216.34', family: 4 }]
        },
        pinnedTransportImpl: vi.fn(async () => {
          wdHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pMentorWd = issueTestPermit({
        supervisor: mentorWdSup,
        requestId: `req-final-mentor-${mode}`,
        stepIndex: stepIdx,
        capability: 'epistemic.consult',
        policy: finalNodePolicy,
        withRegisteredAffordances: true,
      })
      const mentorWdRes = await mentorWdAdapter.consult({
        permit: pMentorWd.permit,
        request: pMentorWd.request,
        currentStep: stepIdx,
      })
      expect(wdHttpCalls).toBe(0)
      expect(mentorWdRes.receipt.status).toBe('skipped')
      expect(mentorWdRes.skippedReason).toBe('execution_token_revoked')
      expect(mentorWdSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // (1c) Web Search redirect hop: `onCheckpointRestore` fires during redirect target DNS -> `0` HTTP calls to redirect host!
    const { supervisor: webRedirSup } = createEpistemicSupervisorWithAuditor({ initialStep: 30 })
    let redirectTargetHttpCalls = 0
    const webRedirAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: webRedirSup.quarantine,
      permitGate: webRedirSup.permitGate,
      dnsLookupImpl: async (hostname) => {
        if (hostname === 'redirected.example.org')
          webRedirSup.sandbox.onCheckpointRestore(2, 'tl-redir-abort', 30)
        return [{ address: '93.184.216.34', family: 4 }]
      },
      pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
        if (req.url.hostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse(['Redirecting'], {
            status: 302,
            headers: { location: 'https://redirected.example.org/search' },
          }).response
        }
        redirectTargetHttpCalls += 1
        return makeLowLevelStreamResponse(['<html><body>Should never fetch</body></html>']).response
      }),
    })
    const pWebRedir = issueTestPermit({
      supervisor: webRedirSup,
      requestId: 'req-final-web-redir-revoke',
      stepIndex: 30,
      capability: 'epistemic.search',
      policy: finalNodePolicy,
      withRegisteredAffordances: true,
    })
    const webRedirRes = await webRedirAdapter.search({
      permit: pWebRedir.permit,
      request: pWebRedir.request,
      currentStep: 30,
    })
    expect(redirectTargetHttpCalls).toBe(0)
    expect(webRedirRes.receipt.status).toBe('skipped')
    expect(webRedirRes.receipt.skippedReason).toBe('execution_token_revoked')
    expect(webRedirSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (1d) Web Search result page fetch: Watchdog expires during hit #1 DNS -> `0` HTTP calls to hit #1 or hit #2!
    const { supervisor: webPageSup } = createEpistemicSupervisorWithAuditor({ initialStep: 40 })
    let resultPageHttpCalls = 0
    const webPageAdapter = createAutonomousWebEpistemicSearchAdapter({
      quarantine: webPageSup.quarantine,
      permitGate: webPageSup.permitGate,
      dnsLookupImpl: async (hostname) => {
        if (hostname === 'page1.example.org')
          webPageSup.sandbox.advanceTrustedStep(46) // Exceeds `inFlightWatchdogSteps = 4`
        return [{ address: '93.184.216.34', family: 4 }]
      },
      pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
        if (req.url.hostname === 'html.duckduckgo.com') {
          return makeLowLevelStreamResponse([
            `<html><body>
              <div class="result"><a class="result__a" href="https://page1.example.org/g1">Guide 1</a><div class="result__snippet">Use EmblemKey on DoorMechanismB</div></div>
              <div class="result"><a class="result__a" href="https://page2.example.org/g2">Guide 2</a><div class="result__snippet">Use EmblemKey on DoorMechanismB</div></div>
            </body></html>`,
          ]).response
        }
        resultPageHttpCalls += 1
        return makeLowLevelStreamResponse(['<html><body><p>Use EmblemKey on DoorMechanismB.</p></body></html>']).response
      }),
    })
    const pWebPage = issueTestPermit({
      supervisor: webPageSup,
      requestId: 'req-final-web-page-wd',
      stepIndex: 40,
      capability: 'epistemic.search',
      policy: finalNodePolicy,
      withRegisteredAffordances: true,
    })
    const webPageRes = await webPageAdapter.search({
      permit: pWebPage.permit,
      request: pWebPage.request,
      currentStep: 40,
    })
    expect(resultPageHttpCalls).toBe(0)
    expect(webPageRes.receipt.status).toBe('skipped')
    expect(webPageRes.receipt.skippedReason).toBe('execution_token_revoked')
    expect(webPageSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // -------------------------------------------------------------------------
    // 2. P1-R13-01: Entity-encoded CAPTCHA pages (`Verify&nbsp;you are human`, `Checking&#32;your browser`,
    //    and post-4000-char CAPTCHA before truncation) MUST fail closed as `anti_bot_gated` with whole-source discard!
    // -------------------------------------------------------------------------
    const { supervisor: captchaSup } = createEpistemicSupervisorWithAuditor({ initialStep: 50 })
    const entityCaptchaPages = [
      '<html><body><p>Use EmblemKey on DoorMechanismB in GameAlpha.</p><p>Verify&nbsp;you are human to continue.</p></body></html>',
      '<html><body><p>Checking&#32;your browser before accessing the guide.</p><p>Use EmblemKey on DoorMechanismB.</p></body></html>',
      `<html><body>${'<p>GameAlpha lore paragraph about ancient stone corridors and torches.</p>'.repeat(90)}<p>Verify&nbsp;you are human</p></body></html>`,
    ]
    for (const [idx, captchaHtml] of entityCaptchaPages.entries()) {
      let compilerInvocations = 0
      const pCap = issueTestPermit({
        supervisor: captchaSup,
        requestId: `req-final-entity-captcha-${idx}`,
        stepIndex: 50 + idx,
        capability: 'epistemic.search',
        policy: finalNodePolicy,
        withRegisteredAffordances: true,
      })
      const captchaWeb = createAutonomousWebEpistemicSearchAdapter({
        quarantine: captchaSup.quarantine,
        permitGate: captchaSup.permitGate,
        compileStructuredCandidates: () => {
          compilerInvocations += 1
          return []
        },
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async (req: PinnedHttpsRequestParams) => {
          if (req.url.hostname === 'html.duckduckgo.com') {
            return makeLowLevelStreamResponse([
              `<html><body><div class="result"><a class="result__a" href="https://guide.example.org/cap-${idx}">Use EmblemKey on DoorMechanismB</a><div class="result__snippet">Use EmblemKey on DoorMechanismB in GameAlpha.</div></div></body></html>`,
            ]).response
          }
          return makeLowLevelStreamResponse([captchaHtml], {
            status: 200,
            headers: { 'content-type': 'text/html' },
          }).response
        }),
      })
      const capRes = await captchaWeb.search({
        permit: pCap.permit,
        request: pCap.request,
        currentStep: 50 + idx,
      })
      expect(compilerInvocations).toBe(0)
      expect(capRes.telemetry.pagesFetched).toBe(0)
      expect(capRes.telemetry.skippedUrls.some(s => s.reason === 'anti_bot_gated')).toBe(true)
      expect(capRes.receipt.status).toBe('skipped')
      expect(capRes.receipt.skippedReason).toBe('anti_bot_gated')
      expect(capRes.receipt.hypothesisIds).toEqual([])
      expect(captchaSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
      expect(captchaSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // -------------------------------------------------------------------------
    // 3. P1-R13-02: Node Mentor blocks plain-text multi-word credentials (`0` HTTP calls) while allowing benign game keys (`1` HTTP call)
    // -------------------------------------------------------------------------
    const { supervisor: multiWordSup } = createEpistemicSupervisorWithAuditor({ initialStep: 60 })
    for (const [idx, secretPlainConstraint] of [
      'API Key: plainval',
      'Access Token = mysecret',
      'Secret Key = plainsecret',
      'Private Key: plainkeyval',
    ].entries()) {
      let multiWordHttpCalls = 0
      const injectingMultiWordGate = {
        ...multiWordSup.permitGate,
        consumeOutboundPermit(consumeParams: Parameters<typeof multiWordSup.permitGate.consumeOutboundPermit>[0]) {
          const res = multiWordSup.permitGate.consumeOutboundPermit(consumeParams)
          if (!res.ok)
            return res
          return {
            ...res,
            canonicalRequest: {
              ...res.canonicalRequest,
              knownConstraints: [secretPlainConstraint],
            },
          }
        },
      }
      const multiWordMentor = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: multiWordSup.quarantine,
        permitGate: injectingMultiWordGate,
        baseUrl: 'https://mentor.example.org/v1',
        apiKey: 'sk-final-multiword-priv',
        dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
        pinnedTransportImpl: vi.fn(async () => {
          multiWordHttpCalls += 1
          return makeLowLevelStreamResponse(['{}']).response
        }),
      })!
      const pMw = issueTestPermit({
        supervisor: multiWordSup,
        requestId: `req-final-mw-priv-${idx}`,
        stepIndex: 60 + idx,
        capability: 'epistemic.consult',
        policy: finalNodePolicy,
        withRegisteredAffordances: true,
      })
      const mwRes = await multiWordMentor.consult({
        permit: pMw.permit,
        request: pMw.request,
        currentStep: 60 + idx,
      })
      expect(multiWordHttpCalls).toBe(0)
      expect(mwRes.receipt.status).toBe('skipped')
      expect(mwRes.skippedReason).toBe('egress_privacy:credential_or_email_pii')
      expect(multiWordSup.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // Benign game key phrases (`scene key`, `door key`, `iron key`, `master key`) proceed cleanly (`1` HTTP call):
    let benignGameKeyHttpCalls = 0
    const benignGameKeyMentor = createOpenAiCompatibleEpistemicMentorAdapter({
      quarantine: multiWordSup.quarantine,
      permitGate: multiWordSup.permitGate,
      baseUrl: 'https://mentor.example.org/v1',
      apiKey: 'sk-final-benign-game-keys',
      dnsLookupImpl: async () => [{ address: '93.184.216.34', family: 4 }],
      pinnedTransportImpl: vi.fn(async () => {
        benignGameKeyHttpCalls += 1
        return makeLowLevelStreamResponse([
          JSON.stringify({ choices: [{ message: { content: JSON.stringify({ hypotheses: [] }) } }] }),
        ]).response
      }),
    })!
    const benignGameObsId = 'obs:step-68-final-game-keys'
    const benignGameGoalId = 'goal_final_benign_game_keys'
    buildExhaustedProbeRecords(multiWordSup, benignGameGoalId, 68, 'tl-primary', 1)
    const benignGameObs = createTrustedObservedEvidenceFromSurface(
      {
        observationId: 'raw-68-game-keys',
        surfaceHash: 'hash-68-game-keys',
        title: 'GameAlpha',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'dlg', text: 'NpcElder mentions DoorMechanismB and silver key.' }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'DoorMechanismB',
            disabled: false,
            bbox: { x: 40, y: 40, width: 120, height: 48 },
          },
        ],
        capturedAt: '2026-12-14T00:00:00.000Z',
        evidenceRefs: [benignGameObsId],
      },
      {
        evidenceId: benignGameObsId,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 68,
        obstacleContextTag: benignGameGoalId,
      },
    )
    const issuedBenignGame = multiWordSup.authorizeAndIssuePermit({
      requestId: 'req-final-benign-game-keys',
      escalation: {
        stepIndex: 68,
        policy: finalNodePolicy,
        blockedGoalId: benignGameGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does EmblemKey unseal DoorMechanismB?',
        evidenceRefs: [benignGameObsId],
        observedEvidenceById: { [benignGameObsId]: benignGameObs },
        registeredAffordances: buildDoorRegisteredAffordances(benignGameGoalId),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [benignGameObsId], confidence: 0.96 }],
      knownConstraints: ['scene key: north_hall', 'door key: silver', 'iron key: 1', 'master key: chest'],
    })
    expect(issuedBenignGame.queryResult?.ok).toBe(true)
    const benignGameRes = await benignGameKeyMentor.consult({
      permit: issuedBenignGame.queryResult!.permit!,
      request: issuedBenignGame.queryResult!.request!,
      currentStep: 68,
    })
    expect(benignGameKeyHttpCalls).toBe(1)
    expect(benignGameRes.receipt.status).toBe('no_actionable_hypothesis')
    expect(multiWordSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // -------------------------------------------------------------------------
    // 4. P1-R13-05: Adversarial 200+ KiB deeply nested containers + thousands of unclosed `<a>` tags
    //    MUST fail closed cleanly (`[]`) well within `< 100ms` (no O(N^2) blowup or stack overflow)!
    // -------------------------------------------------------------------------
    const deepNestedAndUnclosedAnchorsHtml = [
      '<html><body>',
      '<div class="result">'.repeat(80),
      '<a href="https://spam.example.org/x">'.repeat(5_500),
      '<a class="result__a" href="https://guide.example.org/real">Door Guide</a>',
      '</div>'.repeat(80),
      '</body></html>',
    ].join('')
    expect(Buffer.byteLength(deepNestedAndUnclosedAnchorsHtml, 'utf8')).toBeGreaterThan(200 * 1024)

    const tStart1 = performance.now()
    const adversarialRes1 = parsePublicWebSearchHtmlResults(
      deepNestedAndUnclosedAnchorsHtml,
      'https://html.duckduckgo.com/html/',
      5,
    )
    const elapsedMs1 = performance.now() - tStart1
    expect(adversarialRes1).toEqual([])
    expect(elapsedMs1).toBeLessThan(100)

    // Deeply nested result containers (`60 > MAX_SEARCH_CONTAINER_NESTING_DEPTH = 48`) under tag cap MUST also reject cleanly (zero fallback leak!):
    const deepContainersOnlyHtml = [
      '<html><body>',
      '<div class="result">'.repeat(60),
      '<a class="result__a" href="https://guide.example.org/deep">Deep Door Guide</a>',
      '</div>'.repeat(60),
      '</body></html>',
    ].join('')
    const tStart2 = performance.now()
    expect(parsePublicWebSearchHtmlResults(deepContainersOnlyHtml, 'https://html.duckduckgo.com/html/', 5)).toEqual([])
    expect(performance.now() - tStart2).toBeLessThan(100)

    // Uncontainerized fallback with 80 unclosed `<a>` tags (`> 48` anchor depth cap) rejects cleanly in O(N):
    const unclosedAnchorsFallbackHtml = `<html><body>${'<a href="https://x.example.org">'.repeat(80)}<a class="result__a" href="https://guide.example.org/ok">Guide</a></body></html>`
    const tStart3 = performance.now()
    expect(parsePublicWebSearchHtmlResults(unclosedAnchorsFallbackHtml, 'https://html.duckduckgo.com/html/', 5)).toEqual([])
    expect(performance.now() - tStart3).toBeLessThan(100)
  })
})
