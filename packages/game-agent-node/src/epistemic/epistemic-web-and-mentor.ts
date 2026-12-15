import type {
  AgentPreparedToolCall,
  AgentRuntimeComponentManifest,
  AgentToolAdapter,
  AgentToolAdapterRegistration,
  AgentToolCapability,
  AgentToolDispatchReceipt,
  AgentToolInspectResult,
  AgentToolVerificationReceipt,
  AuthoritativeVisualCaptureRecord,
  EgressPrivacyViolation,
  EpistemicEscalationPermit,
  EpistemicHypothesisSandbox,
  EpistemicOutboundPermitGate,
  EpistemicRequest,
  EpistemicSupervisor,
  ExternalEvidenceQuarantine,
  ExternalHypothesisCandidateDraft,
  ExternalRawDocumentInput,
  HostLeakGuard,
  OpaqueEpistemicToolReceipt,
  RunPolicy,
} from '@proj-airi/game-agent-core'

import https from 'node:https'
import process from 'node:process'
import tls from 'node:tls'

import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { lookup as nodeDnsLookup } from 'node:dns/promises'
import { deflateSync, inflateSync } from 'node:zlib'

import {
  agentToolCapability,
  agentToolInspectCapability,
  computeCanonicalSearchQueryFromTerms,
  containsFutureSpoilerMarker,
  containsPromptInjectionDirective,
  createEpistemicSupervisor,
  createHostLeakGuard,
  createValidatedOpaqueEpistemicReceipt,
  deepFreeze,
  doesDraftMatchRegisteredAffordance,
  EpistemicEscalationPermitSchema,
  EpistemicProbeContractSchema,
  EpistemicRequestSchema,
  inspectBoundedStructureEgressPrivacy,
  inspectEpistemicRequestEgressPrivacy,
  isStrongEpistemicObservableSignal as isStrongObservableSignal,
  materializeBoundedRegisteredAffordanceAst,
  MAX_EPISTEMIC_HYPOTHESES,
  MAX_SKIPPED_REASON_CHARS,
  EpistemicObservableSignalSchema as ObservableSignalSchema,
  SafeSemanticPredicateSchema,
  verifyToolTransactionWithMutationGuard,
} from '@proj-airi/game-agent-core'

import * as v from 'valibot'

export const EPISTEMIC_HARD_MAX_RESPONSE_BYTES = 256 * 1024
export const DEFAULT_DUCKDUCKGO_HTML_SEARCH_TEMPLATE = 'https://html.duckduckgo.com/html/?q={query}'

const DEFAULT_WEB_TIMEOUT_MS = 10_000
const DEFAULT_TOTAL_SEARCH_DEADLINE_MS = 20_000
const DEFAULT_MENTOR_TIMEOUT_MS = 20_000
const DEFAULT_MAX_REDIRECT_HOPS = 3
const HARD_MAX_REDIRECT_HOPS = 5
const MAX_NON_2XX_CHALLENGE_SCAN_BYTES = 64 * 1024
const MAX_PNG_BINARY_BYTES = 2 * 1024 * 1024
const MAX_PNG_DECOMPRESSED_BYTES = 16 * 1024 * 1024
const MAX_PNG_DIMENSION_PX = 2048
const MIN_PNG_DIMENSION_PX = 16
const PNG_SIGNATURE_BYTES = new Uint8Array([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++)
      c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1)
    table[n] = c >>> 0
  }
  return table
})()

export function computePngChunkCrc32(typeAscii: string, data: Uint8Array): number {
  let crc = 0xFFFFFFFF
  for (let i = 0; i < 4; i++)
    crc = CRC32_TABLE[(crc ^ typeAscii.charCodeAt(i)) & 0xFF]! ^ (crc >>> 8)
  for (let i = 0; i < data.byteLength; i++)
    crc = CRC32_TABLE[(crc ^ data[i]!) & 0xFF]! ^ (crc >>> 8)
  return (crc ^ 0xFFFFFFFF) >>> 0
}

export function resolveBoundedEpistemicBytes(requested?: number): number {
  if (typeof requested !== 'number' || !Number.isFinite(requested) || requested <= 0)
    return EPISTEMIC_HARD_MAX_RESPONSE_BYTES

  return Math.min(EPISTEMIC_HARD_MAX_RESPONSE_BYTES, Math.max(1, Math.trunc(requested)))
}

export function redactSensitiveSecretValues(
  rawText: string,
  secrets: readonly (string | undefined)[] = [],
): string {
  let out = rawText
  for (const sec of secrets) {
    const clean = sec?.trim()
    if (clean && clean.length >= 5)
      out = out.split(clean).join('[REDACTED]')
  }
  out = out.replace(/\bBearer\s+[\w.~+/=-]+/gi, 'Bearer [REDACTED]')
  out = out.replace(/\bsk-[\w-]{8,}\b/g, '[REDACTED_KEY]')
  return out
}

export function sanitizeUrlForTelemetry(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl.trim())
    return `${parsed.protocol}//${parsed.host}${parsed.pathname}`
  }
  catch {
    return 'invalid-url'
  }
}

function buildProcessHostEnvLeakGuard(extraGuard?: HostLeakGuard): HostLeakGuard {
  const envTokens: string[] = []
  for (const key of ['USERNAME', 'USER', 'LOGNAME', 'COMPUTERNAME', 'HOSTNAME', 'USERPROFILE', 'HOME']) {
    const val = process.env[key]?.trim()
    if (val && val.length >= 3)
      envTokens.push(val)
  }
  const envGuard = createHostLeakGuard(envTokens)
  return {
    findMatchedForbiddenToken(text: string): string | undefined {
      return extraGuard?.findMatchedForbiddenToken(text) ?? envGuard.findMatchedForbiddenToken(text)
    },
  }
}

export function ipv4OctetsToU32(a: number, b: number, c: number, d: number): number {
  return ((((a << 24) >>> 0) + (b << 16) + (c << 8) + d) >>> 0)
}

/**
 * Explicit positive-allowlist table of IANA Globally Reachable IPv4 Unicast intervals (`P0-03` ①).
 * Derived as the exact sorted, disjoint positive intervals inside `1.0.0.0`–`223.255.255.255`
 * complementing the complete IANA IPv4 Special-Purpose Address Registry (RFC 6890 / RFC 8190):
 * - Excludes `0.0.0.0/8` (RFC 791), `10.0.0.0/8` (RFC 1918), `100.64.0.0/10` (RFC 6598 CGNAT),
 *   `127.0.0.0/8` (RFC 1122 Loopback), `169.254.0.0/16` (RFC 3927 Link-Local), `172.16.0.0/12` (RFC 1918),
 *   `192.0.0.0/24` (RFC 6890 IETF Protocol Assignments), `192.0.2.0/24` (RFC 5737 TEST-NET-1),
 *   `192.31.196.0/24` (RFC 7535 AS112-v4), `192.52.193.0/24` (RFC 7450 AMT),
 *   `192.88.99.0/24` (RFC 7526 Deprecated 6to4 Relay), `192.168.0.0/16` (RFC 1918),
 *   `192.175.48.0/24` (RFC 7534 Direct Delegation AS112), `198.18.0.0/15` (RFC 2544 Benchmarking),
 *   `198.51.100.0/24` (RFC 5737 TEST-NET-2), `203.0.113.0/24` (RFC 5737 TEST-NET-3),
 *   `224.0.0.0/4` (RFC 5771 Multicast), and `240.0.0.0/4` + `255.255.255.255/32` (RFC 1112 / RFC 8190 Reserved & Broadcast).
 * Anything outside these explicit positive intervals is default-denied (`false`).
 */
export const IPV4_GLOBAL_UNICAST_POSITIVE_RANGES: ReadonlyArray<readonly [number, number]> = Object.freeze([
  Object.freeze([ipv4OctetsToU32(1, 0, 0, 0), ipv4OctetsToU32(9, 255, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(11, 0, 0, 0), ipv4OctetsToU32(100, 63, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(100, 128, 0, 0), ipv4OctetsToU32(126, 255, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(128, 0, 0, 0), ipv4OctetsToU32(169, 253, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(169, 255, 0, 0), ipv4OctetsToU32(172, 15, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(172, 32, 0, 0), ipv4OctetsToU32(191, 255, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 0, 1, 0), ipv4OctetsToU32(192, 0, 1, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 0, 3, 0), ipv4OctetsToU32(192, 31, 195, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 31, 197, 0), ipv4OctetsToU32(192, 52, 192, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 52, 194, 0), ipv4OctetsToU32(192, 88, 98, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 88, 100, 0), ipv4OctetsToU32(192, 167, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 169, 0, 0), ipv4OctetsToU32(192, 175, 47, 255)] as const),
  Object.freeze([ipv4OctetsToU32(192, 175, 49, 0), ipv4OctetsToU32(198, 17, 255, 255)] as const),
  Object.freeze([ipv4OctetsToU32(198, 20, 0, 0), ipv4OctetsToU32(198, 51, 99, 255)] as const),
  Object.freeze([ipv4OctetsToU32(198, 51, 101, 0), ipv4OctetsToU32(203, 0, 112, 255)] as const),
  Object.freeze([ipv4OctetsToU32(203, 0, 114, 0), ipv4OctetsToU32(223, 255, 255, 255)] as const),
])

function isGlobalUnicastIpv4Octets(a: number, b: number, c: number, d: number): boolean {
  const addr = ipv4OctetsToU32(a, b, c, d)
  for (const [minU32, maxU32] of IPV4_GLOBAL_UNICAST_POSITIVE_RANGES) {
    if (addr < minU32)
      return false
    if (addr <= maxU32)
      return true
  }
  return false
}

function parseDottedIpv4Octets(host: string): [number, number, number, number] | undefined {
  const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host)
  if (!m)
    return undefined

  const a = Number(m[1])
  const b = Number(m[2])
  const c = Number(m[3])
  const d = Number(m[4])
  if ([a, b, c, d].some(o => !Number.isInteger(o) || o < 0 || o > 255))
    return undefined

  return [a, b, c, d]
}

function parseIpv6ToHextets(rawHost: string): Uint16Array | undefined {
  if (!rawHost.includes(':') || rawHost.includes('%'))
    return undefined

  let working = rawHost.toLowerCase()
  let trailingIpv4Hextets: [number, number] | undefined

  const lastColon = working.lastIndexOf(':')
  if (lastColon >= 0 && working.slice(lastColon + 1).includes('.')) {
    const v4Octets = parseDottedIpv4Octets(working.slice(lastColon + 1))
    if (!v4Octets)
      return undefined
    trailingIpv4Hextets = [
      ((v4Octets[0] << 8) | v4Octets[1]) >>> 0,
      ((v4Octets[2] << 8) | v4Octets[3]) >>> 0,
    ]
    working = `${working.slice(0, lastColon)}:0:0`
  }

  const doubleColonParts = working.split('::')
  if (doubleColonParts.length > 2)
    return undefined

  const parseSide = (side: string): number[] | undefined => {
    if (!side)
      return []
    const tokens = side.split(':')
    const nums: number[] = []
    for (const tok of tokens) {
      if (!/^[0-9a-f]{1,4}$/.test(tok))
        return undefined
      nums.push(Number.parseInt(tok, 16))
    }
    return nums
  }

  let full: number[]
  if (doubleColonParts.length === 2) {
    const left = parseSide(doubleColonParts[0]!)
    const right = parseSide(doubleColonParts[1]!)
    if (!left || !right)
      return undefined
    const missing = 8 - (left.length + right.length)
    if (missing < 1)
      return undefined
    full = [...left, ...Array.from({ length: missing }, () => 0), ...right]
  }
  else {
    const parsed = parseSide(working)
    if (!parsed || parsed.length !== 8)
      return undefined
    full = parsed
  }

  if (full.length !== 8)
    return undefined

  if (trailingIpv4Hextets) {
    full[6] = trailingIpv4Hextets[0]
    full[7] = trailingIpv4Hextets[1]
  }

  return new Uint16Array(full)
}

export function ipv6HextetsToBigInt(h: Uint16Array): bigint {
  let acc = 0n
  for (let i = 0; i < 8; i++)
    acc = (acc << 16n) | BigInt(h[i]!)
  return acc
}

function mustParseIpv6BigInt(literal: string): bigint {
  const parsed = parseIpv6ToHextets(literal)
  if (!parsed)
    throw new Error(`Invalid static IPv6 range boundary: ${literal}`)
  return ipv6HextetsToBigInt(parsed)
}

/**
 * Explicit positive-allowlist table of exact IANA-Allocated RIR Global Unicast IPv6 prefixes (`P0-03`).
 * Source: IANA IPv6 Global Unicast Address Assignments (`https://www.iana.org/assignments/ipv6-unicast-address-assignments/`)
 * intersected with the complement of the IANA IPv6 Special-Purpose Address Registry (RFC 6890 / RFC 9637):
 * - Includes ONLY allocated RIR Global Unicast prefixes:
 *   `2001:0200::/23`..`2001:0e00::/23` (split around RFC 3849 Documentation `2001:0db8::/32`),
 *   `2001:1200::/23`..`2001:3800::/22`, `2001:4000::/23`..`2001:5000::/20`, `2001:8000::/19`..`2001:b000::/20`,
 *   `2003:0000::/18` (RIPE), `2400:0000::/12` (APNIC), `2600:0000::/12` + `2610:0000::/23` + `2620:0000::/23`
 *   (split around Direct Delegation AS112 `2620:004f:8000::/48`) + `2630:0000::/12` (ARIN),
 *   `2800:0000::/12` (LACNIC), `2a00:0000::/12` + `2a10:0000::/12` (RIPE), and `2c00:0000::/12` (AFRINIC).
 * - Default-denies EVERY unassigned internal gap (`2001:1000::/23`, `2001:3c00::/22`, `2001:6000::/19`,
 *   `2001:c000::/18`, `2003:4000::..23ff::` including `2100::/8` & `2200::/7`, `2410::..25ff::`,
 *   `2610:0200::..261f::`, `2620:0200::..262f::`, `2640::..27ff::`, `2810::..29ff::`, `2a20::..2bff::`,
 *   `2c10::..ffff::`) as well as all special-purpose ranges (`::/96`, `::ffff:0:0/96`, `64:ff9b::/96`,
 *   `100::/64`, `2000::/16`, `2001:0000::/23`, `2001:0db8::/32`, `2002::/16`, `2620:004f:8000::/48`,
 *   `3ffe::/16`, `3fff::/20`, `5f00::/16`, `fc00::/7`, `fe80::/10`, `ff00::/8`).
 */
export const IPV6_GLOBAL_UNICAST_POSITIVE_RANGES: ReadonlyArray<readonly [bigint, bigint]> = Object.freeze([
  Object.freeze([
    mustParseIpv6BigInt('2001:0200:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2001:0db7:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2001:0db9:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2001:0fff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2001:1200:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2001:3bff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2001:4000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2001:5fff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2001:8000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2001:bfff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2003:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2003:3fff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2400:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('240f:ffff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2600:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2610:01ff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2620:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2620:004f:7fff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2620:004f:8001:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2620:01ff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2630:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('263f:ffff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2800:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('280f:ffff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2a00:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2a1f:ffff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
  Object.freeze([
    mustParseIpv6BigInt('2c00:0000:0000:0000:0000:0000:0000:0000'),
    mustParseIpv6BigInt('2c0f:ffff:ffff:ffff:ffff:ffff:ffff:ffff'),
  ] as const),
])

function isGlobalUnicastIpv6Hextets(h: Uint16Array): boolean {
  const addr = ipv6HextetsToBigInt(h)
  for (const [minBig, maxBig] of IPV6_GLOBAL_UNICAST_POSITIVE_RANGES) {
    if (addr < minBig)
      return false
    if (addr <= maxBig)
      return true
  }
  return false
}

export function normalizeCanonicalIpLiteral(rawIp: string): { canonical: string, family: 4 | 6 } | undefined {
  const clean = rawIp.trim().replace(/^\[|\]$/g, '').toLowerCase()
  if (!clean)
    return undefined

  const v4 = parseDottedIpv4Octets(clean)
  if (v4) {
    return {
      canonical: `${v4[0]}.${v4[1]}.${v4[2]}.${v4[3]}`,
      family: 4,
    }
  }

  const v6 = parseIpv6ToHextets(clean)
  if (v6) {
    const hexGroups = Array.from(v6, word => word.toString(16).padStart(4, '0'))
    return {
      canonical: hexGroups.join(':'),
      family: 6,
    }
  }

  return undefined
}

export function isPublicRoutableIpAddress(rawIp: string, expectedFamily?: 4 | 6): boolean {
  const clean = rawIp.trim().replace(/^\[|\]$/g, '').toLowerCase()
  if (!clean)
    return false

  const v4 = parseDottedIpv4Octets(clean)
  if (v4) {
    if (expectedFamily === 6)
      return false
    return isGlobalUnicastIpv4Octets(v4[0], v4[1], v4[2], v4[3])
  }

  const v6 = parseIpv6ToHextets(clean)
  if (v6) {
    if (expectedFamily === 4)
      return false
    return isGlobalUnicastIpv6Hextets(v6)
  }

  return false
}

export type EpistemicUrlValidationResult
  = | { ok: true, normalizedUrl: string, parsedUrl: URL, cleanHostname: string, literalIp?: { address: string, family: 4 | 6 } }
    | { ok: false, reason: string }

/**
 * Validates URL syntax, enforces `https:` only without embedded credentials,
 * and delegates literal IPv4/IPv6 classification directly to `isPublicRoutableIpAddress` (`P0-03` #2).
 */
export function validatePublicHttpsEpistemicUrl(rawUrl: string): EpistemicUrlValidationResult {
  if (typeof rawUrl !== 'string' || rawUrl.trim().length === 0)
    return { ok: false, reason: 'empty_url' }

  if (/https?:\/\/\[[^\]]*%/i.test(rawUrl))
    return { ok: false, reason: 'ipv6_zone_index_disallowed' }

  let parsed: URL
  try {
    parsed = new URL(rawUrl.trim())
  }
  catch {
    return { ok: false, reason: 'malformed_url' }
  }

  if (parsed.protocol !== 'https:')
    return { ok: false, reason: 'non_https_protocol_disallowed' }

  if (parsed.username || parsed.password)
    return { ok: false, reason: 'embedded_credentials_disallowed' }

  const rawHostname = parsed.hostname
  const unbracketed = rawHostname.replace(/^\[|\]$/g, '').toLowerCase().replace(/\.+$/, '')
  if (!unbracketed)
    return { ok: false, reason: 'empty_hostname' }

  if (
    unbracketed === 'localhost'
    || unbracketed.endsWith('.localhost')
    || unbracketed.endsWith('.local')
    || unbracketed.endsWith('.internal')
    || unbracketed.endsWith('.home.arpa')
  ) {
    return { ok: false, reason: 'local_hostname_disallowed' }
  }

  if (rawHostname.startsWith('[') || unbracketed.includes(':')) {
    const normV6 = normalizeCanonicalIpLiteral(unbracketed)
    if (!normV6 || normV6.family !== 6 || !isPublicRoutableIpAddress(normV6.canonical, 6))
      return { ok: false, reason: 'non_global_unicast_ipv6_disallowed' }

    return {
      ok: true,
      normalizedUrl: parsed.toString(),
      parsedUrl: parsed,
      cleanHostname: unbracketed,
      literalIp: { address: normV6.canonical, family: 6 },
    }
  }

  if (parseDottedIpv4Octets(unbracketed)) {
    const normV4 = normalizeCanonicalIpLiteral(unbracketed)
    if (!normV4 || normV4.family !== 4 || !isPublicRoutableIpAddress(normV4.canonical, 4))
      return { ok: false, reason: 'non_global_unicast_ipv4_disallowed' }

    return {
      ok: true,
      normalizedUrl: parsed.toString(),
      parsedUrl: parsed,
      cleanHostname: unbracketed,
      literalIp: { address: normV4.canonical, family: 4 },
    }
  }

  const labels = unbracketed.split('.')
  if (labels.length < 2)
    return { ok: false, reason: 'unqualified_hostname_disallowed' }

  const tld = labels[labels.length - 1]!
  if (!/^[a-z]{2,63}$|^xn--[a-z0-9-]{2,59}$/.test(tld))
    return { ok: false, reason: 'invalid_public_tld' }

  return {
    ok: true,
    normalizedUrl: parsed.toString(),
    parsedUrl: parsed,
    cleanHostname: unbracketed,
  }
}

export function isPublicHttpsEpistemicUrl(rawUrl: string): boolean {
  return validatePublicHttpsEpistemicUrl(rawUrl).ok
}

export interface ResolvedDnsAddress {
  readonly address: string
  readonly family: 4 | 6
}

export type EpistemicDnsLookupFn = (
  hostname: string,
) => Promise<readonly ResolvedDnsAddress[]>

export interface PinnedHttpsRequestParams {
  readonly url: URL
  readonly originalHostname: string
  readonly pinnedAddress: ResolvedDnsAddress
  readonly approvedAddresses: readonly ResolvedDnsAddress[]
  readonly method: 'GET' | 'POST'
  readonly headers: Readonly<Record<string, string>>
  readonly body?: string
  readonly timeoutMs: number
  readonly signal?: AbortSignal
}

export interface PinnedHttpsLowLevelResponse {
  readonly status: number
  readonly headers: Pick<Headers, 'get'>
  readonly body: ReadableStream<Uint8Array> | null
}

export type PinnedHttpsTransportFn = (
  params: PinnedHttpsRequestParams,
) => Promise<PinnedHttpsLowLevelResponse>

export const defaultNodeDnsAllLookup: EpistemicDnsLookupFn = async (hostname: string) => {
  const records = await nodeDnsLookup(hostname, { all: true, verbatim: true })
  return records
    .filter((rec): rec is { address: string, family: 4 | 6 } => rec.family === 4 || rec.family === 6)
    .map(rec => ({ address: rec.address, family: rec.family }))
}

/**
 * Factory for the production IP-pinned HTTPS transport (`P0-03` #3 & #4):
 * - Asserts before opening any socket that `pinnedAddress` is a member of `approvedAddresses`
 *   and that EVERY address in `approvedAddresses` satisfies `isPublicRoutableIpAddress`.
 * - Pins `lookup` exclusively to `pinnedAddress` while preserving `servername` (SNI) and
 *   `tls.checkServerIdentity` certificate verification against `originalHostname`, with `agent: false`.
 */
function isTunFakeIpV4Address(canonicalIp: string, family: 4 | 6): boolean {
  if (family !== 4)
    return false
  const parts = canonicalIp.split('.').map(Number)
  return parts.length === 4 && parts[0] === 198 && (parts[1] === 18 || parts[1] === 19)
}

function isApprovedEpistemicResolvedAddress(
  canonicalIp: string,
  family: 4 | 6,
  options: { allowTunFakeIp?: boolean, isLiteralIpHost?: boolean } = {},
): boolean {
  if (isPublicRoutableIpAddress(canonicalIp, family))
    return true
  // Opt-in local TUN Fake-IP (`198.18.0.0/15`, e.g. Mihomo / FlClash) ONLY for DNS-resolved public FQDNs
  // (NEVER for literal IP hosts; TLS SNI + CA certificate identity check still verifies the real public origin!).
  return options.allowTunFakeIp === true
    && !options.isLiteralIpHost
    && isTunFakeIpV4Address(canonicalIp, family)
}

export function createNodePinnedHttpsTransport(options: {
  httpsRequestImpl?: typeof https.request
  allowTunFakeIp?: boolean
} = {}): PinnedHttpsTransportFn {
  const httpsReqFn = options.httpsRequestImpl ?? https.request
  const allowTunFakeIp = options.allowTunFakeIp === true

  return (params: PinnedHttpsRequestParams): Promise<PinnedHttpsLowLevelResponse> => {
    return new Promise((resolvePromise, rejectPromise) => {
      if (params.signal?.aborted) {
        const abortErr = new Error('Aborted')
        abortErr.name = 'AbortError'
        rejectPromise(abortErr)
        return
      }

      const urlValidation = validatePublicHttpsEpistemicUrl(params.url.toString())
      if (!urlValidation.ok) {
        rejectPromise(new Error(`transport_url_invalid:${urlValidation.reason}`))
        return
      }

      const canonicalUrlHost = urlValidation.cleanHostname
      const canonicalOriginalHost = params.originalHostname.trim().replace(/^\[|\]$/g, '').toLowerCase().replace(/\.+$/, '')
      if (!canonicalOriginalHost || canonicalUrlHost !== canonicalOriginalHost) {
        rejectPromise(new Error('transport_hostname_mismatch'))
        return
      }

      const cleanPinnedIp = params.pinnedAddress.address.trim()
      const normalizedPinned = normalizeCanonicalIpLiteral(cleanPinnedIp)
      if (!normalizedPinned || normalizedPinned.family !== params.pinnedAddress.family) {
        rejectPromise(new Error('pinned_address_not_in_approved_public_set'))
        return
      }

      // If URL / originalHostname is an IPv4 or IPv6 literal, `pinnedAddress` and `approvedAddresses` MUST equal that exact literal (`P0-03` ②)!
      const isLiteralIpHost = Boolean(urlValidation.literalIp)
      if (urlValidation.literalIp) {
        const normalizedUrlLiteral = normalizeCanonicalIpLiteral(urlValidation.literalIp.address)
        if (
          !normalizedUrlLiteral
          || normalizedUrlLiteral.canonical !== normalizedPinned.canonical
          || normalizedUrlLiteral.family !== normalizedPinned.family
          || params.approvedAddresses.length !== 1
        ) {
          rejectPromise(new Error('transport_ip_literal_pin_mismatch'))
          return
        }
      }

      const allApprovedPublic = params.approvedAddresses.length > 0
        && params.approvedAddresses.every((addr) => {
          const normApproved = normalizeCanonicalIpLiteral(addr.address)
          return Boolean(
            normApproved
            && normApproved.family === addr.family
            && isApprovedEpistemicResolvedAddress(normApproved.canonical, addr.family, { allowTunFakeIp, isLiteralIpHost }),
          )
        })
      const pinnedIsInApprovedSet = params.approvedAddresses.some((addr) => {
        const normApproved = normalizeCanonicalIpLiteral(addr.address)
        return Boolean(
          normApproved
          && normApproved.canonical === normalizedPinned.canonical
          && addr.family === params.pinnedAddress.family,
        )
      })

      if (
        !allApprovedPublic
        || !pinnedIsInApprovedSet
        || !isApprovedEpistemicResolvedAddress(normalizedPinned.canonical, params.pinnedAddress.family, { allowTunFakeIp, isLiteralIpHost })
      ) {
        rejectPromise(new Error('pinned_address_not_in_approved_public_set'))
        return
      }

      const canonicalPinnedIp = normalizedPinned.canonical
      let settled = false
      const port = params.url.port ? Number(params.url.port) : 443
      const requestHeaders: Record<string, string> = {
        ...params.headers,
        host: params.url.host,
      }
      if (params.method === 'POST' && params.body !== undefined && !requestHeaders['content-length'])
        requestHeaders['content-length'] = String(Buffer.byteLength(params.body, 'utf8'))

      const req = httpsReqFn(
        {
          protocol: 'https:',
          hostname: canonicalOriginalHost,
          port,
          path: `${params.url.pathname}${params.url.search}`,
          method: params.method,
          headers: requestHeaders,
          ...(isLiteralIpHost ? {} : { servername: canonicalOriginalHost }),
          rejectUnauthorized: true,
          agent: false,
          timeout: params.timeoutMs,
          checkServerIdentity: (_servername, cert) =>
            tls.checkServerIdentity(isLiteralIpHost ? canonicalPinnedIp : canonicalOriginalHost, cert),
          lookup: (_hostname, lookupOpts, callback) => {
            const cb = typeof lookupOpts === 'function' ? lookupOpts : callback
            const wantsAll = typeof lookupOpts === 'object' && lookupOpts !== null && 'all' in lookupOpts && lookupOpts.all === true
            if (wantsAll) {
              ;(cb as (err: Error | null, addresses: Array<{ address: string, family: number }>) => void)(
                null,
                [{ address: canonicalPinnedIp, family: params.pinnedAddress.family }],
              )
            }
            else {
              ;(cb as (err: Error | null, address: string, family: number) => void)(
                null,
                canonicalPinnedIp,
                params.pinnedAddress.family,
              )
            }
          },
        },
        (res) => {
          settled = true
          const normalizedHeaders = new Map<string, string>()
          for (const [k, val] of Object.entries(res.headers)) {
            if (Array.isArray(val))
              normalizedHeaders.set(k.toLowerCase(), val.join(', '))
            else if (typeof val === 'string')
              normalizedHeaders.set(k.toLowerCase(), val)
          }

          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              res.on('data', (chunk: Buffer | Uint8Array) => {
                controller.enqueue(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength))
              })
              res.on('end', () => {
                try {
                  controller.close()
                }
                catch {
                  // Stream may already be closed
                }
              })
              res.on('error', (err) => {
                try {
                  controller.error(err)
                }
                catch {
                  // Ignore if already cancelled
                }
              })
            },
            cancel() {
              res.destroy()
              req.destroy()
            },
          })

          resolvePromise({
            status: res.statusCode ?? 0,
            headers: {
              get: name => normalizedHeaders.get(name.toLowerCase()) ?? null,
            },
            body: stream,
          })
        },
      )

      const onAbort = () => {
        req.destroy()
        if (!settled) {
          settled = true
          const abortErr = new Error('Aborted')
          abortErr.name = 'AbortError'
          rejectPromise(abortErr)
        }
      }

      params.signal?.addEventListener('abort', onAbort, { once: true })

      req.on('timeout', () => {
        req.destroy()
        if (!settled) {
          settled = true
          params.signal?.removeEventListener('abort', onAbort)
          const timeoutErr = new Error('Timeout')
          timeoutErr.name = 'AbortError'
          rejectPromise(timeoutErr)
        }
      })

      req.on('error', (err) => {
        if (!settled) {
          settled = true
          params.signal?.removeEventListener('abort', onAbort)
          rejectPromise(err)
        }
      })

      if (params.method === 'POST' && params.body !== undefined)
        req.write(params.body, 'utf8')

      req.end()
    })
  }
}

export const defaultNodePinnedHttpsTransport: PinnedHttpsTransportFn = createNodePinnedHttpsTransport()

function racePromiseWithAbortAndDeadline<T>(
  work: Promise<T>,
  signal: AbortSignal | undefined,
  timeoutMs: number,
): Promise<T> {
  return new Promise<T>((resolvePromise, rejectPromise) => {
    if (signal?.aborted || timeoutMs <= 0) {
      const abortErr = new Error('Aborted')
      abortErr.name = 'AbortError'
      rejectPromise(abortErr)
      return
    }

    let done = false
    let timer: ReturnType<typeof setTimeout> | undefined

    const finishReject = () => {
      if (done)
        return
      done = true
      if (timer !== undefined)
        clearTimeout(timer)
      signal?.removeEventListener('abort', finishReject)
      const abortErr = new Error('Aborted')
      abortErr.name = 'AbortError'
      rejectPromise(abortErr)
    }

    timer = setTimeout(finishReject, Math.max(1, Math.trunc(timeoutMs)))
    signal?.addEventListener('abort', finishReject, { once: true })

    work.then(
      (val) => {
        if (done)
          return
        done = true
        if (timer !== undefined)
          clearTimeout(timer)
        signal?.removeEventListener('abort', finishReject)
        resolvePromise(val)
      },
      (err) => {
        if (done)
          return
        done = true
        if (timer !== undefined)
          clearTimeout(timer)
        signal?.removeEventListener('abort', finishReject)
        rejectPromise(err)
      },
    )
  })
}

export async function resolveAndValidateAllPublicDnsAddresses(
  urlCheck: Extract<EpistemicUrlValidationResult, { ok: true }>,
  dnsLookupFn: EpistemicDnsLookupFn,
  options: { signal?: AbortSignal, timeoutMs?: number, allowTunFakeIp?: boolean } = {},
): Promise<
  | { ok: true, approvedAddresses: readonly ResolvedDnsAddress[], pinnedAddress: ResolvedDnsAddress }
  | { ok: false, reason: 'dns_resolution_failed' | 'dns_empty_result' | 'dns_resolved_non_public_ip' | 'timeout_or_aborted' }
> {
  if (options.signal?.aborted)
    return { ok: false, reason: 'timeout_or_aborted' }

  const effectiveDnsTimeoutMs = options.timeoutMs ?? DEFAULT_WEB_TIMEOUT_MS
  if (!Number.isFinite(effectiveDnsTimeoutMs) || effectiveDnsTimeoutMs <= 0)
    return { ok: false, reason: 'timeout_or_aborted' }

  if (urlCheck.literalIp) {
    const normLiteral = normalizeCanonicalIpLiteral(urlCheck.literalIp.address)
    if (
      !normLiteral
      || normLiteral.family !== urlCheck.literalIp.family
      || !isPublicRoutableIpAddress(normLiteral.canonical, normLiteral.family)
    ) {
      return { ok: false, reason: 'dns_resolved_non_public_ip' }
    }

    const pinned: ResolvedDnsAddress = deepFreeze({ address: normLiteral.canonical, family: normLiteral.family })
    return {
      ok: true,
      approvedAddresses: deepFreeze([pinned]),
      pinnedAddress: pinned,
    }
  }

  let resolvedList: readonly ResolvedDnsAddress[]
  try {
    // Always enforce `timeoutMs` deadline on DNS resolution even when `options.signal` is omitted (`P2-02`)!
    resolvedList = await racePromiseWithAbortAndDeadline(
      dnsLookupFn(urlCheck.cleanHostname),
      options.signal,
      effectiveDnsTimeoutMs,
    )
  }
  catch (err) {
    if ((err instanceof Error && err.name === 'AbortError') || options.signal?.aborted)
      return { ok: false, reason: 'timeout_or_aborted' }
    return { ok: false, reason: 'dns_resolution_failed' }
  }

  if (options.signal?.aborted)
    return { ok: false, reason: 'timeout_or_aborted' }

  if (!Array.isArray(resolvedList) || resolvedList.length === 0)
    return { ok: false, reason: 'dns_empty_result' }

  const approved: ResolvedDnsAddress[] = []
  for (const item of resolvedList) {
    if (!item || (item.family !== 4 && item.family !== 6) || typeof item.address !== 'string')
      return { ok: false, reason: 'dns_resolved_non_public_ip' }
    const normItem = normalizeCanonicalIpLiteral(item.address)
    if (
      !normItem
      || normItem.family !== item.family
      || !isApprovedEpistemicResolvedAddress(normItem.canonical, normItem.family, {
        allowTunFakeIp: options.allowTunFakeIp === true,
        isLiteralIpHost: false,
      })
    ) {
      return { ok: false, reason: 'dns_resolved_non_public_ip' }
    }
    approved.push(deepFreeze({ address: normItem.canonical, family: normItem.family }))
  }

  return {
    ok: true,
    approvedAddresses: deepFreeze(approved),
    pinnedAddress: approved[0]!,
  }
}

const ANTI_BOT_HTML_MARKERS: readonly RegExp[] = [
  /\bcf-turnstile\b/i,
  /challenges\.cloudflare\.com\/turnstile/i,
  /\b_cf_chl_opt\b|\bcf-chl-bypass\b|\/cdn-cgi\/challenge-platform\//i,
  /attention\s+required!\s*\|\s*cloudflare/i,
  /\bg-recaptcha\b|google\.com\/recaptcha|recaptcha\/api\.js/i,
  /\bh-captcha\b|hcaptcha\.com\/1\/api\.js/i,
  /<\s*altcha-widget\b|\baltcha-payload\b/i,
  /captcha-delivery\.com|\bdatadome\b|\bpx-captcha\b|\bperimeterx\b|\barkoselabs\b|\bfuncaptcha\b|\bgeetest\b/i,
  /verify\s+(?:that\s+)?you\s+are\s+(?:a\s+)?human/i,
  /are\s+you\s+a\s+human|prove\s+you\s+are\s+human|\bhuman\s+verification\b/i,
  /complete\s+the\s+(?:security\s+check|captcha|challenge)\s+to\s+(?:access|continue)/i,
  /please\s+solve\s+this\s+captcha|enter\s+the\s+characters\s+you\s+see\s+below/i,
  /unusual\s+traffic\s+from\s+your\s+computer\s+network/i,
  /checking\s+your\s+browser\b|enable\s+javascript\s+and\s+cookies\s+to\s+continue|\bcloudflare\s+turnstile\b/i,
]

const ANTI_BOT_REDIRECT_URL_RE
  = /\/cdn-cgi\/challenge-platform\/|challenges\.cloudflare\.com|google\.com\/recaptcha|captcha-delivery\.com|[/?&]captcha(?:[=/&]|$)/i

export function detectAntiBotOrCaptchaGate(params: {
  status: number
  headers?: Pick<Headers, 'get'>
  locationUrl?: string
  bodyText?: string
}): boolean {
  if (params.status === 403 || params.status === 429)
    return true

  const cfMitigated = params.headers?.get('cf-mitigated')?.toLowerCase() ?? ''
  if (cfMitigated.includes('challenge') || cfMitigated.includes('captcha'))
    return true

  const wafAction = params.headers?.get('x-amzn-waf-action')?.toLowerCase() ?? ''
  if (wafAction.includes('captcha') || wafAction.includes('challenge'))
    return true

  const pxHeader = params.headers?.get('x-px-blocked') ?? params.headers?.get('x-datadome') ?? ''
  if (pxHeader.toLowerCase().includes('protected') || pxHeader === '1')
    return true

  if (params.locationUrl && ANTI_BOT_REDIRECT_URL_RE.test(params.locationUrl))
    return true

  if (params.bodyText) {
    for (const marker of ANTI_BOT_HTML_MARKERS) {
      if (marker.test(params.bodyText))
        return true
    }
  }

  return false
}

const MAX_STREAM_CANCEL_WAIT_MS = 150

async function cancelStreamBounded(
  target: { cancel: () => Promise<unknown> } | null | undefined,
  maxWaitMs = MAX_STREAM_CANCEL_WAIT_MS,
): Promise<void> {
  if (!target || typeof target.cancel !== 'function')
    return
  let cancelTimer: ReturnType<typeof setTimeout> | undefined
  try {
    await Promise.race([
      Promise.resolve().then(() => target.cancel()).catch(() => {}),
      new Promise<void>((resolveTimer) => {
        cancelTimer = setTimeout(resolveTimer, Math.max(10, Math.trunc(maxWaitMs)))
        cancelTimer.unref?.()
      }),
    ])
  }
  catch {
    // Ignore cancellation errors on already-closed or broken streams
  }
  finally {
    if (cancelTimer !== undefined)
      clearTimeout(cancelTimer)
  }
}

async function cancelLowLevelStreamSafely(body: ReadableStream<Uint8Array> | null | undefined): Promise<void> {
  await cancelStreamBounded(body)
}

export type BoundedStreamReadResult
  = | { ok: true, text: string, bytesRead: number }
    | {
      ok: false
      reason: 'response_too_large' | 'unstreamable_response_body' | 'anti_bot_gated' | 'timeout_or_aborted'
      bytesRead: number
    }

export async function readBoundedUtf8Stream(
  res: Pick<PinnedHttpsLowLevelResponse, 'headers' | 'body'>,
  requestedMaxBytes?: number,
  options: {
    detectAntiBotMidStream?: boolean
    signal?: AbortSignal
    deadlineAtMs?: number
    chunkTimeoutMs?: number
  } = {},
): Promise<BoundedStreamReadResult> {
  if (options.signal?.aborted || (options.deadlineAtMs !== undefined && Date.now() >= options.deadlineAtMs)) {
    await cancelLowLevelStreamSafely(res.body)
    return { ok: false, reason: 'timeout_or_aborted', bytesRead: 0 }
  }

  const maxBytes = resolveBoundedEpistemicBytes(requestedMaxBytes)

  const declaredLength = res.headers?.get?.('content-length')
  if (declaredLength !== null && declaredLength !== undefined) {
    const parsedLength = Number(declaredLength)
    if (!Number.isFinite(parsedLength) || parsedLength < 0 || parsedLength > maxBytes) {
      await cancelLowLevelStreamSafely(res.body)
      return { ok: false, reason: 'response_too_large', bytesRead: 0 }
    }
  }

  if (!res.body || typeof res.body.getReader !== 'function') {
    await cancelLowLevelStreamSafely(res.body)
    return { ok: false, reason: 'unstreamable_response_body', bytesRead: 0 }
  }

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let totalBytes = 0
  let rollingTail = ''

  try {
    while (true) {
      const remainingDeadlineMs = options.deadlineAtMs !== undefined
        ? options.deadlineAtMs - Date.now()
        : (options.chunkTimeoutMs ?? DEFAULT_WEB_TIMEOUT_MS)
      if (options.signal?.aborted || remainingDeadlineMs <= 0) {
        await cancelStreamBounded(reader)
        return { ok: false, reason: 'timeout_or_aborted', bytesRead: totalBytes }
      }

      let readStep: ReadableStreamReadResult<Uint8Array>
      try {
        readStep = await racePromiseWithAbortAndDeadline(
          reader.read(),
          options.signal,
          Math.min(options.chunkTimeoutMs ?? DEFAULT_WEB_TIMEOUT_MS, remainingDeadlineMs),
        )
      }
      catch (err) {
        await cancelStreamBounded(reader)
        if ((err instanceof Error && err.name === 'AbortError') || options.signal?.aborted)
          return { ok: false, reason: 'timeout_or_aborted', bytesRead: totalBytes }
        throw err
      }

      const { done, value } = readStep
      if (options.signal?.aborted || (options.deadlineAtMs !== undefined && Date.now() >= options.deadlineAtMs)) {
        await cancelStreamBounded(reader)
        return { ok: false, reason: 'timeout_or_aborted', bytesRead: totalBytes }
      }
      if (done)
        break
      if (!value)
        continue
      totalBytes += value.byteLength
      if (totalBytes > maxBytes) {
        await cancelStreamBounded(reader)
        return { ok: false, reason: 'response_too_large', bytesRead: totalBytes }
      }
      chunks.push(value)

      if (options.detectAntiBotMidStream) {
        const chunkStr = Buffer.from(value.buffer, value.byteOffset, value.byteLength).toString('utf8')
        const windowText = `${rollingTail}${chunkStr}`
        if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: windowText })) {
          await cancelStreamBounded(reader)
          return { ok: false, reason: 'anti_bot_gated', bytesRead: totalBytes }
        }
        rollingTail = windowText.slice(-512)
      }
    }
  }
  finally {
    reader.releaseLock()
  }

  const merged = Buffer.concat(
    chunks.map(chunk => Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength)),
  ).toString('utf8')

  if (options.detectAntiBotMidStream && detectAntiBotOrCaptchaGate({ status: 200, bodyText: merged }))
    return { ok: false, reason: 'anti_bot_gated', bytesRead: totalBytes }

  return {
    ok: true,
    text: merged,
    bytesRead: totalBytes,
  }
}

interface SafeConstrainedHttpsFetchResult {
  readonly ok: boolean
  readonly status?: number
  readonly contentType?: string
  readonly finalUrl: string
  readonly text?: string
  readonly bytesRead: number
  readonly hops: number
  readonly pinnedAddressesUsed: readonly string[]
  readonly skippedReason?: 'anti_bot_gated'
  readonly rejectedReason?: string
}

interface BoundNetworkExecutionContext {
  readonly signal: AbortSignal
  readonly isAuthorized: () => boolean
  readonly dispose: () => void
}

/**
 * Links Core `executionToken` lifecycle (`onCheckpointRestore` / watchdog expiry) into Node's
 * DNS, HTTP, redirect, and result-page AbortSignal chain (`P0-R13-01`).
 */
function createBoundNetworkExecutionContext(
  permitGate: EpistemicOutboundPermitGate,
  executionToken: string,
  externalSignal?: AbortSignal,
): BoundNetworkExecutionContext {
  const controller = new AbortController()
  const onAbort = (): void => {
    if (!controller.signal.aborted)
      controller.abort()
  }

  const tokenSignal = permitGate.getExecutionAbortSignal?.(executionToken)
  if (externalSignal?.aborted || tokenSignal?.aborted) {
    onAbort()
  }
  else {
    externalSignal?.addEventListener('abort', onAbort, { once: true })
    tokenSignal?.addEventListener('abort', onAbort, { once: true })
  }

  const isAuthorized = (): boolean => {
    if (controller.signal.aborted || externalSignal?.aborted || tokenSignal?.aborted) {
      onAbort()
      return false
    }
    if (typeof permitGate.isExecutionTokenActive === 'function' && !permitGate.isExecutionTokenActive(executionToken)) {
      onAbort()
      return false
    }
    return true
  }

  const dispose = (): void => {
    externalSignal?.removeEventListener('abort', onAbort)
    tokenSignal?.removeEventListener('abort', onAbort)
  }

  return {
    signal: controller.signal,
    isAuthorized,
    dispose,
  }
}

async function fetchViaConstrainedPublicHttps(params: {
  url: string
  method: 'GET' | 'POST'
  headers?: Record<string, string>
  body?: string
  deadlineAtMs: number
  timeoutMs: number
  maxResponseBytes?: number
  maxRedirects?: number
  allowRedirects: boolean
  checkAntiBotHtml: boolean
  dnsLookupImpl: EpistemicDnsLookupFn
  pinnedTransportImpl: PinnedHttpsTransportFn
  allowTunFakeIp?: boolean
  externalSignal?: AbortSignal
  isExecutionAuthorized?: () => boolean
}): Promise<SafeConstrainedHttpsFetchResult> {
  if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
    return {
      ok: false,
      finalUrl: params.url,
      bytesRead: 0,
      hops: 0,
      pinnedAddressesUsed: [],
      rejectedReason: 'execution_token_revoked',
    }
  }

  if (params.externalSignal?.aborted) {
    return {
      ok: false,
      finalUrl: params.url,
      bytesRead: 0,
      hops: 0,
      pinnedAddressesUsed: [],
      rejectedReason: 'aborted_before_start',
    }
  }

  const remainingFromDeadline = params.deadlineAtMs - Date.now()
  if (remainingFromDeadline <= 0) {
    return {
      ok: false,
      finalUrl: params.url,
      bytesRead: 0,
      hops: 0,
      pinnedAddressesUsed: [],
      rejectedReason: 'timeout_or_aborted',
    }
  }

  const maxRedirects = params.allowRedirects
    ? Math.max(0, Math.min(HARD_MAX_REDIRECT_HOPS, Math.trunc(params.maxRedirects ?? DEFAULT_MAX_REDIRECT_HOPS)))
    : 0
  const effectiveTimeoutMs = Math.max(50, Math.min(Math.trunc(params.timeoutMs), remainingFromDeadline))
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), effectiveTimeoutMs)
  const onExternalAbort = () => controller.abort()
  params.externalSignal?.addEventListener('abort', onExternalAbort, { once: true })

  let currentRawUrl = params.url
  let currentMethod = params.method
  let currentBody = params.body
  const pinnedAddressesUsed: string[] = []

  try {
    for (let hop = 0; hop <= maxRedirects; hop++) {
      if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
        return {
          ok: false,
          finalUrl: currentRawUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'execution_token_revoked',
        }
      }

      const hopRemainingMs = params.deadlineAtMs - Date.now()
      if (controller.signal.aborted || hopRemainingMs <= 0) {
        return {
          ok: false,
          finalUrl: currentRawUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'timeout_or_aborted',
        }
      }

      const urlCheck = validatePublicHttpsEpistemicUrl(currentRawUrl)
      if (!urlCheck.ok) {
        return {
          ok: false,
          finalUrl: currentRawUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: hop === 0
            ? `ssrf_blocked:${urlCheck.reason}`
            : `ssrf_redirect_blocked:${urlCheck.reason}`,
        }
      }

      // Race DNS resolution against shared deadline & AbortSignal (`P2-02`)
      const dnsCheck = await resolveAndValidateAllPublicDnsAddresses(urlCheck, params.dnsLookupImpl, {
        signal: controller.signal,
        timeoutMs: Math.min(effectiveTimeoutMs, hopRemainingMs),
        allowTunFakeIp: params.allowTunFakeIp === true,
      })
      if (!dnsCheck.ok) {
        if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
          return {
            ok: false,
            finalUrl: urlCheck.normalizedUrl,
            bytesRead: 0,
            hops: hop,
            pinnedAddressesUsed,
            rejectedReason: 'execution_token_revoked',
          }
        }
        if (dnsCheck.reason === 'timeout_or_aborted') {
          return {
            ok: false,
            finalUrl: urlCheck.normalizedUrl,
            bytesRead: 0,
            hops: hop,
            pinnedAddressesUsed,
            rejectedReason: 'timeout_or_aborted',
          }
        }

        return {
          ok: false,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: hop === 0
            ? `ssrf_dns_blocked:${dnsCheck.reason}`
            : `ssrf_redirect_dns_blocked:${dnsCheck.reason}`,
        }
      }

      // `P0-R13-01`: Re-verify Core execution token AFTER DNS returns and BEFORE initiating any HTTP GET/POST!
      if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
        return {
          ok: false,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'execution_token_revoked',
        }
      }

      const postDnsRemainingMs = params.deadlineAtMs - Date.now()
      if (controller.signal.aborted || postDnsRemainingMs <= 0) {
        return {
          ok: false,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'timeout_or_aborted',
        }
      }

      pinnedAddressesUsed.push(dnsCheck.pinnedAddress.address)

      const res = await racePromiseWithAbortAndDeadline(
        params.pinnedTransportImpl({
          url: urlCheck.parsedUrl,
          originalHostname: urlCheck.cleanHostname,
          pinnedAddress: dnsCheck.pinnedAddress,
          approvedAddresses: dnsCheck.approvedAddresses,
          method: currentMethod,
          headers: params.headers ?? {},
          ...(currentMethod === 'POST' && currentBody !== undefined ? { body: currentBody } : {}),
          timeoutMs: Math.min(effectiveTimeoutMs, postDnsRemainingMs),
          signal: controller.signal,
        }),
        controller.signal,
        Math.min(effectiveTimeoutMs, postDnsRemainingMs),
      )

      if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
        await cancelLowLevelStreamSafely(res.body)
        return {
          ok: false,
          status: res.status,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'execution_token_revoked',
        }
      }

      if (controller.signal.aborted || Date.now() >= params.deadlineAtMs) {
        await cancelLowLevelStreamSafely(res.body)
        return {
          ok: false,
          status: res.status,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: 'timeout_or_aborted',
        }
      }

      const rawLocation = res.headers?.get?.('location')?.trim()

      // Check status, WAF headers, and redirect challenge URL BEFORE redirect handling (`P1-09`)
      if (
        detectAntiBotOrCaptchaGate({
          status: res.status,
          headers: res.headers,
          locationUrl: rawLocation,
        })
      ) {
        await cancelLowLevelStreamSafely(res.body)
        return {
          ok: false,
          status: res.status,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: 0,
          hops: hop,
          pinnedAddressesUsed,
          skippedReason: 'anti_bot_gated',
          rejectedReason: 'anti_bot_gated',
        }
      }

      if (res.status >= 300 && res.status < 400) {
        let redirectProbeBytes = 0
        if (params.checkAntiBotHtml && res.body) {
          let redirectBodyCheck: BoundedStreamReadResult
          try {
            redirectBodyCheck = await readBoundedUtf8Stream(
              res,
              Math.min(resolveBoundedEpistemicBytes(params.maxResponseBytes), 16 * 1024),
              {
                detectAntiBotMidStream: true,
                signal: controller.signal,
                deadlineAtMs: params.deadlineAtMs,
              },
            )
          }
          catch {
            return {
              ok: false,
              status: res.status,
              finalUrl: urlCheck.normalizedUrl,
              bytesRead: 0,
              hops: hop,
              pinnedAddressesUsed,
              rejectedReason: 'redirect_body_inspection_failed',
            }
          }
          redirectProbeBytes = redirectBodyCheck.bytesRead
          // `P1-09` (`N:1193-1218`): Stop following redirects on ANY body inspection failure (not only `anti_bot_gated`)!
          if (!redirectBodyCheck.ok) {
            return {
              ok: false,
              status: res.status,
              finalUrl: urlCheck.normalizedUrl,
              bytesRead: redirectProbeBytes,
              hops: hop,
              pinnedAddressesUsed,
              ...(redirectBodyCheck.reason === 'anti_bot_gated' ? { skippedReason: 'anti_bot_gated' as const } : {}),
              rejectedReason: redirectBodyCheck.reason,
            }
          }
          if (detectAntiBotOrCaptchaGate({ status: res.status, bodyText: redirectBodyCheck.text })) {
            return {
              ok: false,
              status: res.status,
              finalUrl: urlCheck.normalizedUrl,
              bytesRead: redirectProbeBytes,
              hops: hop,
              pinnedAddressesUsed,
              skippedReason: 'anti_bot_gated',
              rejectedReason: 'anti_bot_gated',
            }
          }
        }
        else {
          await cancelLowLevelStreamSafely(res.body)
        }

        if (!params.allowRedirects || hop >= maxRedirects || !rawLocation) {
          return {
            ok: false,
            status: res.status,
            finalUrl: urlCheck.normalizedUrl,
            bytesRead: redirectProbeBytes,
            hops: hop,
            pinnedAddressesUsed,
            rejectedReason: 'redirect_not_allowed_or_limit_exceeded',
          }
        }

        let resolvedNextUrl: string
        try {
          resolvedNextUrl = new URL(rawLocation, urlCheck.normalizedUrl).toString()
        }
        catch {
          return {
            ok: false,
            status: res.status,
            finalUrl: urlCheck.normalizedUrl,
            bytesRead: 0,
            hops: hop + 1,
            pinnedAddressesUsed,
            rejectedReason: 'malformed_redirect_location',
          }
        }

        const nextHopUrlCheck = validatePublicHttpsEpistemicUrl(resolvedNextUrl)
        if (!nextHopUrlCheck.ok) {
          return {
            ok: false,
            status: res.status,
            finalUrl: resolvedNextUrl,
            bytesRead: 0,
            hops: hop + 1,
            pinnedAddressesUsed,
            rejectedReason: `ssrf_redirect_blocked:${nextHopUrlCheck.reason}`,
          }
        }

        currentRawUrl = nextHopUrlCheck.normalizedUrl
        if (res.status === 303 || ((res.status === 301 || res.status === 302) && currentMethod === 'POST')) {
          currentMethod = 'GET'
          currentBody = undefined
        }
        continue
      }

      // Inspect bounded non-2xx error bodies (e.g. HTTP 503/401/451 challenge pages) for anti-bot markers before classifying (`P1-09`)
      if (res.status < 200 || res.status >= 300) {
        let non2xxBytes = 0
        if (params.checkAntiBotHtml && res.body) {
          const probeErrStream = await readBoundedUtf8Stream(
            res,
            Math.min(resolveBoundedEpistemicBytes(params.maxResponseBytes), MAX_NON_2XX_CHALLENGE_SCAN_BYTES),
            {
              detectAntiBotMidStream: true,
              signal: controller.signal,
              deadlineAtMs: params.deadlineAtMs,
            },
          )
          non2xxBytes = probeErrStream.bytesRead
          if (!probeErrStream.ok && probeErrStream.reason === 'anti_bot_gated') {
            return {
              ok: false,
              status: res.status,
              finalUrl: urlCheck.normalizedUrl,
              bytesRead: non2xxBytes,
              hops: hop,
              pinnedAddressesUsed,
              skippedReason: 'anti_bot_gated',
              rejectedReason: 'anti_bot_gated',
            }
          }
        }
        else {
          await cancelLowLevelStreamSafely(res.body)
        }

        return {
          ok: false,
          status: res.status,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: non2xxBytes,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: `http_${res.status}`,
        }
      }

      const streamed = await readBoundedUtf8Stream(res, params.maxResponseBytes, {
        detectAntiBotMidStream: params.checkAntiBotHtml,
        signal: controller.signal,
        deadlineAtMs: params.deadlineAtMs,
      })

      if (!streamed.ok) {
        if (streamed.reason === 'anti_bot_gated') {
          return {
            ok: false,
            status: res.status,
            finalUrl: urlCheck.normalizedUrl,
            bytesRead: streamed.bytesRead,
            hops: hop,
            pinnedAddressesUsed,
            skippedReason: 'anti_bot_gated',
            rejectedReason: 'anti_bot_gated',
          }
        }

        return {
          ok: false,
          status: res.status,
          finalUrl: urlCheck.normalizedUrl,
          bytesRead: streamed.bytesRead,
          hops: hop,
          pinnedAddressesUsed,
          rejectedReason: streamed.reason,
        }
      }

      const rawContentType = res.headers?.get?.('content-type')?.trim().toLowerCase()
      return {
        ok: true,
        status: res.status,
        ...(rawContentType ? { contentType: rawContentType } : {}),
        finalUrl: urlCheck.normalizedUrl,
        text: streamed.text,
        bytesRead: streamed.bytesRead,
        hops: hop,
        pinnedAddressesUsed,
      }
    }

    return {
      ok: false,
      finalUrl: currentRawUrl,
      bytesRead: 0,
      hops: maxRedirects,
      pinnedAddressesUsed,
      rejectedReason: 'redirect_limit_exceeded',
    }
  }
  catch (err) {
    if (params.isExecutionAuthorized && !params.isExecutionAuthorized()) {
      return {
        ok: false,
        finalUrl: currentRawUrl,
        bytesRead: 0,
        hops: 0,
        pinnedAddressesUsed,
        rejectedReason: 'execution_token_revoked',
      }
    }
    const isAbort = (err instanceof Error && err.name === 'AbortError') || controller.signal.aborted
    return {
      ok: false,
      finalUrl: currentRawUrl,
      bytesRead: 0,
      hops: 0,
      pinnedAddressesUsed,
      rejectedReason: isAbort ? 'timeout_or_aborted' : 'network_error',
    }
  }
  finally {
    clearTimeout(timer)
    params.externalSignal?.removeEventListener('abort', onExternalAbort)
  }
}

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, '\'')
    .replace(/&#(\d{1,7});/g, (_m, dec) => {
      const code = Number(dec)
      return Number.isInteger(code) && code >= 0x20 && code <= 0x10FFFF
        ? String.fromCodePoint(code)
        : ' '
    })
    .replace(/&#x([0-9a-f]{1,6});/gi, (_m, hex) => {
      const code = Number.parseInt(hex, 16)
      return Number.isInteger(code) && code >= 0x20 && code <= 0x10FFFF
        ? String.fromCodePoint(code)
        : ' '
    })
}

const HTML_VOID_ELEMENTS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
])

const HTML_HEADING_TAGS = new Set([
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
])

const HTML_BLOCK_BREAK_TAGS = new Set([
  'article',
  'blockquote',
  'div',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'li',
  'p',
  'section',
  'tr',
])

const IGNORED_READABLE_PROSE_SUBTREE_TAGS = new Set([
  'aside',
  'canvas',
  'footer',
  'head',
  'iframe',
  'nav',
  'noembed',
  'noframes',
  'noscript',
  'plaintext',
  'script',
  'style',
  'svg',
  'template',
  'textarea',
  'title',
  'xmp',
])

const IGNORED_SEARCH_DOM_SUBTREE_TAGS = new Set([
  'canvas',
  'head',
  'iframe',
  'noembed',
  'noframes',
  'noscript',
  'plaintext',
  'script',
  'style',
  'svg',
  'template',
  'textarea',
  'title',
  'xmp',
])

const HTML_RAWTEXT_AND_RCDATA_TAGS = new Set([
  'iframe',
  'noembed',
  'noframes',
  'script',
  'style',
  'textarea',
  'title',
  'xmp',
])

const MAX_IGNORED_SUBTREE_STACK_DEPTH = 128
const MAX_SEARCH_HTML_TOTAL_TAGS = 6_000
const MAX_SEARCH_CONTAINER_NESTING_DEPTH = 48
const MAX_SEARCH_PARSE_WORK_STEPS = 40_000

type ScannedHtmlToken
  = | {
    readonly kind: 'tag'
    readonly start: number
    readonly end: number
    readonly tagLower: string
    readonly isClosing: boolean
    readonly isSelfClosing: boolean
    readonly rawAttrs: string
  }
  | {
    readonly kind: 'text'
    readonly start: number
    readonly end: number
    readonly rawText: string
  }
  | {
    readonly kind: 'comment'
    readonly start: number
    readonly end: number
  }

/**
 * Deterministic linear quote-aware HTML5 token scanner (`P1-09` R8 `N1535-1994`):
 * - Respects single/double-quoted attribute strings (`data-note="a > b"`) so `>` inside quotes NEVER closes a tag.
 * - Handles `<!-- ... -->` comments, `<!DOCTYPE ...>` declarations, and HTML5 raw-text `<script>` / `<style>` blocks
 *   (so `</template>` inside `<script>` comments/strings never prematurely closes an outer `<template>`!).
 */
function scanHtmlTokensWithDiagnostics(
  rawHtml: string,
  scanOptions?: { readonly rawTextNoscript?: boolean },
): {
  readonly tokens: readonly ScannedHtmlToken[]
  readonly hasAmbiguousRawTextSubtree: boolean
  readonly hasMalformedTagOrEof: boolean
} {
  const rawTextNoscript = scanOptions?.rawTextNoscript === true
  const tokens: ScannedHtmlToken[] = []
  const len = rawHtml.length
  let hasAmbiguousRawTextSubtree = false
  let hasMalformedTagOrEof = false
  let i = 0

  while (i < len) {
    if (rawHtml[i] !== '<') {
      const nextLt = rawHtml.indexOf('<', i)
      const end = nextLt >= 0 ? nextLt : len
      tokens.push({
        kind: 'text',
        start: i,
        end,
        rawText: rawHtml.slice(i, end),
      })
      i = end
      continue
    }

    if (rawHtml.startsWith('<!--', i)) {
      const closeComment = rawHtml.indexOf('-->', i + 4)
      if (closeComment < 0)
        hasMalformedTagOrEof = true
      const end = closeComment >= 0 ? closeComment + 3 : len
      tokens.push({ kind: 'comment', start: i, end })
      i = end
      continue
    }

    if (i + 1 < len && (rawHtml[i + 1] === '!' || rawHtml[i + 1] === '?')) {
      let j = i + 2
      let quote: string | null = null
      let encounteredUnquotedInnerLt = false
      while (j < len) {
        const ch = rawHtml[j]!
        if (quote !== null) {
          if (ch === quote)
            quote = null
          j += 1
          continue
        }
        if (ch === '"' || ch === '\'') {
          quote = ch
          j += 1
          continue
        }
        if (ch === '<') {
          encounteredUnquotedInnerLt = true
          break
        }
        if (ch === '>')
          break
        j += 1
      }
      if (encounteredUnquotedInnerLt || j >= len || rawHtml[j] !== '>')
        hasMalformedTagOrEof = true
      const end = encounteredUnquotedInnerLt ? j : (j < len ? j + 1 : len)
      tokens.push({ kind: 'comment', start: i, end })
      i = end
      continue
    }

    let j = i + 1
    let isClosing = false
    if (j < len && rawHtml[j] === '/') {
      isClosing = true
      j += 1
    }

    const nameStart = j
    if (j < len && /[a-z]/i.test(rawHtml[j]!)) {
      j += 1
      while (j < len && /[a-z0-9-]/i.test(rawHtml[j]!))
        j += 1
    }

    const rawTagName = rawHtml.slice(nameStart, j)
    // `P1-09` R10/R12 (`N1681-1724`): Require strict HTML5 ASCII whitespace (`\t\n\f\r `) or `/` or `>` boundary,
    // require a literal terminating `>`, and mark malformed HTML when a bare `<` immediately follows a recognized tag name (`<body>Guide<div</body>`).
    if (rawTagName.length > 0 && j >= len)
      hasMalformedTagOrEof = true

    const boundaryValid = rawTagName.length > 0
      && j < len
      && /[\t\n\f\r />]/.test(rawHtml[j]!)

    if (!boundaryValid) {
      // `P1-09` R13 (`N1703-1715`): ANY invalid character boundary immediately after a recognized tag name
      // (`<body>Guide<div=</body>`, `<body>Guide<div"x"></body>`, `<body>Guide<div</body>`), closing `</`, or `<>`
      // MUST mark `hasMalformedTagOrEof = true` (never silently downgrading a broken tag open to trusted body prose!).
      if (isClosing || rawTagName.length > 0 || (j < len && rawHtml[j] === '>'))
        hasMalformedTagOrEof = true
      const nextLt = rawHtml.indexOf('<', i + 1)
      const end = nextLt >= 0 ? nextLt : len
      tokens.push({
        kind: 'text',
        start: i,
        end,
        rawText: rawHtml.slice(i, end),
      })
      i = end
      continue
    }

    const tagLower = rawTagName.toLowerCase()
    const attrStart = j
    let quote: string | null = null
    let encounteredUnquotedInnerLt = false
    while (j < len) {
      const ch = rawHtml[j]!
      if (quote !== null) {
        if (ch === quote)
          quote = null
        j += 1
        continue
      }
      if (ch === '"' || ch === '\'') {
        quote = ch
        j += 1
        continue
      }
      // `P1-09` R11 (`N1715-1731`): Reject any unquoted `<` inside an open tag before `>` so malformed tags
      // can NEVER consume a subsequent tag's closing `>`!
      if (ch === '<') {
        encounteredUnquotedInnerLt = true
        break
      }
      if (ch === '>')
        break
      j += 1
    }

    // `P1-09` R10/R11: Never emit a `'tag'` token unless a literal closing `>` was found with zero unquoted inner `<`!
    if (encounteredUnquotedInnerLt || j >= len || rawHtml[j] !== '>') {
      hasMalformedTagOrEof = true
      const end = encounteredUnquotedInnerLt ? j : len
      tokens.push({
        kind: 'text',
        start: i,
        end,
        rawText: rawHtml.slice(i, end),
      })
      i = end
      continue
    }

    const rawAttrs = rawHtml.slice(attrStart, j)
    const tagEnd = j + 1
    const isSelfClosing = !isClosing && HTML_VOID_ELEMENTS.has(tagLower)

    tokens.push({
      kind: 'tag',
      start: i,
      end: tagEnd,
      tagLower,
      isClosing,
      isSelfClosing,
      rawAttrs,
    })
    i = tagEnd

    // `P1-09` R9/R10/R13 (`N1775-1823`): Handle HTML5 `<plaintext>` (unclosed raw-to-EOF -> malformed/ambiguous)
    // and ALL HTML5 RAWTEXT + RCDATA elements (`script`, `style`, `textarea`, `title`, `xmp`, `iframe`, `noembed`, `noframes`)
    // with strict HTML5 ASCII whitespace end-tag boundary (`[\t\n\f\r />]`) + literal `>` termination check —
    // so `<textarea><body>Guide</body></textarea>` NEVER parses inner `<body>` as an element tag!
    if (!isClosing && !isSelfClosing && tagLower === 'plaintext') {
      hasAmbiguousRawTextSubtree = true
      hasMalformedTagOrEof = true
      if (i < len) {
        tokens.push({
          kind: 'text',
          start: i,
          end: len,
          rawText: rawHtml.slice(i),
        })
      }
      i = len
      continue
    }

    const isRawTextOrRcdataTag = HTML_RAWTEXT_AND_RCDATA_TAGS.has(tagLower)
      || (rawTextNoscript && tagLower === 'noscript')
    if (!isClosing && !isSelfClosing && isRawTextOrRcdataTag) {
      const strictHtml5CloseRe = new RegExp(`<\\/${tagLower}(?=[\\t\\n\\f\\r />])`, 'gi')
      strictHtml5CloseRe.lastIndex = i
      let rawContentEnd = len
      let closedCleanly = false

      while (true) {
        const match = strictHtml5CloseRe.exec(rawHtml)
        if (!match) {
          hasAmbiguousRawTextSubtree = true
          rawContentEnd = len
          break
        }
        const closeAttrStart = match.index + match[0].length
        const closeGt = rawHtml.indexOf('>', closeAttrStart)
        if (closeGt < 0) {
          hasAmbiguousRawTextSubtree = true
          hasMalformedTagOrEof = true
          rawContentEnd = len
          break
        }
        const closeAttrSlice = rawHtml.slice(closeAttrStart, closeGt)
        if (closeAttrSlice.includes('<')) {
          hasAmbiguousRawTextSubtree = true
          strictHtml5CloseRe.lastIndex = closeAttrStart + 1
          continue
        }
        rawContentEnd = match.index
        closedCleanly = true
        break
      }

      const rawSlice = rawHtml.slice(i, rawContentEnd)
      const nestedSameTagRe = new RegExp(`<!--|<\\/?\\s*${tagLower}\\b`, 'i')
      if (!closedCleanly || nestedSameTagRe.test(rawSlice))
        hasAmbiguousRawTextSubtree = true

      if (rawContentEnd > i) {
        tokens.push({
          kind: 'text',
          start: i,
          end: rawContentEnd,
          rawText: rawSlice,
        })
      }
      i = rawContentEnd
    }
  }

  return { tokens, hasAmbiguousRawTextSubtree, hasMalformedTagOrEof }
}

function scanHtmlTokens(rawHtml: string): readonly ScannedHtmlToken[] {
  return scanHtmlTokensWithDiagnostics(rawHtml).tokens
}

function collectVisibleReadableTextFromTokens(
  tokens: readonly ScannedHtmlToken[],
  options: {
    readonly ignoredTags: ReadonlySet<string>
    readonly requireExplicitBodyScope: boolean
    readonly maxChars: number
  },
): string {
  // `P1-09` R10/R13 (`N1843-1922`): Explicit 3-state single-`<body>` FSM + bounded LIFO `ignoredTagStack`!
  // Rejects missing/unclosed/nested/duplicate `<body>`, `<body>` inside ignored subtrees, unclosed ignored subtrees,
  // AND crossed closing tags (`<body><template><nav></template></nav>Guide</body>` -> top `'nav' !== 'template'` -> `""`)!
  const ignoredTagStack: string[] = []
  let bodyState: 'before_body' | 'in_body' | 'after_body' = 'before_body'
  const chunks: string[] = []

  for (const tok of tokens) {
    if (tok.kind === 'comment')
      continue

    if (tok.kind === 'tag') {
      if (tok.tagLower === 'body') {
        if (options.requireExplicitBodyScope) {
          if (ignoredTagStack.length > 0)
            return ''
          if (!tok.isClosing && !tok.isSelfClosing) {
            if (bodyState !== 'before_body')
              return ''
            bodyState = 'in_body'
          }
          else if (tok.isClosing) {
            if (bodyState !== 'in_body')
              return ''
            bodyState = 'after_body'
          }
          else {
            return ''
          }
        }
        continue
      }

      if (options.ignoredTags.has(tok.tagLower)) {
        if (!tok.isClosing && !tok.isSelfClosing) {
          if (ignoredTagStack.length >= MAX_IGNORED_SUBTREE_STACK_DEPTH)
            return ''
          ignoredTagStack.push(tok.tagLower)
        }
        else if (tok.isClosing) {
          const topTag = ignoredTagStack[ignoredTagStack.length - 1]
          if (topTag === tok.tagLower) {
            ignoredTagStack.pop()
          }
          else if (options.requireExplicitBodyScope || ignoredTagStack.includes(tok.tagLower)) {
            return ''
          }
        }
        continue
      }

      if (ignoredTagStack.length > 0)
        continue

      if (options.requireExplicitBodyScope && bodyState !== 'in_body')
        continue

      if (tok.tagLower === 'br')
        chunks.push('\n')
      else if (tok.isClosing && HTML_BLOCK_BREAK_TAGS.has(tok.tagLower))
        chunks.push('\n\n')
      else
        chunks.push(' ')
      continue
    }

    if (ignoredTagStack.length > 0)
      continue
    if (options.requireExplicitBodyScope && bodyState !== 'in_body')
      continue

    chunks.push(tok.rawText)
  }

  if (options.requireExplicitBodyScope && (bodyState !== 'after_body' || ignoredTagStack.length > 0))
    return ''
  if (ignoredTagStack.length > 0)
    return ''

  const decoded = decodeHtmlEntities(chunks.join(''))
  const normalized = decoded
    .split(/\n{2,}/)
    .map(para => para.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .join('\n\n')
  if (!Number.isFinite(options.maxChars))
    return normalized
  return normalized.slice(0, Math.max(64, options.maxChars))
}

export function extractCleanReadableTextFromHtml(rawHtml: string, maxChars = 6_000): string {
  const { tokens } = scanHtmlTokensWithDiagnostics(rawHtml)
  return collectVisibleReadableTextFromTokens(tokens, {
    ignoredTags: IGNORED_READABLE_PROSE_SUBTREE_TAGS,
    requireExplicitBodyScope: false,
    maxChars,
  })
}

/**
 * Extracts readable prose strictly from a single well-formed `<body>...</body>` scope (`P1-09` R8/R9/R10):
 * - Rejects HTML lacking `<body>...</body>`, unclosed tags at EOF (`<body>Guide</body`), duplicate/nested `<body>`,
 *   unclosed hidden subtrees, or ambiguous `<script>`/`<style>` blocks (`""` -> `pageVerifiedClean = false`).
 */
export function extractCleanReadableBodyTextFromHtml(rawHtml: string, maxChars = 4_000): string {
  const scanned = scanHtmlTokensWithDiagnostics(rawHtml, { rawTextNoscript: true })
  if (scanned.hasAmbiguousRawTextSubtree || scanned.hasMalformedTagOrEof)
    return ''
  return collectVisibleReadableTextFromTokens(scanned.tokens, {
    ignoredTags: IGNORED_READABLE_PROSE_SUBTREE_TAGS,
    requireExplicitBodyScope: true,
    maxChars,
  })
}

type ReadablePageBodyOutcome
  = | { readonly kind: 'ok', readonly text: string }
    | { readonly kind: 'anti_bot_gated' }
    | { readonly kind: 'empty_or_unreadable' }

/**
 * Extracts and validates destination page body with post-decode/post-normalization CAPTCHA circuit-breaking
 * BEFORE truncation (`P1-R13-01`), ensuring entity-obfuscated challenges (`Verify&nbsp;you are human`,
 * `Checking&#32;your browser`) discard the entire source cleanly as `anti_bot_gated`.
 */
function extractCleanReadablePageBodyWithAntiBotCheck(
  rawBody: string,
  contentType: string | undefined,
  maxChars = 4_000,
): ReadablePageBodyOutcome {
  const mimeEssence = (contentType ?? '').split(';')[0]?.trim().toLowerCase() ?? ''
  if (mimeEssence === 'text/plain') {
    if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: rawBody }))
      return { kind: 'anti_bot_gated' }
    // Reject HTML markup smuggled under `text/plain`
    if (/<(?:!doctype|html|head|body|script|style|template|noscript|a|p|div|span|h[1-6])\b/i.test(rawBody))
      return { kind: 'empty_or_unreadable' }
    const normalizedPlain = rawBody
      .replace(/\r\n/g, '\n')
      .split(/\n{2,}/)
      .map(para => para.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
      .join('\n\n')
    if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: normalizedPlain }))
      return { kind: 'anti_bot_gated' }
    const boundedPlain = normalizedPlain.slice(0, Math.max(64, maxChars)).trim()
    return boundedPlain.length > 0
      ? { kind: 'ok', text: boundedPlain }
      : { kind: 'empty_or_unreadable' }
  }

  if (mimeEssence === '' || mimeEssence === 'text/html' || mimeEssence === 'application/xhtml+xml') {
    if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: decodeHtmlEntities(rawBody) }))
      return { kind: 'anti_bot_gated' }

    const fullNormalizedBody = extractCleanReadableBodyTextFromHtml(rawBody, Number.POSITIVE_INFINITY).trim()
    if (!fullNormalizedBody)
      return { kind: 'empty_or_unreadable' }
    if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: fullNormalizedBody }))
      return { kind: 'anti_bot_gated' }

    const boundedBody = fullNormalizedBody.slice(0, Math.max(64, maxChars)).trim()
    return boundedBody.length > 0
      ? { kind: 'ok', text: boundedBody }
      : { kind: 'empty_or_unreadable' }
  }

  return { kind: 'empty_or_unreadable' }
}

export interface ParsedPublicSearchHit {
  readonly url: string
  readonly title: string
  readonly snippet: string
}

function unwrapSearchRedirectUrl(rawHref: string, baseSearchUrl: string): string | undefined {
  const decodedHref = decodeHtmlEntities(rawHref).trim()
  if (!decodedHref)
    return undefined

  let resolved: URL
  try {
    resolved = new URL(decodedHref, baseSearchUrl)
  }
  catch {
    return undefined
  }

  const uddg = resolved.searchParams.get('uddg')
  const candidate = uddg ? uddg.trim() : resolved.toString()
  const checked = validatePublicHttpsEpistemicUrl(candidate)
  return checked.ok ? checked.normalizedUrl : undefined
}

const RESULT_ITEM_CLASS_TOKENS = new Set([
  'b_algo',
  'fdb',
  'g',
  'result',
  'result-card',
  'result-item',
  'results_links',
  'results_links_deep',
  'search-result',
  'search-result-item',
  'serp-item',
  'web-result',
])

/**
 * Deterministic linear HTML open-tag attribute tokenizer (`P1-09` R7 `N1712-1723`):
 * Parses exact attribute names (`class`, `href`, `data-testid`, etc.) and single/double/unquoted
 * values without regex `\b` hyphen ambiguity — so `data-class="result__a"`, `aria-class="result__a"`,
 * and `data-href="https://..."` are NEVER mistaken for `class` or `href`!
 */
export function parseHtmlTagAttributes(rawAttrs: string): ReadonlyMap<string, string> {
  const attrs = new Map<string, string>()
  const len = rawAttrs.length
  let i = 0

  while (i < len) {
    while (i < len && (/[\s/]/.test(rawAttrs[i]!)))
      i += 1
    if (i >= len)
      break

    const nameStart = i
    while (i < len && !/[\s=/>"']/.test(rawAttrs[i]!))
      i += 1
    const attrName = rawAttrs.slice(nameStart, i).trim().toLowerCase()
    if (!attrName) {
      i += 1
      continue
    }

    while (i < len && /\s/.test(rawAttrs[i]!))
      i += 1

    let attrVal = ''
    if (i < len && rawAttrs[i] === '=') {
      i += 1
      while (i < len && /\s/.test(rawAttrs[i]!))
        i += 1

      if (i < len && (rawAttrs[i] === '"' || rawAttrs[i] === '\'')) {
        const quoteChar = rawAttrs[i]!
        i += 1
        const valStart = i
        while (i < len && rawAttrs[i] !== quoteChar)
          i += 1
        attrVal = rawAttrs.slice(valStart, i)
        if (i < len && rawAttrs[i] === quoteChar)
          i += 1
      }
      else {
        const valStart = i
        while (i < len && !/[\s>]/.test(rawAttrs[i]!))
          i += 1
        attrVal = rawAttrs.slice(valStart, i)
      }
    }

    if (!attrs.has(attrName))
      attrs.set(attrName, attrVal)
  }

  return attrs
}

/**
 * Tag-name-matched paired subtree sanitizer (`P1-09` R8 `N1670-1674`):
 * Strips comments and `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, `<head>`, `<title>`
 * subtrees using per-tag depth tracking over quote-aware `scanHtmlTokens` so nested `<template><template>...</template><a>hidden</a></template>`
 * or cross-nested `<noscript><template></noscript><a>hidden</a></template>` can NEVER cross-close or leak hidden anchors!
 */
function sanitizeSearchHtmlForDomParsing(html: string): string {
  // `P1-09` R8/R10 (`N2059-2096`): Propagate `hasAmbiguousRawTextSubtree` / `hasMalformedTagOrEof` / unclosed ignored-subtree
  // diagnostics into search DOM parsing, and suppress spans until ALL opened ignored tags close so cross-nested
  // `<noscript><template></noscript><a>hidden</a></template>` leaks zero hidden anchors while keeping clean sibling result cards!
  const scanned = scanHtmlTokensWithDiagnostics(html)
  if (scanned.hasAmbiguousRawTextSubtree || scanned.hasMalformedTagOrEof)
    return ''

  const ignoredDepthByTag = new Map<string, number>()
  let totalIgnoredDepth = 0
  let totalTagCount = 0
  const keptSlices: string[] = []

  for (const tok of scanned.tokens) {
    if (tok.kind === 'comment') {
      keptSlices.push(' ')
      continue
    }

    if (tok.kind === 'tag') {
      totalTagCount += 1
      if (totalTagCount > MAX_SEARCH_HTML_TOTAL_TAGS)
        return ''
    }

    if (tok.kind === 'tag' && IGNORED_SEARCH_DOM_SUBTREE_TAGS.has(tok.tagLower)) {
      if (!tok.isClosing && !tok.isSelfClosing) {
        if (totalIgnoredDepth >= MAX_IGNORED_SUBTREE_STACK_DEPTH)
          return ''
        ignoredDepthByTag.set(tok.tagLower, (ignoredDepthByTag.get(tok.tagLower) ?? 0) + 1)
        totalIgnoredDepth += 1
      }
      else if (tok.isClosing) {
        const prev = ignoredDepthByTag.get(tok.tagLower) ?? 0
        if (prev > 0) {
          ignoredDepthByTag.set(tok.tagLower, prev - 1)
          totalIgnoredDepth -= 1
        }
        else {
          return ''
        }
      }
      keptSlices.push(' ')
      continue
    }

    if (totalIgnoredDepth > 0) {
      keptSlices.push(' ')
      continue
    }

    keptSlices.push(html.slice(tok.start, tok.end))
  }

  if (totalIgnoredDepth > 0)
    return ''

  return keptSlices.join('')
}

const RESULT_DATA_MARKER_VALUES = new Set([
  'result',
  'web-result',
  'organic',
])

function isSearchResultItemOpenTag(tagLower: string, attrs: string): boolean {
  if (tagLower === 'article')
    return true

  if (tagLower !== 'div' && tagLower !== 'li' && tagLower !== 'section' && tagLower !== 'tr')
    return false

  const attrMap = parseHtmlTagAttributes(attrs)
  for (const dataKey of ['data-testid', 'data-nrn', 'data-layout']) {
    const dataVal = attrMap.get(dataKey)?.trim().toLowerCase()
    if (dataVal && RESULT_DATA_MARKER_VALUES.has(dataVal))
      return true
  }

  const rawClasses = (attrMap.get('class') ?? '').trim().toLowerCase()
  if (!rawClasses)
    return false

  const tokens = rawClasses.split(/\s+/).filter(Boolean)
  // BEM child elements like `result__body`, `result__snippet`, `result__extras`, or plural wrappers `results` are NOT result card roots!
  return tokens.some(tok => RESULT_ITEM_CLASS_TOKENS.has(tok))
}

interface SearchHtmlParseBudget {
  steps: number
  exceeded: boolean
}

function consumeSearchParseStep(budget: SearchHtmlParseBudget, count = 1): boolean {
  budget.steps += count
  if (budget.steps > MAX_SEARCH_PARSE_WORK_STEPS) {
    budget.exceeded = true
    return false
  }
  return true
}

function extractBalancedSearchResultContainersWithDiagnostics(
  html: string,
  budget: SearchHtmlParseBudget,
): { readonly ok: boolean, readonly containers: string[] } {
  const sanitized = sanitizeSearchHtmlForDomParsing(html)
  if (!sanitized)
    return { ok: true, containers: [] }

  const scanned = scanHtmlTokens(sanitized)
  const allTags: Array<{
    readonly index: number
    readonly endIndex: number
    readonly isClosing: boolean
    readonly isSelfClosing: boolean
    readonly tagLower: string
    readonly attrs: string
  }> = []

  for (const tok of scanned) {
    if (tok.kind !== 'tag')
      continue
    allTags.push({
      index: tok.start,
      endIndex: tok.end,
      isClosing: tok.isClosing,
      isSelfClosing: tok.isSelfClosing,
      tagLower: tok.tagLower,
      attrs: tok.rawAttrs,
    })
    if (allTags.length > MAX_SEARCH_HTML_TOTAL_TAGS) {
      budget.exceeded = true
      return { ok: false, containers: [] }
    }
  }

  // `P1-R13-05`: Single-pass O(N) stack tag-pair precomputation (eliminating O(N^2) forward close scans & recursion).
  const closeIdxByOpenIdx = new Int32Array(allTags.length).fill(-1)
  const isResultOpen = new Uint8Array(allTags.length)
  const openStacksByTag = new Map<string, number[]>()

  for (let i = 0; i < allTags.length; i++) {
    if (!consumeSearchParseStep(budget))
      return { ok: false, containers: [] }
    const t = allTags[i]!
    if (t.isSelfClosing)
      continue
    if (!t.isClosing) {
      isResultOpen[i] = isSearchResultItemOpenTag(t.tagLower, t.attrs) ? 1 : 0
      let stack = openStacksByTag.get(t.tagLower)
      if (!stack) {
        stack = []
        openStacksByTag.set(t.tagLower, stack)
      }
      if (stack.length >= MAX_IGNORED_SUBTREE_STACK_DEPTH) {
        budget.exceeded = true
        return { ok: false, containers: [] }
      }
      stack.push(i)
    }
    else {
      const stack = openStacksByTag.get(t.tagLower)
      if (stack && stack.length > 0) {
        const openIdx = stack.pop()!
        closeIdxByOpenIdx[openIdx] = i
      }
    }
  }

  // Single O(N) sweep with bounded explicit container stack (`<= MAX_SEARCH_CONTAINER_NESTING_DEPTH`) extracting leaf cards!
  const activeResultStack: Array<{ readonly openIdx: number, readonly closeIdx: number, hasMatchedChild: boolean }> = []
  const leafRanges: Array<{ readonly openIdx: number, readonly closeIdx: number }> = []

  for (let i = 0; i < allTags.length; i++) {
    if (!consumeSearchParseStep(budget))
      return { ok: false, containers: [] }

    while (activeResultStack.length > 0 && activeResultStack[activeResultStack.length - 1]!.closeIdx <= i) {
      const finished = activeResultStack.pop()!
      if (!finished.hasMatchedChild)
        leafRanges.push({ openIdx: finished.openIdx, closeIdx: finished.closeIdx })
    }

    if (isResultOpen[i] === 1) {
      const closeIdx = closeIdxByOpenIdx[i]!
      if (closeIdx > i) {
        const parent = activeResultStack[activeResultStack.length - 1]
        if (parent && closeIdx >= parent.closeIdx)
          continue
        if (parent)
          parent.hasMatchedChild = true
        if (activeResultStack.length >= MAX_SEARCH_CONTAINER_NESTING_DEPTH) {
          budget.exceeded = true
          return { ok: false, containers: [] }
        }
        activeResultStack.push({ openIdx: i, closeIdx, hasMatchedChild: false })
      }
    }
  }

  while (activeResultStack.length > 0) {
    const finished = activeResultStack.pop()!
    if (!finished.hasMatchedChild)
      leafRanges.push({ openIdx: finished.openIdx, closeIdx: finished.closeIdx })
  }

  const containers = leafRanges.map(range => sanitized.slice(allTags[range.openIdx]!.index, allTags[range.closeIdx]!.endIndex))
  return { ok: true, containers }
}

/**
 * Stack-balanced linear DOM result-container extractor (`P1-09`, `P1-R13-05`):
 * Locates actual `<div|article|li|section|tr>` result-item containers in O(N) time with bounded stacks
 * and rejects oversized/excessively-nested search HTML cleanly.
 */
export function extractBalancedSearchResultContainers(html: string): string[] {
  const budget: SearchHtmlParseBudget = { steps: 0, exceeded: false }
  const res = extractBalancedSearchResultContainersWithDiagnostics(html, budget)
  return res.ok ? res.containers : []
}

const TITLE_ANCHOR_CLASS_TOKENS = new Set([
  'result__a',
  'result-link',
  'result-title',
])

const FALLBACK_STANDALONE_TITLE_CLASS_TOKENS = new Set([
  'result__a',
])

const SNIPPET_CLASS_TOKENS = new Set([
  'result__snippet',
  'result-snippet',
  'search-snippet',
  'snippet',
  'b_caption',
])

function hasStandaloneHtmlClassToken(attrs: string, allowedTokens: ReadonlySet<string>): boolean {
  const attrMap = parseHtmlTagAttributes(attrs)
  const rawClasses = (attrMap.get('class') ?? '').trim().toLowerCase()
  if (!rawClasses)
    return false
  return rawClasses.split(/\s+/).some(tok => allowedTokens.has(tok))
}

function extractHrefFromAnchorAttrs(attrs: string): string {
  const attrMap = parseHtmlTagAttributes(attrs)
  return (attrMap.get('href') ?? '').trim()
}

interface ParsedAnchorCandidate {
  readonly openTagIdx: number
  readonly closeTagIdx: number
  readonly rawAttrs: string
  readonly innerHtml: string
  readonly enclosingHeadingTagIdx: number
}

function validateAndExtractSingleHeadingAnchorTitle(
  anchor: ParsedAnchorCandidate,
  allTokens: readonly ScannedHtmlToken[],
  options: { readonly requireInnerHeading: boolean },
  budget: SearchHtmlParseBudget,
): string | undefined {
  if (!consumeSearchParseStep(budget))
    return undefined

  // 1. If the `<a ...>` sits inside an enclosing `<h1..h6>` in the parent fragment, that enclosing heading
  //    MUST be a single unnested balanced `<hN>...</hN>` containing NO other heading boundaries and NO sibling anchors!
  if (anchor.enclosingHeadingTagIdx >= 0) {
    const openHeading = allTokens[anchor.enclosingHeadingTagIdx]
    if (!openHeading || openHeading.kind !== 'tag' || openHeading.isClosing || !HTML_HEADING_TAGS.has(openHeading.tagLower))
      return undefined

    let nextHeadingIdx = -1
    for (let k = anchor.enclosingHeadingTagIdx + 1; k < allTokens.length; k++) {
      if (!consumeSearchParseStep(budget))
        return undefined
      const t = allTokens[k]!
      if (t.kind === 'tag' && HTML_HEADING_TAGS.has(t.tagLower)) {
        nextHeadingIdx = k
        break
      }
    }
    if (nextHeadingIdx <= anchor.closeTagIdx)
      return undefined
    const closeHeading = allTokens[nextHeadingIdx]!
    if (closeHeading.kind !== 'tag' || !closeHeading.isClosing || closeHeading.tagLower !== openHeading.tagLower)
      return undefined

    // Count top-level anchors inside this `<hN>...</hN>` block (must be 1) AND forbid non-whitespace text outside `anchor`!
    let anchorOpenCountInHeading = 0
    for (let k = anchor.enclosingHeadingTagIdx + 1; k < nextHeadingIdx; k++) {
      if (!consumeSearchParseStep(budget))
        return undefined
      const t = allTokens[k]!
      if (t.kind === 'tag' && t.tagLower === 'a' && !t.isClosing && !t.isSelfClosing)
        anchorOpenCountInHeading += 1
      if ((k < anchor.openTagIdx || k > anchor.closeTagIdx) && t.kind === 'text' && decodeHtmlEntities(t.rawText).trim().length > 0)
        return undefined
    }
    if (anchorOpenCountInHeading !== 1)
      return undefined
  }

  // 2. Inspect tokens INSIDE `<a ...>innerHtml</a>` (`P1-09` R8/R9/R10):
  //    - Propagate scanner ambiguity/malformed diagnostics.
  //    - Zero nested `<a>` tags allowed.
  //    - If inner headings (`h1..h6`) exist, there MUST be AT MOST ONE balanced non-empty `<hN>...</hN>` with zero outside text!
  const innerScanned = scanHtmlTokensWithDiagnostics(anchor.innerHtml)
  if (innerScanned.hasAmbiguousRawTextSubtree || innerScanned.hasMalformedTagOrEof)
    return undefined
  const innerTokens = innerScanned.tokens
  const innerHeadings: Array<Extract<ScannedHtmlToken, { kind: 'tag' }> & { tokenIdx: number }> = []

  for (let idx = 0; idx < innerTokens.length; idx++) {
    const t = innerTokens[idx]!
    if (t.kind !== 'tag')
      continue
    if (t.tagLower === 'a')
      return undefined
    if (HTML_HEADING_TAGS.has(t.tagLower))
      innerHeadings.push({ ...t, tokenIdx: idx })
  }

  if (innerHeadings.length === 0) {
    if (options.requireInnerHeading)
      return undefined
    const clean = extractCleanReadableTextFromHtml(anchor.innerHtml, 200)
    return clean || undefined
  }

  // An anchor already inside an enclosing `<hN>` cannot ALSO contain an inner `<hM>` (nested headings forbidden)!
  if (anchor.enclosingHeadingTagIdx >= 0)
    return undefined

  if (innerHeadings.length !== 2)
    return undefined

  const [hOpen, hClose] = innerHeadings as [typeof innerHeadings[0], typeof innerHeadings[0]]
  if (hOpen.isClosing || hOpen.isSelfClosing || !hClose.isClosing || hOpen.tagLower !== hClose.tagLower)
    return undefined

  // `P1-09` R9 (`N2256-2268, 2417, 2506`): Whenever ANY `<h1..h6>` appears inside an anchor — even when
  // `requireInnerHeading` is `false` (`class="result__a"`) — enforce ALL heading constraints uniformly:
  // 1) Forbid any non-whitespace text outside `[hOpen .. hClose]` (`<a class="result__a"><h5></h5>OutsideTitle</a>` -> rejected!).
  // 2) Require the text strictly INSIDE `[hOpen.end .. hClose.start)` to be non-empty!
  for (let idx = 0; idx < innerTokens.length; idx++) {
    if (idx > hOpen.tokenIdx && idx < hClose.tokenIdx)
      continue
    const t = innerTokens[idx]!
    if (t.kind === 'text' && decodeHtmlEntities(t.rawText).trim().length > 0)
      return undefined
  }

  const innerHeadingBodyHtml = anchor.innerHtml.slice(hOpen.end, hClose.start)
  const cleanHeadingTitle = extractCleanReadableTextFromHtml(innerHeadingBodyHtml, 200)
  return cleanHeadingTitle || undefined
}

function collectTopLevelAnchorsFromTokens(
  htmlFragment: string,
  tokens: readonly ScannedHtmlToken[],
  budget: SearchHtmlParseBudget,
): { readonly ok: boolean, readonly anchors: readonly ParsedAnchorCandidate[] } {
  // `P1-R13-05`: Single-pass O(N) bounded stack precomputation of `<a>...</a>` pairs so hundreds/thousands of
  // unclosed `<a>` tags NEVER trigger O(N^2) forward scans!
  const anchorCloseIdxByOpenIdx = new Int32Array(tokens.length).fill(-1)
  const anchorOpenStack: number[] = []
  for (let idx = 0; idx < tokens.length; idx++) {
    if (!consumeSearchParseStep(budget))
      return { ok: false, anchors: [] }
    const t = tokens[idx]!
    if (t.kind === 'tag' && t.tagLower === 'a' && !t.isSelfClosing) {
      if (!t.isClosing) {
        if (anchorOpenStack.length >= MAX_SEARCH_CONTAINER_NESTING_DEPTH) {
          budget.exceeded = true
          return { ok: false, anchors: [] }
        }
        anchorOpenStack.push(idx)
      }
      else if (anchorOpenStack.length > 0) {
        const openIdx = anchorOpenStack.pop()!
        anchorCloseIdxByOpenIdx[openIdx] = idx
      }
    }
  }

  const anchors: ParsedAnchorCandidate[] = []
  let activeHeadingIdx = -1
  let i = 0

  while (i < tokens.length) {
    if (!consumeSearchParseStep(budget))
      return { ok: false, anchors: [] }
    const tok = tokens[i]!
    if (tok.kind === 'tag') {
      if (HTML_HEADING_TAGS.has(tok.tagLower)) {
        if (!tok.isClosing && !tok.isSelfClosing) {
          // Only record unnested heading start; if another heading opened before close, mark `-2` (corrupt nesting)
          activeHeadingIdx = activeHeadingIdx === -1 ? i : -2
        }
        else if (tok.isClosing) {
          if (activeHeadingIdx >= 0) {
            const openH = tokens[activeHeadingIdx]!
            activeHeadingIdx = (openH.kind === 'tag' && openH.tagLower === tok.tagLower) ? -1 : -2
          }
        }
        i += 1
        continue
      }

      if (tok.tagLower === 'a' && !tok.isClosing && !tok.isSelfClosing) {
        const closeIdx = anchorCloseIdxByOpenIdx[i]!
        if (closeIdx > i) {
          const closeTok = tokens[closeIdx]!
          anchors.push({
            openTagIdx: i,
            closeTagIdx: closeIdx,
            rawAttrs: tok.rawAttrs,
            innerHtml: htmlFragment.slice(tok.end, closeTok.start),
            enclosingHeadingTagIdx: activeHeadingIdx,
          })
          // Also update `activeHeadingIdx` if any heading tags appeared inside the skipped `[i+1 .. closeIdx-1]` range
          for (let k = i + 1; k < closeIdx; k++) {
            if (!consumeSearchParseStep(budget))
              return { ok: false, anchors: [] }
            const inner = tokens[k]!
            if (inner.kind === 'tag' && HTML_HEADING_TAGS.has(inner.tagLower) && activeHeadingIdx >= 0)
              activeHeadingIdx = -2
          }
          i = closeIdx + 1
          continue
        }
      }
    }
    i += 1
  }

  return { ok: true, anchors }
}

function extractSnippetFromSanitizedContainer(
  containerHtml: string,
  tokens: readonly ScannedHtmlToken[],
  budget: SearchHtmlParseBudget,
): string {
  const snippetCandidateTags = new Set(['a', 'div', 'p', 'span'])
  for (let i = 0; i < tokens.length; i++) {
    if (!consumeSearchParseStep(budget))
      return ''
    const tok = tokens[i]!
    if (
      tok.kind !== 'tag'
      || tok.isClosing
      || tok.isSelfClosing
      || !snippetCandidateTags.has(tok.tagLower)
      || !hasStandaloneHtmlClassToken(tok.rawAttrs, SNIPPET_CLASS_TOKENS)
    ) {
      continue
    }

    let depth = 1
    let closeStart = containerHtml.length
    for (let j = i + 1; j < tokens.length; j++) {
      if (!consumeSearchParseStep(budget))
        return ''
      const inner = tokens[j]!
      if (inner.kind === 'tag' && inner.tagLower === tok.tagLower && !inner.isSelfClosing) {
        if (inner.isClosing) {
          depth -= 1
          if (depth === 0) {
            closeStart = inner.start
            break
          }
        }
        else {
          depth += 1
        }
      }
    }
    return extractCleanReadableTextFromHtml(containerHtml.slice(tok.end, closeStart), 360)
  }
  return ''
}

function extractHitFromSingleResultContainer(
  containerHtml: string,
  _baseSearchUrl: string,
  _searchHost: string,
  budget: SearchHtmlParseBudget,
): { rawHref: string, title: string, snippet: string } | undefined {
  const containerScanned = scanHtmlTokensWithDiagnostics(containerHtml)
  if (containerScanned.hasAmbiguousRawTextSubtree || containerScanned.hasMalformedTagOrEof)
    return undefined
  const tokens = containerScanned.tokens

  // `P1-09` R10 (`N2454-2515`): Container-scope heading uniqueness, pairing, non-emptiness, and title-anchor binding!
  const containerHeadings: Array<Extract<ScannedHtmlToken, { kind: 'tag' }> & { tokenIdx: number }> = []
  for (let idx = 0; idx < tokens.length; idx++) {
    if (!consumeSearchParseStep(budget))
      return undefined
    const t = tokens[idx]!
    if (t.kind === 'tag' && HTML_HEADING_TAGS.has(t.tagLower))
      containerHeadings.push({ ...t, tokenIdx: idx })
  }

  let soleHeadingPair: { readonly openIdx: number, readonly closeIdx: number } | undefined
  if (containerHeadings.length > 0) {
    if (containerHeadings.length !== 2)
      return undefined
    const [hOpen, hClose] = containerHeadings as [typeof containerHeadings[0], typeof containerHeadings[0]]
    if (hOpen.isClosing || hOpen.isSelfClosing || !hClose.isClosing || hOpen.tagLower !== hClose.tagLower)
      return undefined
    const headingInnerText = extractCleanReadableTextFromHtml(containerHtml.slice(hOpen.end, hClose.start), 200)
    if (!headingInnerText)
      return undefined
    soleHeadingPair = { openIdx: hOpen.tokenIdx, closeIdx: hClose.tokenIdx }
  }

  const doesAnchorAlignWithContainerHeading = (anchor: ParsedAnchorCandidate): boolean => {
    if (!soleHeadingPair)
      return true
    const anchorWrapsSoleHeading = anchor.openTagIdx < soleHeadingPair.openIdx && soleHeadingPair.closeIdx < anchor.closeTagIdx
    const soleHeadingWrapsAnchor = soleHeadingPair.openIdx < anchor.openTagIdx && anchor.closeTagIdx < soleHeadingPair.closeIdx
    return anchorWrapsSoleHeading || soleHeadingWrapsAnchor
  }

  const localSnippet = extractSnippetFromSanitizedContainer(containerHtml, tokens, budget)
  if (budget.exceeded)
    return undefined
  const anchorRes = collectTopLevelAnchorsFromTokens(containerHtml, tokens, budget)
  if (!anchorRes.ok || budget.exceeded)
    return undefined
  const anchors = anchorRes.anchors

  // Branch 1: Explicit title class token (`result__a`, `result-link`, `result-title`)
  for (const anchor of anchors) {
    if (!hasStandaloneHtmlClassToken(anchor.rawAttrs, TITLE_ANCHOR_CLASS_TOKENS))
      continue
    if (anchor.enclosingHeadingTagIdx === -2 || !doesAnchorAlignWithContainerHeading(anchor))
      return undefined
    const rawHref = extractHrefFromAnchorAttrs(anchor.rawAttrs)
    const title = validateAndExtractSingleHeadingAnchorTitle(anchor, tokens, { requireInnerHeading: false }, budget)
    if (budget.exceeded)
      return undefined
    return (rawHref && title) ? { rawHref, title, snippet: localSnippet } : undefined
  }

  // Branch 2a: Single unnested `<h1..h6>...<a href="...">Title</a>...</h1..h6>`
  for (const anchor of anchors) {
    if (anchor.enclosingHeadingTagIdx < 0)
      continue
    if (!doesAnchorAlignWithContainerHeading(anchor))
      return undefined
    const rawHref = extractHrefFromAnchorAttrs(anchor.rawAttrs)
    const title = validateAndExtractSingleHeadingAnchorTitle(anchor, tokens, { requireInnerHeading: false }, budget)
    if (budget.exceeded)
      return undefined
    if (rawHref && title)
      return { rawHref, title, snippet: localSnippet }
  }

  // Branch 2b: Anchor directly wrapping a SINGLE unnested balanced `<h1..h6>` (`<a href="..."><hN>Title</hN></a>`)
  for (const anchor of anchors) {
    if (anchor.enclosingHeadingTagIdx !== -1)
      continue
    if (!doesAnchorAlignWithContainerHeading(anchor))
      return undefined
    const rawHref = extractHrefFromAnchorAttrs(anchor.rawAttrs)
    const title = validateAndExtractSingleHeadingAnchorTitle(anchor, tokens, { requireInnerHeading: true }, budget)
    if (budget.exceeded)
      return undefined
    if (rawHref && title)
      return { rawHref, title, snippet: localSnippet }
  }

  return undefined
}

/**
 * Balanced linear DOM container search result parser (`P1-09`, `P1-R13-05`):
 * - Extracts `{ url, title, snippet }` strictly within each balanced result container `<tag>...</tag>` in O(N) time.
 * - Enforces hard caps on total tags, nesting depth, and work steps, rejecting the entire response cleanly on limit overflow.
 */
export function parsePublicWebSearchHtmlResults(
  html: string,
  baseSearchUrl: string,
  maxResults = 5,
): ParsedPublicSearchHit[] {
  const hits: ParsedPublicSearchHit[] = []
  const seenUrls = new Set<string>()
  const limit = Math.max(1, Math.min(12, Math.trunc(maxResults)))

  let searchHost = ''
  try {
    searchHost = new URL(baseSearchUrl).hostname.toLowerCase()
  }
  catch {
    return []
  }

  const sanitizedHtml = sanitizeSearchHtmlForDomParsing(html)
  if (!sanitizedHtml)
    return []

  const budget: SearchHtmlParseBudget = { steps: 0, exceeded: false }
  const balancedRes = extractBalancedSearchResultContainersWithDiagnostics(sanitizedHtml, budget)
  if (!balancedRes.ok || budget.exceeded)
    return []

  const balancedContainers = balancedRes.containers
  if (balancedContainers.length > 0) {
    for (const containerHtml of balancedContainers) {
      if (hits.length >= limit)
        break

      const extracted = extractHitFromSingleResultContainer(containerHtml, baseSearchUrl, searchHost, budget)
      if (budget.exceeded)
        return []
      if (!extracted)
        continue

      const cleanUrl = unwrapSearchRedirectUrl(extracted.rawHref, baseSearchUrl)
      if (!cleanUrl || seenUrls.has(cleanUrl))
        continue

      seenUrls.add(cleanUrl)
      hits.push({
        url: cleanUrl,
        title: extracted.title,
        snippet: extracted.snippet,
      })
    }

    return budget.exceeded ? [] : hits
  }

  // Uncontainerized fallback (`P1-09` R8/R9/R10): scan `sanitizedHtml`, reject any malformed/empty/nested top-level
  // headings (`<h4></h4><a class="result__a">...`), enforce `FALLBACK_STANDALONE_TITLE_CLASS_TOKENS` + single-heading
  // validation, and DROP unenclosed sibling snippets (`snippet: ''`)!
  const fallbackScanned = scanHtmlTokensWithDiagnostics(sanitizedHtml)
  if (fallbackScanned.hasAmbiguousRawTextSubtree || fallbackScanned.hasMalformedTagOrEof)
    return []
  const fallbackTokens = fallbackScanned.tokens

  let openFallbackHeading: { readonly tagLower: string, readonly end: number } | null = null
  for (const t of fallbackTokens) {
    if (!consumeSearchParseStep(budget))
      return []
    if (t.kind !== 'tag' || !HTML_HEADING_TAGS.has(t.tagLower))
      continue
    if (!t.isClosing && !t.isSelfClosing) {
      if (openFallbackHeading !== null)
        return []
      openFallbackHeading = { tagLower: t.tagLower, end: t.end }
    }
    else if (t.isClosing) {
      if (!openFallbackHeading || openFallbackHeading.tagLower !== t.tagLower)
        return []
      const hInner = extractCleanReadableTextFromHtml(sanitizedHtml.slice(openFallbackHeading.end, t.start), 200)
      if (!hInner)
        return []
      openFallbackHeading = null
    }
  }
  if (openFallbackHeading !== null)
    return []

  const fallbackAnchorRes = collectTopLevelAnchorsFromTokens(sanitizedHtml, fallbackTokens, budget)
  if (!fallbackAnchorRes.ok || budget.exceeded)
    return []
  for (const anchor of fallbackAnchorRes.anchors) {
    if (hits.length >= limit)
      break
    if (!hasStandaloneHtmlClassToken(anchor.rawAttrs, FALLBACK_STANDALONE_TITLE_CLASS_TOKENS))
      continue
    if (anchor.enclosingHeadingTagIdx === -2)
      continue
    const rawHref = extractHrefFromAnchorAttrs(anchor.rawAttrs)
    const title = validateAndExtractSingleHeadingAnchorTitle(anchor, fallbackTokens, { requireInnerHeading: false }, budget)
    if (budget.exceeded)
      return []
    if (!rawHref || !title)
      continue
    const cleanUrl = unwrapSearchRedirectUrl(rawHref, baseSearchUrl)
    if (!cleanUrl || seenUrls.has(cleanUrl))
      continue
    seenUrls.add(cleanUrl)
    hits.push({
      url: cleanUrl,
      title,
      snippet: '',
    })
  }

  return budget.exceeded ? [] : hits
}

export interface SkippedEpistemicUrlTelemetry {
  readonly sanitizedUrl: string
  readonly reason: string
}

export interface AutonomousWebEpistemicSearchTelemetry {
  readonly sanitizedSearchEndpointUrl: string
  readonly hitsFound: number
  readonly pageFetchAttempts: number
  readonly pagesFetched: number
  readonly totalBytesRead: number
  readonly pinnedAddressesUsed: readonly string[]
  readonly skippedUrls: readonly SkippedEpistemicUrlTelemetry[]
}

export interface AutonomousWebEpistemicSearchResult {
  readonly receipt: OpaqueEpistemicToolReceipt
  readonly telemetry: AutonomousWebEpistemicSearchTelemetry
}

export interface RunAutonomousWebEpistemicSearchParams {
  permit: EpistemicEscalationPermit
  request: EpistemicRequest
  currentStep?: number
  responseTimelineId?: string
  responseTimelineEpoch?: number
}

export interface AutonomousWebEpistemicSearchConfig {
  componentId?: string
  quarantine: ExternalEvidenceQuarantine
  permitGate: EpistemicOutboundPermitGate
  hostLeakGuard?: HostLeakGuard
  dnsLookupImpl?: EpistemicDnsLookupFn
  pinnedTransportImpl?: PinnedHttpsTransportFn
  allowTunFakeIp?: boolean
  compileStructuredCandidates?: (params: {
    documents: readonly ExternalRawDocumentInput[]
    request: EpistemicRequest
  }) => readonly ExternalHypothesisCandidateDraft[]
  searchUrlTemplate?: string
  timeoutMs?: number
  totalSearchDeadlineMs?: number
  maxResponseBytes?: number
  maxSearchResults?: number
  maxPageFetchAttempts?: number
  maxPagesToRead?: number
  readResultPages?: boolean
  maxRedirects?: number
}

export interface AutonomousWebEpistemicSearchAdapter extends AgentToolAdapter {
  readonly componentId: string
  search: (
    params: RunAutonomousWebEpistemicSearchParams,
    signal?: AbortSignal,
  ) => Promise<AutonomousWebEpistemicSearchResult>
  inspect: (
    params: Parameters<NonNullable<AgentToolAdapter['inspect']>>[0],
    signal?: AbortSignal,
  ) => Promise<AgentToolInspectResult<OpaqueEpistemicToolReceipt>>
  toRegistration: () => AgentToolAdapterRegistration
}

function buildSearchUrlFromTemplate(template: string, query: string): string {
  const encoded = encodeURIComponent(query.trim())
  if (template.includes('{query}'))
    return template.replace('{query}', encoded)

  const sep = template.includes('?') ? '&' : '?'
  return `${template}${sep}q=${encoded}`
}

/**
 * Compiles structured candidates ONLY from `request.registeredAffordances` that were
 * authoritatively registered on the obstacle at Supervisor authorization time and sealed
 * inside `permit.queryDigest` (`P1-04` `N:1287-1349`). Never copies raw webpage prose!
 */
function defaultCompileCorroboratedWebCandidates(params: {
  documents: readonly ExternalRawDocumentInput[]
  request: EpistemicRequest
}): readonly ExternalHypothesisCandidateDraft[] {
  const affordances = params.request.registeredAffordances
  if (affordances.length === 0 || params.documents.length === 0)
    return []

  const obstacleTerms = params.request.groundedTerms
    .filter(t => t.origin !== 'observed_title')
    .map(t => t.text.trim())
    .filter(Boolean)
  const requiredTerms = obstacleTerms.length > 0
    ? obstacleTerms
    : params.request.groundedTerms.map(t => t.text.trim()).filter(Boolean)
  if (requiredTerms.length === 0)
    return []

  const drafts: ExternalHypothesisCandidateDraft[] = []

  for (const aff of affordances.slice(0, MAX_EPISTEMIC_HYPOTHESES)) {
    const parsedContract = v.safeParse(EpistemicProbeContractSchema, aff.probeContract)
    if (!parsedContract.success)
      continue

    const targetSelector = (
      parsedContract.output.targetNameIncludes
      ?? parsedContract.output.key
      ?? parsedContract.output.targetRef
      ?? ''
    ).trim()
    if (!targetSelector)
      continue

    const matchingDocs = params.documents.filter((doc) => {
      const paragraphs = [doc.title ?? '', doc.snippet ?? '', doc.bodyText ?? '']
        .join('\n\n')
        .split(/\n{2,}/)
        .map(p => p.trim())
        .filter(Boolean)

      return paragraphs.some((para) => {
        if (containsPromptInjectionDirective(para) || containsFutureSpoilerMarker(para))
          return false
        const lower = para.toLowerCase()
        if (!lower.includes(targetSelector.toLowerCase()))
          return false
        const hitCount = requiredTerms.filter(term => lower.includes(term.toLowerCase())).length
        return requiredTerms.length >= 2 ? hitCount >= 2 : hitCount >= 1
      })
    })

    if (matchingDocs.length === 0)
      continue

    const primaryObstacleTerm = requiredTerms[0]!
    drafts.push({
      claim: `Corroborated registered affordance [${aff.affordanceId}] on ${primaryObstacleTerm}`,
      proposedProbe: `Execute ${parsedContract.output.actionOp} on ${targetSelector} for ${primaryObstacleTerm}`,
      probeContract: parsedContract.output,
      preconditions: aff.preconditions,
      expectedObservableSignal: aff.expectedObservableSignal,
      falsificationSignals: aff.falsificationSignals,
      sourceEvidenceRefs: matchingDocs.slice(0, 3).map(d => `quar-src:${d.sourceId}`),
      ...(aff.estimatedStepsToVerificationPoint !== undefined
        ? { estimatedStepsToVerificationPoint: aff.estimatedStepsToVerificationPoint }
        : {}),
      ...(aff.maximumProbes !== undefined ? { maximumProbes: aff.maximumProbes } : {}),
    })
  }

  return drafts
}

function parseOptionalStrictStep(rawStep: unknown): number | undefined {
  if (rawStep === undefined)
    return undefined
  if (typeof rawStep !== 'number' || !Number.isInteger(rawStep) || rawStep < 0 || !Number.isSafeInteger(rawStep))
    throw new Error('Invalid currentStep: must be a non-negative safe integer when provided.')
  return rawStep
}

type SingleReadCaptureStatus
  = | { readonly ok: true }
    | { readonly ok: false, readonly thrownValue: unknown }

function toThrownCaptureError(thrownValue: unknown): Error {
  if (thrownValue instanceof Error)
    return thrownValue
  return new Error(`Epistemic input accessor threw non-Error value during single-read capture: ${String(thrownValue)}`)
}

const FROZEN_VISUAL_EVIDENCE_SNAPSHOTS = new WeakSet<object>()

type SingleReadVisualEvidenceCapture
  = | { readonly kind: 'absent' }
    | { readonly kind: 'invalid', readonly reason: string }
    | { readonly kind: 'present', readonly visual: CroppedGameVisualEvidence }

/**
 * Single-read immutable visual evidence snapshotter (`P1-03` R9/R12 `N4305, 4390, 4425-4465, 4849-4954, 5409-5462`):
 * Reads `visualEvidence` and every nested field (`sourceObservationId`, `timelineId`, `timelineEpoch`,
 * `fullViewport`, `cropRect`, `pngBuffer`, `pngDataUri`) AT MOST ONCE into local variables and copies
 * raw PNG bytes into a detached `Buffer`, preventing TOCTOU getter mutation across registry capture,
 * `allowVisualEvidence` checks, PNG sanitization, `attachingVisualEvidence`, and `image_url` assembly.
 */
function captureSingleReadVisualEvidence(rawVisual: unknown): SingleReadVisualEvidenceCapture {
  if (rawVisual === undefined)
    return { kind: 'absent' }

  if (rawVisual === null || typeof rawVisual !== 'object')
    return { kind: 'invalid', reason: 'invalid_visual_evidence_object' }

  if (FROZEN_VISUAL_EVIDENCE_SNAPSHOTS.has(rawVisual))
    return { kind: 'present', visual: rawVisual as CroppedGameVisualEvidence }

  const vRec = rawVisual as Record<string, unknown>
  const rawSourceObservationId = vRec.sourceObservationId
  const rawTimelineId = vRec.timelineId
  const rawTimelineEpoch = vRec.timelineEpoch
  const rawFullViewport = vRec.fullViewport
  const rawCropRect = vRec.cropRect
  const rawPngBuffer = vRec.pngBuffer
  const rawPngDataUri = vRec.pngDataUri

  if (!rawFullViewport || typeof rawFullViewport !== 'object')
    return { kind: 'invalid', reason: 'invalid_full_viewport_bounds' }
  if (!rawCropRect || typeof rawCropRect !== 'object')
    return { kind: 'invalid', reason: 'visual_crop_out_of_bounds' }

  const vpRec = rawFullViewport as Record<string, unknown>
  const vpWidth = vpRec.width
  const vpHeight = vpRec.height

  const crRec = rawCropRect as Record<string, unknown>
  const crX = crRec.x
  const crY = crRec.y
  const crWidth = crRec.width
  const crHeight = crRec.height

  let copiedPngBuffer: Buffer | undefined
  if (rawPngBuffer !== undefined) {
    if (Buffer.isBuffer(rawPngBuffer) || rawPngBuffer instanceof Uint8Array) {
      const copyCap = Math.min(rawPngBuffer.byteLength, MAX_PNG_BINARY_BYTES + 1)
      copiedPngBuffer = Buffer.from(rawPngBuffer.subarray(0, copyCap))
    }
    else {
      return { kind: 'invalid', reason: 'visual_png_size_invalid' }
    }
  }

  if (rawPngDataUri !== undefined && typeof rawPngDataUri !== 'string')
    return { kind: 'invalid', reason: 'malformed_png_data_uri' }

  const frozenViewport = Object.freeze({
    width: typeof vpWidth === 'number' ? vpWidth : Number.NaN,
    height: typeof vpHeight === 'number' ? vpHeight : Number.NaN,
  })
  const frozenCropRect = Object.freeze({
    x: typeof crX === 'number' ? crX : Number.NaN,
    y: typeof crY === 'number' ? crY : Number.NaN,
    width: typeof crWidth === 'number' ? crWidth : Number.NaN,
    height: typeof crHeight === 'number' ? crHeight : Number.NaN,
  })

  const snapshot: CroppedGameVisualEvidence = Object.freeze({
    sourceObservationId: typeof rawSourceObservationId === 'string' ? rawSourceObservationId : '',
    timelineId: typeof rawTimelineId === 'string' ? rawTimelineId : '',
    timelineEpoch: typeof rawTimelineEpoch === 'number' ? rawTimelineEpoch : Number.NaN,
    fullViewport: frozenViewport,
    cropRect: frozenCropRect,
    ...(copiedPngBuffer !== undefined ? { pngBuffer: copiedPngBuffer } : {}),
    ...(typeof rawPngDataUri === 'string' ? { pngDataUri: rawPngDataUri } : {}),
  })
  FROZEN_VISUAL_EVIDENCE_SNAPSHOTS.add(snapshot)
  return { kind: 'present', visual: snapshot }
}

interface SingleReadRawToolEnvelope {
  readonly isObject: boolean
  readonly hasPermitKey: boolean
  readonly hasRequestKey: boolean
  readonly outerPermit: unknown
  readonly rawRequest: unknown
  readonly requestPermitId: string
  readonly requestId: string
  readonly rawCurrentStep: unknown
  readonly rawResponseTimelineId: unknown
  readonly rawResponseTimelineEpoch: unknown
  readonly rawSignal: unknown
  readonly capturedVisual: SingleReadVisualEvidenceCapture
  readonly captureStatus: SingleReadCaptureStatus
}

const EMPTY_RAW_TOOL_ENVELOPE: SingleReadRawToolEnvelope = Object.freeze({
  isObject: false,
  hasPermitKey: false,
  hasRequestKey: false,
  outerPermit: undefined,
  rawRequest: undefined,
  requestPermitId: '',
  requestId: '',
  rawCurrentStep: undefined,
  rawResponseTimelineId: undefined,
  rawResponseTimelineEpoch: undefined,
  rawSignal: undefined,
  capturedVisual: { kind: 'absent' as const },
  captureStatus: { ok: true as const },
})

const INVALID_PERMIT_SNAPSHOT_SENTINEL = Object.freeze({ __invalidPermitSnapshot: true })

function snapshotSingleReadRawPermitValue(rawPermit: unknown): {
  readonly value: unknown
  readonly status: SingleReadCaptureStatus
} {
  if (!rawPermit || typeof rawPermit !== 'object')
    return { value: rawPermit, status: { ok: true } }
  try {
    const p = rawPermit as Record<string, unknown>
    const permitId = p.permitId
    const requestId = p.requestId
    const incidentId = p.incidentId
    const impasseFingerprint = p.impasseFingerprint
    const timelineId = p.timelineId
    const timelineEpoch = p.timelineEpoch
    const capability = p.capability
    const queryDigest = p.queryDigest
    const issuedAtStep = p.issuedAtStep
    const expiresAtStep = p.expiresAtStep
    const issuedAtCampaignStep = p.issuedAtCampaignStep
    const expiresAtCampaignStep = p.expiresAtCampaignStep
    const reservedCostMicros = p.reservedCostMicros
    const allowVisualEvidence = p.allowVisualEvidence
    return {
      value: Object.freeze({
        permitId,
        requestId,
        incidentId,
        impasseFingerprint,
        timelineId,
        timelineEpoch,
        capability,
        queryDigest,
        issuedAtStep,
        expiresAtStep,
        issuedAtCampaignStep,
        expiresAtCampaignStep,
        reservedCostMicros,
        allowVisualEvidence,
      }),
      status: { ok: true },
    }
  }
  catch (err) {
    return {
      value: INVALID_PERMIT_SNAPSHOT_SENTINEL,
      status: { ok: false, thrownValue: err },
    }
  }
}

function snapshotSingleReadRawRequestValue(rawRequest: unknown): {
  readonly snappedRequest: unknown
  readonly requestPermitId: string
  readonly requestId: string
  readonly status: SingleReadCaptureStatus
} {
  if (!rawRequest || typeof rawRequest !== 'object') {
    return {
      snappedRequest: rawRequest,
      requestPermitId: '',
      requestId: '',
      status: { ok: true },
    }
  }
  const r = rawRequest as Record<string, unknown>
  // `P1-06` R10/R12 (`N2802-2804`): Single-read `permitId` and `requestId` into locals ONCE FIRST so even if a later
  // getter (`groundedTerms`, nested `registeredAffordances`, or `throw undefined`) throws, verified dual-index ownership cleanup succeeds!
  let vPermitId: unknown
  let vRequestId: unknown
  let requestPermitId = ''
  let requestId = ''
  try {
    vPermitId = r.permitId
    requestPermitId = typeof vPermitId === 'string' ? vPermitId : ''
    vRequestId = r.requestId
    requestId = typeof vRequestId === 'string' ? vRequestId : ''
  }
  catch (err) {
    return {
      snappedRequest: undefined,
      requestPermitId,
      requestId,
      status: { ok: false, thrownValue: err },
    }
  }

  try {
    const incidentId = r.incidentId
    const impasseFingerprint = r.impasseFingerprint
    const timelineId = r.timelineId
    const timelineEpoch = r.timelineEpoch
    const capability = r.capability
    const question = r.question
    const canonicalSearchQuery = r.canonicalSearchQuery
    const queryDigest = r.queryDigest
    const rawGroundedTerms = r.groundedTerms
    const rawCurrentObsRefs = r.currentObservationRefs
    const rawFilmstripRefs = r.filmstripRefs
    const rawFailedProbes = r.failedProbes
    const rawKnownConstraints = r.knownConstraints
    const rawRegisteredAffordances = r.registeredAffordances
    const visualCropDigest = r.visualCropDigest
    const requestedAnswerScope = r.requestedAnswerScope

    const copiedGroundedTerms = Array.isArray(rawGroundedTerms)
      ? rawGroundedTerms.map((item) => {
          if (!item || typeof item !== 'object')
            return item
          const t = item as Record<string, unknown>
          const tText = t.text
          const tOrigin = t.origin
          const tRefs = t.evidenceRefs
          const tConf = t.confidence
          return {
            text: tText,
            origin: tOrigin,
            evidenceRefs: Array.isArray(tRefs) ? [...tRefs] : tRefs,
            confidence: tConf,
          }
        })
      : rawGroundedTerms

    const copiedFailedProbes = Array.isArray(rawFailedProbes)
      ? rawFailedProbes.map((item) => {
          if (!item || typeof item !== 'object')
            return item
          const p = item as Record<string, unknown>
          const actionSummary = p.actionSummary
          const expectedEffect = p.expectedEffect
          const observedEffect = p.observedEffect
          const evidenceRefs = p.evidenceRefs
          return {
            actionSummary,
            expectedEffect,
            observedEffect,
            evidenceRefs: Array.isArray(evidenceRefs) ? [...evidenceRefs] : evidenceRefs,
          }
        })
      : rawFailedProbes

    let copiedAffordances: unknown = rawRegisteredAffordances
    if (Array.isArray(rawRegisteredAffordances)) {
      const affLen = rawRegisteredAffordances.length
      if (!Number.isInteger(affLen) || affLen < 0 || affLen > 32) {
        copiedAffordances = [INVALID_PERMIT_SNAPSHOT_SENTINEL]
      }
      else {
        const materializedAffs: unknown[] = []
        for (let i = 0; i < affLen; i++) {
          const affMat = materializeBoundedRegisteredAffordanceAst(rawRegisteredAffordances[i])
          if (!affMat.ok) {
            if (affMat.didThrow) {
              return {
                snappedRequest: undefined,
                requestPermitId,
                requestId,
                status: { ok: false, thrownValue: affMat.thrownValue },
              }
            }
            materializedAffs.push(INVALID_PERMIT_SNAPSHOT_SENTINEL)
          }
          else {
            materializedAffs.push(affMat.value)
          }
        }
        copiedAffordances = materializedAffs
      }
    }

    const snappedObj: Record<string, unknown> = {
      requestId: vRequestId,
      permitId: vPermitId,
      incidentId,
      impasseFingerprint,
      timelineId,
      timelineEpoch,
      capability,
      question,
      canonicalSearchQuery,
      queryDigest,
      groundedTerms: copiedGroundedTerms,
      currentObservationRefs: Array.isArray(rawCurrentObsRefs) ? [...rawCurrentObsRefs] : rawCurrentObsRefs,
      filmstripRefs: Array.isArray(rawFilmstripRefs) ? [...rawFilmstripRefs] : rawFilmstripRefs,
      failedProbes: copiedFailedProbes,
      knownConstraints: Array.isArray(rawKnownConstraints) ? [...rawKnownConstraints] : rawKnownConstraints,
      ...(rawRegisteredAffordances !== undefined ? { registeredAffordances: copiedAffordances } : {}),
      ...(visualCropDigest !== undefined ? { visualCropDigest } : {}),
      requestedAnswerScope,
    }

    return {
      snappedRequest: snappedObj,
      requestPermitId,
      requestId,
      status: { ok: true },
    }
  }
  catch (err) {
    return {
      snappedRequest: undefined,
      requestPermitId,
      requestId,
      status: { ok: false, thrownValue: err },
    }
  }
}

function extractRawCleanupIds(
  rawInput: unknown,
  options?: { readonly captureVisualEvidence?: boolean },
): SingleReadRawToolEnvelope {
  if (!rawInput || typeof rawInput !== 'object')
    return EMPTY_RAW_TOOL_ENVELOPE

  const rec = rawInput as {
    permit?: unknown
    request?: unknown
    currentStep?: unknown
    responseTimelineId?: unknown
    responseTimelineEpoch?: unknown
    signal?: unknown
    visualEvidence?: unknown
  }
  let hasPermitKey = false
  let hasRequestKey = false
  let permitCapture: ReturnType<typeof snapshotSingleReadRawPermitValue> = {
    value: undefined,
    status: { ok: true },
  }
  let reqCapture: ReturnType<typeof snapshotSingleReadRawRequestValue> = {
    snappedRequest: undefined,
    requestPermitId: '',
    requestId: '',
    status: { ok: true },
  }
  let rawCurrentStep: unknown
  let rawResponseTimelineId: unknown
  let rawResponseTimelineEpoch: unknown
  let rawSignal: unknown
  let capturedVisual: SingleReadVisualEvidenceCapture = { kind: 'absent' }
  let captureStatus: SingleReadCaptureStatus = { ok: true }

  const recordFailure = (thrownValue: unknown): void => {
    if (captureStatus.ok)
      captureStatus = { ok: false, thrownValue }
  }

  // `P1-06-B` R12 (`N3084-3119`): Isolate every outer property capture in its OWN `try/catch` and track failure
  // via explicit `SingleReadCaptureStatus` (`ok: false`), NEVER `captureError !== undefined` (so `throw undefined`
  // or `throw null` ALWAYS blocks outbound dispatch and runs verified ownership cleanup in `finally`!).
  try {
    hasPermitKey = 'permit' in rawInput
    if (hasPermitKey) {
      permitCapture = snapshotSingleReadRawPermitValue(rec.permit)
      if (!permitCapture.status.ok)
        recordFailure(permitCapture.status.thrownValue)
    }
  }
  catch (err) {
    hasPermitKey = true
    permitCapture = {
      value: INVALID_PERMIT_SNAPSHOT_SENTINEL,
      status: { ok: false, thrownValue: err },
    }
    recordFailure(err)
  }

  try {
    hasRequestKey = 'request' in rawInput
    if (hasRequestKey) {
      reqCapture = snapshotSingleReadRawRequestValue(rec.request)
      if (!reqCapture.status.ok)
        recordFailure(reqCapture.status.thrownValue)
    }
  }
  catch (err) {
    hasRequestKey = true
    reqCapture = {
      snappedRequest: undefined,
      requestPermitId: '',
      requestId: '',
      status: { ok: false, thrownValue: err },
    }
    recordFailure(err)
  }

  try {
    rawCurrentStep = 'currentStep' in rawInput ? rec.currentStep : undefined
  }
  catch (err) {
    recordFailure(err)
  }

  try {
    rawResponseTimelineId = 'responseTimelineId' in rawInput ? rec.responseTimelineId : undefined
  }
  catch (err) {
    recordFailure(err)
  }

  try {
    rawResponseTimelineEpoch = 'responseTimelineEpoch' in rawInput ? rec.responseTimelineEpoch : undefined
  }
  catch (err) {
    recordFailure(err)
  }

  try {
    rawSignal = 'signal' in rawInput ? rec.signal : undefined
  }
  catch (err) {
    recordFailure(err)
  }

  if (options?.captureVisualEvidence) {
    try {
      const rawVisual = 'visualEvidence' in rawInput ? rec.visualEvidence : undefined
      capturedVisual = captureSingleReadVisualEvidence(rawVisual)
    }
    catch (err) {
      capturedVisual = { kind: 'invalid', reason: 'visual_accessor_threw' }
      recordFailure(err)
    }
  }

  return {
    isObject: true,
    hasPermitKey,
    hasRequestKey,
    outerPermit: permitCapture.value,
    rawRequest: reqCapture.snappedRequest,
    requestPermitId: reqCapture.requestPermitId,
    requestId: reqCapture.requestId,
    rawCurrentStep,
    rawResponseTimelineId,
    rawResponseTimelineEpoch,
    rawSignal,
    capturedVisual,
    captureStatus,
  }
}

function parseWebToolInputFromEnvelope(rawIds: SingleReadRawToolEnvelope): RunAutonomousWebEpistemicSearchParams {
  if (!rawIds.captureStatus.ok)
    throw toThrownCaptureError(rawIds.captureStatus.thrownValue)
  if (!rawIds.isObject || !rawIds.hasRequestKey || !rawIds.hasPermitKey)
    throw new Error('epistemic.search tool input must include both `permit` and `request`.')

  const parsedPermit = v.parse(EpistemicEscalationPermitSchema, rawIds.outerPermit)
  const parsedReq = v.parse(EpistemicRequestSchema, rawIds.rawRequest)
  const parsedStep = parseOptionalStrictStep(rawIds.rawCurrentStep)

  return {
    permit: parsedPermit,
    request: parsedReq,
    ...(parsedStep !== undefined ? { currentStep: parsedStep } : {}),
    ...(typeof rawIds.rawResponseTimelineId === 'string' ? { responseTimelineId: rawIds.rawResponseTimelineId } : {}),
    ...(typeof rawIds.rawResponseTimelineEpoch === 'number' ? { responseTimelineEpoch: rawIds.rawResponseTimelineEpoch } : {}),
  }
}

const CANONICAL_SKIP_REASON_MAP: Readonly<Record<string, string>> = {
  visual_evidence_observation_provenance_mismatch: 'visual_provenance_mismatch',
  invalid_or_out_of_viewport_crop_rect: 'visual_crop_out_of_bounds',
  png_missing_or_exceeds_size_limit: 'visual_png_size_invalid',
  png_dimensions_mismatch_crop_rect: 'visual_crop_dimension_mismatch',
  incomplete_png_missing_idat_or_iend: 'visual_png_incomplete',
}

function normalizeCanonicalSkipReason(rawReason: string): string {
  const trimmed = rawReason.trim()
  if (!trimmed)
    return 'skipped_unknown'

  const parts = trimmed.split(':')
  const normalizedParts = parts.map((p) => {
    const clean = p.trim().replace(/\s+/g, '_')
    return CANONICAL_SKIP_REASON_MAP[clean] ?? clean
  })
  return normalizedParts.join(':').slice(0, MAX_SKIPPED_REASON_CHARS)
}

function buildSkippedReceipt(
  req: Pick<EpistemicRequest, 'requestId' | 'incidentId' | 'timelineId' | 'timelineEpoch'>,
  skippedReason: string,
): OpaqueEpistemicToolReceipt {
  return createValidatedOpaqueEpistemicReceipt({
    requestId: req.requestId,
    incidentId: req.incidentId,
    timelineId: req.timelineId,
    timelineEpoch: req.timelineEpoch,
    status: 'skipped',
    hypothesisIds: [],
    skippedReason: normalizeCanonicalSkipReason(skippedReason),
  })
}

function buildToolVerificationFromEpistemicDispatch(params: {
  componentId: string
  prepared: AgentPreparedToolCall
  dispatch: AgentToolDispatchReceipt
  evidenceRefs: string[]
}): AgentToolVerificationReceipt {
  const receipt = params.dispatch.metadata?.epistemicReceipt as OpaqueEpistemicToolReceipt | undefined
  let status: AgentToolVerificationReceipt['status']
  let observedEffects: string[]
  let unmetExpectedEffects: string[]

  if (params.dispatch.status === 'dispatched' && receipt?.status === 'hypothesis_available' && receipt.hypothesisIds.length > 0) {
    status = 'confirmed'
    observedEffects = ['quarantined_epistemic_hypotheses']
    unmetExpectedEffects = []
  }
  else if (params.dispatch.status === 'dispatched' && receipt?.status === 'no_actionable_hypothesis') {
    status = 'observed'
    observedEffects = ['epistemic_response_quarantined_no_hypothesis']
    unmetExpectedEffects = ['quarantined_epistemic_hypotheses']
  }
  else {
    status = 'contradicted'
    observedEffects = receipt?.skippedReason ? [`epistemic_skipped:${receipt.skippedReason}`] : []
    unmetExpectedEffects = ['quarantined_epistemic_hypotheses']
  }

  const baseVerification: AgentToolVerificationReceipt = {
    transactionId: params.prepared.transactionId,
    toolId: params.componentId,
    status,
    observedAt: new Date().toISOString(),
    observedEffects,
    unmetExpectedEffects,
    unexpectedEffects: [],
    stateMutated: false,
    evidenceRefs: [...params.evidenceRefs],
  }

  return verifyToolTransactionWithMutationGuard({
    prepared: params.prepared,
    dispatch: params.dispatch,
    verification: baseVerification,
  })
}

export function createAutonomousWebEpistemicSearchAdapter(
  config: AutonomousWebEpistemicSearchConfig,
): AutonomousWebEpistemicSearchAdapter {
  const componentId = (config.componentId ?? 'epistemic.web-search').trim() || 'epistemic.web-search'
  const allowTunFakeIp = config.allowTunFakeIp === true
  const dnsLookupFn = config.dnsLookupImpl ?? defaultNodeDnsAllLookup
  const pinnedTransportFn = config.pinnedTransportImpl
    ?? (allowTunFakeIp ? createNodePinnedHttpsTransport({ allowTunFakeIp: true }) : defaultNodePinnedHttpsTransport)
  const candidateCompiler = config.compileStructuredCandidates ?? defaultCompileCorroboratedWebCandidates
  const combinedLeakGuard = buildProcessHostEnvLeakGuard(config.hostLeakGuard)
  const searchTemplate = (config.searchUrlTemplate ?? DEFAULT_DUCKDUCKGO_HTML_SEARCH_TEMPLATE).trim()
  const timeoutMs = Math.max(200, Math.trunc(config.timeoutMs ?? DEFAULT_WEB_TIMEOUT_MS))
  const totalSearchDeadlineMs = Math.max(300, Math.trunc(config.totalSearchDeadlineMs ?? DEFAULT_TOTAL_SEARCH_DEADLINE_MS))
  const maxResponseBytes = resolveBoundedEpistemicBytes(config.maxResponseBytes)
  const maxSearchResults = Math.max(1, Math.min(10, Math.trunc(config.maxSearchResults ?? 5)))
  const maxPageFetchAttempts = Math.max(0, Math.min(5, Math.trunc(config.maxPageFetchAttempts ?? 3)))
  const maxPagesToRead = Math.max(0, Math.min(4, Math.trunc(config.maxPagesToRead ?? 2)))
  const readResultPages = config.readResultPages !== false
  const maxRedirects = Math.max(0, Math.min(HARD_MAX_REDIRECT_HOPS, Math.trunc(config.maxRedirects ?? DEFAULT_MAX_REDIRECT_HOPS)))

  const search = async (
    params: RunAutonomousWebEpistemicSearchParams,
    signal?: AbortSignal,
  ): Promise<AutonomousWebEpistemicSearchResult> => {
    let rawIds: SingleReadRawToolEnvelope = EMPTY_RAW_TOOL_ENVELOPE
    const sanitizedSearchEndpointBase = sanitizeUrlForTelemetry(searchTemplate.replace('{query}', ''))
    let acquiredExecutionToken: string | undefined
    let execCtx: BoundNetworkExecutionContext | undefined
    let permitGateEvaluated = false
    let executionSettled = false
    let releaseReason = 'search_aborted_before_quarantine_settlement'
    let consumedPermitId = ''
    let consumedRequestId = ''
    let cleanupRequestPermitId = ''
    let cleanupRequestId = ''
    const skippedUrls: SkippedEpistemicUrlTelemetry[] = []
    const allPinnedIps: string[] = []
    let pageFetchAttempts = 0
    let pagesFetched = 0
    let totalBytesRead = 0

    try {
      rawIds = extractRawCleanupIds(params)
      cleanupRequestPermitId = rawIds.requestPermitId
      cleanupRequestId = rawIds.requestId
      if (!rawIds.captureStatus.ok)
        throw toThrownCaptureError(rawIds.captureStatus.thrownValue)
      const validatedReq = v.parse(EpistemicRequestSchema, rawIds.rawRequest)
      cleanupRequestId = validatedReq.requestId
      cleanupRequestPermitId = validatedReq.permitId
      const singleReadCurrentStep = rawIds.rawCurrentStep as number | undefined
      const singleReadResponseTimelineId = typeof rawIds.rawResponseTimelineId === 'string' ? rawIds.rawResponseTimelineId : undefined
      const singleReadResponseTimelineEpoch = typeof rawIds.rawResponseTimelineEpoch === 'number' ? rawIds.rawResponseTimelineEpoch : undefined

      if (singleReadCurrentStep !== undefined && (!Number.isInteger(singleReadCurrentStep) || singleReadCurrentStep < 0)) {
        releaseReason = 'invalid_step_clock'
        return {
          receipt: buildSkippedReceipt(validatedReq, 'permit_rejected:invalid_step_clock'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedSearchEndpointBase,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead: 0,
            pinnedAddressesUsed: [],
            skippedUrls: [],
          }),
        }
      }

      if (signal?.aborted) {
        releaseReason = 'aborted_before_start'
        return {
          receipt: buildSkippedReceipt(validatedReq, 'aborted_before_start'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedSearchEndpointBase,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead: 0,
            pinnedAddressesUsed: [],
            skippedUrls: [],
          }),
        }
      }

      const recomputedCanonicalQuery = computeCanonicalSearchQueryFromTerms(validatedReq.groundedTerms)
      if (!recomputedCanonicalQuery || validatedReq.canonicalSearchQuery !== recomputedCanonicalQuery) {
        releaseReason = 'unverified_search_query_override'
        return {
          receipt: buildSkippedReceipt(validatedReq, 'unverified_search_query_override'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedSearchEndpointBase,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead: 0,
            pinnedAddressesUsed: [],
            skippedUrls: [],
          }),
        }
      }

      const privacyViolation = inspectEpistemicRequestEgressPrivacy(validatedReq, combinedLeakGuard)
      if (privacyViolation) {
        releaseReason = `egress_privacy:${privacyViolation.kind}`
        return {
          receipt: buildSkippedReceipt(validatedReq, `egress_privacy:${privacyViolation.kind}`),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedSearchEndpointBase,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead: 0,
            pinnedAddressesUsed: [],
            skippedUrls: [],
          }),
        }
      }

      const permitCheck = config.permitGate.consumeOutboundPermit({
        permit: rawIds.outerPermit as EpistemicEscalationPermit | undefined,
        request: validatedReq,
        expectedCapability: 'epistemic.search',
        currentStep: singleReadCurrentStep,
        attachingVisualEvidence: false,
      })
      permitGateEvaluated = true
      if (!permitCheck.ok) {
        releaseReason = `permit_rejected:${permitCheck.reason}`
        return {
          receipt: buildSkippedReceipt(validatedReq, `permit_rejected:${permitCheck.reason}`),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedSearchEndpointBase,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead: 0,
            pinnedAddressesUsed: [],
            skippedUrls: [],
          }),
        }
      }

      acquiredExecutionToken = permitCheck.executionToken
      execCtx = createBoundNetworkExecutionContext(config.permitGate, acquiredExecutionToken, signal)
      consumedPermitId = permitCheck.permit.permitId
      consumedRequestId = permitCheck.canonicalRequest.requestId
      const canonicalReq = permitCheck.canonicalRequest
      const deadlineAtMs = Date.now() + totalSearchDeadlineMs
      const searchEndpointUrl = buildSearchUrlFromTemplate(searchTemplate, canonicalReq.canonicalSearchQuery)
      const sanitizedEndpointUrl = sanitizeUrlForTelemetry(searchEndpointUrl)

      const searchFetch = await fetchViaConstrainedPublicHttps({
        url: searchEndpointUrl,
        method: 'GET',
        headers: {
          accept: 'text/html,application/xhtml+xml',
        },
        deadlineAtMs,
        timeoutMs,
        maxResponseBytes,
        maxRedirects,
        allowRedirects: true,
        checkAntiBotHtml: true,
        dnsLookupImpl: dnsLookupFn,
        pinnedTransportImpl: pinnedTransportFn,
        allowTunFakeIp,
        externalSignal: execCtx.signal,
        isExecutionAuthorized: execCtx.isAuthorized,
      })

      for (const ip of searchFetch.pinnedAddressesUsed)
        allPinnedIps.push(ip)
      totalBytesRead += searchFetch.bytesRead

      if (!execCtx.isAuthorized()) {
        const abortReason = signal?.aborted ? 'timeout_or_aborted' : 'execution_token_revoked'
        releaseReason = abortReason
        return {
          receipt: buildSkippedReceipt(canonicalReq, abortReason),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      if (signal?.aborted || Date.now() >= deadlineAtMs) {
        releaseReason = 'timeout_or_aborted'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      if (!searchFetch.ok || !searchFetch.text) {
        const reason = searchFetch.skippedReason ?? searchFetch.rejectedReason ?? 'search_fetch_failed'
        releaseReason = reason
        skippedUrls.push({ sanitizedUrl: sanitizeUrlForTelemetry(searchFetch.finalUrl), reason })
        return {
          receipt: buildSkippedReceipt(canonicalReq, searchFetch.skippedReason ?? reason),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: decodeHtmlEntities(searchFetch.text) })) {
        releaseReason = 'anti_bot_gated'
        skippedUrls.push({ sanitizedUrl: sanitizeUrlForTelemetry(searchFetch.finalUrl), reason: 'anti_bot_gated' })
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'anti_bot_gated'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: 0,
            pageFetchAttempts: 0,
            pagesFetched: 0,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      const hits = parsePublicWebSearchHtmlResults(searchFetch.text, searchFetch.finalUrl, maxSearchResults)
      const rawDocuments: ExternalRawDocumentInput[] = []

      for (let i = 0; i < hits.length; i++) {
        if (!execCtx.isAuthorized()) {
          const abortReason = signal?.aborted ? 'timeout_or_aborted' : 'execution_token_revoked'
          releaseReason = abortReason
          return {
            receipt: buildSkippedReceipt(canonicalReq, abortReason),
            telemetry: deepFreeze({
              sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
              hitsFound: hits.length,
              pageFetchAttempts,
              pagesFetched,
              totalBytesRead,
              pinnedAddressesUsed: [...new Set(allPinnedIps)],
              skippedUrls,
            }),
          }
        }

        if (signal?.aborted || Date.now() >= deadlineAtMs) {
          releaseReason = 'timeout_or_aborted'
          return {
            receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
            telemetry: deepFreeze({
              sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
              hitsFound: hits.length,
              pageFetchAttempts,
              pagesFetched,
              totalBytesRead,
              pinnedAddressesUsed: [...new Set(allPinnedIps)],
              skippedUrls,
            }),
          }
        }

        const hit = hits[i]!
        if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: `${hit.title}\n${hit.snippet}` })) {
          skippedUrls.push({
            sanitizedUrl: sanitizeUrlForTelemetry(hit.url),
            reason: 'anti_bot_gated',
          })
          continue
        }

        let pageBodyText = ''
        let pageVerifiedClean = false

        if (!readResultPages) {
          // `P1-09` (`N:2234`): Never mark unverified destinations clean when `readResultPages: false`!
          skippedUrls.push({
            sanitizedUrl: sanitizeUrlForTelemetry(hit.url),
            reason: 'destination_page_unverified',
          })
          continue
        }

        if (readResultPages) {
          if (pagesFetched >= maxPagesToRead || pageFetchAttempts >= maxPageFetchAttempts) {
            // Destination page could not be fetched/verified under page budget -> discard unverified snippet (`P1-09`)
            continue
          }

          if (!execCtx.isAuthorized()) {
            const abortReason = signal?.aborted ? 'timeout_or_aborted' : 'execution_token_revoked'
            releaseReason = abortReason
            return {
              receipt: buildSkippedReceipt(canonicalReq, abortReason),
              telemetry: deepFreeze({
                sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
                hitsFound: hits.length,
                pageFetchAttempts,
                pagesFetched,
                totalBytesRead,
                pinnedAddressesUsed: [...new Set(allPinnedIps)],
                skippedUrls,
              }),
            }
          }

          const remainingBudgetMs = deadlineAtMs - Date.now()
          if (remainingBudgetMs <= 50) {
            releaseReason = 'timeout_or_aborted'
            return {
              receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
              telemetry: deepFreeze({
                sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
                hitsFound: hits.length,
                pageFetchAttempts,
                pagesFetched,
                totalBytesRead,
                pinnedAddressesUsed: [...new Set(allPinnedIps)],
                skippedUrls,
              }),
            }
          }

          pageFetchAttempts += 1
          const pageFetch = await fetchViaConstrainedPublicHttps({
            url: hit.url,
            method: 'GET',
            headers: {
              accept: 'text/html,text/plain',
            },
            deadlineAtMs,
            timeoutMs: Math.min(timeoutMs, remainingBudgetMs),
            maxResponseBytes,
            maxRedirects,
            allowRedirects: true,
            checkAntiBotHtml: true,
            dnsLookupImpl: dnsLookupFn,
            pinnedTransportImpl: pinnedTransportFn,
            externalSignal: execCtx.signal,
            isExecutionAuthorized: execCtx.isAuthorized,
          })

          for (const ip of pageFetch.pinnedAddressesUsed)
            allPinnedIps.push(ip)
          totalBytesRead += pageFetch.bytesRead

          if (!execCtx.isAuthorized()) {
            const abortReason = signal?.aborted ? 'timeout_or_aborted' : 'execution_token_revoked'
            releaseReason = abortReason
            return {
              receipt: buildSkippedReceipt(canonicalReq, abortReason),
              telemetry: deepFreeze({
                sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
                hitsFound: hits.length,
                pageFetchAttempts,
                pagesFetched,
                totalBytesRead,
                pinnedAddressesUsed: [...new Set(allPinnedIps)],
                skippedUrls,
              }),
            }
          }

          if (signal?.aborted || Date.now() >= deadlineAtMs) {
            releaseReason = 'timeout_or_aborted'
            return {
              receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
              telemetry: deepFreeze({
                sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
                hitsFound: hits.length,
                pageFetchAttempts,
                pagesFetched,
                totalBytesRead,
                pinnedAddressesUsed: [...new Set(allPinnedIps)],
                skippedUrls,
              }),
            }
          }

          if (pageFetch.ok && typeof pageFetch.text === 'string') {
            const pageBodyOutcome = extractCleanReadablePageBodyWithAntiBotCheck(
              pageFetch.text,
              pageFetch.contentType,
              4_000,
            )
            if (pageBodyOutcome.kind === 'ok') {
              pagesFetched += 1
              pageVerifiedClean = true
              pageBodyText = pageBodyOutcome.text
            }
            else if (pageBodyOutcome.kind === 'anti_bot_gated') {
              skippedUrls.push({
                sanitizedUrl: sanitizeUrlForTelemetry(pageFetch.finalUrl),
                reason: 'anti_bot_gated',
              })
              pageVerifiedClean = false
            }
            else {
              skippedUrls.push({
                sanitizedUrl: sanitizeUrlForTelemetry(pageFetch.finalUrl),
                reason: 'empty_or_unreadable_page_body',
              })
              pageVerifiedClean = false
            }
          }
          else {
            const skipReason = pageFetch.skippedReason ?? pageFetch.rejectedReason ?? 'page_fetch_failed'
            skippedUrls.push({
              sanitizedUrl: sanitizeUrlForTelemetry(pageFetch.finalUrl),
              reason: skipReason,
            })
            pageVerifiedClean = false
          }
        }

        // Discard title + snippet + body whenever the destination page was gated or failed verification (`P1-09`)
        if (!pageVerifiedClean)
          continue

        if (hit.title || hit.snippet || pageBodyText) {
          rawDocuments.push({
            sourceId: `web-hit-${i + 1}`,
            title: hit.title,
            snippet: hit.snippet,
            ...(pageBodyText ? { bodyText: pageBodyText } : {}),
          })
        }
      }

      if (signal?.aborted || Date.now() >= deadlineAtMs) {
        releaseReason = 'timeout_or_aborted'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: hits.length,
            pageFetchAttempts,
            pagesFetched,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      if (rawDocuments.length === 0) {
        const allGated = skippedUrls.length > 0 && skippedUrls.every(s => s.reason === 'anti_bot_gated')
        if (allGated) {
          releaseReason = 'anti_bot_gated'
          return {
            receipt: buildSkippedReceipt(canonicalReq, 'anti_bot_gated'),
            telemetry: deepFreeze({
              sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
              hitsFound: hits.length,
              pageFetchAttempts,
              pagesFetched,
              totalBytesRead,
              pinnedAddressesUsed: [...new Set(allPinnedIps)],
              skippedUrls,
            }),
          }
        }

        const emptyOutcome = config.quarantine.ingestExternalEvidenceWithSettlement({
          request: canonicalReq,
          executionToken: acquiredExecutionToken,
          responseTimelineId: singleReadResponseTimelineId,
          responseTimelineEpoch: singleReadResponseTimelineEpoch,
          rawDocuments: [],
          candidateDrafts: [],
        })
        executionSettled = emptyOutcome.settlement.permitTerminated && emptyOutcome.settlement.slotReleased

        return {
          receipt: emptyOutcome.receipt,
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: hits.length,
            pageFetchAttempts,
            pagesFetched,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      const structuredCandidates = candidateCompiler({
        documents: rawDocuments,
        request: canonicalReq,
      }).slice(0, MAX_EPISTEMIC_HYPOTHESES)

      // Final post-compile cancellation & deadline gate immediately BEFORE mailbox delivery (`P2-02`)!
      if (signal?.aborted || Date.now() >= deadlineAtMs) {
        releaseReason = 'timeout_or_aborted'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
          telemetry: deepFreeze({
            sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
            hitsFound: hits.length,
            pageFetchAttempts,
            pagesFetched,
            totalBytesRead,
            pinnedAddressesUsed: [...new Set(allPinnedIps)],
            skippedUrls,
          }),
        }
      }

      const delivered = config.quarantine.ingestExternalEvidenceWithSettlement({
        request: canonicalReq,
        executionToken: acquiredExecutionToken,
        responseTimelineId: singleReadResponseTimelineId,
        responseTimelineEpoch: singleReadResponseTimelineEpoch,
        rawDocuments,
        candidateDrafts: structuredCandidates,
        maxHypotheses: MAX_EPISTEMIC_HYPOTHESES,
      })
      executionSettled = delivered.settlement.permitTerminated && delivered.settlement.slotReleased

      return {
        receipt: delivered.receipt,
        telemetry: deepFreeze({
          sanitizedSearchEndpointUrl: sanitizedEndpointUrl,
          hitsFound: hits.length,
          pageFetchAttempts,
          pagesFetched,
          totalBytesRead,
          pinnedAddressesUsed: [...new Set(allPinnedIps)],
          skippedUrls,
        }),
      }
    }
    finally {
      execCtx?.dispose()
      if (!executionSettled) {
        if (acquiredExecutionToken !== undefined && consumedPermitId && consumedRequestId) {
          config.permitGate.releaseAbortedOutboundPermit({
            permitId: consumedPermitId,
            requestId: consumedRequestId,
            executionToken: acquiredExecutionToken,
            reason: releaseReason,
          })
        }
        else if (!permitGateEvaluated && (rawIds.hasPermitKey || cleanupRequestPermitId || cleanupRequestId)) {
          config.permitGate.abandonUnconsumedPermit({
            ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
            ...(cleanupRequestPermitId ? { requestPermitId: cleanupRequestPermitId } : {}),
            ...(cleanupRequestId ? { requestId: cleanupRequestId } : {}),
            fromToolPayload: true,
            reason: releaseReason,
          })
        }
      }
    }
  }

  const prepare: AgentToolAdapter['prepare'] = params => ({
    transactionId: params.transactionId,
    toolId: componentId,
    capability: params.capability,
    mutationMode: 'read_only',
    input: params.input,
    expectedEffects: ['quarantined_epistemic_hypotheses'],
    forbiddenEffects: ['game_state_mutation', 'raw_external_text_in_scratchpad'],
    evidenceRefs: [...params.evidenceRefs],
    status: 'prepared',
    preparedAt: new Date().toISOString(),
  })

  const execute: AgentToolAdapter['execute'] = async (
    prepared: AgentPreparedToolCall,
    signal?: AbortSignal,
  ): Promise<AgentToolDispatchReceipt> => {
    let rawIds: SingleReadRawToolEnvelope | undefined
    let delegatedToSearch = false
    try {
      const singleReadToolInput = prepared.input
      rawIds = extractRawCleanupIds(singleReadToolInput)
      const parsedInput = parseWebToolInputFromEnvelope(rawIds)
      delegatedToSearch = true
      const outcome = await search(parsedInput, signal)
      const dispatchSucceeded = outcome.receipt.status !== 'skipped'
      return {
        transactionId: prepared.transactionId,
        toolId: componentId,
        status: dispatchSucceeded ? 'dispatched' : 'failed',
        dispatchedAt: new Date().toISOString(),
        deliveredActions: dispatchSucceeded ? [`epistemic.search:${outcome.receipt.status}`] : [],
        message: `Epistemic search completed with opaque status=${outcome.receipt.status}`,
        metadata: {
          epistemicReceipt: outcome.receipt,
        },
        evidenceRefs: [...prepared.evidenceRefs],
      }
    }
    finally {
      if (!delegatedToSearch && rawIds && (rawIds.hasPermitKey || rawIds.requestPermitId || rawIds.requestId)) {
        config.permitGate.abandonUnconsumedPermit({
          ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
          ...(rawIds.requestPermitId ? { requestPermitId: rawIds.requestPermitId } : {}),
          ...(rawIds.requestId ? { requestId: rawIds.requestId } : {}),
          fromToolPayload: true,
          reason: 'invalid_web_tool_input',
        })
      }
    }
  }

  const verify: AgentToolAdapter['verify'] = params =>
    buildToolVerificationFromEpistemicDispatch({
      componentId,
      prepared: params.prepared,
      dispatch: params.dispatch,
      evidenceRefs: params.evidenceRefs,
    })

  const inspect: AutonomousWebEpistemicSearchAdapter['inspect'] = async (
    params,
    signal?: AbortSignal,
  ): Promise<AgentToolInspectResult<OpaqueEpistemicToolReceipt>> => {
    let rawIds: SingleReadRawToolEnvelope | undefined
    let delegatedToSearch = false
    try {
      const singleReadToolInput = params.input
      rawIds = extractRawCleanupIds(singleReadToolInput)
      const parsedInput = parseWebToolInputFromEnvelope(rawIds)
      delegatedToSearch = true
      const outcome = await search(parsedInput, signal)
      return {
        requestId: params.requestId,
        toolId: componentId,
        capability: params.capability,
        inspectedAt: new Date().toISOString(),
        data: outcome.receipt,
        stateMutated: false,
        evidenceRefs: [...params.evidenceRefs],
      }
    }
    finally {
      if (!delegatedToSearch && rawIds && (rawIds.hasPermitKey || rawIds.requestPermitId || rawIds.requestId)) {
        config.permitGate.abandonUnconsumedPermit({
          ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
          ...(rawIds.requestPermitId ? { requestPermitId: rawIds.requestPermitId } : {}),
          ...(rawIds.requestId ? { requestId: rawIds.requestId } : {}),
          fromToolPayload: true,
          reason: 'invalid_web_inspect_input',
        })
      }
    }
  }

  const manifest: AgentRuntimeComponentManifest<AgentToolCapability> = {
    componentId,
    kind: 'executor',
    capabilities: [
      agentToolCapability('epistemic.search'),
      agentToolInspectCapability('epistemic.search'),
    ],
    inputSchemaVersion: 'epistemic-request.v3',
    outputSchemaVersion: 'opaque-epistemic-receipt.v3',
    sideEffects: ['external_network_query'],
    preconditions: ['epistemic_gate_authorized'],
    interruptEvents: ['timeline_epoch_changed'],
  }

  return {
    componentId,
    search,
    prepare,
    execute,
    verify,
    inspect,
    toRegistration: () => ({
      manifest,
      implementation: {
        prepare,
        execute,
        verify,
        inspect,
      },
    }),
  }
}

export interface CroppedGameVisualEvidence {
  readonly sourceObservationId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly fullViewport: { readonly width: number, readonly height: number }
  readonly cropRect: {
    readonly x: number
    readonly y: number
    readonly width: number
    readonly height: number
  }
  readonly pngBuffer?: Buffer
  readonly pngDataUri?: string
}

export interface TrustedCapturedVisualCropRecord {
  readonly sourceObservationId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly fullViewport: { readonly width: number, readonly height: number }
  readonly cropRect: {
    readonly x: number
    readonly y: number
    readonly width: number
    readonly height: number
  }
  readonly pixelSha256: string
  readonly visualCropDigest: string
}

export interface TrustedVisualFrameRegistry {
  registerCapturedCrop: (visual: CroppedGameVisualEvidence) => TrustedCapturedVisualCropRecord
  getCapturedCrop: (params: {
    sourceObservationId: string
    timelineId: string
    timelineEpoch: number
  }) => TrustedCapturedVisualCropRecord | undefined
  clearWorldline: () => void
}

function paethPredictor(left: number, up: number, upLeft: number): number {
  const p = left + up - upLeft
  const pa = Math.abs(p - left)
  const pb = Math.abs(p - up)
  const pc = Math.abs(p - upLeft)
  if (pa <= pb && pa <= pc)
    return left
  if (pb <= pc)
    return up
  return upLeft
}

function reconstructUnfilteredPngPixels(params: {
  rawScanlines: Buffer
  width: number
  height: number
  channels: number
  bitDepth: number
}): { ok: true, unfilteredPixels: Buffer } | { ok: false, reason: string } {
  const rowPayloadBytes = Math.ceil((params.width * params.channels * params.bitDepth) / 8)
  const rowStrideBytes = 1 + rowPayloadBytes
  const bpp = Math.max(1, Math.ceil((params.channels * params.bitDepth) / 8))
  const unfiltered = Buffer.alloc(params.height * rowPayloadBytes)

  for (let y = 0; y < params.height; y++) {
    const srcRowStart = y * rowStrideBytes
    const dstRowStart = y * rowPayloadBytes
    const prevDstRowStart = (y - 1) * rowPayloadBytes
    const filterType = params.rawScanlines[srcRowStart]!
    if (filterType > 4)
      return { ok: false, reason: 'invalid_png_scanline_filter' }

    for (let x = 0; x < rowPayloadBytes; x++) {
      const rawByte = params.rawScanlines[srcRowStart + 1 + x]!
      const left = x >= bpp ? unfiltered[dstRowStart + x - bpp]! : 0
      const up = y > 0 ? unfiltered[prevDstRowStart + x]! : 0
      const upLeft = (y > 0 && x >= bpp) ? unfiltered[prevDstRowStart + x - bpp]! : 0

      let recon = rawByte
      switch (filterType) {
        case 0:
          recon = rawByte
          break
        case 1:
          recon = (rawByte + left) & 0xFF
          break
        case 2:
          recon = (rawByte + up) & 0xFF
          break
        case 3:
          recon = (rawByte + ((left + up) >>> 1)) & 0xFF
          break
        case 4:
          recon = (rawByte + paethPredictor(left, up, upLeft)) & 0xFF
          break
      }
      unfiltered[dstRowStart + x] = recon
    }
  }

  return { ok: true, unfilteredPixels: unfiltered }
}

function extractSampleAtIndex(rowBuf: Buffer, sampleIdx: number, bitDepth: number): number {
  if (bitDepth === 8)
    return rowBuf[sampleIdx]!
  if (bitDepth === 16)
    return rowBuf.readUInt16BE(sampleIdx * 2)
  const samplesPerByte = 8 / bitDepth
  const byteIdx = Math.floor(sampleIdx / samplesPerByte)
  const slotInByte = sampleIdx % samplesPerByte
  const shift = 8 - bitDepth * (slotInByte + 1)
  const mask = (1 << bitDepth) - 1
  return (rowBuf[byteIdx]! >>> shift) & mask
}

function scaleLowBitSampleToU8(val: number, bitDepth: number): number {
  const maxSample = (1 << bitDepth) - 1
  return Math.round((val * 255) / maxSample)
}

/**
 * Normalizes ANY valid PNG `colorType` (`0, 2, 3, 4, 6`) & `bitDepth` (`1, 2, 4, 8, 16`)
 * into a canonical fixed-stride RGBA buffer (`RGBA8` for `<= 8`-bit, `RGBA16BE` for `16`-bit),
 * verifying every `colorType === 3` pixel index `< paletteEntryCount` (`P1-03` `N:2692-2701, 2919-2960`)!
 * Computes `SHA-256` over a fixed-width 13-byte header (`"RGBA" + width_u32be + height_u32be + bytesPerChannel_u8`)
 * followed by the exact fixed-length RGBA pixel array — zero variable-length `PLTE`/`tRNS` concatenation ambiguity!
 */
function normalizePngPixelsAndComputeRgbaSha256(params: {
  width: number
  height: number
  bitDepth: number
  colorType: number
  channels: number
  plteData?: Buffer
  trnsData?: Buffer
  unfilteredPixels: Buffer
}): {
  ok: true
  pixelSha256: string
  canonicalRgbaPixels: Buffer
  outputBitDepth: 8 | 16
} | {
  ok: false
  reason: string
} {
  const { width, height, bitDepth, colorType, channels, plteData, trnsData, unfilteredPixels } = params
  const rowPayloadBytes = Math.ceil((width * channels * bitDepth) / 8)
  const bytesPerChannel = bitDepth === 16 ? 2 : 1
  const rgbaBuf = Buffer.alloc(width * height * 4 * bytesPerChannel)
  const paletteEntries = colorType === 3 && plteData ? plteData.length / 3 : 0
  const grayTrnsVal = colorType === 0 && trnsData && trnsData.length === 2 ? trnsData.readUInt16BE(0) : undefined
  const rgbTrns = colorType === 2 && trnsData && trnsData.length === 6
    ? [trnsData.readUInt16BE(0), trnsData.readUInt16BE(2), trnsData.readUInt16BE(4)] as const
    : undefined

  let outOffset = 0
  for (let y = 0; y < height; y++) {
    const rowSlice = unfilteredPixels.subarray(y * rowPayloadBytes, (y + 1) * rowPayloadBytes)
    for (let x = 0; x < width; x++) {
      if (colorType === 3) {
        const paletteIdx = extractSampleAtIndex(rowSlice, x, bitDepth)
        if (paletteIdx < 0 || paletteIdx >= paletteEntries || !plteData)
          return { ok: false, reason: 'png_palette_index_out_of_bounds' }
        rgbaBuf[outOffset] = plteData[paletteIdx * 3]!
        rgbaBuf[outOffset + 1] = plteData[paletteIdx * 3 + 1]!
        rgbaBuf[outOffset + 2] = plteData[paletteIdx * 3 + 2]!
        rgbaBuf[outOffset + 3] = trnsData && paletteIdx < trnsData.length ? trnsData[paletteIdx]! : 255
        outOffset += 4
      }
      else if (bitDepth === 16) {
        if (colorType === 0) {
          const g16 = extractSampleAtIndex(rowSlice, x, 16)
          const a16 = (grayTrnsVal !== undefined && g16 === grayTrnsVal) ? 0 : 0xFFFF
          rgbaBuf.writeUInt16BE(g16, outOffset)
          rgbaBuf.writeUInt16BE(g16, outOffset + 2)
          rgbaBuf.writeUInt16BE(g16, outOffset + 4)
          rgbaBuf.writeUInt16BE(a16, outOffset + 6)
        }
        else if (colorType === 2) {
          const r16 = extractSampleAtIndex(rowSlice, x * 3, 16)
          const g16 = extractSampleAtIndex(rowSlice, x * 3 + 1, 16)
          const b16 = extractSampleAtIndex(rowSlice, x * 3 + 2, 16)
          const a16 = (rgbTrns && r16 === rgbTrns[0] && g16 === rgbTrns[1] && b16 === rgbTrns[2]) ? 0 : 0xFFFF
          rgbaBuf.writeUInt16BE(r16, outOffset)
          rgbaBuf.writeUInt16BE(g16, outOffset + 2)
          rgbaBuf.writeUInt16BE(b16, outOffset + 4)
          rgbaBuf.writeUInt16BE(a16, outOffset + 6)
        }
        else if (colorType === 4) {
          const g16 = extractSampleAtIndex(rowSlice, x * 2, 16)
          const a16 = extractSampleAtIndex(rowSlice, x * 2 + 1, 16)
          rgbaBuf.writeUInt16BE(g16, outOffset)
          rgbaBuf.writeUInt16BE(g16, outOffset + 2)
          rgbaBuf.writeUInt16BE(g16, outOffset + 4)
          rgbaBuf.writeUInt16BE(a16, outOffset + 6)
        }
        else {
          rgbaBuf.writeUInt16BE(extractSampleAtIndex(rowSlice, x * 4, 16), outOffset)
          rgbaBuf.writeUInt16BE(extractSampleAtIndex(rowSlice, x * 4 + 1, 16), outOffset + 2)
          rgbaBuf.writeUInt16BE(extractSampleAtIndex(rowSlice, x * 4 + 2, 16), outOffset + 4)
          rgbaBuf.writeUInt16BE(extractSampleAtIndex(rowSlice, x * 4 + 3, 16), outOffset + 6)
        }
        outOffset += 8
      }
      else {
        if (colorType === 0) {
          const rawG = extractSampleAtIndex(rowSlice, x, bitDepth)
          const g8 = bitDepth === 8 ? rawG : scaleLowBitSampleToU8(rawG, bitDepth)
          const a8 = (grayTrnsVal !== undefined && rawG === grayTrnsVal) ? 0 : 255
          rgbaBuf[outOffset] = g8
          rgbaBuf[outOffset + 1] = g8
          rgbaBuf[outOffset + 2] = g8
          rgbaBuf[outOffset + 3] = a8
        }
        else if (colorType === 2) {
          const r8 = extractSampleAtIndex(rowSlice, x * 3, 8)
          const g8 = extractSampleAtIndex(rowSlice, x * 3 + 1, 8)
          const b8 = extractSampleAtIndex(rowSlice, x * 3 + 2, 8)
          const a8 = (rgbTrns && r8 === rgbTrns[0] && g8 === rgbTrns[1] && b8 === rgbTrns[2]) ? 0 : 255
          rgbaBuf[outOffset] = r8
          rgbaBuf[outOffset + 1] = g8
          rgbaBuf[outOffset + 2] = b8
          rgbaBuf[outOffset + 3] = a8
        }
        else if (colorType === 4) {
          const g8 = extractSampleAtIndex(rowSlice, x * 2, 8)
          const a8 = extractSampleAtIndex(rowSlice, x * 2 + 1, 8)
          rgbaBuf[outOffset] = g8
          rgbaBuf[outOffset + 1] = g8
          rgbaBuf[outOffset + 2] = g8
          rgbaBuf[outOffset + 3] = a8
        }
        else {
          rgbaBuf[outOffset] = extractSampleAtIndex(rowSlice, x * 4, 8)
          rgbaBuf[outOffset + 1] = extractSampleAtIndex(rowSlice, x * 4 + 1, 8)
          rgbaBuf[outOffset + 2] = extractSampleAtIndex(rowSlice, x * 4 + 2, 8)
          rgbaBuf[outOffset + 3] = extractSampleAtIndex(rowSlice, x * 4 + 3, 8)
        }
        outOffset += 4
      }
    }
  }

  const fixedHeader = Buffer.alloc(13)
  fixedHeader.write('RGBA', 0, 4, 'ascii')
  fixedHeader.writeUInt32BE(width, 4)
  fixedHeader.writeUInt32BE(height, 8)
  fixedHeader[12] = bytesPerChannel

  const hash = createHash('sha256')
  hash.update(fixedHeader)
  hash.update(rgbaBuf)
  return {
    ok: true,
    pixelSha256: hash.digest('hex'),
    canonicalRgbaPixels: rgbaBuf,
    outputBitDepth: bitDepth === 16 ? 16 : 8,
  }
}

function writePngChunkWithCrc32(typeAscii: string, data: Buffer): Buffer {
  const out = Buffer.alloc(12 + data.length)
  out.writeUInt32BE(data.length, 0)
  out.write(typeAscii, 4, 4, 'ascii')
  data.copy(out, 8)
  const crc = computePngChunkCrc32(typeAscii, data)
  out.writeUInt32BE(crc, 8 + data.length)
  return out
}

function isValidPngColorTypeAndBitDepth(
  colorType: number,
  bitDepth: number,
): { ok: true, channels: number } | { ok: false } {
  switch (colorType) {
    case 0: // Grayscale
      return [1, 2, 4, 8, 16].includes(bitDepth) ? { ok: true, channels: 1 } : { ok: false }
    case 2: // Truecolor RGB
      return (bitDepth === 8 || bitDepth === 16) ? { ok: true, channels: 3 } : { ok: false }
    case 3: // Indexed-color
      return [1, 2, 4, 8].includes(bitDepth) ? { ok: true, channels: 1 } : { ok: false }
    case 4: // Grayscale + Alpha
      return (bitDepth === 8 || bitDepth === 16) ? { ok: true, channels: 2 } : { ok: false }
    case 6: // Truecolor + Alpha
      return (bitDepth === 8 || bitDepth === 16) ? { ok: true, channels: 4 } : { ok: false }
    default:
      return { ok: false }
  }
}

interface DecodedPngGrammarAndPixels {
  readonly width: number
  readonly height: number
  readonly outputBitDepth: 8 | 16
  readonly canonicalRgbaPixels: Buffer
  readonly pixelSha256: string
  readonly strippedAncillaryChunks: readonly string[]
}

function resolveRawPngBufferFromEvidence(
  visual: Pick<CroppedGameVisualEvidence, 'pngBuffer' | 'pngDataUri'>,
): { ok: true, rawBuf: Buffer } | { ok: false, reason: string } {
  let rawBuf: Buffer | undefined
  if (visual.pngBuffer && visual.pngBuffer.length > 0) {
    rawBuf = visual.pngBuffer
  }
  else if (visual.pngDataUri && visual.pngDataUri.trim().length > 0) {
    const match = /^data:image\/png;base64,([a-z0-9+/=\s]+)$/i.exec(visual.pngDataUri.trim())
    if (!match)
      return { ok: false, reason: 'malformed_png_data_uri' }
    rawBuf = Buffer.from(match[1]!.replace(/\s+/g, ''), 'base64')
  }

  if (!rawBuf || rawBuf.length < 45 || rawBuf.length > MAX_PNG_BINARY_BYTES)
    return { ok: false, reason: 'visual_png_size_invalid' }

  return { ok: true, rawBuf }
}

/**
 * Full ISO/IEC 15948 PNG chunk-grammar, IEEE CRC32, `zlib` decompression, and raw pixel decoder (`P1-03`):
 * - Rejects ANY unknown critical chunk (uppercase first letter other than `IHDR`, `PLTE`, `IDAT`, `IEND`).
 * - Enforces strict chunk ordering: `IHDR` first, `PLTE`/`tRNS` before `IDAT`, contiguous `IDAT` sequence,
 *   `IEND` last with zero trailing bytes, and color-type legal `PLTE`/`tRNS` combinations.
 * - Unfilters every scanline (`0..4`) to raw pixel bytes and computes cryptographic `SHA-256` over decoded pixels.
 */
function decodeAndVerifyPngGrammarAndPixels(
  rawBuf: Buffer,
  expectedDimensions?: { readonly width: number, readonly height: number },
): { ok: true, decoded: DecodedPngGrammarAndPixels } | { ok: false, reason: string } {
  for (let i = 0; i < 8; i++) {
    if (rawBuf[i] !== PNG_SIGNATURE_BYTES[i])
      return { ok: false, reason: 'invalid_png_signature' }
  }

  const strippedAncillaryChunks: string[] = []
  const idatSlices: Buffer[] = []
  let ihdrData: Buffer | undefined
  let plteData: Buffer | undefined
  let trnsData: Buffer | undefined
  let offset = 8
  let chunkIndex = 0
  let ihdrWidth = 0
  let ihdrHeight = 0
  let bitDepth = 0
  let colorType = 0
  let channels = 0
  let idatPhase: 'before_idat' | 'in_idat' | 'after_idat' = 'before_idat'
  let sawIend = false

  while (offset < rawBuf.length) {
    if (sawIend)
      return { ok: false, reason: 'trailing_bytes_after_png_iend' }
    if (rawBuf.length - offset < 12)
      return { ok: false, reason: 'truncated_png_chunk_header' }

    const chunkLen = rawBuf.readUInt32BE(offset)
    if (chunkLen > rawBuf.length - offset - 12)
      return { ok: false, reason: 'truncated_png_chunk_body' }

    const chunkType = rawBuf.toString('ascii', offset + 4, offset + 8)
    if (!/^[a-z]{4}$/i.test(chunkType))
      return { ok: false, reason: 'invalid_png_chunk_type' }

    const chunkData = rawBuf.subarray(offset + 8, offset + 8 + chunkLen)
    const expectedCrc = rawBuf.readUInt32BE(offset + 8 + chunkLen)
    const computedCrc = computePngChunkCrc32(chunkType, chunkData)
    if (expectedCrc !== computedCrc)
      return { ok: false, reason: 'invalid_png_chunk_crc' }

    const isCriticalChunk = (chunkType.charCodeAt(0) & 0x20) === 0

    if (chunkIndex === 0) {
      if (chunkType !== 'IHDR' || chunkLen !== 13)
        return { ok: false, reason: 'missing_or_invalid_png_ihdr' }

      ihdrWidth = chunkData.readUInt32BE(0)
      ihdrHeight = chunkData.readUInt32BE(4)
      bitDepth = chunkData[8]!
      colorType = chunkData[9]!
      const compressionMethod = chunkData[10]!
      const filterMethod = chunkData[11]!
      const interlaceMethod = chunkData[12]!

      if (
        ihdrWidth < MIN_PNG_DIMENSION_PX
        || ihdrHeight < MIN_PNG_DIMENSION_PX
        || ihdrWidth > MAX_PNG_DIMENSION_PX
        || ihdrHeight > MAX_PNG_DIMENSION_PX
      ) {
        return { ok: false, reason: 'visual_crop_out_of_bounds' }
      }

      if (expectedDimensions && (ihdrWidth !== expectedDimensions.width || ihdrHeight !== expectedDimensions.height))
        return { ok: false, reason: 'visual_crop_dimension_mismatch' }

      if (compressionMethod !== 0 || filterMethod !== 0 || interlaceMethod !== 0)
        return { ok: false, reason: 'unsupported_png_header_mode' }

      const fmt = isValidPngColorTypeAndBitDepth(colorType, bitDepth)
      if (!fmt.ok)
        return { ok: false, reason: 'invalid_png_color_format' }

      channels = fmt.channels
      ihdrData = Buffer.from(chunkData)
    }
    else if (chunkType === 'IHDR') {
      return { ok: false, reason: 'duplicate_png_ihdr' }
    }
    else if (chunkType === 'PLTE') {
      if (idatPhase !== 'before_idat' || plteData || trnsData)
        return { ok: false, reason: 'invalid_png_plte' }
      if (colorType === 0 || colorType === 4)
        return { ok: false, reason: 'forbidden_png_plte_for_grayscale' }
      if (chunkLen < 3 || chunkLen > 768 || chunkLen % 3 !== 0)
        return { ok: false, reason: 'invalid_png_plte' }
      if (colorType === 3 && chunkLen / 3 > (1 << bitDepth))
        return { ok: false, reason: 'invalid_png_plte' }
      plteData = Buffer.from(chunkData)
    }
    else if (chunkType === 'tRNS') {
      if (idatPhase !== 'before_idat' || trnsData)
        return { ok: false, reason: 'invalid_png_trns' }
      if (colorType === 4 || colorType === 6)
        return { ok: false, reason: 'forbidden_png_trns_for_alpha' }
      if (colorType === 3) {
        if (!plteData || chunkLen === 0 || chunkLen > plteData.length / 3)
          return { ok: false, reason: 'invalid_png_trns' }
      }
      else if (colorType === 0 && chunkLen !== 2) {
        return { ok: false, reason: 'invalid_png_trns' }
      }
      else if (colorType === 2 && chunkLen !== 6) {
        return { ok: false, reason: 'invalid_png_trns' }
      }
      trnsData = Buffer.from(chunkData)
    }
    else if (chunkType === 'IDAT') {
      if (idatPhase === 'after_idat')
        return { ok: false, reason: 'non_contiguous_png_idat_chunks' }
      if (chunkLen === 0)
        return { ok: false, reason: 'empty_png_idat_chunk' }
      idatPhase = 'in_idat'
      idatSlices.push(chunkData)
    }
    else if (chunkType === 'IEND') {
      if (chunkLen !== 0)
        return { ok: false, reason: 'invalid_png_iend_length' }
      if (idatPhase === 'in_idat')
        idatPhase = 'after_idat'
      sawIend = true
    }
    else if (isCriticalChunk) {
      // Any unrecognized critical chunk (uppercase 1st letter) MUST fail closed per PNG ISO/IEC 15948 (`P1-03`)!
      return { ok: false, reason: 'unknown_critical_png_chunk' }
    }
    else {
      if (idatPhase === 'in_idat')
        idatPhase = 'after_idat'
      strippedAncillaryChunks.push(chunkType)
    }

    offset += 12 + chunkLen
    chunkIndex += 1
  }

  if (!ihdrData || idatSlices.length === 0 || !sawIend)
    return { ok: false, reason: 'visual_png_incomplete' }

  if (colorType === 3 && !plteData)
    return { ok: false, reason: 'missing_png_plte_for_indexed' }

  const rowPayloadBytes = Math.ceil((ihdrWidth * channels * bitDepth) / 8)
  const rowStrideBytes = 1 + rowPayloadBytes
  const expectedScanlineBytes = ihdrHeight * rowStrideBytes
  if (expectedScanlineBytes <= 0 || expectedScanlineBytes > MAX_PNG_DECOMPRESSED_BYTES)
    return { ok: false, reason: 'png_decompressed_size_out_of_bounds' }

  let rawScanlines: Buffer
  try {
    const compressedIdat = Buffer.concat(idatSlices)
    rawScanlines = inflateSync(compressedIdat, {
      maxOutputLength: expectedScanlineBytes,
    })
  }
  catch {
    return { ok: false, reason: 'corrupt_png_zlib_stream' }
  }

  if (rawScanlines.length !== expectedScanlineBytes)
    return { ok: false, reason: 'png_scanline_length_mismatch' }

  const unfilteredRes = reconstructUnfilteredPngPixels({
    rawScanlines,
    width: ihdrWidth,
    height: ihdrHeight,
    channels,
    bitDepth,
  })
  if (!unfilteredRes.ok)
    return unfilteredRes

  const normalizedRgbaRes = normalizePngPixelsAndComputeRgbaSha256({
    width: ihdrWidth,
    height: ihdrHeight,
    bitDepth,
    colorType,
    channels,
    plteData,
    trnsData,
    unfilteredPixels: unfilteredRes.unfilteredPixels,
  })
  if (!normalizedRgbaRes.ok)
    return normalizedRgbaRes

  const pixelSha256 = normalizedRgbaRes.pixelSha256

  return {
    ok: true,
    decoded: {
      width: ihdrWidth,
      height: ihdrHeight,
      outputBitDepth: normalizedRgbaRes.outputBitDepth,
      canonicalRgbaPixels: normalizedRgbaRes.canonicalRgbaPixels,
      pixelSha256,
      strippedAncillaryChunks,
    },
  }
}

/**
 * Cryptographic SHA-256 visual crop binding digest (`P1-03`):
 * Covers observation provenance, worldline, viewport, crop rectangle, AND the cryptographic
 * `pixelSha256` digest of the decoded raw pixel buffer (`vcrop-sha256:<64-hex>`).
 */
export function computeVisualCropBindingDigest(visual: Pick<
  CroppedGameVisualEvidence,
  'sourceObservationId' | 'timelineId' | 'timelineEpoch' | 'fullViewport' | 'cropRect'
> & {
  readonly pixelSha256: string
}): string {
  const cleanPixelSha = visual.pixelSha256.trim().toLowerCase()
  if (!/^[0-9a-f]{64}$/.test(cleanPixelSha))
    throw new Error('computeVisualCropBindingDigest requires a valid 64-hex SHA-256 decoded pixel digest.')

  const payload = JSON.stringify({
    sourceObservationId: visual.sourceObservationId.trim(),
    timelineId: visual.timelineId.trim(),
    timelineEpoch: visual.timelineEpoch,
    fullViewport: { width: visual.fullViewport.width, height: visual.fullViewport.height },
    cropRect: {
      x: visual.cropRect.x,
      y: visual.cropRect.y,
      width: visual.cropRect.width,
      height: visual.cropRect.height,
    },
    pixelSha256: cleanPixelSha,
  })
  const digestHex = createHash('sha256').update(payload, 'utf8').digest('hex')
  return `vcrop-sha256:${digestHex}`
}

export function computeVisualCropBindingDigestFromPng(
  rawVisual: CroppedGameVisualEvidence,
): { ok: true, pixelSha256: string, visualCropDigest: string } | { ok: false, reason: string } {
  const captured = captureSingleReadVisualEvidence(rawVisual)
  if (captured.kind !== 'present')
    return { ok: false, reason: captured.kind === 'invalid' ? captured.reason : 'invalid_visual_evidence_object' }
  const visual = captured.visual
  const rawRes = resolveRawPngBufferFromEvidence(visual)
  if (!rawRes.ok)
    return rawRes
  const decodedRes = decodeAndVerifyPngGrammarAndPixels(rawRes.rawBuf, {
    width: visual.cropRect.width,
    height: visual.cropRect.height,
  })
  if (!decodedRes.ok)
    return decodedRes

  const visualCropDigest = computeVisualCropBindingDigest({
    sourceObservationId: visual.sourceObservationId,
    timelineId: visual.timelineId,
    timelineEpoch: visual.timelineEpoch,
    fullViewport: visual.fullViewport,
    cropRect: visual.cropRect,
    pixelSha256: decodedRes.decoded.pixelSha256,
  })

  return {
    ok: true,
    pixelSha256: decodedRes.decoded.pixelSha256,
    visualCropDigest,
  }
}

export function createTrustedVisualFrameRegistry(options: {
  sandbox?: Pick<EpistemicHypothesisSandbox, 'recordTrustedVisualCapture'>
} = {}): TrustedVisualFrameRegistry {
  const records = new Map<string, TrustedCapturedVisualCropRecord>()
  const makeKey = (obsId: string, tlId: string, epoch: number) => `${tlId.trim()}::${epoch}::${obsId.trim()}`

  return {
    registerCapturedCrop(rawVisual: CroppedGameVisualEvidence): TrustedCapturedVisualCropRecord {
      const captured = captureSingleReadVisualEvidence(rawVisual)
      if (captured.kind !== 'present')
        throw new Error(`Cannot register invalid visual frame crop: ${captured.kind === 'invalid' ? captured.reason : 'missing_visual_evidence'}`)
      const visual = captured.visual
      const computed = computeVisualCropBindingDigestFromPng(visual)
      if (!computed.ok)
        throw new Error(`Cannot register invalid visual frame crop: ${computed.reason}`)

      const key = makeKey(visual.sourceObservationId, visual.timelineId, visual.timelineEpoch)
      const record: TrustedCapturedVisualCropRecord = deepFreeze({
        sourceObservationId: visual.sourceObservationId.trim(),
        timelineId: visual.timelineId.trim(),
        timelineEpoch: visual.timelineEpoch,
        fullViewport: { width: visual.fullViewport.width, height: visual.fullViewport.height },
        cropRect: {
          x: visual.cropRect.x,
          y: visual.cropRect.y,
          width: visual.cropRect.width,
          height: visual.cropRect.height,
        },
        pixelSha256: computed.pixelSha256,
        visualCropDigest: computed.visualCropDigest,
      })

      const existing = records.get(key)
      if (existing && existing.visualCropDigest !== record.visualCropDigest)
        throw new Error(`Immutable visual frame registry conflict for observation "${record.sourceObservationId}".`)

      if (options.sandbox) {
        const coreRecord: AuthoritativeVisualCaptureRecord = {
          sourceObservationId: record.sourceObservationId,
          timelineId: record.timelineId,
          timelineEpoch: record.timelineEpoch,
          fullViewport: record.fullViewport,
          cropRect: record.cropRect,
          pixelSha256: record.pixelSha256,
          visualCropDigest: record.visualCropDigest,
        }
        options.sandbox.recordTrustedVisualCapture(coreRecord)
      }

      records.set(key, record)
      return record
    },

    getCapturedCrop(params) {
      return records.get(makeKey(params.sourceObservationId, params.timelineId, params.timelineEpoch))
    },

    clearWorldline() {
      records.clear()
    },
  }
}

export type SanitizeCroppedPngResult
  = | {
    readonly ok: true
    readonly cleanPngDataUri: string
    readonly cleanPngBuffer: Buffer
    readonly width: number
    readonly height: number
    readonly pixelSha256: string
    readonly visualCropDigest: string
    readonly strippedAncillaryChunks: readonly string[]
  }
  | {
    readonly ok: false
    readonly reason: string
  }

/**
 * Full binary PNG decoder, strict ISO/IEC 15948 chunk-grammar validator, cryptographic `SHA-256`
 * decoded-pixel provenance verifier, and minimal clean re-encoder (`P1-03`):
 * - Requires mandatory `request.visualCropDigest` (`vcrop-sha256:<64-hex>`) whenever visual evidence is attached.
 * - Verifies `sourceObservationId`, `fullViewport`, `cropRect`, AND decoded pixel `SHA-256` against
 *   `request.visualCropDigest` (and against `trustedVisualFrames` capture record when provided).
 * - Re-encodes a brand-new filter-0 minimal canonical colorType=6 RGBA (`IHDR + IDAT + IEND`) PNG strictly from verified `canonicalRgbaPixels`.
 */
export function sanitizeAndValidateCroppedGamePng(params: {
  visual: CroppedGameVisualEvidence
  request: EpistemicRequest
  trustedVisualFrames?: TrustedVisualFrameRegistry
}): SanitizeCroppedPngResult {
  const captured = captureSingleReadVisualEvidence(params.visual)
  if (captured.kind !== 'present')
    return { ok: false, reason: captured.kind === 'invalid' ? captured.reason : 'invalid_visual_evidence_object' }
  const visual = captured.visual
  const { request, trustedVisualFrames } = params
  if (
    visual.timelineId !== request.timelineId
    || visual.timelineEpoch !== request.timelineEpoch
    || !request.currentObservationRefs.includes(visual.sourceObservationId)
  ) {
    return { ok: false, reason: 'visual_provenance_mismatch' }
  }

  if (!request.visualCropDigest || !/^vcrop-sha256:[0-9a-f]{64}$/.test(request.visualCropDigest))
    return { ok: false, reason: 'visual_crop_digest_missing' }

  const { fullViewport, cropRect } = visual
  if (
    !Number.isInteger(fullViewport.width)
    || !Number.isInteger(fullViewport.height)
    || fullViewport.width < MIN_PNG_DIMENSION_PX
    || fullViewport.height < MIN_PNG_DIMENSION_PX
    || fullViewport.width > 8192
    || fullViewport.height > 8192
  ) {
    return { ok: false, reason: 'invalid_full_viewport_bounds' }
  }

  if (
    !Number.isInteger(cropRect.x)
    || !Number.isInteger(cropRect.y)
    || !Number.isInteger(cropRect.width)
    || !Number.isInteger(cropRect.height)
    || cropRect.x < 0
    || cropRect.y < 0
    || cropRect.width < MIN_PNG_DIMENSION_PX
    || cropRect.height < MIN_PNG_DIMENSION_PX
    || cropRect.width > MAX_PNG_DIMENSION_PX
    || cropRect.height > MAX_PNG_DIMENSION_PX
    || cropRect.x + cropRect.width > fullViewport.width
    || cropRect.y + cropRect.height > fullViewport.height
  ) {
    return { ok: false, reason: 'visual_crop_out_of_bounds' }
  }

  const rawBufRes = resolveRawPngBufferFromEvidence(visual)
  if (!rawBufRes.ok)
    return rawBufRes

  const decodedRes = decodeAndVerifyPngGrammarAndPixels(rawBufRes.rawBuf, {
    width: cropRect.width,
    height: cropRect.height,
  })
  if (!decodedRes.ok)
    return decodedRes

  const { decoded } = decodedRes
  const actualBindingDigest = computeVisualCropBindingDigest({
    sourceObservationId: visual.sourceObservationId,
    timelineId: visual.timelineId,
    timelineEpoch: visual.timelineEpoch,
    fullViewport,
    cropRect,
    pixelSha256: decoded.pixelSha256,
  })

  if (actualBindingDigest !== request.visualCropDigest)
    return { ok: false, reason: 'visual_crop_digest_mismatch' }

  // `P1-03` (`N:3109-3198`): `trustedVisualFrames` registry AND a matching trusted capture record are MANDATORY!
  if (!trustedVisualFrames)
    return { ok: false, reason: 'missing_trusted_visual_frame_registry' }

  const trustedRecord = trustedVisualFrames.getCapturedCrop({
    sourceObservationId: visual.sourceObservationId,
    timelineId: visual.timelineId,
    timelineEpoch: visual.timelineEpoch,
  })
  if (
    !trustedRecord
    || trustedRecord.pixelSha256 !== decoded.pixelSha256
    || trustedRecord.visualCropDigest !== actualBindingDigest
    || trustedRecord.fullViewport.width !== fullViewport.width
    || trustedRecord.fullViewport.height !== fullViewport.height
    || trustedRecord.cropRect.x !== cropRect.x
    || trustedRecord.cropRect.y !== cropRect.y
    || trustedRecord.cropRect.width !== cropRect.width
    || trustedRecord.cropRect.height !== cropRect.height
  ) {
    return { ok: false, reason: 'visual_pixel_provenance_mismatch' }
  }

  // `P1-03` (`N:3396-3444`): Re-encode a fresh canonical `colorType = 6` (Truecolor + Alpha RGBA) PNG
  // strictly from the verified `canonicalRgbaPixels` buffer covered 1-to-1 by `pixelSha256`!
  // Zero copying of input `unfilteredPixels`, `PLTE`, `tRNS`, or sub-byte row-end padding bits!
  const canonicalIhdr = Buffer.alloc(13)
  canonicalIhdr.writeUInt32BE(decoded.width, 0)
  canonicalIhdr.writeUInt32BE(decoded.height, 4)
  canonicalIhdr[8] = decoded.outputBitDepth
  canonicalIhdr[9] = 6 // Canonical RGBA Truecolor + Alpha
  canonicalIhdr[10] = 0
  canonicalIhdr[11] = 0
  canonicalIhdr[12] = 0

  const bytesPerChannel = decoded.outputBitDepth === 16 ? 2 : 1
  const rgbaRowPayloadBytes = decoded.width * 4 * bytesPerChannel
  const cleanFilter0Scanlines = Buffer.alloc(decoded.height * (1 + rgbaRowPayloadBytes))
  for (let y = 0; y < decoded.height; y++) {
    const dstRow = y * (1 + rgbaRowPayloadBytes)
    const srcRow = y * rgbaRowPayloadBytes
    cleanFilter0Scanlines[dstRow] = 0
    decoded.canonicalRgbaPixels.copy(cleanFilter0Scanlines, dstRow + 1, srcRow, srcRow + rgbaRowPayloadBytes)
  }

  const freshCompressedIdat = deflateSync(cleanFilter0Scanlines, { level: 6 })
  const encodedParts: Buffer[] = [
    Buffer.from(PNG_SIGNATURE_BYTES),
    writePngChunkWithCrc32('IHDR', canonicalIhdr),
    writePngChunkWithCrc32('IDAT', freshCompressedIdat),
    writePngChunkWithCrc32('IEND', Buffer.alloc(0)),
  ]

  const cleanPngBuffer = Buffer.concat(encodedParts)
  return {
    ok: true,
    cleanPngDataUri: `data:image/png;base64,${cleanPngBuffer.toString('base64')}`,
    cleanPngBuffer,
    width: decoded.width,
    height: decoded.height,
    pixelSha256: decoded.pixelSha256,
    visualCropDigest: actualBindingDigest,
    strippedAncillaryChunks: decoded.strippedAncillaryChunks,
  }
}

const MentorHypothesisDraftItemSchema = v.object({
  claim: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(320)),
  proposedProbe: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240)),
  probeContract: EpistemicProbeContractSchema,
  preconditions: v.optional(v.pipe(v.array(SafeSemanticPredicateSchema), v.maxLength(8)), []),
  expectedObservableSignal: v.pipe(
    v.array(ObservableSignalSchema),
    v.minLength(1),
    v.maxLength(6),
    v.check(sigs => sigs.every(isStrongObservableSignal), 'Expected signals must be strong.'),
  ),
  falsificationSignals: v.pipe(
    v.array(ObservableSignalSchema),
    v.minLength(1),
    v.maxLength(6),
    v.check(sigs => sigs.every(isStrongObservableSignal), 'Falsification signals must be concrete.'),
  ),
  estimatedStepsToVerificationPoint: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(200))),
  maximumProbes: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8))),
})

const MentorStructuredResponsePayloadSchema = v.object({
  hypotheses: v.pipe(v.array(MentorHypothesisDraftItemSchema), v.maxLength(MAX_EPISTEMIC_HYPOTHESES)),
  notes: v.optional(v.pipe(v.string(), v.maxLength(600))),
})

const OpenAiChatCompletionEnvelopeSchema = v.object({
  choices: v.pipe(
    v.array(
      v.object({
        message: v.object({
          content: v.union([
            v.string(),
            v.array(
              v.object({
                type: v.optional(v.string()),
                text: v.optional(v.string()),
              }),
            ),
          ]),
        }),
      }),
    ),
    v.minLength(1),
  ),
})

export interface EpistemicMentorConsultParams {
  permit: EpistemicEscalationPermit
  request: EpistemicRequest
  currentStep?: number
  responseTimelineId?: string
  responseTimelineEpoch?: number
  visualEvidence?: CroppedGameVisualEvidence
  signal?: AbortSignal
}

export interface EpistemicMentorConsultResult {
  readonly receipt: OpaqueEpistemicToolReceipt
  readonly model: string
  readonly latencyMs: number
  readonly bytesRead: number
  readonly pinnedAddressesUsed: readonly string[]
  readonly strippedPngChunks?: readonly string[]
  readonly skippedReason?: string
}

export interface OpenAiCompatibleEpistemicMentorConfig {
  componentId?: string
  quarantine: ExternalEvidenceQuarantine
  permitGate: EpistemicOutboundPermitGate
  trustedVisualFrames?: TrustedVisualFrameRegistry
  hostLeakGuard?: HostLeakGuard
  dnsLookupImpl?: EpistemicDnsLookupFn
  pinnedTransportImpl?: PinnedHttpsTransportFn
  allowTunFakeIp?: boolean
  baseUrl?: string
  baseUrlEnv?: string
  model?: string
  apiKey?: string
  apiKeyEnv?: string
  allowVisualEvidence?: boolean
  timeoutMs?: number
  maxResponseBytes?: number
  maxTokens?: number
}

export interface EpistemicMentorAdapter extends AgentToolAdapter {
  readonly componentId: string
  readonly model: string
  readonly sanitizedEndpointUrl: string
  consult: (params: EpistemicMentorConsultParams) => Promise<EpistemicMentorConsultResult>
  inspect: (
    params: Parameters<NonNullable<AgentToolAdapter['inspect']>>[0],
    signal?: AbortSignal,
  ) => Promise<AgentToolInspectResult<OpaqueEpistemicToolReceipt>>
  toRegistration: () => AgentToolAdapterRegistration
}

function inspectBoundedOutboundPayloadEgressPrivacy(
  rootPayload: unknown,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  return inspectBoundedStructureEgressPrivacy(rootPayload, 'mentorPayload', hostLeakGuard)
}
function resolveChatCompletionsUrl(rawBaseUrl: string): string {
  const trimmed = rawBaseUrl.trim().replace(/\/+$/, '')
  if (trimmed.toLowerCase().endsWith('/chat/completions'))
    return trimmed
  return `${trimmed}/chat/completions`
}

function extractJsonObjectText(rawContent: string): string | undefined {
  const trimmed = rawContent.trim()
  if (!trimmed)
    return undefined

  const fenceMatch = /```(?:json)?([\s\S]*?)```/i.exec(trimmed)
  const candidate = (fenceMatch ? fenceMatch[1]! : trimmed).trim()
  const firstBrace = candidate.indexOf('{')
  const lastBrace = candidate.lastIndexOf('}')
  if (firstBrace < 0 || lastBrace <= firstBrace)
    return undefined

  return candidate.slice(firstBrace, lastBrace + 1)
}

function parseMentorToolInputFromEnvelope(
  rawIds: SingleReadRawToolEnvelope,
): EpistemicMentorConsultParams {
  if (!rawIds.captureStatus.ok)
    throw toThrownCaptureError(rawIds.captureStatus.thrownValue)
  if (!rawIds.isObject || !rawIds.hasRequestKey || !rawIds.hasPermitKey)
    throw new Error('epistemic.consult tool input must include both `permit` and `request`.')

  const capturedVisual = rawIds.capturedVisual
  if (capturedVisual.kind === 'invalid')
    throw new Error(`Invalid visualEvidence in epistemic.consult tool input: ${capturedVisual.reason}`)

  const parsedPermit = v.parse(EpistemicEscalationPermitSchema, rawIds.outerPermit)
  const parsedReq = v.parse(EpistemicRequestSchema, rawIds.rawRequest)
  const parsedStep = parseOptionalStrictStep(rawIds.rawCurrentStep)

  return {
    permit: parsedPermit,
    request: parsedReq,
    ...(parsedStep !== undefined ? { currentStep: parsedStep } : {}),
    ...(typeof rawIds.rawResponseTimelineId === 'string' ? { responseTimelineId: rawIds.rawResponseTimelineId } : {}),
    ...(typeof rawIds.rawResponseTimelineEpoch === 'number' ? { responseTimelineEpoch: rawIds.rawResponseTimelineEpoch } : {}),
    ...(capturedVisual.kind === 'present' ? { visualEvidence: capturedVisual.visual } : {}),
    ...(rawIds.rawSignal && typeof rawIds.rawSignal === 'object' ? { signal: rawIds.rawSignal as AbortSignal } : {}),
  }
}

export const MENTOR_API_KEY_ENV_ALLOWLIST_RE = /^(?:OPENAI|GEMINI|MIMO|ANTHROPIC|DEEPSEEK|AIRI_MENTOR)_[A-Z0-9_]*API_KEY$/

/**
 * Returns `true` only for the canonical official OpenAI HTTPS origin (`https://api.openai.com`).
 */
export function isOfficialOpenAiMentorBaseUrl(baseUrl: string): boolean {
  try {
    const parsed = new URL(baseUrl.trim())
    return parsed.protocol === 'https:'
      && parsed.hostname.toLowerCase() === 'api.openai.com'
      && (parsed.port === '' || parsed.port === '443')
  }
  catch {
    return false
  }
}

/**
 * Enforces `M13-Int-FINAL P0-06` mentor credential binding & env-name allowlist:
 * - Refuses to implicitly inherit `OPENAI_API_KEY` for custom non-OpenAI `baseUrl`s;
 * - Rejects any non-allowlisted host environment variable name (e.g. `AWS_SECRET_ACCESS_KEY`, `GITHUB_TOKEN`).
 */
export function resolveValidatedMentorApiKeyEnv(params: {
  baseUrl: string
  apiKeyEnv?: string
}): { ok: true, apiKeyEnv: string } | { ok: false, error: string } {
  const cleanBase = params.baseUrl.trim()
  if (!cleanBase)
    return { ok: false, error: 'Mentor baseUrl must not be empty.' }
  const cleanEnv = params.apiKeyEnv?.trim()
  if (cleanEnv) {
    if (!MENTOR_API_KEY_ENV_ALLOWLIST_RE.test(cleanEnv)) {
      return {
        ok: false,
        error: `Rejected --mentor-api-key-env "${cleanEnv}": must match ${MENTOR_API_KEY_ENV_ALLOWLIST_RE.source}.`,
      }
    }
    return { ok: true, apiKeyEnv: cleanEnv }
  }
  if (isOfficialOpenAiMentorBaseUrl(cleanBase))
    return { ok: true, apiKeyEnv: 'OPENAI_API_KEY' }
  return {
    ok: false,
    error: `Custom mentor baseUrl "${sanitizeUrlForTelemetry(cleanBase)}" requires an explicit allowlisted --mentor-api-key-env (implicit OPENAI_API_KEY inheritance is forbidden).`,
  }
}

export function createOpenAiCompatibleEpistemicMentorAdapter(
  options?: OpenAiCompatibleEpistemicMentorConfig,
): EpistemicMentorAdapter | undefined {
  if (!options?.quarantine || !options?.permitGate)
    return undefined

  const envBaseUrl = options.baseUrlEnv ? process.env[options.baseUrlEnv] : undefined
  const resolvedBaseUrl = (options.baseUrl ?? envBaseUrl ?? '').trim()
  if (!resolvedBaseUrl)
    return undefined

  let resolvedApiKey = (options.apiKey ?? '').trim()
  if (!resolvedApiKey) {
    const validatedEnv = resolveValidatedMentorApiKeyEnv({
      baseUrl: resolvedBaseUrl,
      apiKeyEnv: options.apiKeyEnv,
    })
    if (!validatedEnv.ok)
      return undefined
    resolvedApiKey = (process.env[validatedEnv.apiKeyEnv] ?? '').trim()
  }
  if (!resolvedApiKey)
    return undefined

  const componentId = (options.componentId ?? 'epistemic.mentor-openai').trim() || 'epistemic.mentor-openai'
  const model = (options.model ?? 'gpt-4o').trim() || 'gpt-4o'
  const endpointUrl = resolveChatCompletionsUrl(resolvedBaseUrl)
  const sanitizedEndpointUrl = sanitizeUrlForTelemetry(endpointUrl)
  const timeoutMs = Math.max(200, Math.trunc(options.timeoutMs ?? DEFAULT_MENTOR_TIMEOUT_MS))
  const maxResponseBytes = resolveBoundedEpistemicBytes(options.maxResponseBytes)
  const maxTokens = Math.max(128, Math.min(4_096, Math.trunc(options.maxTokens ?? 1_024)))
  const mentorAllowsVisual = options.allowVisualEvidence === true
  const combinedLeakGuard = buildProcessHostEnvLeakGuard(options.hostLeakGuard)
  const allowTunFakeIp = options.allowTunFakeIp === true
  const dnsLookupFn = options.dnsLookupImpl ?? defaultNodeDnsAllLookup
  const pinnedTransportFn = options.pinnedTransportImpl
    ?? (allowTunFakeIp ? createNodePinnedHttpsTransport({ allowTunFakeIp: true }) : defaultNodePinnedHttpsTransport)

  const consult = async (
    params: EpistemicMentorConsultParams,
  ): Promise<EpistemicMentorConsultResult> => {
    const startedAt = Date.now()
    let rawIds: SingleReadRawToolEnvelope = EMPTY_RAW_TOOL_ENVELOPE
    let acquiredExecutionToken: string | undefined
    let mentorExecCtx: BoundNetworkExecutionContext | undefined
    let permitGateEvaluated = false
    let executionSettled = false
    let releaseReason = 'mentor_aborted_before_quarantine_settlement'
    let consumedPermitId = ''
    let consumedRequestId = ''
    let cleanupRequestPermitId = ''
    let cleanupRequestId = ''
    let validatedReq: EpistemicRequest | undefined

    try {
      rawIds = extractRawCleanupIds(params, { captureVisualEvidence: true })
      cleanupRequestPermitId = rawIds.requestPermitId
      cleanupRequestId = rawIds.requestId
      if (!rawIds.captureStatus.ok)
        throw toThrownCaptureError(rawIds.captureStatus.thrownValue)
      const capturedVisual = rawIds.capturedVisual
      const singleReadCurrentStep = rawIds.rawCurrentStep as number | undefined
      const singleReadResponseTimelineId = typeof rawIds.rawResponseTimelineId === 'string' ? rawIds.rawResponseTimelineId : undefined
      const singleReadResponseTimelineEpoch = typeof rawIds.rawResponseTimelineEpoch === 'number' ? rawIds.rawResponseTimelineEpoch : undefined
      const singleReadSignal = (rawIds.rawSignal && typeof rawIds.rawSignal === 'object')
        ? (rawIds.rawSignal as AbortSignal)
        : undefined

      validatedReq = v.parse(EpistemicRequestSchema, rawIds.rawRequest)
      cleanupRequestId = validatedReq.requestId
      cleanupRequestPermitId = validatedReq.permitId

      if (singleReadCurrentStep !== undefined && (!Number.isInteger(singleReadCurrentStep) || singleReadCurrentStep < 0)) {
        const reason = 'permit_rejected:invalid_step_clock'
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(validatedReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: normalizeCanonicalSkipReason(reason),
        }
      }

      if (singleReadSignal?.aborted) {
        releaseReason = 'aborted_before_start'
        return {
          receipt: buildSkippedReceipt(validatedReq, 'aborted_before_start'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: 'aborted_before_start',
        }
      }

      const privacyViolation = inspectEpistemicRequestEgressPrivacy(validatedReq, combinedLeakGuard)
      if (privacyViolation) {
        const reason = `egress_privacy:${privacyViolation.kind}`
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(validatedReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: normalizeCanonicalSkipReason(reason),
        }
      }

      const wantsVisualAttachment = capturedVisual.kind !== 'absent'
      if (wantsVisualAttachment && !mentorAllowsVisual) {
        const reason = 'visual_evidence_disabled_on_mentor'
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(validatedReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: reason,
        }
      }

      if (capturedVisual.kind === 'invalid') {
        const reason = normalizeCanonicalSkipReason(`visual_rejected:${capturedVisual.reason}`)
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(validatedReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: reason,
        }
      }

      let cleanPngDataUri: string | undefined
      let strippedPngChunks: readonly string[] | undefined
      if (capturedVisual.kind === 'present') {
        const pngCheck = sanitizeAndValidateCroppedGamePng({
          visual: capturedVisual.visual,
          request: validatedReq,
          trustedVisualFrames: options.trustedVisualFrames,
        })
        if (!pngCheck.ok) {
          const reason = normalizeCanonicalSkipReason(`visual_rejected:${pngCheck.reason}`)
          releaseReason = reason
          return {
            receipt: buildSkippedReceipt(validatedReq, reason),
            model,
            latencyMs: Date.now() - startedAt,
            bytesRead: 0,
            pinnedAddressesUsed: [],
            skippedReason: reason,
          }
        }
        cleanPngDataUri = pngCheck.cleanPngDataUri
        strippedPngChunks = pngCheck.strippedAncillaryChunks
      }

      const permitCheck = options.permitGate.consumeOutboundPermit({
        permit: rawIds.outerPermit as EpistemicEscalationPermit | undefined,
        request: validatedReq,
        expectedCapability: 'epistemic.consult',
        currentStep: singleReadCurrentStep,
        attachingVisualEvidence: wantsVisualAttachment,
      })
      permitGateEvaluated = true
      if (!permitCheck.ok) {
        const reason = normalizeCanonicalSkipReason(`permit_rejected:${permitCheck.reason}`)
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(validatedReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: reason,
        }
      }

      acquiredExecutionToken = permitCheck.executionToken
      mentorExecCtx = createBoundNetworkExecutionContext(options.permitGate, acquiredExecutionToken, singleReadSignal)
      consumedPermitId = permitCheck.permit.permitId
      consumedRequestId = permitCheck.canonicalRequest.requestId
      const canonicalReq = permitCheck.canonicalRequest
      const deadlineAtMs = startedAt + timeoutMs

      // New `P1` (`N:3533-3549`): Strip outbound `registeredAffordances` to minimal selection fields
      // (omitting internal `affordanceId` and `blockedGoalId`) AND run a full bounded recursive egress privacy scan!
      const minimalAffordancesForMentor = canonicalReq.registeredAffordances.map(aff => ({
        probeContract: aff.probeContract,
        preconditions: aff.preconditions,
        expectedObservableSignal: aff.expectedObservableSignal,
        falsificationSignals: aff.falsificationSignals,
      }))

      const sanitizedPayloadForMentor = {
        incidentId: canonicalReq.incidentId,
        requestedAnswerScope: canonicalReq.requestedAnswerScope,
        question: canonicalReq.question,
        groundedTerms: canonicalReq.groundedTerms.map(t => ({
          text: t.text,
          origin: t.origin,
          confidence: t.confidence,
        })),
        failedProbes: canonicalReq.failedProbes.map(p => ({
          actionSummary: p.actionSummary,
          expectedEffect: p.expectedEffect,
          observedEffect: p.observedEffect,
        })),
        knownConstraints: canonicalReq.knownConstraints,
        registeredAffordances: minimalAffordancesForMentor,
      }

      const finalPayloadPrivacyViolation = inspectBoundedOutboundPayloadEgressPrivacy(
        sanitizedPayloadForMentor,
        combinedLeakGuard,
      )
      if (finalPayloadPrivacyViolation) {
        const reason = normalizeCanonicalSkipReason(`egress_privacy:${finalPayloadPrivacyViolation.kind}`)
        releaseReason = reason
        return {
          receipt: buildSkippedReceipt(canonicalReq, reason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: 0,
          pinnedAddressesUsed: [],
          skippedReason: reason,
        }
      }

      const systemPrompt = [
        'You are an epistemic game-mechanics mentor assisting an autonomous player strictly on `current_obstacle`.',
        'Every proposed hypothesis MUST copy `probeContract` (preserving every field such as `targetRef` and `targetNameIncludes` verbatim), `preconditions`, `expectedObservableSignal`, and `falsificationSignals` verbatim from one entry in `registeredAffordances`.',
        'Return ONLY a valid JSON object with at most 3 hypotheses matching `{"hypotheses":[{"claim":"...","proposedProbe":"...","probeContract":{...copied verbatim from registeredAffordances...},"preconditions":[...],"expectedObservableSignal":[...],"falsificationSignals":[...],"estimatedStepsToVerificationPoint":0,"maximumProbes":2}]}`.',
        'Do NOT include future chapter spoilers, raw tool calls, or weak ambient signals.',
      ].join(' ')

      const serializedUserPayload = JSON.stringify(sanitizedPayloadForMentor)
      const userMessageContent: string | Array<Record<string, unknown>> = cleanPngDataUri
        ? [
            {
              type: 'text',
              text: serializedUserPayload,
            },
            {
              type: 'image_url',
              image_url: {
                url: cleanPngDataUri,
                detail: 'high',
              },
            },
          ]
        : serializedUserPayload

      const fetched = await fetchViaConstrainedPublicHttps({
        url: endpointUrl,
        method: 'POST',
        headers: {
          'authorization': `Bearer ${resolvedApiKey}`,
          'content-type': 'application/json',
        },
        body: JSON.stringify({
          model,
          temperature: 0,
          max_tokens: maxTokens,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userMessageContent },
          ],
        }),
        deadlineAtMs,
        timeoutMs,
        maxResponseBytes,
        allowRedirects: false,
        checkAntiBotHtml: true,
        dnsLookupImpl: dnsLookupFn,
        pinnedTransportImpl: pinnedTransportFn,
        allowTunFakeIp,
        externalSignal: mentorExecCtx.signal,
        isExecutionAuthorized: mentorExecCtx.isAuthorized,
      })

      if (!mentorExecCtx.isAuthorized()) {
        const abortReason = singleReadSignal?.aborted ? 'timeout_or_aborted' : 'execution_token_revoked'
        releaseReason = abortReason
        return {
          receipt: buildSkippedReceipt(canonicalReq, abortReason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: abortReason,
        }
      }

      if (singleReadSignal?.aborted || Date.now() >= deadlineAtMs) {
        releaseReason = 'timeout_or_aborted'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'timeout_or_aborted',
        }
      }

      if (!fetched.ok || !fetched.text) {
        const rawReason = fetched.skippedReason ?? fetched.rejectedReason ?? 'mentor_request_failed'
        const safeReason = normalizeCanonicalSkipReason(redactSensitiveSecretValues(rawReason, [resolvedApiKey]))
        releaseReason = safeReason
        return {
          receipt: buildSkippedReceipt(canonicalReq, safeReason),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: safeReason,
        }
      }

      let rawEnvelopeJson: unknown
      try {
        rawEnvelopeJson = JSON.parse(fetched.text) as unknown
      }
      catch {
        releaseReason = 'invalid_mentor_envelope_json'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'invalid_mentor_envelope_json'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'invalid_mentor_envelope_json',
        }
      }

      const parsedEnvelope = v.safeParse(OpenAiChatCompletionEnvelopeSchema, rawEnvelopeJson)
      if (!parsedEnvelope.success) {
        releaseReason = 'invalid_mentor_envelope_schema'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'invalid_mentor_envelope_schema'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'invalid_mentor_envelope_schema',
        }
      }

      const rawMessageContent = parsedEnvelope.output.choices[0]!.message.content
      const contentText = typeof rawMessageContent === 'string'
        ? rawMessageContent
        : rawMessageContent
            .map(part => (typeof part.text === 'string' ? part.text : ''))
            .join('\n')

      if (detectAntiBotOrCaptchaGate({ status: 200, bodyText: contentText })) {
        releaseReason = 'anti_bot_gated'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'anti_bot_gated'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'anti_bot_gated',
        }
      }

      const extractedJson = extractJsonObjectText(contentText)
      if (!extractedJson) {
        releaseReason = 'missing_mentor_structured_json'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'missing_mentor_structured_json'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'missing_mentor_structured_json',
        }
      }

      let rawStructuredObj: unknown
      try {
        rawStructuredObj = JSON.parse(extractedJson) as unknown
      }
      catch {
        releaseReason = 'malformed_mentor_structured_json'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'malformed_mentor_structured_json'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'malformed_mentor_structured_json',
        }
      }

      const validatedStructured = v.safeParse(MentorStructuredResponsePayloadSchema, rawStructuredObj)
      if (!validatedStructured.success) {
        releaseReason = 'invalid_mentor_hypothesis_schema'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'invalid_mentor_hypothesis_schema'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'invalid_mentor_hypothesis_schema',
        }
      }

      // Filter mentor drafts strictly against `canonicalReq.registeredAffordances` (`P1-04`, also enforced in Core Quarantine)
      const drafts: ExternalHypothesisCandidateDraft[] = validatedStructured.output.hypotheses
        .slice(0, MAX_EPISTEMIC_HYPOTHESES)
        .map(item => ({
          claim: item.claim,
          proposedProbe: item.proposedProbe,
          probeContract: item.probeContract,
          preconditions: item.preconditions,
          expectedObservableSignal: item.expectedObservableSignal,
          falsificationSignals: item.falsificationSignals,
          ...(item.estimatedStepsToVerificationPoint !== undefined
            ? { estimatedStepsToVerificationPoint: item.estimatedStepsToVerificationPoint }
            : {}),
          ...(item.maximumProbes !== undefined ? { maximumProbes: item.maximumProbes } : {}),
        }))
        .filter(draft =>
          canonicalReq.registeredAffordances.some(aff => doesDraftMatchRegisteredAffordance(draft, aff)),
        )

      // Final post-parse cancellation & deadline gate immediately BEFORE mailbox delivery (`P2-02`)!
      if (singleReadSignal?.aborted || Date.now() >= deadlineAtMs) {
        releaseReason = 'timeout_or_aborted'
        return {
          receipt: buildSkippedReceipt(canonicalReq, 'timeout_or_aborted'),
          model,
          latencyMs: Date.now() - startedAt,
          bytesRead: fetched.bytesRead,
          pinnedAddressesUsed: fetched.pinnedAddressesUsed,
          ...(strippedPngChunks ? { strippedPngChunks } : {}),
          skippedReason: 'timeout_or_aborted',
        }
      }

      const delivered = options.quarantine.ingestExternalEvidenceWithSettlement({
        request: canonicalReq,
        executionToken: acquiredExecutionToken,
        responseTimelineId: singleReadResponseTimelineId,
        responseTimelineEpoch: singleReadResponseTimelineEpoch,
        rawDocuments: validatedStructured.output.notes
          ? [{ sourceId: `mentor:${model}`, bodyText: validatedStructured.output.notes }]
          : [],
        candidateDrafts: drafts,
        maxHypotheses: MAX_EPISTEMIC_HYPOTHESES,
      })
      executionSettled = delivered.settlement.permitTerminated && delivered.settlement.slotReleased

      return {
        receipt: delivered.receipt,
        model,
        latencyMs: Date.now() - startedAt,
        bytesRead: fetched.bytesRead,
        pinnedAddressesUsed: fetched.pinnedAddressesUsed,
        ...(strippedPngChunks ? { strippedPngChunks } : {}),
      }
    }
    catch (err) {
      if (!validatedReq)
        throw err

      const safeErrCode = (err instanceof Error && err.name === 'AbortError')
        ? 'timeout_or_aborted'
        : 'mentor_internal_error'
      releaseReason = safeErrCode
      return {
        receipt: buildSkippedReceipt(validatedReq, safeErrCode),
        model,
        latencyMs: Date.now() - startedAt,
        bytesRead: 0,
        pinnedAddressesUsed: [],
        skippedReason: safeErrCode,
      }
    }
    finally {
      mentorExecCtx?.dispose()
      if (!executionSettled) {
        if (acquiredExecutionToken !== undefined && consumedPermitId && consumedRequestId) {
          options.permitGate.releaseAbortedOutboundPermit({
            permitId: consumedPermitId,
            requestId: consumedRequestId,
            executionToken: acquiredExecutionToken,
            reason: releaseReason,
          })
        }
        else if (!permitGateEvaluated && (rawIds.hasPermitKey || cleanupRequestPermitId || cleanupRequestId)) {
          options.permitGate.abandonUnconsumedPermit({
            ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
            ...(cleanupRequestPermitId ? { requestPermitId: cleanupRequestPermitId } : {}),
            ...(cleanupRequestId ? { requestId: cleanupRequestId } : {}),
            fromToolPayload: true,
            reason: releaseReason,
          })
        }
      }
    }
  }

  const prepare: AgentToolAdapter['prepare'] = params => ({
    transactionId: params.transactionId,
    toolId: componentId,
    capability: params.capability,
    mutationMode: 'read_only',
    input: params.input,
    expectedEffects: ['quarantined_epistemic_hypotheses'],
    forbiddenEffects: ['game_state_mutation', 'raw_external_text_in_scratchpad'],
    evidenceRefs: [...params.evidenceRefs],
    status: 'prepared',
    preparedAt: new Date().toISOString(),
  })

  const execute: AgentToolAdapter['execute'] = async (
    prepared: AgentPreparedToolCall,
    signal?: AbortSignal,
  ): Promise<AgentToolDispatchReceipt> => {
    let rawIds: SingleReadRawToolEnvelope | undefined
    let delegatedToConsult = false
    try {
      const singleReadToolInput = prepared.input
      rawIds = extractRawCleanupIds(singleReadToolInput, { captureVisualEvidence: true })
      const parsedInput = parseMentorToolInputFromEnvelope(rawIds)
      delegatedToConsult = true
      const outcome = await consult({
        ...parsedInput,
        ...(signal ?? parsedInput.signal ? { signal: signal ?? parsedInput.signal } : {}),
      })
      const dispatchSucceeded = outcome.receipt.status !== 'skipped'
      return {
        transactionId: prepared.transactionId,
        toolId: componentId,
        status: dispatchSucceeded ? 'dispatched' : 'failed',
        dispatchedAt: new Date().toISOString(),
        deliveredActions: dispatchSucceeded ? [`epistemic.consult:${outcome.receipt.status}`] : [],
        message: redactSensitiveSecretValues(
          `Epistemic mentor consult completed with opaque status=${outcome.receipt.status}`,
          [resolvedApiKey],
        ),
        metadata: {
          epistemicReceipt: outcome.receipt,
        },
        evidenceRefs: [...prepared.evidenceRefs],
      }
    }
    finally {
      if (!delegatedToConsult && rawIds && (rawIds.hasPermitKey || rawIds.requestPermitId || rawIds.requestId)) {
        options.permitGate.abandonUnconsumedPermit({
          ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
          ...(rawIds.requestPermitId ? { requestPermitId: rawIds.requestPermitId } : {}),
          ...(rawIds.requestId ? { requestId: rawIds.requestId } : {}),
          fromToolPayload: true,
          reason: 'invalid_mentor_tool_input',
        })
      }
    }
  }

  const verify: AgentToolAdapter['verify'] = params =>
    buildToolVerificationFromEpistemicDispatch({
      componentId,
      prepared: params.prepared,
      dispatch: params.dispatch,
      evidenceRefs: params.evidenceRefs,
    })

  const inspect: EpistemicMentorAdapter['inspect'] = async (
    params,
    signal?: AbortSignal,
  ): Promise<AgentToolInspectResult<OpaqueEpistemicToolReceipt>> => {
    let rawIds: SingleReadRawToolEnvelope | undefined
    let delegatedToConsult = false
    try {
      const singleReadToolInput = params.input
      rawIds = extractRawCleanupIds(singleReadToolInput, { captureVisualEvidence: true })
      const parsedInput = parseMentorToolInputFromEnvelope(rawIds)
      delegatedToConsult = true
      const outcome = await consult({
        ...parsedInput,
        ...(signal ?? parsedInput.signal ? { signal: signal ?? parsedInput.signal } : {}),
      })
      return {
        requestId: params.requestId,
        toolId: componentId,
        capability: params.capability,
        inspectedAt: new Date().toISOString(),
        data: outcome.receipt,
        stateMutated: false,
        evidenceRefs: [...params.evidenceRefs],
      }
    }
    finally {
      if (!delegatedToConsult && rawIds && (rawIds.hasPermitKey || rawIds.requestPermitId || rawIds.requestId)) {
        options.permitGate.abandonUnconsumedPermit({
          ...(rawIds.hasPermitKey ? { permit: rawIds.outerPermit } : {}),
          ...(rawIds.requestPermitId ? { requestPermitId: rawIds.requestPermitId } : {}),
          ...(rawIds.requestId ? { requestId: rawIds.requestId } : {}),
          fromToolPayload: true,
          reason: 'invalid_mentor_inspect_input',
        })
      }
    }
  }

  const manifest: AgentRuntimeComponentManifest<AgentToolCapability> = {
    componentId,
    kind: 'executor',
    capabilities: [
      agentToolCapability('epistemic.consult'),
      agentToolInspectCapability('epistemic.consult'),
    ],
    inputSchemaVersion: 'epistemic-request.v3',
    outputSchemaVersion: 'opaque-epistemic-receipt.v3',
    sideEffects: ['external_network_query', 'external_model_inference_cost'],
    preconditions: ['epistemic_gate_authorized'],
    interruptEvents: ['timeline_epoch_changed'],
  }

  return {
    componentId,
    model,
    sanitizedEndpointUrl,
    consult,
    prepare,
    execute,
    verify,
    inspect,
    toRegistration: () => ({
      manifest,
      implementation: {
        prepare,
        execute,
        verify,
        inspect,
      },
    }),
  }
}

export interface CampaignEpistemicSessionWiring {
  readonly epistemicSupervisor?: EpistemicSupervisor
  readonly epistemicSearchAdapter?: AutonomousWebEpistemicSearchAdapter
  readonly epistemicMentorAdapter?: EpistemicMentorAdapter
  readonly mentorConfigError?: string
}

/**
 * Wires `EpistemicSupervisor` + `createAutonomousWebEpistemicSearchAdapter` + optional
 * `createOpenAiCompatibleEpistemicMentorAdapter` for generic host CLI runners (`M13-Int` §5 & `P0-06`).
 * - Leaves `epistemicMentorAdapter` strictly `undefined` unless `mentorBaseUrl` is explicitly provided.
 * - Enforces allowlisted `--mentor-api-key-env` and forbids custom baseUrls from implicitly inheriting `OPENAI_API_KEY`.
 * - Resolves mentor credentials strictly via `process.env[validatedEnv]` without logging or persisting secrets.
 */
export function createCampaignEpistemicSessionWiring(params: {
  runPolicy: RunPolicy
  initialTimelineId?: string
  initialTimelineEpoch?: number
  initialStep?: number
  mentorBaseUrl?: string
  mentorModel?: string
  mentorApiKeyEnv?: string
  searchUrlTemplate?: string
  allowTunFakeIp?: boolean
  dnsLookupImpl?: EpistemicDnsLookupFn
  pinnedTransportImpl?: PinnedHttpsTransportFn
}): CampaignEpistemicSessionWiring {
  const epPolicy = params.runPolicy.epistemic
  if (!epPolicy || epPolicy.mode === 'off')
    return {}

  const allowTunFakeIp = params.allowTunFakeIp ?? (process.env.AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP === '1')
  const epistemicSupervisor = createEpistemicSupervisor({
    ...(params.initialTimelineId ? { initialTimelineId: params.initialTimelineId } : {}),
    initialTimelineEpoch: params.initialTimelineEpoch ?? 0,
    initialStep: params.initialStep ?? 0,
  })
  const epistemicSearchAdapter = epPolicy.capabilities.includes('epistemic.search')
    ? createAutonomousWebEpistemicSearchAdapter({
        quarantine: epistemicSupervisor.quarantine,
        permitGate: epistemicSupervisor.permitGate,
        allowTunFakeIp,
        ...(params.searchUrlTemplate ? { searchUrlTemplate: params.searchUrlTemplate } : {}),
        ...(params.dnsLookupImpl ? { dnsLookupImpl: params.dnsLookupImpl } : {}),
        ...(params.pinnedTransportImpl ? { pinnedTransportImpl: params.pinnedTransportImpl } : {}),
      })
    : undefined

  const cleanMentorBaseUrl = params.mentorBaseUrl?.trim()
  let epistemicMentorAdapter: EpistemicMentorAdapter | undefined
  let mentorConfigError: string | undefined
  if (cleanMentorBaseUrl && epPolicy.capabilities.includes('epistemic.consult')) {
    const validatedEnv = resolveValidatedMentorApiKeyEnv({
      baseUrl: cleanMentorBaseUrl,
      apiKeyEnv: params.mentorApiKeyEnv,
    })
    if (!validatedEnv.ok) {
      mentorConfigError = validatedEnv.error
    }
    else {
      epistemicMentorAdapter = createOpenAiCompatibleEpistemicMentorAdapter({
        quarantine: epistemicSupervisor.quarantine,
        permitGate: epistemicSupervisor.permitGate,
        allowTunFakeIp,
        baseUrl: cleanMentorBaseUrl,
        ...(params.mentorModel?.trim() ? { model: params.mentorModel.trim() } : {}),
        apiKeyEnv: validatedEnv.apiKeyEnv,
        allowVisualEvidence: epPolicy.allowVisualEvidence,
        ...(params.dnsLookupImpl ? { dnsLookupImpl: params.dnsLookupImpl } : {}),
        ...(params.pinnedTransportImpl ? { pinnedTransportImpl: params.pinnedTransportImpl } : {}),
      })
      if (!epistemicMentorAdapter) {
        mentorConfigError = `Mentor credential env "${validatedEnv.apiKeyEnv}" is unset or empty; epistemic.consult disabled.`
      }
    }
  }

  return {
    epistemicSupervisor,
    ...(epistemicSearchAdapter ? { epistemicSearchAdapter } : {}),
    ...(epistemicMentorAdapter ? { epistemicMentorAdapter } : {}),
    ...(mentorConfigError ? { mentorConfigError } : {}),
  }
}
