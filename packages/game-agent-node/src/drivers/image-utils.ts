import type { Buffer } from 'node:buffer'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export interface SharpPipelineLike {
  metadata: () => Promise<{ width?: number, height?: number }>
  extract: (region: { left: number, top: number, width: number, height: number }) => SharpPipelineLike
  resize: (width: number, height: number, options?: { fit?: string, kernel?: string }) => SharpPipelineLike
  removeAlpha: () => SharpPipelineLike
  toColourspace: (space: string) => SharpPipelineLike
  greyscale: () => SharpPipelineLike
  png: () => SharpPipelineLike
  raw: () => SharpPipelineLike
  toBuffer: {
    (): Promise<Buffer>
    (options: { resolveWithObject: true }): Promise<{ data: Buffer, info: { width: number, height: number } }>
  }
}

export type SharpFactoryLike = ((input: Buffer | string) => SharpPipelineLike) & {
  kernel: { nearest: string }
}

let cachedSharp: SharpFactoryLike | undefined

function findWorkspaceRoot(): string {
  let curr = resolve(dirname(fileURLToPath(import.meta.url)))
  for (let depth = 0; depth < 8; depth += 1) {
    if (existsSync(resolve(curr, 'pnpm-workspace.yaml')))
      return curr
    const parent = dirname(curr)
    if (parent === curr)
      break
    curr = parent
  }
  return process.cwd()
}

export function loadWorkspaceSharp(): SharpFactoryLike {
  if (cachedSharp)
    return cachedSharp
  const root = findWorkspaceRoot()
  const rootPkg = resolve(root, 'package.json')
  const req = existsSync(rootPkg) ? createRequire(rootPkg) : createRequire(import.meta.url)
  cachedSharp = req('sharp') as SharpFactoryLike
  return cachedSharp
}

export function computeMeanLuminance(rgb: Uint8Array): number {
  if (rgb.length < 3)
    return 0
  let sum = 0
  const pixels = Math.floor(rgb.length / 3)
  for (let i = 0; i < pixels * 3; i += 3)
    sum += 0.299 * rgb[i]! + 0.587 * rgb[i + 1]! + 0.114 * rgb[i + 2]!
  return sum / pixels
}

export function computeLuminanceStats(rgb: Uint8Array): { meanLuminance: number, stdDev: number } {
  const pixels = Math.floor(rgb.length / 3)
  if (pixels <= 0)
    return { meanLuminance: 0, stdDev: 0 }

  // Evenly subsample very large frames to ~16k pixels so blank-frame detection stays sub-millisecond
  // while still catching small UI icons or text lines against a bright background.
  const stridePx = pixels > 16_384 ? Math.max(1, Math.floor(pixels / 16_384)) : 1
  let count = 0
  let mean = 0
  let m2 = 0
  for (let p = 0; p < pixels; p += stridePx) {
    const idx = p * 3
    const lum = 0.299 * rgb[idx]! + 0.587 * rgb[idx + 1]! + 0.114 * rgb[idx + 2]!
    count += 1
    const delta = lum - mean
    mean += delta / count
    const delta2 = lum - mean
    m2 += delta * delta2
  }
  const variance = count > 1 ? m2 / count : 0
  return {
    meanLuminance: mean,
    stdDev: Math.sqrt(Math.max(0, variance)),
  }
}

/**
 * Detects a solid pure-white blank capture frame (e.g. an unfocused D3D11/DXGI window
 * returning an empty white GDI brush to `PrintWindow`).
 * Explicitly requires both near-maximum luminance (`>= 253 / 255`) and ultra-low spatial
 * variance (`stdDev <= 1.0`), excluding dark transition frames and real bright UI screens.
 */
export function isSolidWhiteBlankFrame(
  rgb: Uint8Array,
  options: { minMeanLuminance?: number, maxStdDev?: number } = {},
): boolean {
  if (rgb.length < 3)
    return false
  const minMeanLuminance = options.minMeanLuminance ?? 253
  const maxStdDev = options.maxStdDev ?? 1.0
  const { meanLuminance, stdDev } = computeLuminanceStats(rgb)
  return meanLuminance >= minMeanLuminance && stdDev <= maxStdDev
}

export function computeRgbDiffRatio(prevRgb: Uint8Array | undefined, currRgb: Uint8Array): number | undefined {
  if (!prevRgb || prevRgb.length !== currRgb.length || currRgb.length === 0)
    return undefined
  let diffSum = 0
  for (let i = 0; i < currRgb.length; i += 1)
    diffSum += Math.abs(currRgb[i]! - prevRgb[i]!)
  return diffSum / (currRgb.length * 255)
}
