import type { MetaStepEvidence } from './reflection-contracts'

const WHITESPACE_AND_PUNCT_RE = /[\s\p{P}\p{S}]+/gu
const STRUCTURED_NUMERIC_RE = /(?<=^|[^\w#])#\d{2,}\b|\b(?:\d{1,2}:\d{2}(?::\d{2})?|\d+\s*\/\s*\d+|lv\.?\s*\d+|\d{3,})\b/gi

/**
 * Normalizes UI/OCR text for language-agnostic character n-gram multiset comparison.
 * Collapses whitespace & punctuation so 1-character RapidOCR punctuation noise (`!` vs `1` vs `|`)
 * only perturbs 2 local n-grams rather than breaking full-string equality.
 */
export function normalizeTextForNgrams(raw: string): string {
  return raw
    .normalize('NFKC')
    .toLowerCase()
    .replace(WHITESPACE_AND_PUNCT_RE, '')
    .trim()
}

/**
 * Extracts structured numeric/time tokens (`23:15`, `7394`, `12/35`, `#104`) into a
 * dedicated channel so subtle numeric progression or investigative timestamps are
 * preserved even when surrounding prose template shares character n-grams.
 */
export function extractStructuredNumericTokens(raw: string): string[] {
  if (!raw)
    return []
  const matches = raw.match(STRUCTURED_NUMERIC_RE)
  if (!matches)
    return []
  const uniq = new Set<string>()
  for (const token of matches)
    uniq.add(token.replace(/\s+/g, '').toLowerCase())
  return [...uniq].slice(0, 16)
}

/**
 * Builds a combined character 2-gram + 3-gram multiset for segmentation-free CJK & Latin comparison.
 */
export function buildCharNgramMultiset(raw: string): { counts: Map<string, number>, total: number } {
  const clean = normalizeTextForNgrams(raw)
  const counts = new Map<string, number>()
  if (!clean)
    return { counts, total: 0 }

  const chars = [...clean]
  if (chars.length < 2) {
    counts.set(clean, 1)
    return { counts, total: 1 }
  }

  let total = 0
  for (let i = 0; i <= chars.length - 2; i++) {
    const bg = `2:${chars[i]}${chars[i + 1]}`
    counts.set(bg, (counts.get(bg) ?? 0) + 1)
    total += 1
  }
  for (let i = 0; i <= chars.length - 3; i++) {
    const tg = `3:${chars[i]}${chars[i + 1]}${chars[i + 2]}`
    counts.set(tg, (counts.get(tg) ?? 0) + 1)
    total += 1
  }
  return { counts, total }
}

export function computeMultisetSimilarity(
  a: { counts: Map<string, number>, total: number },
  b: { counts: Map<string, number>, total: number },
): number {
  if (a.total === 0 && b.total === 0)
    return 1
  if (a.total === 0 || b.total === 0)
    return 0
  let intersection = 0
  const [smaller, larger] = a.counts.size <= b.counts.size ? [a, b] : [b, a]
  for (const [gram, countA] of smaller.counts) {
    const countB = larger.counts.get(gram)
    if (countB !== undefined)
      intersection += Math.min(countA, countB)
  }
  return intersection / Math.max(a.total, b.total)
}

export function computeTextNgramSimilarity(textA: string, textB: string): number {
  return computeMultisetSimilarity(buildCharNgramMultiset(textA), buildCharNgramMultiset(textB))
}

/**
 * Computes step text novelty against a bounded recent history:
 *   N_i = 1 - max_{j in H_i} (sum_g min(c_i(g), c_j(g)) / sum_g c_i(g))
 * Returns 0 when `currentText` has < 2 normalized characters.
 */
export function computeStepTextNovelty(
  currentText: string,
  historyTexts: readonly string[],
): number {
  const current = buildCharNgramMultiset(currentText)
  if (current.total === 0 || normalizeTextForNgrams(currentText).length < 2)
    return 0

  let maxOverlap = 0
  for (const prevRaw of historyTexts) {
    const prev = buildCharNgramMultiset(prevRaw)
    if (prev.total === 0)
      continue
    let intersection = 0
    for (const [gram, countCur] of current.counts) {
      const countPrev = prev.counts.get(gram)
      if (countPrev !== undefined)
        intersection += Math.min(countCur, countPrev)
    }
    const overlap = intersection / current.total
    if (overlap > maxOverlap)
      maxOverlap = overlap
    if (maxOverlap >= 0.995)
      break
  }

  return Math.max(0, Math.min(1, 1 - maxOverlap))
}

export function computeHexHammingDistance(hashA: string, hashB: string): number {
  const len = Math.min(hashA.length, hashB.length)
  if (len === 0)
    return 64
  let dist = Math.abs(hashA.length - hashB.length) * 4
  for (let i = 0; i < len; i++) {
    const xor = (Number.parseInt(hashA[i]!, 16) ^ Number.parseInt(hashB[i]!, 16)) & 0xF
    // 4-bit popcount
    dist += ((xor & 1) + ((xor >> 1) & 1) + ((xor >> 2) & 1) + ((xor >> 3) & 1))
  }
  return dist
}

/**
 * Groups near-identical 64-bit perceptual hashes (`Hamming <= maxDistance`) into
 * canonical visual clusters within a window so idle animations or cursor blinks
 * do not inflate `K_eff`, while distinct scenes/rooms increase `K_eff`.
 */
export function computeEffectiveVisualClusters(
  evidences: readonly MetaStepEvidence[],
  maxHammingDistance = 6,
): number {
  if (evidences.length === 0)
    return 1

  const representatives: Array<{ pHash?: string, clusterKey: string, count: number }> = []
  for (const ev of evidences) {
    const pHash = ev.after.pHash
    const clusterKey = ev.after.visualClusterKey
    let matched: { pHash?: string, clusterKey: string, count: number } | undefined
    for (const rep of representatives) {
      if (rep.clusterKey === clusterKey) {
        matched = rep
        break
      }
      if (pHash && rep.pHash && computeHexHammingDistance(pHash, rep.pHash) <= maxHammingDistance) {
        matched = rep
        break
      }
    }
    if (matched)
      matched.count += 1
    else
      representatives.push({ pHash, clusterKey, count: 1 })
  }

  const total = evidences.length
  let entropy = 0
  for (const rep of representatives) {
    const p = rep.count / total
    if (p > 0)
      entropy -= p * Math.log(p)
  }
  return Math.exp(entropy)
}

/**
 * Computes window-level information gain `G_W in [0, 1]` combining:
 * 1. Reliability-weighted text novelty `G_W^text` (high during genuine dialogue/story reading even on static backgrounds);
 * 2. Effective visual cluster diversity `K_eff` beyond a 2-state A<->B loop (`K_eff > 2.25`);
 * 3. Verified macro milestones or multi-step structured numeric progression.
 */
export function computeWindowInformationGain(evidences: readonly MetaStepEvidence[]): {
  textGain: number
  effectiveVisualClusters: number
  combinedGain: number
} {
  if (evidences.length === 0) {
    return {
      textGain: 0,
      effectiveVisualClusters: 1,
      combinedGain: 0,
    }
  }

  let weightedNoveltySum = 0
  let weightSum = 0
  let highNoveltySteps = 0
  let numericNovelSteps = 0
  let certifiedMilestones = 0

  for (const ev of evidences) {
    const hasText = normalizeTextForNgrams(ev.after.reliableText).length >= 3
    const confWeight = hasText ? Math.max(0.25, ev.after.textConfidence) : 0.1
    weightedNoveltySum += confWeight * ev.textNovelty
    weightSum += confWeight
    if (hasText && ev.textNovelty >= 0.42 && ev.after.textConfidence >= 0.72)
      highNoveltySteps += 1
    if (ev.numericNovelty)
      numericNovelSteps += 1
    if (ev.certifiedMilestone)
      certifiedMilestones += 1
  }

  const meanTextNovelty = weightSum > 0 ? weightedNoveltySum / weightSum : 0
  const sustainedReadingRatio = highNoveltySteps / evidences.length
  const textGain = Math.max(0, Math.min(1, Math.max(meanTextNovelty, Math.min(1, sustainedReadingRatio * 1.6))))

  const effectiveVisualClusters = computeEffectiveVisualClusters(evidences)
  // NOTICE: A 2-state bounce loop (`hub <-> popup`) produces `K_eff = 2.0`.
  // Visual diversity only contributes positive gain above `K_eff = 2.25`.
  const visualDiversityGain = Math.max(0, Math.min(1, (effectiveVisualClusters - 2.25) / 2.75))

  const numericGain = numericNovelSteps >= 2
    ? Math.min(0.45, (numericNovelSteps / evidences.length) * 1.1)
    : 0
  const milestoneBonus = certifiedMilestones > 0 ? 0.65 : 0

  const combinedGain = Math.max(
    0,
    Math.min(1, Math.max(textGain, visualDiversityGain, numericGain, milestoneBonus)),
  )

  return {
    textGain: Number(textGain.toFixed(4)),
    effectiveVisualClusters: Number(effectiveVisualClusters.toFixed(4)),
    combinedGain: Number(combinedGain.toFixed(4)),
  }
}
