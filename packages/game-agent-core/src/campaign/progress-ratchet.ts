import type { CampaignOutcome, VerifiedProgressMilestone } from './campaign-contracts'

export interface ProgressRatchetState {
  timelineEpoch: number
  worldlineProgress: Record<string, VerifiedProgressMilestone>
  historicalProgress: Record<string, VerifiedProgressMilestone>
  maintenanceEventCount: number
}

export interface WorldlineProgressSnapshot {
  timelineEpoch: number
  worldlineProgress: Record<string, VerifiedProgressMilestone>
}

export function createProgressRatchetState(timelineEpoch = 0): ProgressRatchetState {
  return {
    timelineEpoch,
    worldlineProgress: {},
    historicalProgress: {},
    maintenanceEventCount: 0,
  }
}

/**
 * Updates the dual-track `ProgressRatchetState` (`M13-1` §4.5):
 * - Separates active branch `worldlineProgress` ($P_t^{\text{world}}$) from cross-branch
 *   `historicalProgress` ($P_t^{\text{history}} = \bigcup_{\tau \le t} P_\tau^{\text{world}}$).
 * - Blocks `recoverable_defeat` (party wipe respawn) and `branch_bad_end` from ever
 *   granting positive macro progress even when accompanied by large visual/scene changes.
 * - Maintenance actions (healing, resupply, returning to a frontier bookmark) increment
 *   `maintenanceEventCount` without inflating macro milestone counts.
 */
export function advanceProgressRatchet(
  state: ProgressRatchetState,
  params: {
    milestone?: VerifiedProgressMilestone
    stepOutcome?: CampaignOutcome
    isMaintenanceOnly?: boolean
    revokedWorldlineMilestoneKeys?: readonly string[]
  },
): {
  state: ProgressRatchetState
  worldlineAdvanced: boolean
  newlyDiscoveredInHistory: boolean
} {
  const nextWorldline = structuredClone(state.worldlineProgress)
  const nextHistory = structuredClone(state.historicalProgress)
  let maintenanceEventCount = state.maintenanceEventCount

  if (params.revokedWorldlineMilestoneKeys && params.revokedWorldlineMilestoneKeys.length > 0) {
    for (const key of params.revokedWorldlineMilestoneKeys)
      delete nextWorldline[key]
  }

  if (
    params.stepOutcome === 'recoverable_defeat'
    || params.stepOutcome === 'branch_bad_end'
    || params.stepOutcome === 'run_failed'
  ) {
    return {
      state: {
        ...state,
        worldlineProgress: nextWorldline,
        historicalProgress: nextHistory,
      },
      worldlineAdvanced: false,
      newlyDiscoveredInHistory: false,
    }
  }

  if (params.isMaintenanceOnly) {
    maintenanceEventCount += 1
    return {
      state: {
        ...state,
        worldlineProgress: nextWorldline,
        historicalProgress: nextHistory,
        maintenanceEventCount,
      },
      worldlineAdvanced: false,
      newlyDiscoveredInHistory: false,
    }
  }

  const milestone = params.milestone
  if (!milestone || !milestone.milestoneKey.trim()) {
    return {
      state: {
        ...state,
        worldlineProgress: nextWorldline,
        historicalProgress: nextHistory,
      },
      worldlineAdvanced: false,
      newlyDiscoveredInHistory: false,
    }
  }

  const key = milestone.milestoneKey.trim()
  const worldlineAdvanced = !Object.prototype.hasOwnProperty.call(nextWorldline, key)
  const newlyDiscoveredInHistory = !Object.prototype.hasOwnProperty.call(nextHistory, key)

  const record: VerifiedProgressMilestone = {
    ...structuredClone(milestone),
    milestoneKey: key,
    timelineEpoch: state.timelineEpoch,
  }
  nextWorldline[key] = record
  if (newlyDiscoveredInHistory)
    nextHistory[key] = record

  return {
    state: {
      timelineEpoch: state.timelineEpoch,
      worldlineProgress: nextWorldline,
      historicalProgress: nextHistory,
      maintenanceEventCount,
    },
    worldlineAdvanced,
    newlyDiscoveredInHistory,
  }
}

export function snapshotWorldlineProgress(state: ProgressRatchetState): WorldlineProgressSnapshot {
  return {
    timelineEpoch: state.timelineEpoch,
    worldlineProgress: structuredClone(state.worldlineProgress),
  }
}

/**
 * Rolls back `worldlineProgress` ($P_t^{\text{world}}$) to a saved checkpoint snapshot
 * while preserving 100% of `historicalProgress` ($P_t^{\text{history}}$) across rollbacks (`M13-1` §4.5).
 */
export function rollbackWorldlineProgress(
  state: ProgressRatchetState,
  snapshot: WorldlineProgressSnapshot,
): ProgressRatchetState {
  return {
    timelineEpoch: Math.max(state.timelineEpoch, snapshot.timelineEpoch) + 1,
    worldlineProgress: structuredClone(snapshot.worldlineProgress),
    historicalProgress: structuredClone(state.historicalProgress),
    maintenanceEventCount: state.maintenanceEventCount,
  }
}

export function isMilestoneActiveInCurrentWorldline(
  state: ProgressRatchetState,
  milestoneKey: string,
): boolean {
  return Object.prototype.hasOwnProperty.call(state.worldlineProgress, milestoneKey.trim())
}

export function getHistoricalOnlyMilestoneKeys(state: ProgressRatchetState): string[] {
  return Object.keys(state.historicalProgress).filter(
    key => !Object.prototype.hasOwnProperty.call(state.worldlineProgress, key),
  )
}
