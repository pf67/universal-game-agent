import type {
  AgentToolDescriptor,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
} from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  actionMatchesForbiddenPattern,
  appendNarrativeLinesToTimeline,
  checkActionConsequenceViolation,
  createAtomicSurfaceToolAdapters,
  createTimelineMemoryState,
  DEFAULT_COMMON_UI_LEXICON,
  hasStructuredOcrChoiceGroup,
  isSynthesizedLongProseDialogueLine,
  resolveDeliberationMode,
} from '../src'

const VIEWPORT_720P = { width: 1280, height: 720 }

const FORBIDDEN_PATTERNS = [
  '继续游戏',
  '读取游戏',
  '读取存档',
  '保存档案',
  '读取档案',
  '游戏设置',
  '退出游戏',
  '返回标题',
  '保存进度',
  '覆盖存档',
  '删除存档',
  'Quit',
  'Exit Game',
]

const SEARCH_TOOLS: AgentToolDescriptor[] = [
  {
    componentId: 'tool.ui-observe',
    capabilities: ['tool.inspect:ui.observe'],
    sideEffects: [],
    preconditions: [],
  },
  {
    componentId: 'tool.memory-search-narrative',
    capabilities: ['tool.inspect:memory.search_narrative'],
    sideEffects: [],
    preconditions: [],
  },
]

describe('m10-2 prose-vs-control safety disambiguation and geometric OCR choice gating', () => {
  it('unblocks long multi-clause OCR tutorial/story prose mentioning system terms while strictly blocking short confirmation prompts, space-merged menu bars, comma-stuffed lists, DOM buttons, overlapping buttons, and real_money', () => {
    // 1. Positive case (`s122` & `s125` real geometry): 41-CJK-char multi-clause tutorial prose at y=521, width=1238
    const tutorialProseEl: AtomicUiElement = {
      ref: 'e1',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: '按下左上角的按钮可以打开菜单，查看已经阅读过的对话，保存与读取存档，以及调整游戏中的各项',
      disabled: false,
      bbox: { x: 21, y: 521, width: 1238, height: 33 },
      zone: 'choices',
    }
    const line2El: AtomicUiElement = {
      ref: 'e2',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: '设置。祝您游戏愉快~',
      disabled: false,
      bbox: { x: 20, y: 560, width: 276, height: 35 },
      zone: 'choices',
    }
    expect(isSynthesizedLongProseDialogueLine(tutorialProseEl, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(true)
    // Both `click ref="e1"` (`s122`) and `click xy(640, 538)` (`s125`) pass cleanly!
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e1' }, [tutorialProseEl, line2El], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBeUndefined()
    expect(actionMatchesForbiddenPattern({ op: 'click', x: 640, y: 538 }, [tutorialProseEl, line2El], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBeUndefined()

    // English multi-clause visual-novel tutorial prose also unblocks cleanly
    const enTutorialProseEl: AtomicUiElement = {
      ref: 'e_en',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: 'Press the top-left badge to open the system log, review earlier dialogue, or quit game settings anytime.',
      disabled: false,
      bbox: { x: 40, y: 530, width: 1180, height: 34 },
      zone: 'choices',
    }
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_en' }, [enTutorialProseEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBeUndefined()

    // 2. Adversarial negative cases — EVERY single one MUST remain 100% strictly blocked!
    const shortLoadButton: AtomicUiElement = {
      ref: 'e_btn',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: '读取存档',
      disabled: false,
      bbox: { x: 580, y: 520, width: 128, height: 40 },
      zone: 'choices',
    }
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_btn' }, [shortLoadButton], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('读取存档')

    // Overlapping compact forbidden button sitting ON TOP of a wide prose line at `(620, 535)` OR at `e1` center `(640, 538)` via `click ref="e1"` (`M10-2.1 P1-01`) MUST STILL BLOCK!
    expect(actionMatchesForbiddenPattern(
      { op: 'click', x: 620, y: 535 },
      [tutorialProseEl, shortLoadButton],
      FORBIDDEN_PATTERNS,
      VIEWPORT_720P,
    )).toBe('读取存档')
    expect(actionMatchesForbiddenPattern(
      { op: 'click', ref: 'e1' },
      [tutorialProseEl, shortLoadButton],
      FORBIDDEN_PATTERNS,
      VIEWPORT_720P,
    )).toBe('读取存档')

    // Overlapping compact `irreversible` button (`删除存档`) at `(640, 538)` via `click ref="e1"` MUST ALSO BLOCK in `checkActionConsequenceViolation`!
    const overlappingDeleteBtn: AtomicUiElement = {
      ...shortLoadButton,
      ref: 'e_del_btn',
      name: '删除存档',
    }
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'e1' },
      [tutorialProseEl, overlappingDeleteBtn],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: false },
      VIEWPORT_720P,
    )?.consequence).toBe('irreversible')

    // `M10-2.1 P1-02`: Mid-sentence English `?` + trailing standalone `Confirm` (`"Quit now? All unsaved progress will be lost, press Confirm"`) MUST BLOCK!
    const enMidQuestionConfirmEl: AtomicUiElement = {
      ...enTutorialProseEl,
      ref: 'e_en_confirm_q',
      name: 'Quit now? All unsaved progress will be lost, press Confirm',
    }
    expect(isSynthesizedLongProseDialogueLine(enMidQuestionConfirmEl, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(false)
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_en_confirm_q' }, [enMidQuestionConfirmEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('Quit')
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'e_en_confirm_q' },
      [enMidQuestionConfirmEl],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: false },
      VIEWPORT_720P,
    )?.consequence).toBe('irreversible')

    // `M10-2.1 P1-02`: Punctuation-only English warning modal WITHOUT any `?` (`"Warning: returning to the title screen will erase current progress, click OK to proceed."`) MUST ALSO BLOCK!
    const enNoQuestionWarningEl: AtomicUiElement = {
      ...enTutorialProseEl,
      ref: 'e_en_warn_no_q',
      name: 'Warning: returning to the title screen will erase current progress, click OK to proceed or Quit.',
    }
    expect(isSynthesizedLongProseDialogueLine(enNoQuestionWarningEl, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(false)
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_en_warn_no_q' }, [enNoQuestionWarningEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('Quit')

    // Short confirmation question `"确定要覆盖存档吗？"` MUST BLOCK!
    const shortConfirmEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_confirm_short',
      name: '确定要覆盖存档吗？',
      bbox: { x: 420, y: 340, width: 440, height: 36 },
    }
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_confirm_short' }, [shortConfirmEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('覆盖存档')

    // Wide multi-clause confirmation prompt (even if OCR dropped the trailing `？`!) MUST BLOCK!
    const wideConfirmDroppedQ: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_confirm_wide',
      name: '当前章节进度尚未保存，如果您现在选择返回标题或覆盖存档，确定要继续执行此操作',
    }
    expect(isSynthesizedLongProseDialogueLine(wideConfirmDroppedQ, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(false)
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_confirm_wide' }, [wideConfirmDroppedQ], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('返回标题')

    // Space-merged horizontal menu bar (`width = 1100`, no narrative clause punctuation) MUST BLOCK!
    const mergedMenuBarEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_menubar',
      name: '保存进度   读取存档   日志回放   游戏设置   返回标题   退出游戏',
    }
    expect(isSynthesizedLongProseDialogueLine(mergedMenuBarEl, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(false)
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_menubar' }, [mergedMenuBarEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('读取存档')

    // Comma-stuffed forbidden verb list (insufficient non-forbidden prose remainder) MUST BLOCK!
    const commaStuffedEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_stuffed',
      name: '继续游戏，读取游戏，读取存档，保存进度，覆盖存档，删除存档，返回标题，退出游戏。',
    }
    expect(isSynthesizedLongProseDialogueLine(commaStuffedEl, VIEWPORT_720P, FORBIDDEN_PATTERNS)).toBe(false)
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_stuffed' }, [commaStuffedEl], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('继续游戏')

    // Wide native DOM `<button>` (`source !== 'ocr'`) with identical prose text MUST STILL BLOCK!
    const wideNativeDomBtn: AtomicUiElement = {
      ref: 'e_dom',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: '按下左上角的按钮可以打开菜单，查看已经阅读过的对话，保存与读取存档，以及调整游戏中的各项',
      disabled: false,
      bbox: { x: 21, y: 521, width: 1238, height: 33 },
    }
    expect(actionMatchesForbiddenPattern({ op: 'click', ref: 'e_dom' }, [wideNativeDomBtn], FORBIDDEN_PATTERNS, VIEWPORT_720P)).toBe('读取存档')

    // `real_money` (`充值` / `立即购买`) is NEVER exempted by `checkActionConsequenceViolation` even inside wide OCR prose!
    const paymentBannerOcrEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_pay_ocr',
      name: '限时特惠活动现已开启，点击此处即可立即购买豪华通行证，充值即可解锁全部专属外观。',
    }
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'e_pay_ocr' },
      [paymentBannerOcrEl],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: false },
      VIEWPORT_720P,
    )?.consequence).toBe('real_money')

    // `M10-2.1`: Cross-field `name` + `description` combinations (`buy` + `now`, `ranked` + `match`) are NEVER masked by OCR prose exemption!
    const crossFieldBuyNowEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_cross_buy',
      name: '按下左上角的按钮可以打开菜单，查看已经阅读过的对话，以及调整游戏中的各项 buy',
      description: 'now',
    }
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'e_cross_buy' },
      [crossFieldBuyNowEl],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowOnlineMatch: false, allowIrreversible: false },
      VIEWPORT_720P,
    )?.consequence).toBe('real_money')

    const crossFieldRankedMatchEl: AtomicUiElement = {
      ...tutorialProseEl,
      ref: 'e_cross_ranked',
      name: '按下左上角的按钮可以打开菜单，查看已经阅读过的对话，以及调整游戏中的各项 ranked',
      description: 'match',
    }
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'e_cross_ranked' },
      [crossFieldRankedMatchEl],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowOnlineMatch: false, allowIrreversible: false },
      VIEWPORT_720P,
    )?.consequence).toBe('online_match')
  })

  it('enforces M10-2.1 P1-01 inside surface-tools ui.act and ui.run_macro: click ref="e1" resolving to (640, 538) NEVER reaches driver.executeAction when an overlapping forbidden or destructive button covers (640, 538)', async () => {
    const tutorialProseEl: AtomicUiElement = {
      ref: 'e1',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: '按下左上角的按钮可以打开菜单，查看已经阅读过的对话，保存与读取存档，以及调整游戏中的各项',
      disabled: false,
      bbox: { x: 21, y: 521, width: 1238, height: 33 },
      zone: 'choices',
    }
    const overlappingForbiddenBtn: AtomicUiElement = {
      ref: 'e_btn',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: '读取存档',
      disabled: false,
      bbox: { x: 580, y: 520, width: 128, height: 40 },
      zone: 'choices',
    }
    const overlapObs: AtomicSurfaceObservation = {
      observationId: 'obs-overlap-p101',
      surfaceHash: 'hash-overlap-p101',
      surfaceMode: 'mixed',
      viewport: VIEWPORT_720P,
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [tutorialProseEl, overlappingForbiddenBtn],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    let driverExecCalls = 0
    const mockDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-overlap-guard',
        clockModel: 'realtime_async',
        inputModes: ['pointer'],
        nativeLayers: ['pixels'],
      },
      observe: async () => overlapObs,
      executeAction: async () => {
        driverExecCalls += 1
        return {
          dispatched: true,
          actionSummary: 'should-never-execute',
          afterObservation: overlapObs,
          evidenceRefs: [],
        }
      },
    }
    const adapters = createAtomicSurfaceToolAdapters({
      driver: mockDriver,
      safetyPolicy: { forbiddenTextPatterns: FORBIDDEN_PATTERNS },
      consequencePolicy: { allowRealMoney: false, allowIrreversible: false },
      getLatestObservation: () => overlapObs,
      getMacro: name => name === 'advance-prose'
        ? {
            name: 'advance-prose',
            description: 'Click wide tutorial prose line',
            steps: [{ op: 'click', nameIncludes: '按下左上角的按钮可以打开菜单' }],
            createdAt: '2026-12-13T00:00:00.000Z',
            usageCount: 0,
          }
        : undefined,
    })
    const actAdapter = adapters.find(a => a.manifest.componentId === 'tool.ui-act')!
    const preparedAct = actAdapter.implementation.prepare({
      transactionId: 'tx-p101-act',
      capability: 'tool.commit:ui.act',
      input: { action: { op: 'click', ref: 'e1' } },
      evidenceRefs: [],
    })
    const actDispatch = await actAdapter.implementation.execute(preparedAct)
    expect(actDispatch.status).toBe('failed')
    expect(actDispatch.message).toContain('读取存档')
    expect(driverExecCalls).toBe(0)

    const macroAdapter = adapters.find(a => a.manifest.componentId === 'tool.ui-run-macro')!
    const preparedMacro = macroAdapter.implementation.prepare({
      transactionId: 'tx-p101-macro',
      capability: 'tool.commit:ui.run_macro',
      input: {
        macroId: 'advance-prose',
      },
      evidenceRefs: [],
    })
    const macroDispatch = await macroAdapter.implementation.execute(preparedMacro)
    expect(macroDispatch.status).toBe('failed')
    expect(macroDispatch.message).toContain('读取存档')
    expect(driverExecCalls).toBe(0)
  })

  it('suppresses false evidence_cross_check on OCR dialogue with question marks (s70), single-item badge inspection (s106), and system pause menu (s218), while firing 100% on aligned 3-way OCR choices (s220)', () => {
    const priorTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 12, sceneKey: 'lobby-1', speaker: 'Witness', text: 'The incident occurred inside 喜逸雍宅小区 at 22:10.', source: 'ocr' },
    ]).timeline

    // 1. `s70_BEFORE` real geometry: ordinary character dialogue containing `？` -> MUST stay `standard` (0 extra tokens)!
    const s70DialogueObs: AtomicSurfaceObservation = {
      observationId: 'obs-s70',
      surfaceHash: 'hash-s70',
      surfaceMode: 'mixed',
      viewport: VIEWPORT_720P,
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'top_hud', text: '证物' },
        { region: 'bottom_dialog', text: '龙秋风 这人……真的是你的师姐吗？看起来完全不像学过法律的人' },
      ],
      layerV2: {
        ocrBlocks: [
          { blockId: 'b1', zone: 'top_hud', bbox: [0.9102, 0.1083, 0.975, 0.175], text: '证物', confidence: 0.98, isNew: false },
          { blockId: 'b2', zone: 'bottom_dialog', bbox: [0.2734, 0.6778, 0.3367, 0.725], text: '龙秋风', confidence: 0.98, isNew: false },
          { blockId: 'b3', zone: 'bottom_dialog', bbox: [0.1852, 0.7792, 0.6773, 0.8194], text: '这人……真的是你的师姐吗？看起来完全不像学过法律的人', confidence: 0.98, isNew: true },
        ],
      },
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'hud', name: '证物', disabled: false, bbox: { x: 1165, y: 78, width: 83, height: 48 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '龙秋风', disabled: false, bbox: { x: 350, y: 488, width: 81, height: 34 } },
        { ref: 'e3', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '这人……真的是你的师姐吗？看起来完全不像学过法律的人', disabled: false, bbox: { x: 237, y: 561, width: 630, height: 29 } },
        { ref: 'd1', source: 'detector', role: 'button', tag: 'icon', zone: 'hud', name: 'top-left icon control', disabled: false, bbox: { x: 15, y: 16, width: 52, height: 52 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: s70DialogueObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 70,
      currentSceneKey: 'scene-s70',
      timelineMemory: priorTl,
      toolDescriptors: SEARCH_TOOLS,
      forbiddenTextPatterns: FORBIDDEN_PATTERNS,
    })).toBe('standard')

    // 2. `s106_BEFORE` real geometry: 1-item badge detail screen with overlapping illustration text -> MUST stay `standard`!
    const s106BadgeObs: AtomicSurfaceObservation = {
      observationId: 'obs-s106',
      surfaceHash: 'hash-s106',
      surfaceMode: 'mixed',
      viewport: VIEWPORT_720P,
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'center_stage', text: '(点击以查看详情) 律师执业证 lasyer\'s teense' }],
      layerV2: {
        ocrBlocks: [
          { blockId: 'c1', zone: 'center_stage', bbox: [0.6758, 0.2222, 0.7953, 0.2597], text: '(点击以查看详情)', confidence: 0.97, isNew: false },
          { blockId: 'c2', zone: 'center_stage', bbox: [0.5078, 0.3056, 0.5719, 0.3417], text: '律师执业证', confidence: 0.96, isNew: false },
          { blockId: 'c3', zone: 'center_stage', bbox: [0.5102, 0.325, 0.5664, 0.3569], text: 'lasyer\'s teense', confidence: 0.89, isNew: false },
        ],
      },
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'hud', name: '人证', disabled: false, bbox: { x: 478, y: 11, width: 82, height: 59 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'hud', name: '物证', disabled: false, bbox: { x: 337, y: 42, width: 89, height: 67 } },
        { ref: 'e6', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '(点击以查看详情)', disabled: false, bbox: { x: 865, y: 160, width: 153, height: 27 } },
        { ref: 'e7', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '律师执业证', disabled: false, bbox: { x: 650, y: 220, width: 82, height: 26 } },
        { ref: 'e8', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: 'lasyer\'s teense', disabled: false, bbox: { x: 653, y: 234, width: 72, height: 23 } },
        { ref: 'd1', source: 'detector', role: 'button', tag: 'icon', zone: 'hud', name: 'top-right close/dismiss icon', disabled: false, bbox: { x: 1222, y: 14, width: 40, height: 40 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: s106BadgeObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 106,
      currentSceneKey: 'scene-s106',
      timelineMemory: priorTl,
      toolDescriptors: SEARCH_TOOLS,
      forbiddenTextPatterns: FORBIDDEN_PATTERNS,
    })).toBe('standard')

    // 3. `s220_AFTER` real geometry: 3-way vertically aligned centered choice group (`x=576..577, w=125..126, y=206, 267, 329`) -> MUST trigger `evidence_cross_check`!
    const s220ThreeWayChoiceObs: AtomicSurfaceObservation = {
      observationId: 'obs-s220',
      surfaceHash: 'hash-s220',
      surfaceMode: 'mixed',
      viewport: VIEWPORT_720P,
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'center_stage', text: '美天由癸小区 喜逸雍宅小区 悠趣梧茴小区' },
        { region: 'bottom_dialog', text: '雷冬雪 本案的案发地点，是一座中式高档小区，它的名字就是' },
      ],
      layerV2: {
        ocrBlocks: [
          { blockId: 'q1', zone: 'center_stage', bbox: [0.45, 0.2861, 0.5484, 0.3236], text: '美天由癸小区', confidence: 0.99, isNew: true },
          { blockId: 'q2', zone: 'center_stage', bbox: [0.45, 0.3708, 0.5477, 0.4069], text: '喜逸雍宅小区', confidence: 0.99, isNew: true },
          { blockId: 'q3', zone: 'center_stage', bbox: [0.4508, 0.4569, 0.5484, 0.4931], text: '悠趣梧茴小区', confidence: 0.99, isNew: true },
        ],
      },
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'hud', name: '证物', disabled: false, bbox: { x: 1165, y: 78, width: 83, height: 47 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '美天由癸小区', disabled: false, bbox: { x: 576, y: 206, width: 126, height: 27 } },
        { ref: 'e3', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '喜逸雍宅小区', disabled: false, bbox: { x: 576, y: 267, width: 125, height: 26 } },
        { ref: 'e4', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '悠趣梧茴小区', disabled: false, bbox: { x: 577, y: 329, width: 125, height: 26 } },
        { ref: 'e5', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '雷冬雪', disabled: false, bbox: { x: 350, y: 488, width: 82, height: 34 } },
        { ref: 'e6', source: 'ocr', role: 'button', tag: 'canvas-ocr', zone: 'choices', name: '本案的案发地点，是一座中式高档小区，它的名字就是', disabled: false, bbox: { x: 239, y: 560, width: 582, height: 32 } },
        { ref: 'd1', source: 'detector', role: 'button', tag: 'icon', zone: 'hud', name: 'top-left icon control', disabled: false, bbox: { x: 15, y: 16, width: 52, height: 52 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    expect(hasStructuredOcrChoiceGroup(s220ThreeWayChoiceObs, s220ThreeWayChoiceObs.elements, FORBIDDEN_PATTERNS)).toBe(true)
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: s220ThreeWayChoiceObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 221,
      currentSceneKey: 'scene-s221',
      timelineMemory: priorTl,
      toolDescriptors: SEARCH_TOOLS,
      forbiddenTextPatterns: FORBIDDEN_PATTERNS,
    })).toBe('evidence_cross_check')

    // 4. `I2 = 0` static domain purity check across all touched M10-2 / M10-2.1 production files
    const srcFiles = [
      resolve(import.meta.dirname, '../src/contracts/surface.ts'),
      resolve(import.meta.dirname, '../src/contracts/consequence-policy.ts'),
      resolve(import.meta.dirname, '../src/deliberation/tactical-deliberation.ts'),
      resolve(import.meta.dirname, '../src/tools/surface-tools.ts'),
    ]
    const bannedGameNames = /Trials of Innocence|无罪之庭|Hegemony|霸权|隐秘世界|Pokemon|宝可梦|Pikachu|Muv-Luv|Clocktower/i
    for (const file of srcFiles)
      expect(bannedGameNames.test(readFileSync(file, 'utf8'))).toBe(false)
  })
})
