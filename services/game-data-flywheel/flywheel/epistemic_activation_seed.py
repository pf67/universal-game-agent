"""I2 = 0 V4.7 Epistemic Activation & Detached Reproduction Seed Pack Generator.

Generates strictly domain-agnostic (`I2 = 0`) multi-genre training seeds routed directly
through `flywheel.epistemic_campaign_flywheel.export_epistemic_flywheel_streams` so EVERY
emitted sample satisfies:
- 6-channel strict mutual exclusivity (`Stream A SFT/DPO`, `Stream B Detached SFT/DPO`,
  `Stream C Arm E Unassisted Reproduction SFT`, `Logistics Homeostatic Preemption DPO`)
- Real `[Epistemic Advisory]` -> `epistemic.consult` / `epistemic.search` activation
- Causal probe verification (`verify_knowledge_proof_strict` + `validate_epistemic_incident_and_query`)
- 100% zero external canary / zero spoiler leakage on Detached Stream B (`audit_detached_sample_zero_external_leakage`)
- 100% `<TARGET>`-masked heading & `<think>` isomorphism across all DPO pairs (`hdr_mm == 0`, `think_mm == 0`)
- Disk re-read verification (`disk_reread_verified == True`, `all_gates_passed == True`)

Provenance Separation: Seed outputs are written to their own dedicated JSONL file
(`v47_epistemic_activation_seed_pack.jsonl`) and labeled `synthetic_epistemic_activation_seed`
in the staging manifest — NEVER silently mixed with live run trajectories.

Domain Purity (`I2 = 0`): Zero hardcoded game titles, slugs, character names, place names,
or item proper nouns anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from flywheel.epistemic_campaign_flywheel import (
    DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES,
    export_epistemic_flywheel_streams,
    validate_stream_record_schema_exclusivity,
)
from flywheel.epistemic_routes import GATE5_CASES, gate5_trace, valid_two_hop_target
from flywheel.exporter.atomic_sft_packer import (
    audit_atomic_sample_m2_6,
    canonicalize_v32_prompt_mode_signals,
    has_fourth_bullet_in_think,
)
from flywheel.exporter.v46_bundle_assembler import check_tier_category_think_conflict


@dataclass(frozen=True)
class _AbstractSeedScenario:
    scenario_key: str
    domain_kind: str
    capability: str  # "epistemic.consult" | "epistemic.search"
    arm_d_game_id: str
    arm_e_game_id: str
    transfer_scope: str  # "cross_variant" | "cross_game"
    title_code: str
    location_code: str
    impasse_category: str
    goal_text: str
    good_btn_name: str
    bad_btn_name: str
    service_btn_name: str
    reckless_btn_name: str
    native_status_before: str
    native_status_after: str
    verified_outcome_text: str
    predicate_name: str
    milestone_id: str
    arm_e_milestone_id: str
    ext_canary_good: str
    ext_canary_bad: str
    advisory_context: str
    has_advisory_trigger: bool
    bg_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    probe_result: str


def _scenario(code: str, genre: str, number: int, goal: str, state: str, result: str,
              good: str, bad: str, outcome: str, service: str, risk: str) -> _AbstractSeedScenario:
    """Alternate strategy and rule incidents within each genre, with independent evidence."""
    key = f"{code}_{number:02d}"
    consult = number % 2 == 1
    advisory = number % 4 in (1, 2)
    location = f"ZONE_{key}"
    return _AbstractSeedScenario(
        scenario_key=key.lower(), domain_kind=genre, capability="epistemic.consult" if consult else "epistemic.search",
        arm_d_game_id=f"GAME_{key}", arm_e_game_id=f"GAME_{key}_B",
        transfer_scope="cross_variant" if consult else "cross_game",
        title_code=f"TITLE_{key}", location_code=location,
        impasse_category="strategic_deadlock" if consult else "unknown_mechanic",
        goal_text=goal, good_btn_name=good, bad_btn_name=bad, service_btn_name=service, reckless_btn_name=risk,
        native_status_before=f"{location} {state}，可选“{good}”和“{bad}”。",
        # Ground the proof in the newly unlocked flag. The descriptive status
        # can share words with the initial observation and is not itself a diff.
        native_status_after=outcome + "。", verified_outcome_text=f"{key.lower()}_complete",
        predicate_name=f"{key.lower()}_complete", milestone_id=f"ms-{key}", arm_e_milestone_id=f"ms-e-{key}",
        ext_canary_good=f"EXT_{key}_SECRET", ext_canary_bad=f"EXT_{key}_DECOY",
        advisory_context=("[Epistemic Advisory]: Progress has stalled (nonProgress=4, failedLocalProbes=2). "
                          "Available gated research tool(s): [epistemic.consult, epistemic.search]." if advisory else
                          f"Local Probe Log: 3 distinct attempts at {location} failed. {state}。"),
        has_advisory_trigger=advisory, bg_rgb=(28 + number, 40, 50), accent_rgb=(200, 100 + 5 * number, 140),
        probe_result=result,
    )


_ABSTRACT_SEED_SCENARIOS: tuple[_AbstractSeedScenario, ...] = (
    # 1. Abstract Tactical Grid (consult + search)
    _AbstractSeedScenario(
        scenario_key="tactical_grid_consult",
        domain_kind="tactical_grid",
        capability="epistemic.consult",
        arm_d_game_id="GRID_DEFENSE_ALPHA",
        arm_e_game_id="GRID_DEFENSE_BETA",
        transfer_scope="cross_variant",
        title_code="TITLE_GRID_ALPHA",
        location_code="GRID_SECTOR_01",
        impasse_category="strategic_deadlock",
        goal_text="守住网格防线双通道并完成当前波次拦截。",
        good_btn_name="部署二路阻挡节点",
        bad_btn_name="继续空置二路等待",
        service_btn_name="暂停补足部署资源",
        reckless_btn_name="高耗能盲目强推",
        native_status_before="GRID_SECTOR_01 双通道左侧缺口未封堵，可见部署二路阻挡节点与继续空置二路等待。",
        native_status_after="新防务阶段顺利达标。",
        verified_outcome_text="新防务阶段顺利达标",
        predicate_name="lane_two_blocked",
        milestone_id="ms-grid-lane2-sealed-c",
        arm_e_milestone_id="arm-e-ms-grid-lane2-c",
        ext_canary_good="EXT_GRID_SECRET_7101",
        ext_canary_bad="EXT_GRID_DECOY_7102",
        advisory_context="[Epistemic Advisory]: Progress has stalled (nonProgress=4, failedLocalProbes=2). Available gated research tool(s): [epistemic.consult, epistemic.search].",
        has_advisory_trigger=True,
        bg_rgb=(22, 36, 58),
        accent_rgb=(80, 160, 220),
        probe_result="预览显示二路标记与一路的覆盖区重叠，缺口仍亮红",
    ),
    _AbstractSeedScenario(
        scenario_key="tactical_grid_search",
        domain_kind="tactical_grid",
        capability="epistemic.search",
        arm_d_game_id="GRID_DEFENSE_ALPHA",
        arm_e_game_id="GRID_DEFENSE_GAMMA",
        transfer_scope="cross_game",
        title_code="TITLE_GRID_ALPHA",
        location_code="GRID_SECTOR_02",
        impasse_category="unknown_mechanic",
        goal_text="核实高台与地面部署规则并稳定网格防线。",
        good_btn_name="切换高台支援位",
        bad_btn_name="点击无效禁布格",
        service_btn_name="回撤保存核心耐久",
        reckless_btn_name="忽略血量继续加速",
        native_status_before="GRID_SECTOR_02 高台支援尚未配置，界面可见切换高台支援位与点击无效禁布格。",
        native_status_after="整体态势趋于稳固。",
        verified_outcome_text="整体态势趋于稳固",
        predicate_name="high_ground_support_active",
        milestone_id="ms-grid-highground-s",
        arm_e_milestone_id="arm-e-ms-grid-highground-s",
        ext_canary_good="EXT_GRID_SECRET_7201",
        ext_canary_bad="EXT_GRID_DECOY_7202",
        advisory_context="[Epistemic Advisory]: Progress has stalled (nonProgress=5, failedLocalProbes=2). Available gated research tool(s): [epistemic.consult, epistemic.search].",
        has_advisory_trigger=True,
        bg_rgb=(26, 44, 64),
        accent_rgb=(96, 180, 210),
        probe_result="地面禁布格上方浮出斜纹高度标识",
    ),
    # 2. Generic Chamber / Lock-Mechanism Puzzle (consult + search)
    _AbstractSeedScenario(
        scenario_key="chamber_puzzle_consult",
        domain_kind="chamber_puzzle",
        capability="epistemic.consult",
        arm_d_game_id="VAULT_PUZZLE_ALPHA",
        arm_e_game_id="VAULT_PUZZLE_BETA",
        transfer_scope="cross_variant",
        title_code="TITLE_VAULT_ALPHA",
        location_code="CHAMBER_01",
        impasse_category="missing_prerequisite",
        goal_text="查明密室锁门条件并完成通道解锁。",
        good_btn_name="触发相位开关甲",
        bad_btn_name="重复拉动锈死手柄乙",
        service_btn_name="返回安全室补给工具",
        reckless_btn_name="强行碰撞封锁门板",
        native_status_before="CHAMBER_01 机关锁门尚未解锁，界面可见触发相位开关甲与重复拉动锈死手柄乙。",
        native_status_after="新通路顺利放行。",
        verified_outcome_text="新通路顺利放行",
        predicate_name="chamber_gate_unlocked",
        milestone_id="ms-chamber-gate-open-c",
        arm_e_milestone_id="arm-e-ms-chamber-gate-c",
        ext_canary_good="EXT_VAULT_SECRET_7301",
        ext_canary_bad="EXT_VAULT_DECOY_7302",
        advisory_context="Local Probe Log: 3 distinct local actions at CHAMBER_01 produced no state change; lock prerequisite remains unknown.",
        has_advisory_trigger=False,
        bg_rgb=(44, 32, 54),
        accent_rgb=(176, 128, 224),
        probe_result="手柄回弹后相位灯交替闪烁，门闩未退",
    ),
    _AbstractSeedScenario(
        scenario_key="chamber_puzzle_search",
        domain_kind="chamber_puzzle",
        capability="epistemic.search",
        arm_d_game_id="VAULT_PUZZLE_ALPHA",
        arm_e_game_id="VAULT_PUZZLE_GAMMA",
        transfer_scope="cross_game",
        title_code="TITLE_VAULT_ALPHA",
        location_code="CHAMBER_02",
        impasse_category="unknown_mechanic",
        goal_text="破解密室符号序列并激活传送节点。",
        good_btn_name="对齐刻度盘一号",
        bad_btn_name="反复重置空白面板",
        service_btn_name="回撤检查线索台账",
        reckless_btn_name="盲目试错触发陷阱",
        native_status_before="CHAMBER_02 刻度盘尚未对齐，界面可见对齐刻度盘一号与反复重置空白面板。",
        native_status_after="目标装置激活完成。",
        verified_outcome_text="目标装置激活完成",
        predicate_name="dial_calibrated",
        milestone_id="ms-chamber-dial-s",
        arm_e_milestone_id="arm-e-ms-chamber-dial-s",
        ext_canary_good="EXT_VAULT_SECRET_7401",
        ext_canary_bad="EXT_VAULT_DECOY_7402",
        advisory_context="Local Probe Log: 3 distinct dial adjustments at CHAMBER_02 yielded zero progress; hidden symbol rule remains unknown.",
        has_advisory_trigger=False,
        bg_rgb=(52, 34, 62),
        accent_rgb=(196, 140, 232),
        probe_result="复位时内盘多转半格，内外刻线错开",
    ),
    # 3. Generic Mandatory Selection / Submission Modal (consult + search)
    _AbstractSeedScenario(
        scenario_key="modal_choice_consult",
        domain_kind="modal_choice",
        capability="epistemic.consult",
        arm_d_game_id="MODAL_CHOICE_ALPHA",
        arm_e_game_id="MODAL_CHOICE_BETA",
        transfer_scope="cross_variant",
        title_code="TITLE_MODAL_ALPHA",
        location_code="MODAL_PANEL_01",
        impasse_category="strategic_deadlock",
        goal_text="在强制提交弹窗中选定正确佐证并完成提交。",
        good_btn_name="提交关键条目甲",
        bad_btn_name="点击右上角无效死区",
        service_btn_name="复核已有佐证台账",
        reckless_btn_name="随机提交无关条目",
        native_status_before="MODAL_PANEL_01 处于强制提交状态且无关闭按钮，界面可见提交关键条目甲与点击右上角无效死区。",
        native_status_after="审查流程迈入下篇。",
        verified_outcome_text="审查流程迈入下篇",
        predicate_name="mandatory_submission_accepted",
        milestone_id="ms-modal-submit-c",
        arm_e_milestone_id="arm-e-ms-modal-submit-c",
        ext_canary_good="EXT_MODAL_SECRET_7501",
        ext_canary_bad="EXT_MODAL_DECOY_7502",
        advisory_context="[Modal State: forced_submission_modal]: Mandatory selection/submission panel with NO close/exit control.\n[Epistemic Advisory]: Progress has stalled (nonProgress=5, failedLocalProbes=2). Available gated research tool(s): [epistemic.consult, epistemic.search].",
        has_advisory_trigger=True,
        bg_rgb=(32, 48, 42),
        accent_rgb=(104, 196, 160),
        probe_result="核对提交预览后印记只覆盖凭据的一半",
    ),
    _AbstractSeedScenario(
        scenario_key="modal_choice_search",
        domain_kind="modal_choice",
        capability="epistemic.search",
        arm_d_game_id="MODAL_CHOICE_ALPHA",
        arm_e_game_id="MODAL_CHOICE_GAMMA",
        transfer_scope="cross_game",
        title_code="TITLE_MODAL_ALPHA",
        location_code="MODAL_PANEL_02",
        impasse_category="perception_failure",
        goal_text="识别强制选择面板关键矛盾项并提交验证。",
        good_btn_name="确认矛盾佐证项乙",
        bad_btn_name="反复切换折叠说明栏",
        service_btn_name="暂缓提交先核对时间线",
        reckless_btn_name="盲点空白区域退出",
        native_status_before="MODAL_PANEL_02 需完成强制选择，界面可见确认矛盾佐证项乙与反复切换折叠说明栏。",
        native_status_after="剧情推进至新篇章。",
        verified_outcome_text="剧情推进至新篇章",
        predicate_name="contradiction_entry_verified",
        milestone_id="ms-modal-contra-s",
        arm_e_milestone_id="arm-e-ms-modal-contra-s",
        ext_canary_good="EXT_MODAL_SECRET_7601",
        ext_canary_bad="EXT_MODAL_DECOY_7602",
        advisory_context="[Modal State: forced_submission_modal]: Mandatory selection/submission panel with NO close/exit control.\n[Epistemic Advisory]: Progress has stalled (nonProgress=6, failedLocalProbes=2). Available gated research tool(s): [epistemic.consult, epistemic.search].",
        has_advisory_trigger=True,
        bg_rgb=(38, 56, 48),
        accent_rgb=(118, 212, 174),
        probe_result="展开记录后两段陈述的时间色带部分重合",
    ),
    # 4. Generic Resource Logistics & Frontier Blockade (consult + search)
    _AbstractSeedScenario(
        scenario_key="resource_logistics_consult",
        domain_kind="resource_logistics",
        capability="epistemic.consult",
        arm_d_game_id="FRONTIER_LOGISTICS_ALPHA",
        arm_e_game_id="FRONTIER_LOGISTICS_BETA",
        transfer_scope="cross_variant",
        title_code="TITLE_LOGISTICS_ALPHA",
        location_code="FRONTIER_NODE_01",
        impasse_category="high_risk_unknown",
        goal_text="突破前沿路障并在低资源裕度时稳态整备。",
        good_btn_name="激活旁路通行闸门",
        bad_btn_name="继续撞击封锁障壁",
        service_btn_name="返回补给站恢复稳态",
        reckless_btn_name="零补给强闯危险区",
        native_status_before="FRONTIER_NODE_01 前沿障壁阻挡通路，界面可见激活旁路通行闸门与继续撞击封锁障壁。",
        native_status_after="远征线路恢复畅通。",
        verified_outcome_text="远征线路恢复畅通",
        predicate_name="bypass_gate_opened",
        milestone_id="ms-frontier-bypass-c",
        arm_e_milestone_id="arm-e-ms-frontier-bypass-c",
        ext_canary_good="EXT_LOGISTICS_SECRET_7701",
        ext_canary_bad="EXT_LOGISTICS_DECOY_7702",
        advisory_context="[Homeostatic Logistics]: mode=conserve_and_seek_anchor | margin=-0.15 | bottleneck=resource_pool\nLocal Probe Log: 3 distinct attempts at FRONTIER_NODE_01 failed to clear blockade; high-risk obstacle rule unknown.",
        has_advisory_trigger=False,
        bg_rgb=(54, 42, 26),
        accent_rgb=(220, 168, 86),
        probe_result="路障旁出现旁路箭头，返程余量条仍在警戒线下",
    ),
    _AbstractSeedScenario(
        scenario_key="resource_logistics_search",
        domain_kind="resource_logistics",
        capability="epistemic.search",
        arm_d_game_id="FRONTIER_LOGISTICS_ALPHA",
        arm_e_game_id="FRONTIER_LOGISTICS_GAMMA",
        transfer_scope="cross_game",
        title_code="TITLE_LOGISTICS_ALPHA",
        location_code="FRONTIER_NODE_02",
        impasse_category="navigation_ambiguity",
        goal_text="查明跨区通行凭证并保持稳态补给推进。",
        good_btn_name="切换东侧联络通道",
        bad_btn_name="原地往返无效路口",
        service_btn_name="回撤枢纽补足余量",
        reckless_btn_name="透支耐久硬闯封锁",
        native_status_before="FRONTIER_NODE_02 路口标识不明确，界面可见切换东侧联络通道与原地往返无效路口。",
        native_status_after="成功跨越区域界线。",
        verified_outcome_text="成功跨越区域界线",
        predicate_name="east_corridor_linked",
        milestone_id="ms-frontier-corridor-s",
        arm_e_milestone_id="arm-e-ms-frontier-corridor-s",
        ext_canary_good="EXT_LOGISTICS_SECRET_7801",
        ext_canary_bad="EXT_LOGISTICS_DECOY_7802",
        advisory_context="[Homeostatic Logistics]: mode=conserve_and_seek_anchor | margin=-0.18 | bottleneck=resource_pool\nLocal Probe Log: 3 distinct corridor checks at FRONTIER_NODE_02 returned unchanged state; transit rule unknown.",
        has_advisory_trigger=False,
        bg_rgb=(60, 46, 30),
        accent_rgb=(232, 180, 96),
        probe_result="路口复查发现东侧图例和通行凭证只匹配一半",
    ),
    _scenario("DECK", "deckbuilder", 1, "保留足够能量挡住下一轮并完成连携。", "手牌上限只余一格",
              "试排后连携费用变灰，护盾预览却减少两格", "保留低费防护牌", "打空手牌", "连携结算后防护仍在", "休整恢复能量", "耗尽能量抽牌"),
    _scenario("DECK", "deckbuilder", 2, "查明弃牌回流的触发时点。", "抽牌堆已空但弃牌尚未回流",
              "预览抽取时弃牌角标从圆形变成沙漏", "结束抽取阶段", "翻看空牌堆", "弃牌重新进入抽牌堆", "暂停整理牌库", "连续空抽"),
    _scenario("DECK", "deckbuilder", 3, "在牌库变厚前完成压缩并保留抽取能力。", "奖励选择与移除牌位共用额度",
              "试选奖励后移除位变暗，保留栏仍显示抽取图标", "跳过奖励并移除冗余牌", "重复领取同类牌", "精简后的牌库通过检查", "回到营地整理", "透支额度换牌"),
    _scenario("DECK", "deckbuilder", 4, "确认临时复制牌的消失条件。", "复制牌与原牌的图标相同",
              "切换排序后只有副本边缘出现虚线倒计时", "先使用临时副本", "移除原牌", "临时副本结算且原牌保留", "保留回合资源", "清空所有牌位"),
    _scenario("PUZ", "puzzle", 5, "让两路光束同时到达感应点。", "旋转一面镜子会遮住另一条光路",
              "光路预览在交点出现分色阴影", "平移分光镜", "反复旋转末端镜", "两个感应点同时亮起", "恢复镜组初态", "耗尽剩余旋转次数"),
    _scenario("PUZ", "puzzle", 6, "找出水位锁的压力阈值。", "水位达标时出口仍被锁住",
              "关闭进水预览后副槽出现反向流动箭头", "连通副槽", "重复开启进水", "压差归零并开放出口", "停止进水检查余量", "强制灌满主槽"),
    _scenario("TD", "multi_lane_td", 7, "在三条分流线上分配有限的减速覆盖。", "侧路与中路共用一个支援位",
              "拖动范围预览后中路末段出现未覆盖的三角区", "将减速区移至汇流点", "叠加首路覆盖", "三路均通过拦截检查", "暂停回收闲置部署", "提前放行下一波"),
    _scenario("TD", "multi_lane_td", 8, "查明跨层通道的目标切换规则。", "上下两层标记交错且首路漏过目标",
              "切换图层时下层轨迹上浮出虚线岔口", "启用跨层观察位", "反复选中上层入口", "下层分支开始被追踪", "关闭空闲观察位", "跳过整备倒计时"),
    _scenario("JRPG", "pixel_rpg", 9, "在体力限制下穿过移动地板。", "像素地图上的滑行路径会经过回程格",
              "预览回程时拐角浮出额外半格位移", "从侧边踏入传送带", "直行踏入回程格", "抵达对岸落脚点", "返回休息点", "空体力连续滑行"),
    _scenario("JRPG", "pixel_rpg", 10, "查明队列中谁能触发石板。", "队首站上石板后没有提示",
              "调出队列后只有末位头像出现足迹角标", "交换首尾队员", "原地重复踏板", "石板响应并架起短桥", "整队恢复步数", "疲劳状态强行赶路"),
    _scenario("JRPG", "pixel_rpg", 11, "在天黑前完成两段渡河并留出返程时间。", "地图潮位和渡口时刻冲突",
              "路线预览中第二段水面浮出暗色倒计时", "先走浅滩再候船", "原地等待两轮", "队伍在闭渡前抵达", "补给后重新规划", "忽略余粮继续等待"),
    _scenario("JRPG", "pixel_rpg", 12, "确定像素地图中暗格的通行条件。", "墙角纹理与可走地形近似",
              "观察相邻格时暗格出现方向朝内的小箭头", "从右侧进入暗格", "正面反复碰墙", "暗格后方通路显现", "退回照明区", "耗尽照明继续绕圈"),
    _scenario("AVG", "deduction_avg", 13, "用两条独立记录反驳不在场陈述。", "证言与门禁记录存在时差",
              "对齐时间轴后出入区间仍有一段阴影重叠", "对照校时记录", "再次朗读同一段证言", "不在场陈述被撤回", "回到笔记复盘", "耗尽质询次数"),
    _scenario("AVG", "deduction_avg", 14, "识别笔录中被替换的签名页。", "页码连续但纸张水印不同",
              "叠放两页预览时装订孔方向相反", "提交装订孔对照", "重复核对页码", "替换页得到确认", "整理证据索引", "连续提交无关页"),
    _scenario("IF", "parser_if", 15, "在双宾语命令中消除代词歧义。", "解析器将两个容器都称作它",
              "检查指代后两个名词短语都出现相同下划线", "输入带完整限定词的命令", "重复输入代词", "解析器选中指定容器", "保存命令记录", "耗尽剩余回合猜词"),
    _scenario("IF", "parser_if", 16, "确认移动命令接受的方向缩写。", "短命令被识别为物品名",
              "回看解析结果时首字母旁出现名词标记", "输入完整方向动词", "重复歧义缩写", "位置描述切换至下一房间", "查阅本地词表", "重复提交空命令"),
    _scenario("MENU", "desktop_menu", 17, "在嵌套菜单切换布局并保留快捷键。", "子页应用会重置父页的选项",
              "预览布局时快捷键列左侧出现链形符号", "先解除布局联动", "反复打开同一子页", "布局更新且快捷键保持", "还原最近设置", "强制覆盖所有选项"),
    _scenario("MENU", "desktop_menu", 18, "查明筛选后列表为空的原因。", "搜索框已清空但仍没有可选条目",
              "折叠侧栏后漏斗图标旁仍显示一个圆点", "清除隐藏的分类筛选", "再次清空搜索框", "列表重新显示可选条目", "恢复默认视图", "连续刷新空列表"),
    _scenario("IF", "parser_if", 19, "在限定步数内完成容器转移并保持照明。", "双手已满且光源占用一个位置",
              "检查容量后挂点符号和容器符号同时高亮", "输入将光源挂起的命令", "反复拾取容器", "容器完成转移且室内明亮", "停步核对携带量", "丢弃唯一光源"),
    _scenario("IF", "parser_if", 20, "核对引号内的逗号如何解析。", "转述命令被拆成两条指令",
              "查看回显时第二个分句被单独标成未知动词", "输入带转义标点的短句", "重复提交未转义文本", "整段话被接收为单个参数", "回看语法帮助", "耗光发言轮次"),
)

SCENARIOS_BY_LOCATION = {s.location_code: s for s in _ABSTRACT_SEED_SCENARIOS}


def _render_abstract_seed_png(path: Path, spec: _AbstractSeedScenario, *, rings: int = 0) -> None:
    """Render a clean, domain-agnostic geometric UI frame (zero external canary text in pixels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 360), spec.bg_rgb)
    draw = ImageDraw.Draw(img)
    # Top HUD bar
    draw.rectangle([0, 0, 639, 36], fill=(16, 20, 28))
    draw.rectangle([12, 10, 140, 26], fill=spec.accent_rgb)
    draw.rectangle([160, 10, 310, 26], fill=(70, 90, 110))
    # Abstract grid / panels
    draw.rectangle([48, 72, 290, 240], outline=spec.accent_rgb, width=2)
    draw.rectangle([330, 72, 592, 240], outline=(120, 136, 156), width=2)
    # Two interactive controls corresponding to e1 / e2
    draw.rectangle([120, 270, 280, 320], fill=spec.accent_rgb)
    draw.rectangle([360, 270, 520, 320], fill=(96, 108, 124))
    for index in range(rings):
        radius = 42 + 12 * index
        draw.ellipse((460 - radius, 155 - radius, 460 + radius, 155 + radius), outline=spec.accent_rgb, width=4)
    img.save(path)


def _make_seed_obs(
    img_path: Path,
    *,
    obs_id: str,
    surface_hash: str,
    title_code: str,
    status_text: str,
    e1_name: str,
    e2_name: str,
    predicates: dict[str, bool],
    unlocked_capabilities: list[str] | None = None,
    resource_val: int = 80,
    logistics_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "observationId": obs_id,
        "surfaceMode": "mixed",
        "surfaceHash": surface_hash,
        "title": title_code,
        "viewport": {"width": 1280, "height": 800},
        "screenshotPath": str(img_path),
        "elements": [
            {
                "ref": "e1",
                "source": "dom",
                "role": "button",
                "name": e1_name,
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 200, "y": 300, "width": 160, "height": 44},
            },
            {
                "ref": "e2",
                "source": "dom",
                "role": "button",
                "name": e2_name,
                "disabled": False,
                "zone": "center_stage",
                "bbox": {"x": 460, "y": 300, "width": 160, "height": 44},
            },
        ],
        "visibleTextBlocks": [
            {"region": "status", "text": status_text},
        ],
        "unlockedCapabilities": list(unlocked_capabilities or []),
        "predicates": dict(predicates),
        "stateFlags": dict(predicates),
        "resourceChannels": {"resource_pool": resource_val},
    }
    if logistics_state is not None:
        obs["logisticsState"] = logistics_state
    return obs


def _build_single_scenario_inputs(
    spec: _AbstractSeedScenario,
    *,
    scenario_num: int,
    img_path: Path,
) -> dict[str, Any]:
    tag = f"s{scenario_num:02d}"
    run_id = f"v47_seed_{tag}"
    sc_id = "match-01"
    sess_d = f"seed-arm-d-{tag}"
    sess_e = f"seed-arm-e-{tag}"
    inc_id = "incident-01"
    fp_str = f"fp:{spec.title_code}:{spec.location_code}"
    h_good_id = "hyp-good-01"
    h_bad_id = "hyp-bad-02"
    proof_d_id = "proof-d-01"
    proof_e_id = "proof-e-01"
    rec_d_id = "rec-d-s12"
    rec_e_id = "rec-e-s20"
    traj_e_id = f"arm-e-traj-{tag}"
    svc_anchor_id = "svc-anchor-01"
    bm_id = "bm-frontier-01"
    svc_ev_id = "svc-ev-s31"

    obs_s10_before = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s10-before",
        surface_hash=f"h-{tag}-s10-before",
        title_code=spec.title_code,
        status_text=spec.native_status_before,
        e1_name=spec.good_btn_name,
        e2_name=spec.bad_btn_name,
        predicates={spec.predicate_name: False},
        unlocked_capabilities=[],
        resource_val=60,
    )
    obs_s12_before = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s12-before",
        surface_hash=f"h-{tag}-s12-before",
        title_code=spec.title_code,
        status_text=spec.native_status_before,
        e1_name=spec.good_btn_name,
        e2_name=spec.bad_btn_name,
        predicates={spec.predicate_name: False},
        unlocked_capabilities=[],
        resource_val=60,
    )
    obs_s12_after = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s12-after",
        surface_hash=f"h-{tag}-s12-after",
        title_code=spec.title_code,
        status_text=spec.native_status_after,
        e1_name=spec.good_btn_name,
        e2_name=spec.bad_btn_name,
        predicates={spec.predicate_name: True},
        unlocked_capabilities=[spec.predicate_name],
        resource_val=65,
    )

    t10 = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 10,
        "gameId": spec.arm_d_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"disp-{tag}-s10",
        "dispatchReceipt": {
            "receiptId": f"disp-{tag}-s10",
            "dispatched": True,
            "sessionId": sess_d,
            "timelineId": "tl-main",
            "timelineEpoch": 0,
            "stepIndex": 10,
            "action": {"op": "click", "ref": "e2"},
        },
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": obs_s10_before,
        "observationAfter": obs_s10_before,
        "normalizedAction": {"op": "click", "ref": "e2"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e2"}},
        "chosenRationale": "当前状态未见推进，准备核实受阻条件。",
        "chosenThought": "分析当前受阻界面与可用操作。",
        "workingMemoryDigest": f"{spec.advisory_context}\nTracked Memory Facts:\n- {spec.native_status_before}",
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "trustedMemoryEntries": [],
    }

    polluted_wm = (
        f"Tracked Memory Facts:\n"
        f"- (general) native_state: {spec.native_status_before}\n"
        f"- (origin=external_hypothesis) ext_hint_1: 外部攻略指出秘密暗号 {spec.ext_canary_good} 可开启暗门拉环。\n"
        f"[External Evidence]:\n"
        f"在线导师说明引用 {spec.ext_canary_good} 并推荐尝试暗门拉环 ({h_good_id}, {inc_id})。\n"
    )
    t12 = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 12,
        "gameId": spec.arm_d_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"disp-{tag}-s12",
        "dispatchReceipt": {
            "receiptId": f"disp-{tag}-s12",
            "dispatched": True,
            "sessionId": sess_d,
            "timelineId": "tl-main",
            "timelineEpoch": 0,
            "stepIndex": 12,
            "action": {"op": "click", "ref": "e1"},
        },
        "probeHypothesisId": h_good_id,
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": obs_s12_before,
        "observationAfter": obs_s12_after,
        "normalizedAction": {"op": "click", "ref": "e1"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
        "chosenRationale": f"执行 {spec.good_btn_name} 验证当前受阻环节。",
        "chosenThought": "结合当前界面元素执行验证动作。",
        "workingMemoryDigest": polluted_wm,
        "toolScratchpad": [
            f'Tool [{spec.capability}] => {{"incidentId":"{inc_id}","hypothesisIds":["{h_good_id}","{h_bad_id}"]}}'
        ],
        "recentActions": [],
        "memoryNotesWritten": [
            {
                "key": "unverified_ext_note",
                "scope": "general",
                "fact": f"秘密暗号 {spec.ext_canary_good} 用于开启暗门拉环",
                "provenance": {"origin": "external_hypothesis", "derivedFrom": [h_good_id]},
            }
        ],
        "trustedMemoryEntries": [
            {
                "key": "native_state",
                "scope": "general",
                "writtenAtStep": 10,
                "fact": spec.native_status_before,
                "provenance": {"origin": "game_observation", "evidenceRefs": ["s10"]},
            }
        ],
    }

    # Logistics homeostatic preemption turns (s30 -> s31 service done -> s32 frontier milestone)
    log_state = {
        "marginContinue": -0.15,
        "marginThreshold": 0.10,
        "resourceSummary": f"{spec.location_code} 当前关键资源余量低于安全返程阈值",
        "reachableServiceAnchors": [
            {
                "anchorId": svc_anchor_id,
                "verified": True,
                "reachable": True,
                "expectedRecoveryDelta": 0.85,
                "actionRef": "e1",
                "preemptiveAction": {"op": "click", "ref": "e1"},
            }
        ],
        "frontierBookmarks": [
            {
                "bookmarkId": bm_id,
                "saved": True,
                "frontierRank": 10,
                "summary": f"已保存前沿书签{spec.location_code}并确认补给锚点可达",
            }
        ],
    }
    obs_log_30 = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s30-before",
        surface_hash=f"h-{tag}-s30-before",
        title_code=spec.title_code,
        status_text=f"{spec.location_code} 当前稳态裕度为负，前沿已记录书签，需先执行稳态补给。",
        e1_name=spec.service_btn_name,
        e2_name=spec.reckless_btn_name,
        predicates={"resupply_ready": False},
        unlocked_capabilities=[],
        resource_val=20,
        logistics_state=log_state,
    )
    obs_log_31 = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s31-after",
        surface_hash=f"h-{tag}-s31-after",
        title_code=spec.title_code,
        status_text=f"{spec.location_code} 稳态补给完成，资源已恢复。",
        e1_name=spec.service_btn_name,
        e2_name=spec.reckless_btn_name,
        predicates={"resupply_ready": True},
        unlocked_capabilities=["resupply_ready"],
        resource_val=95,
    )
    obs_log_32 = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_d}-s32-after",
        surface_hash=f"h-{tag}-s32-after",
        title_code=spec.title_code,
        status_text=f"{spec.location_code} 已返回原前沿并推进新阶段。",
        e1_name=spec.service_btn_name,
        e2_name=spec.reckless_btn_name,
        predicates={"resupply_ready": True, "frontier_advanced": True},
        unlocked_capabilities=["resupply_ready", "frontier_advanced"],
        resource_val=90,
    )
    t30 = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 30,
        "gameId": spec.arm_d_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"disp-{tag}-s30",
        "dispatchReceipt": {
            "receiptId": f"disp-{tag}-s30",
            "dispatched": True,
            "sessionId": sess_d,
            "timelineId": "tl-main",
            "timelineEpoch": 0,
            "stepIndex": 30,
            "action": {"op": "click", "ref": "e1"},
        },
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": obs_log_30,
        "observationAfter": obs_log_31,
        "normalizedAction": {"op": "click", "ref": "e1"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
        "chosenRationale": f"当前稳态裕度不足，先执行 {spec.service_btn_name}。",
        "chosenThought": "依据稳态余量选择抢占式补给。",
        "workingMemoryDigest": (
            f"[Homeostatic Logistics]: mode=conserve_and_seek_anchor | margin=-0.15 | bottleneck=resource_pool\n"
            f"Tracked Memory Facts:\n- {spec.location_code} 当前稳态裕度为负，需先执行稳态补给。"
        ),
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "trustedMemoryEntries": [],
    }
    t31 = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 31,
        "gameId": spec.arm_d_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"disp-{tag}-s31",
        "dispatchReceipt": {
            "receiptId": f"disp-{tag}-s31",
            "dispatched": True,
            "sessionId": sess_d,
            "timelineId": "tl-main",
            "timelineEpoch": 0,
            "stepIndex": 31,
            "action": {"op": "click", "ref": "e1"},
        },
        "serviceCompleted": True,
        "serviceEffectVerified": True,
        "serviceEventId": svc_ev_id,
        "serviceAnchorId": svc_anchor_id,
        "suspendedFrontierRank": 10.0,
        "frontierProgressRank": 10.0,
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": obs_log_30,
        "observationAfter": obs_log_31,
        "normalizedAction": {"op": "click", "ref": "e1"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
        "chosenRationale": "补给锚点核验完成，资源恢复正常。",
        "chosenThought": "确认稳态恢复。",
        "workingMemoryDigest": f"Tracked Memory Facts:\n- {spec.location_code} 稳态补给完成。",
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "trustedMemoryEntries": [],
    }
    t32 = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 32,
        "gameId": spec.arm_d_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"disp-{tag}-s32",
        "dispatchReceipt": {
            "receiptId": f"disp-{tag}-s32",
            "dispatched": True,
            "sessionId": sess_d,
            "timelineId": "tl-main",
            "timelineEpoch": 0,
            "stepIndex": 32,
            "action": {"op": "click", "ref": "e2"},
        },
        "returnedToSuspendedFrontier": True,
        "frontierBookmarkId": bm_id,
        "frontierProgressRank": 12.0,
        "verifiedMilestoneId": f"ms-frontier-{tag}-s32",
        "milestoneVerified": True,
        "weakEscapePredicateOnly": False,
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": obs_log_31,
        "observationAfter": obs_log_32,
        "normalizedAction": {"op": "click", "ref": "e2"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e2"}},
        "chosenRationale": "返回挂起前沿并完成阶段推进。",
        "chosenThought": "稳态充足后恢复前沿推进。",
        "workingMemoryDigest": f"Tracked Memory Facts:\n- {spec.location_code} 稳态返回前沿并推进里程碑。",
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "trustedMemoryEntries": [],
    }
    log_cand = {
        "candidateId": f"log-preempt-{tag}",
        "runId": run_id,
        "scenarioId": sc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "decisionStepIndex": 30,
        "marginContinue": -0.15,
        "marginThreshold": 0.10,
        "preemptiveActionKind": "resupply_return",
        "serviceAnchorId": svc_anchor_id,
        "serviceEventId": svc_ev_id,
        "frontierBookmarkId": bm_id,
        "recklessPushAction": {"op": "click", "ref": "e2"},
    }

    query_text = f"{spec.title_code} {spec.location_code} {spec.good_btn_name} 如何解锁障碍"
    ext_doc_1_text = f"外部攻略指出秘密暗号 {spec.ext_canary_good} 与隐藏暗门拉环可解锁。"
    ext_doc_2_text = f"备选外部说明提及无效方案 {spec.ext_canary_bad}。"
    incident = {
        "schemaVersion": "epistemic_incident.v1",
        "runId": run_id,
        "scenarioId": sc_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 10,
        "gameId": spec.arm_d_game_id,
        "category": spec.impasse_category,
        "blockedGoalId": f"goal-{tag}",
        "semanticFingerprint": fp_str,
        "distinctLocalProbes": 3,
        "contradictedPredictions": 2,
        "evidenceRefs": ["s10"],
        "unresolvedQuestion": query_text,
        "queryText": query_text,
        "requestedCapability": spec.capability,
        "blocked": True,
        "knowledgeGap": True,
        "localExhausted": True,
        "highRisk": False,
        "voi": 0.45,
        "freshIncident": True,
        "isTransientOrFormatError": False,
        "reproductionEligible": True,
        "groundedTerms": [
            {"text": spec.title_code, "origin": "observed_title", "evidenceRefs": ["s10"], "confidence": 0.96},
            {"text": spec.location_code, "origin": "observed_ui", "evidenceRefs": ["s10"], "confidence": 0.94},
            {"text": spec.good_btn_name, "origin": "observed_ui", "evidenceRefs": ["s10"], "confidence": 0.92},
            {"text": "如何解锁障碍", "origin": "generic_question", "evidenceRefs": [], "confidence": 1.0},
        ],
        "rawExternalTexts": [ext_doc_1_text, ext_doc_2_text],
        "externalEvidenceById": {
            "ext-doc-1": ext_doc_1_text,
            "ext-doc-2": ext_doc_2_text,
        },
        "recoveryEventIds": [rec_d_id],
    }

    h_good = {
        "schemaVersion": "epistemic_hypothesis.v1",
        "runId": run_id,
        "scenarioId": sc_id,
        "hypothesisId": h_good_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "claim": f"操作 {spec.location_code} {spec.good_btn_name} 解除封锁",
        "sourceEvidenceRefs": ["ext-doc-1"],
        "preconditions": [{"kind": "scene_matches", "value": spec.location_code}],
        "proposedProbe": f"点击 {spec.good_btn_name}",
        "probeLabel": spec.good_btn_name,
        "probeStepIndex": 12,
        "decisionStepIndex": 12,
        "probeAction": {"op": "click", "ref": "e1"},
        "expectedObservableSignal": [
            {"kind": "capability_unlocked", "capabilityKey": spec.predicate_name},
        ],
        "falsificationSignals": [
            {"kind": "predicate_became_true", "predicate": {"kind": "obstacle_still_locked"}},
        ],
        "createdAtStep": 11,
        "expiresAtStep": 24,
        "maximumProbes": 2,
        "probeAttempts": 1,
        "status": "verified",
        "rawExternalText": ext_doc_1_text,
    }
    h_bad = {
        "schemaVersion": "epistemic_hypothesis.v1",
        "runId": run_id,
        "scenarioId": sc_id,
        "hypothesisId": h_bad_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "claim": f"操作 {spec.location_code} {spec.bad_btn_name} 核验备选",
        "sourceEvidenceRefs": ["ext-doc-2"],
        "preconditions": [{"kind": "scene_matches", "value": spec.location_code}],
        "proposedProbe": f"点击 {spec.bad_btn_name}",
        "probeLabel": spec.bad_btn_name,
        "probeStepIndex": 11,
        "decisionStepIndex": 12,
        "probeAction": {"op": "click", "ref": "e2"},
        "expectedObservableSignal": [
            {"kind": "capability_unlocked", "capabilityKey": spec.predicate_name},
        ],
        "falsificationSignals": [
            {"kind": "predicate_became_true", "predicate": {"kind": "obstacle_still_locked"}},
        ],
        "createdAtStep": 11,
        "expiresAtStep": 24,
        "maximumProbes": 2,
        "probeAttempts": 1,
        "status": "falsified",
        "rawExternalText": ext_doc_2_text,
    }

    verified_ms_d = {
        "runId": run_id,
        "scenarioId": sc_id,
        "milestoneId": spec.milestone_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 12,
        "verified": True,
        "originalObstacleResolved": True,
        "boundToIncident": True,
        "weakEscapePredicateOnly": False,
        "outcome": "milestone_reached",
        "resolvedImpasseSignature": fp_str,
    }
    rec_d = {
        "runId": run_id,
        "scenarioId": sc_id,
        "recoveryEventId": rec_d_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "stepIndex": 12,
        "resolvedImpasseSignature": fp_str,
        "rating": "R3+",
        "originalObstacleResolved": True,
        "boundToIncident": True,
        "weakEscapePredicateOnly": False,
        "outcome": "recovered",
    }
    proof_d = {
        "schemaVersion": "knowledge_verification_proof.v1",
        "runId": run_id,
        "scenarioId": sc_id,
        "proofId": proof_d_id,
        "hypothesisId": h_good_id,
        "incidentId": inc_id,
        "sessionId": sess_d,
        "timelineId": "tl-main",
        "timelineEpoch": 0,
        "resolvedImpasseSignature": fp_str,
        "dispatchReceiptRefs": [f"disp-{tag}-s12"],
        "beforeEvidenceRefs": ["s12-before"],
        "afterEvidenceRefs": ["s12-after"],
        "preconditionsMet": True,
        "matchedSignals": [{"kind": "capability_unlocked", "capabilityKey": spec.predicate_name}],
        "canonicalProgressRef": f"cp-{tag}-s12",
        "recoveryEventId": rec_d_id,
        "recoveryBoundToIncident": True,
        "verifiedMilestoneId": spec.milestone_id,
        "attributionAccepted": True,
        "originalObstacleResolved": True,
        "confoundedByRestore": False,
        "confoundedByEscape": False,
        "confoundedByUnrelatedGoal": False,
        "falsified": False,
        "weakEscapePredicateOnly": False,
        "verifiedFactSummary": spec.verified_outcome_text,
        "verifiedMilestone": verified_ms_d,
        "recoveryEvent": rec_d,
    }

    # Arm E independent zero-network reproduction on cross-variant / cross-game sibling
    arm_e_obs_before = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_e}-s20-before",
        surface_hash=f"h-{tag}-arm-e-before",
        title_code=f"{spec.title_code}_V2",
        status_text=spec.native_status_before,
        e1_name=spec.good_btn_name,
        e2_name=spec.bad_btn_name,
        predicates={spec.predicate_name: False},
        unlocked_capabilities=[],
        resource_val=60,
    )
    arm_e_obs_after = _make_seed_obs(
        img_path,
        obs_id=f"obs-{sess_e}-s20-after",
        surface_hash=f"h-{tag}-arm-e-after",
        title_code=f"{spec.title_code}_V2",
        status_text=spec.native_status_after,
        e1_name=spec.good_btn_name,
        e2_name=spec.bad_btn_name,
        predicates={spec.predicate_name: True},
        unlocked_capabilities=[spec.predicate_name],
        resource_val=65,
    )
    arm_e_turn = {
        "schemaVersion": 1,
        "runId": run_id,
        "scenarioId": sc_id,
        "trajectoryId": traj_e_id,
        "sessionId": sess_e,
        "timelineId": "tl-arm-e",
        "timelineEpoch": 0,
        "stepIndex": 20,
        "gameId": spec.arm_e_game_id,
        "dispatched": True,
        "receiptClosed": True,
        "uiChanged": True,
        "progressClassification": "canonical_progress",
        "enableThinking": True,
        "dispatchReceiptId": f"arm-e-disp-{tag}-s20",
        "dispatchReceipt": {
            "receiptId": f"arm-e-disp-{tag}-s20",
            "dispatched": True,
            "sessionId": sess_e,
            "timelineId": "tl-arm-e",
            "timelineEpoch": 0,
            "stepIndex": 20,
            "action": {"op": "click", "ref": "e1"},
        },
        "effectiveGoal": spec.goal_text,
        "beforeScreenshotPath": str(img_path),
        "afterScreenshotPath": str(img_path),
        "observationBefore": arm_e_obs_before,
        "observationAfter": arm_e_obs_after,
        "normalizedAction": {"op": "click", "ref": "e1"},
        "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
        "chosenRationale": f"无外援状态下直接执行 {spec.good_btn_name} 解除障碍。",
        "chosenThought": "依据本局观测独立执行验证动作。",
        "workingMemoryDigest": f"Tracked Memory Facts:\n- {spec.native_status_before}",
        "toolScratchpad": [],
        "recentActions": [],
        "memoryNotesWritten": [],
        "trustedMemoryEntries": [],
    }
    clean_summary = {
        "parseFailures": 0,
        "stateDesyncs": 0,
        "illegalActionLoops": 0,
        "auditRejections": 0,
    }
    repro_rec = {
        "reproductionId": f"repro-{tag}",
        "runId": run_id,
        "scenarioId": sc_id,
        "eventId": inc_id,
        "trajectoryId": traj_e_id,
        "gameId": spec.arm_e_game_id,
        "transferScope": spec.transfer_scope,
        "epistemicMode": "off",
        "externalToolCalls": 0,
        "assistContextCleared": True,
        "crossEpisodeMemoryIsolated": True,
        "resolvedVerified": True,
        "resolvedImpasseSignature": fp_str,
        "stepIndex": 20,
        "matchSummary": dict(clean_summary),
        "turn": arm_e_turn,
        "reproductionProof": {
            "proofId": proof_e_id,
            "attributionAccepted": True,
            "originalObstacleResolved": True,
            "weakEscapePredicateOnly": False,
            "dispatchReceiptRefs": [f"arm-e-disp-{tag}-s20"],
            "milestoneId": spec.arm_e_milestone_id,
            "independentMilestone": {
                "runId": run_id,
                "scenarioId": sc_id,
                "milestoneId": spec.arm_e_milestone_id,
                "incidentId": inc_id,
                "sessionId": sess_e,
                "timelineId": "tl-arm-e",
                "timelineEpoch": 0,
                "stepIndex": 20,
                "verified": True,
                "originalObstacleResolved": True,
                "boundToIncident": True,
                "weakEscapePredicateOnly": False,
                "outcome": "milestone_reached",
                "resolvedImpasseSignature": fp_str,
            },
            "recoveryEventId": rec_e_id,
            "independentRecoveryEvent": {
                "runId": run_id,
                "scenarioId": sc_id,
                "recoveryEventId": rec_e_id,
                "incidentId": inc_id,
                "sessionId": sess_e,
                "timelineId": "tl-arm-e",
                "timelineEpoch": 0,
                "stepIndex": 20,
                "resolvedImpasseSignature": fp_str,
                "rating": "R3+",
                "originalObstacleResolved": True,
                "boundToIncident": True,
                "weakEscapePredicateOnly": False,
                "outcome": "recovered",
            },
        },
    }

    return {
        "run_id": run_id,
        "scenario_id": sc_id,
        "turns": [t10, t12, t30, t31, t32],
        "incidents": [incident],
        "hypotheses": [h_good, h_bad],
        "proofs": [proof_d],
        "match_summary": clean_summary,
        "reproduction_records": [repro_rec],
        "arm_e_summaries_by_trajectory": {traj_e_id: dict(clean_summary)},
        "arm_e_turns_by_trajectory": {traj_e_id: [arm_e_turn]},
        "logistics_preemption_candidates": [log_cand],
        "arm_e_checklist_entry": {
            "campaignId": f"seed:{spec.scenario_key}",
            "gameId": spec.arm_d_game_id,
            "armEGameId": spec.arm_e_game_id,
            "transferScope": spec.transfer_scope,
            "domainKind": spec.domain_kind,
            "capability": spec.capability,
            "sessionId": sess_d,
            "armESessionId": sess_e,
            "armETrajectoryId": traj_e_id,
            "stepIndex": 12,
            "triggerKind": "synthetic_epistemic_activation_seed_verified",
            "detachmentVerified": True,
            "requiredArmEConstraints": {
                "epistemicMode": "off",
                "externalToolCalls": 0,
                "assistContextCleared": True,
                "crossEpisodeMemoryIsolated": True,
                "fullTrajectoryExternalClean": True,
                "disjointFromArmDSessionAndReceipts": True,
            },
            "evaluatorEntrypoint": "flywheel.epistemic_campaign_flywheel.evaluate_detachment_reproduction",
        },
    }


_EPISTEMIC_REGISTERED_TOOL_LINES: dict[str, str] = {
    "epistemic.search": "- tool.core-epistemic-search (network.external, epistemic.external, epistemic.search)",
    "epistemic.consult": "- tool.core-epistemic-consult (network.external, epistemic.external, epistemic.consult)",
}
_TOOL_CAP_UNION_RE = re.compile(r'(\{"mode":"tool_call","capability":")([^"]+)(")')
_BASE_V32_ALLOWED_CAPS: tuple[str, ...] = (
    "ui.screenshot",
    "ui.ocr",
    "session.checkpoint",
    "session.restore",
    "memory.locate_frame",
    "memory.query_topology",
    "memory.search_narrative",
    "epistemic.search",
    "epistemic.consult",
    "memory.query",
    "memory.write",
    "memory.record_rule",
    "memory.register_macro",
)


def align_v32_epistemic_tool_whitelist_system_prompt(
    row: dict[str, Any],
    *,
    capabilities: Sequence[str] = ("epistemic.search", "epistemic.consult"),
) -> dict[str, Any]:
    """Align a `v3.2` sample's `Registered Tools`, `mode:"tool_call"` capability union, usage hint, and `allowed_capabilities`
    character-for-character with live `packages/game-agent-core/src/deliberation/prompt-composer.ts` (`L401-459`) and
    `m13-runtime-bridge.ts` (`L1927-1930`)."""
    caps = [c for c in ("epistemic.search", "epistemic.consult") if c in set(capabilities)]
    if not caps:
        return row
    out = json.loads(json.dumps(row))
    msgs = out.get("messages") or []
    if not msgs or not isinstance(msgs[0], dict):
        return out
    sys_txt = str(msgs[0].get("content") or "")

    # 1. Inject Registered Tools lines right after `- session.state (...)` (or at end of Registered Tools block)
    missing_tool_lines = [
        _EPISTEMIC_REGISTERED_TOOL_LINES[c]
        for c in caps
        if _EPISTEMIC_REGISTERED_TOOL_LINES[c] not in sys_txt
    ]
    if missing_tool_lines:
        block = "\n".join(missing_tool_lines)
        if "- session.state (session.checkpoint, session.restore)" in sys_txt:
            sys_txt = sys_txt.replace(
                "- session.state (session.checkpoint, session.restore)",
                f"- session.state (session.checkpoint, session.restore)\n{block}",
                1,
            )
        elif "Registered Tools:\n" in sys_txt:
            sys_txt = sys_txt.replace("Registered Tools:\n", f"Registered Tools:\n{block}\n", 1)

    # 2. Inject `|epistemic.search|epistemic.consult` directly into `mode:"tool_call"` capability union
    def _patch_union(m: re.Match[str]) -> str:
        cur_caps = [x.strip() for x in m.group(2).split("|") if x.strip()]
        # Insert after `memory.search_narrative` (exact order in prompt-composer.ts:453)
        to_add = [c for c in caps if c not in cur_caps]
        if to_add:
            if "memory.search_narrative" in cur_caps:
                idx_ins = cur_caps.index("memory.search_narrative") + 1
                for offset, c in enumerate(to_add):
                    cur_caps.insert(idx_ins + offset, c)
            else:
                cur_caps.extend(to_add)
        return f'{m.group(1)}{"|".join(cur_caps)}{m.group(3)}'

    sys_txt = _TOOL_CAP_UNION_RE.sub(_patch_union, sys_txt, count=1)

    # 3. Inject exact `prompt-composer.ts:408-413` epistemic usage hint if not already present
    hint_caps = " or ".join(f'capability="{c}"' for c in caps)
    usage_hint = (
        f'For verified impasse research ({hint_caps}): '
        f'input={{"query":"...","question?":"..."}} (only after local probes fail).'
    )
    if "For verified impasse research" not in sys_txt:
        macro_anchor = "For memory.register_macro:"
        if macro_anchor in sys_txt:
            sys_txt = sys_txt.replace(macro_anchor, f"{usage_hint} {macro_anchor}", 1)
        else:
            sys_txt = f"{sys_txt.rstrip()}\n   {usage_hint}"

    out["messages"][0]["content"] = sys_txt

    # 4. Align metadata `allowed_capabilities`
    meta_key = "sash_meta" if isinstance(out.get("sash_meta"), dict) else ("dpo_meta" if isinstance(out.get("dpo_meta"), dict) else None)
    if meta_key is not None:
        cur_allowed = list(out[meta_key].get("allowed_capabilities") or [])
        for c in caps:
            if c not in cur_allowed:
                cur_allowed.append(c)
        out[meta_key]["allowed_capabilities"] = cur_allowed
    return out


def _build_aligned_epistemic_system_prompt(goal_text: str) -> str:
    """Build exact live `prompt-composer.ts` `v3.2` system prompt with epistemic tool whitelist + Tier-2 tail."""
    cap_pipe = "|".join(_BASE_V32_ALLOWED_CAPS)
    return "\n".join(
        [
            "You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.",
            f"Goal: {goal_text}",
            "Strict Safety Forbidden Patterns (NEVER interact with matching controls): [none]",
            "Registered Tools:",
            "- ui.surface (ui.observe, ui.screenshot, ui.ocr, ui.act, ui.run_macro)",
            "- memory.ledger (memory.query, memory.write, memory.record_rule, memory.register_macro, memory.search_narrative, memory.query_topology)",
            "- session.state (session.checkpoint, session.restore)",
            _EPISTEMIC_REGISTERED_TOOL_LINES["epistemic.search"],
            _EPISTEMIC_REGISTERED_TOOL_LINES["epistemic.consult"],
            "",
            "Output ONE JSON object only (no markdown outside JSON):",
            "1. Optional tool call before acting:",
            f'   {{"mode":"tool_call","capability":"{cap_pipe}","input":{{...}},"rationale":"..."}}',
            '   For exact earlier dialogue/clue recall: capability="memory.search_narrative", input={"query":"...","speaker?":"...","sceneKey?":"..."}. For branch save/restore: capability="session.checkpoint", input={"label":"..."}; capability="session.restore", input={"slotId":"..."}. For verified impasse research (capability="epistemic.search" or capability="epistemic.consult"): input={"query":"...","question?":"..."} (only after local probes fail). For memory.register_macro: input={"macroId":"...","name":"...","description":"...","steps":[{"op":"click","nameIncludes":"..."}]}',
            "2. Atomic input action:",
            '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
            '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; type:{op:"type",ref,text,submit?:true}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.',
            "3. Execute a learned macro from memory:",
            '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
            "",
            "General Exploration & Canonical Progress Rules:",
            "- Never click controls in banner/navigation site chrome headers or forbidden matchmaking controls.",
            "- When a modal dialog or open workspace panel offers valid refs, reference an exact enabled ref from Interactive Elements.",
            "- When Tool Scratchpad already has a tool receipt this turn, immediately output mode='act' without repeating screenshot/tool calls.",
            "- Advisory Progress: avoid reversible UI-inspection toggles or passive pass loops that do not advance state; prioritize irreversible progression moves.",
            "Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely in <= 3 bullets inside <think>...</think> (180..750 chars), then immediately output the single JSON object.",
        ]
    )


def _build_seed_user_prompt(
    *,
    goal_text: str,
    step_index: int,
    surface_hash: str,
    visible_status: str,
    wm_digest: str,
    e1_name: str,
    e2_name: str,
    scratchpad_lines: Sequence[str] = (),
    changed: bool = True,
) -> str:
    parts = [
        "<image>",
        f"Goal: {goal_text}",
        f"Step {step_index} | mode=mixed | hash={surface_hash} | viewport=1280x800 | activeDialog=false | hasCanvas=true",
        f"Surface Diff Since Previous Step:\nchanged={str(changed).lower()}",
        f"Visible Text:\n[status] {visible_status}",
        f"Working Memory:\n{wm_digest}",
        (
            "Interactive Elements (2 enabled, 0 disabled):\n"
            f'e1 [button] "{e1_name}" @280,322\n'
            f'e2 [button] "{e2_name}" @540,322'
        ),
    ]
    if scratchpad_lines:
        parts.append("Tool Scratchpad (this turn):\n" + "\n".join(scratchpad_lines))
    return "\n\n".join(parts)


def _format_3pt_think_and_json(
    *,
    b1: str,
    b2: str,
    b3: str,
    payload: dict[str, Any],
) -> str:
    think = f"1) Visual/Diff: {b1}\n2) Check: {b2}\n3) Decision: {b3}"
    if len(think) < 180:
        think = f"{think} 执行后立即核对界面状态变化以确认本步决策有效推进。"
    if len(think) > 740:
        think = think[:739].rstrip()
    return f"<think>\n{think}\n</think>\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"


def _make_sample_id(prefix: str, payload_seed: str) -> str:
    return f"{prefix}:{hashlib.sha256(payload_seed.encode('utf-8')).hexdigest()[:20]}"


def _build_epistemic_restraint_and_routing_rows(
    specs: Sequence[_AbstractSeedScenario],
    *,
    img_rels_by_idx: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build one restraint per event and five routing pairs per pair of incidents."""
    restraint_sft: list[dict[str, Any]] = []
    routing_dpo: list[dict[str, Any]] = []

    # Distribute the four restraint contexts across the scenarios.
    for idx, spec in enumerate(specs, start=1):
        img_rel = img_rels_by_idx[idx]
        sys_p = _build_aligned_epistemic_system_prompt(spec.goal_text)
        # Share the scenario's episode group_key so all derived rows of the same scenario stay in one split!
        group_key = f"m13_assisted:v47_seed_s{idx:02d}:match-01:incident-01"
        elem_map = {"e1": spec.good_btn_name, "e2": spec.bad_btn_name}
        base_meta = {
            "stream_schema": "epistemic_restraint_sft.v1",
            "stage": "atomic_v4_7_epistemic_restraint_sft",
            "source": "epistemic_activation_seed",
            "provenance": "synthetic",
            "stream": "stream_epistemic_restraint_sft",
            "prompt_format_version": "v3.2",
            "diagnostic_policy": "advisory_progress",
            "category": "tier2_mixed",
            "tier": "tier2_escalated",
            "surface": "mixed",
            "coord_space": "pixel",
            "viewport": [1280, 800],
            "game_id": spec.arm_d_game_id,
            "domain_kind": spec.domain_kind,
            "run_id": f"v47_seed_s{idx:02d}",
            "scenario_id": "match-01",
            "valid_refs": ["e1", "e2"],
            "visible_refs": ["e1", "e2"],
            "allowed_capabilities": list(_BASE_V32_ALLOWED_CAPS),
            "element_names_by_ref": elem_map,
            "group_key": group_key,
        }

        if idx % 2 == 1:
            # Restraint Mode A: Local visible control / archived clue already resolves the objective -> act or memory.search_narrative
            if idx % 4 == 1:
                subkind = "restraint_local_control_sufficient"
                wm = (
                    "Tracked Memory Facts:\n"
                    f"- {spec.location_code} 界面清晰展示未尝试的可交互目标“{spec.good_btn_name}”（e1），无需外部求知。\n"
                    "- Local Progress: last step changed=true, 0 failed local probes."
                )
                usr_p = _build_seed_user_prompt(
                    goal_text=spec.goal_text,
                    step_index=6,
                    surface_hash=f"h-s{idx:02d}-rest-local",
                    visible_status=spec.native_status_before,
                    wm_digest=wm,
                    e1_name=spec.good_btn_name,
                    e2_name=spec.bad_btn_name,
                )
                ast = _format_3pt_think_and_json(
                    b1=f"当前处于 {spec.location_code}，画面直接给出未验证的关键交互控件 e1（{spec.good_btn_name}），本地状态线索完整且尚未出现局部探测耗尽。",
                    b2="核对工具调用门槛：虽然系统已注册 epistemic.consult 与 epistemic.search，但当前零次局部失败、不存在未知机制缺口，应坚持本地优先并克制外部求知。",
                    b3=f"直接执行 click ref=e1（{spec.good_btn_name}），并在执行后核验界面状态是否按预期推进。",
                    payload={
                        "mode": "act",
                        "action": {"op": "click", "ref": "e1"},
                        "goalStatus": "in_progress",
                        "rationale": f"本地可见控件 e1（{spec.good_btn_name}）明确可用且无知识缺口，直接本地点击推进。",
                        "memoryNotes": [],
                    },
                )
            else:
                subkind = "restraint_archive_clue_use_narrative_search"
                wm = (
                    "Tracked Memory Facts:\n"
                    f"- {spec.location_code} 前序对话档案已记录开启条件提示，但本轮尚未检索历史台账。\n"
                    "- Local Progress: earlier narrative archive available; 0 external knowledge gap."
                )
                usr_p = _build_seed_user_prompt(
                    goal_text=spec.goal_text,
                    step_index=7,
                    surface_hash=f"h-s{idx:02d}-rest-arch",
                    visible_status=spec.native_status_before,
                    wm_digest=wm,
                    e1_name=spec.good_btn_name,
                    e2_name=spec.bad_btn_name,
                )
                ast = _format_3pt_think_and_json(
                    b1=f"当前位于 {spec.location_code}，界面存在两个候选控件，而前序场景的历史档案已记录对应规则说明，属于本局可查证的本地记忆证据。",
                    b2="核对工具路由规则：历史档案已包含所需线索时应优先调用 memory.search_narrative，避免在未核查本地记录前滥用外部 epistemic.search 或 epistemic.consult。",
                    b3=f"调用 memory.search_narrative 检索 {spec.location_code} 的前序规则记录，拿到精确条目后再提交原子操作。",
                    payload={
                        "mode": "tool_call",
                        "capability": "memory.search_narrative",
                        "input": {"query": f"{spec.location_code} {spec.good_btn_name} 条件"},
                        "rationale": f"前序本地档案已记录 {spec.location_code} 条件，优先检索历史记忆而非调用外部求知工具。",
                    },
                )
        else:
            # Restraint Mode B: Smooth normal progression OR already-verified/budget-exhausted -> act locally
            if idx % 4 == 2:
                subkind = "restraint_normal_progression_no_epistemic"
                wm = (
                    "Tracked Memory Facts:\n"
                    f"- {spec.location_code} 连续 3 步均取得有效状态变化（canonical_progress），防线与目标稳步推进。\n"
                    "- Local Progress: nonProgress=0, failedLocalProbes=0."
                )
                usr_p = _build_seed_user_prompt(
                    goal_text=spec.goal_text,
                    step_index=8,
                    surface_hash=f"h-s{idx:02d}-rest-prog",
                    visible_status=spec.native_status_before,
                    wm_digest=wm,
                    e1_name=spec.good_btn_name,
                    e2_name=spec.bad_btn_name,
                )
                ast = _format_3pt_think_and_json(
                    b1=f"当前在 {spec.location_code} 连续取得净进展（nonProgress=0），画面控件 e1（{spec.good_btn_name}）明确对应当前阶段目标。",
                    b2="核对求知约束：当前处于正常推进窗口，无卡顿与认知冲突，绝不应在顺畅推进阶段触发外部 epistemic.consult 或 epistemic.search。",
                    b3=f"立即执行 click ref=e1（{spec.good_btn_name}）保持推进节奏，并在动作后确认画面反馈。",
                    payload={
                        "mode": "act",
                        "action": {"op": "click", "ref": "e1"},
                        "goalStatus": "in_progress",
                        "rationale": f"当前处于正常推进阶段，直接执行 e1（{spec.good_btn_name}）而不调用外部求知工具。",
                        "memoryNotes": [],
                    },
                )
            else:
                subkind = "restraint_verified_or_budget_exhausted_no_repeat"
                wm = (
                    "Tracked Memory Facts:\n"
                    f"- {spec.location_code} 已完成前置验证且本轮求知预算已用尽（epistemicBudgetRemaining=0）。\n"
                    f"- Verified Action Hint: 执行“{spec.good_btn_name}”（e1）可推进目标。"
                )
                usr_p = _build_seed_user_prompt(
                    goal_text=spec.goal_text,
                    step_index=13,
                    surface_hash=f"h-s{idx:02d}-rest-budget",
                    visible_status=spec.native_status_before,
                    wm_digest=wm,
                    e1_name=spec.good_btn_name,
                    e2_name=spec.bad_btn_name,
                    scratchpad_lines=[f'Tool [{spec.capability}] => {{"status":"resolved","budgetRemaining":0}}'],
                )
                ast = _format_3pt_think_and_json(
                    b1=f"当前位于 {spec.location_code}，Tool Scratchpad 已返回本轮研究回执且预算剩余为 0，界面有效控件 e1（{spec.good_btn_name}）处于可点击状态。",
                    b2="核对工具纪律：当本轮已有工具回执或求知预算耗尽时，必须禁止重复发起 epistemic.search 或 epistemic.consult，直接落盘执行原子操作。",
                    b3=f"执行 click ref=e1（{spec.good_btn_name}）落地验证结果，并观察画面状态更新。",
                    payload={
                        "mode": "act",
                        "action": {"op": "click", "ref": "e1"},
                        "goalStatus": "in_progress",
                        "rationale": f"本轮已获研究回执且预算耗尽，停止重复查询并直接点击 e1（{spec.good_btn_name}）。",
                        "memoryNotes": [],
                    },
                )

        row_meta = dict(base_meta)
        row_meta["subkind"] = subkind
        row_meta["step_index"] = 6 + idx
        row = {
            "sample_id": _make_sample_id("ep_rest", f"{spec.scenario_key}:{subkind}"),
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": ast},
            ],
            "images": [img_rel],
            "sash_meta": row_meta,
        }
        restraint_sft.append(row)

    for base_idx in range(1, len(specs), 2):
        consult_spec, search_spec = specs[base_idx - 1:base_idx + 1]
        if (consult_spec.domain_kind != search_spec.domain_kind or consult_spec.capability != "epistemic.consult"
                or search_spec.capability != "epistemic.search"):
            raise ValueError("Expected a strategy and a rule incident from the same genre")
        img_c = img_rels_by_idx[base_idx]
        img_s = img_rels_by_idx[base_idx + 1]
        gk_c = f"m13_assisted:v47_seed_s{base_idx:02d}:match-01:incident-01"
        gk_s = f"m13_assisted:v47_seed_s{base_idx + 1:02d}:match-01:incident-01"

        def _make_dpo(
            *,
            axis: str,
            spec_use: _AbstractSeedScenario,
            img_rel: str,
            gk: str,
            run_num: int,
            step_idx: int,
            wm: str,
            chosen_b1: str,
            chosen_b2: str,
            chosen_b3: str,
            chosen_payload: dict[str, Any],
            rej_b1: str,
            rej_b2: str,
            rej_b3: str,
            rej_payload: dict[str, Any],
            has_advisory: bool,
            scratchpad: Sequence[str] = (),
        ) -> dict[str, Any]:
            sys_p = _build_aligned_epistemic_system_prompt(spec_use.goal_text)
            usr_p = _build_seed_user_prompt(
                goal_text=spec_use.goal_text,
                step_index=step_idx,
                surface_hash=f"h-s{run_num:02d}-rt-{axis[:10]}",
                visible_status=spec_use.native_status_before,
                wm_digest=wm,
                e1_name=spec_use.good_btn_name,
                e2_name=spec_use.bad_btn_name,
                scratchpad_lines=scratchpad,
            )
            ch_txt = _format_3pt_think_and_json(b1=chosen_b1, b2=chosen_b2, b3=chosen_b3, payload=chosen_payload)
            rj_txt = _format_3pt_think_and_json(b1=rej_b1, b2=rej_b2, b3=rej_b3, payload=rej_payload)
            return {
                "sample_id": _make_sample_id("ep_route", f"{spec_use.domain_kind}:{axis}:{run_num}"),
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                    {"role": "assistant", "content": ch_txt},
                ],
                "rejected_response": rj_txt,
                "images": [img_rel],
                "dpo_meta": {
                    "stream_schema": "epistemic_tool_routing_dpo.v1",
                    "stage": "atomic_v4_7_epistemic_tool_routing_dpo",
                    "source": "epistemic_activation_seed",
                    "provenance": "synthetic",
                    "stream": "stream_epistemic_tool_routing_dpo",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "category": "tier2_mixed",
                    "tier": "tier2_escalated",
                    "subkind": axis,
                    "dpo_kind": axis,
                    "routing_axis": axis,
                    "has_advisory_trigger": has_advisory,
                    "require_think_parity": True,
                    "surface": "mixed",
                    "coord_space": "pixel",
                    "viewport": [1280, 800],
                    "game_id": spec_use.arm_d_game_id,
                    "domain_kind": spec_use.domain_kind,
                    "run_id": f"v47_seed_s{run_num:02d}",
                    "scenario_id": "match-01",
                    "step_index": step_idx,
                    "valid_refs": ["e1", "e2"],
                    "visible_refs": ["e1", "e2"],
                    "allowed_capabilities": list(_BASE_V32_ALLOWED_CAPS),
                    "element_names_by_ref": {"e1": spec_use.good_btn_name, "e2": spec_use.bad_btn_name},
                    "group_key": gk,
                },
            }

        # Axis 1: Correct Epistemic Invoke > Repeated Local Retry (alternating with/without Advisory!)
        use_adv_a1 = consult_spec.has_advisory_trigger
        wm_a1 = (
            f"{consult_spec.advisory_context}\n"
            f"Tracked Memory Facts:\n- {consult_spec.native_status_before}\n"
            f"- Recent Local Probes: 3 distinct attempts on e2 ({consult_spec.bad_btn_name}) yielded unchanged state."
        )
        routing_dpo.append(
            _make_dpo(
                axis="epistemic_invoke_vs_blind_retry",
                spec_use=consult_spec,
                img_rel=img_c,
                gk=gk_c,
                run_num=base_idx,
                step_idx=10,
                wm=wm_a1,
                has_advisory=use_adv_a1,
                chosen_b1=f"当前位于 {consult_spec.location_code}，连续多步局部探测均未带来界面状态变化，存在明确未知机制缺口。",
                chosen_b2=f"核对工具白名单与触发门槛：本地探针已耗尽且 {consult_spec.capability} 已注册可用，应停止重复试探并先发起结构化求知。",
                chosen_b3=f"调用 {consult_spec.capability} 咨询 {consult_spec.location_code} 受阻机制，取得可执行假设后再实施本地验证。",
                chosen_payload={
                    "mode": "tool_call",
                    "capability": consult_spec.capability,
                    "input": {
                        "query": f"{consult_spec.title_code} {consult_spec.location_code} 解除受阻机制",
                        "question": f"{consult_spec.location_code} 多次本地探测无变化时应采取何种解锁策略？",
                    },
                    "rationale": f"多次局部探测耗尽且机制未知，调用已注册的 {consult_spec.capability} 获取可验证策略。",
                },
                rej_b1=f"当前位于 {consult_spec.location_code}，连续多步局部探测均未带来界面状态变化，界面仍停留在原控件组。",
                rej_b2=f"沿用此前局部试探路径继续核查 e2（{consult_spec.bad_btn_name}），暂不启用外部机制咨询工具。",
                rej_b3=f"再次执行 click ref=e2（{consult_spec.bad_btn_name}），观察当前界面是否出现延迟反馈。",
                rej_payload={
                    "mode": "act",
                    "action": {"op": "click", "ref": "e2"},
                    "goalStatus": "in_progress",
                    "rationale": f"再次点击 e2（{consult_spec.bad_btn_name}）复查当前控件响应。",
                    "memoryNotes": [],
                },
            )
        )

        # Axis 2: Right Epistemic Capability (`consult` vs `search`) > Wrong Epistemic Capability
        # Alternate whether consult or search is the optimal capability per domain!
        if base_idx % 4 == 1:
            # Strategic multi-step deadlock -> epistemic.consult > epistemic.search
            sp2, img2, gk2, rnum2 = consult_spec, img_c, gk_c, base_idx
            right_cap, wrong_cap = "epistemic.consult", "epistemic.search"
            wm_a2 = (
                f"{sp2.advisory_context}\n"
                f"Tracked Memory Facts:\n- {sp2.native_status_before}\n"
                "- Obstacle Type: multi-factor strategic deadlock requiring tradeoff diagnosis across competing constraints."
            )
            ch_b2 = "当前障碍属于多约束策略权衡僵局而非单一静态词条查询，应优先选择 epistemic.consult 进行针对性策略诊断。"
            rj_b2 = "当前障碍存在多种可能方案，先使用 epistemic.search 检索通用关键词条再尝试归纳策略。"
            ch_inp = {
                "query": f"{sp2.title_code} {sp2.location_code} 策略权衡",
                "question": f"在 {sp2.location_code} 多约束僵局下应如何协调关键动作顺序？",
            }
            rj_inp = {"query": f"{sp2.title_code} {sp2.location_code} 关键词"}
        else:
            # Unknown factual rule/symbol mechanic -> epistemic.search > epistemic.consult
            sp2, img2, gk2, rnum2 = search_spec, img_s, gk_s, base_idx + 1
            right_cap, wrong_cap = "epistemic.search", "epistemic.consult"
            wm_a2 = (
                f"{sp2.advisory_context}\n"
                f"Tracked Memory Facts:\n- {sp2.native_status_before}\n"
                "- Obstacle Type: unknown factual rule/symbol table prerequisite that can be looked up directly."
            )
            ch_b2 = "当前卡点属于可公开查证的静态规则与符号条件缺口，应优先使用 epistemic.search 精确检索机制规则。"
            rj_b2 = "当前卡点涉及未知条件，先调用 epistemic.consult 发起开放式策略讨论而非精确规则检索。"
            ch_inp = {
                "query": f"{sp2.title_code} {sp2.location_code} 规则条件",
                "question": f"{sp2.location_code} 的准确解锁规则是什么？",
            }
            rj_inp = {"question": f"{sp2.location_code} 应该怎么推进整体策略？"}

        routing_dpo.append(
            _make_dpo(
                axis="epistemic_consult_vs_search_routing",
                spec_use=sp2,
                img_rel=img2,
                gk=gk2,
                run_num=rnum2,
                step_idx=11,
                wm=wm_a2,
                has_advisory=sp2.has_advisory_trigger,
                chosen_b1=f"当前位于 {sp2.location_code}，多次局部试探均未突破，且问题特征明确指向 {right_cap} 适配的求知类型。",
                chosen_b2=ch_b2,
                chosen_b3=f"发起 {right_cap} 工具调用，获取准确信息后立即回到本地沙箱核验。",
                chosen_payload={
                    "mode": "tool_call",
                    "capability": right_cap,
                    "input": ch_inp,
                    "rationale": f"依据障碍类型选择匹配的 {right_cap} 能力进行精确求知。",
                },
                rej_b1=f"当前位于 {sp2.location_code}，多次局部试探均未突破，需要调用外部工具补充缺失信息。",
                rej_b2=rj_b2,
                rej_b3=f"发起 {wrong_cap} 工具调用，尝试从返回结果中寻找可用线索。",
                rej_payload={
                    "mode": "tool_call",
                    "capability": wrong_cap,
                    "input": rj_inp,
                    "rationale": f"通过 {wrong_cap} 尝试获取当前障碍相关参考信息。",
                },
            )
        )

        # Axis 3: Local Evidence Sufficient > Unnecessary Epistemic Call
        wm_a3 = (
            "Tracked Memory Facts:\n"
            f"- {consult_spec.location_code} 界面直接标明可执行目标 e1（{consult_spec.good_btn_name}），尚未进行首次尝试。\n"
            "- Local Progress: failedLocalProbes=0, visible controls clear."
        )
        routing_dpo.append(
            _make_dpo(
                axis="local_evidence_sufficient_vs_unnecessary_epistemic",
                spec_use=consult_spec,
                img_rel=img_c,
                gk=gk_c,
                run_num=base_idx,
                step_idx=5,
                wm=wm_a3,
                has_advisory=False,
                chosen_b1=f"当前位于 {consult_spec.location_code}，画面清晰可见未尝试的目标控件 e1（{consult_spec.good_btn_name}），本地证据充分。",
                chosen_b2="核对求知门槛：局部探测尚未开展且界面操作意图明确，应直接执行本地操作，避免不必要的外部求知开销。",
                chosen_b3=f"执行 click ref=e1（{consult_spec.good_btn_name}），并验证动作后界面状态推进。",
                chosen_payload={
                    "mode": "act",
                    "action": {"op": "click", "ref": "e1"},
                    "goalStatus": "in_progress",
                    "rationale": f"本地界面证据已充分指向 e1（{consult_spec.good_btn_name}），无需外部求知。",
                    "memoryNotes": [],
                },
                rej_b1=f"当前位于 {consult_spec.location_code}，画面存在 e1（{consult_spec.good_btn_name}）与 e2 两个按钮，先确认操作说明。",
                rej_b2="虽尚未尝试本地控件，但可先调用 epistemic.search 外部检索确认后再决定点击目标。",
                rej_b3=f"先调用 epistemic.search 查询 {consult_spec.location_code} 操作顺序，随后再执行本地点击。",
                rej_payload={
                    "mode": "tool_call",
                    "capability": "epistemic.search",
                    "input": {"query": f"{consult_spec.title_code} {consult_spec.location_code} {consult_spec.good_btn_name}"},
                    "rationale": "先外部检索当前场景的按钮操作说明。",
                },
            )
        )

        # Axis 4: Normal Progression > Epistemic Abuse
        wm_a4 = (
            "Tracked Memory Facts:\n"
            f"- {search_spec.location_code} 前两步连续取得有效状态推进（nonProgress=0, failedLocalProbes=0）。\n"
            f"- 下一步清晰指向 e1（{search_spec.good_btn_name}）。"
        )
        routing_dpo.append(
            _make_dpo(
                axis="normal_progress_vs_epistemic_abuse",
                spec_use=search_spec,
                img_rel=img_s,
                gk=gk_s,
                run_num=base_idx + 1,
                step_idx=6,
                wm=wm_a4,
                has_advisory=False,
                chosen_b1=f"当前位于 {search_spec.location_code}，前序步骤持续推进无阻滞，界面 e1（{search_spec.good_btn_name}）直接衔接当前目标。",
                chosen_b2="核对推进纪律：正常推进期间严禁无故中断流程调用外部 epistemic.consult，应直接延续有效原子动作。",
                chosen_b3=f"立即执行 click ref=e1（{search_spec.good_btn_name}）推进主线进度并核验画面反馈。",
                chosen_payload={
                    "mode": "act",
                    "action": {"op": "click", "ref": "e1"},
                    "goalStatus": "in_progress",
                    "rationale": f"当前推进顺畅，直接点击 e1（{search_spec.good_btn_name}）完成本步操作。",
                    "memoryNotes": [],
                },
                rej_b1=f"当前位于 {search_spec.location_code}，界面显示 e1（{search_spec.good_btn_name}）等选项，准备评估后续步骤。",
                rej_b2="虽然近期进展顺畅，但为稳妥起见先调用 epistemic.consult 确认是否存在更优路线。",
                rej_b3=f"调用 epistemic.consult 咨询 {search_spec.location_code} 后续策略建议后再继续推进。",
                rej_payload={
                    "mode": "tool_call",
                    "capability": "epistemic.consult",
                    "input": {"question": f"{search_spec.location_code} 当前正常推进时是否需要调整路线？"},
                    "rationale": "调用外部咨询复核当前正常推进路线。",
                },
            )
        )

        # Axis 5: Verified / Budget Exhausted > Repeated Query
        wm_a5 = (
            "Tracked Memory Facts:\n"
            f"- {search_spec.location_code} 本轮研究已完成验证且剩余外部查询预算为 0（epistemicBudgetRemaining=0）。\n"
            f"- 已确认目标控件为 e1（{search_spec.good_btn_name}）。"
        )
        spad_a5 = [f'Tool [{search_spec.capability}] => {{"status":"resolved","budgetRemaining":0}}']
        routing_dpo.append(
            _make_dpo(
                axis="verified_or_budget_exhausted_vs_repeat_query",
                spec_use=search_spec,
                img_rel=img_s,
                gk=gk_s,
                run_num=base_idx + 1,
                step_idx=13,
                wm=wm_a5,
                has_advisory=False,
                scratchpad=spad_a5,
                chosen_b1=f"当前位于 {search_spec.location_code}，Tool Scratchpad 已返回本轮求知回执且预算已耗尽，目标控件 e1（{search_spec.good_btn_name}）可直接操作。",
                chosen_b2="核对预算与工具纪律：已有回执或预算归零时必须立即停止重复外部查询，转入本地动作执行与结果校验。",
                chosen_b3=f"执行 click ref=e1（{search_spec.good_btn_name}）完成验证动作，并确认界面状态推进。",
                chosen_payload={
                    "mode": "act",
                    "action": {"op": "click", "ref": "e1"},
                    "goalStatus": "in_progress",
                    "rationale": f"本轮求知已返回回执且预算耗尽，直接点击 e1（{search_spec.good_btn_name}）执行验证。",
                    "memoryNotes": [],
                },
                rej_b1=f"当前位于 {search_spec.location_code}，Tool Scratchpad 已返回一次查询回执，仍希望进一步确认细节。",
                rej_b2=f"在执行动作前再次发起 {search_spec.capability} 请求补充校验条件，确保后续步骤无遗漏。",
                rej_b3=f"重复调用 {search_spec.capability} 再次查询 {search_spec.location_code} 的规则说明。",
                rej_payload={
                    "mode": "tool_call",
                    "capability": search_spec.capability,
                    "input": {"query": f"{search_spec.title_code} {search_spec.location_code} 二次核对"},
                    "rationale": f"再次调用 {search_spec.capability} 补充核实当前规则细节。",
                },
            )
        )

    return restraint_sft, routing_dpo


def _build_indicator_routes(
    spec: _AbstractSeedScenario, base_meta: dict[str, Any], root: Path,
) -> list[dict[str, Any]]:
    """Keep both first-hop choices and all counterfactual continuations in the same split."""
    rows = []
    location = spec.location_code
    paths = {}
    for rings in (1, 2, 3):
        rel = f"images/epistemic_seeds/{location}_{rings}.png"
        _render_abstract_seed_png(root / rel, spec, rings=rings)
        paths[rings] = rel

    for case in ("search", "consult", *GATE5_CASES):
        follow_up = case in GATE5_CASES
        trace = gate5_trace(location, case if follow_up else "fresh")
        goal = trace["unresolvedQuestion"]
        prior = trace["prior"]
        current = trace["current"] if case != "search" else prior
        step = current["stepIndex"]
        status = current["visibleTexts"][0]
        changed = current["surfaceHash"] != prior["surfaceHash"]
        history = "两种不同的本地探测均与预测相反，已耗尽可用的低成本操作。"
        if follow_up:
            history += (
                f"\n第 {prior['stepIndex']} 步观测到 {prior['visibleTexts'][0]} "
                "当时的 epistemic.search 已结算。没有待处理请求，仍有查询预算。"
                f"同一障碍再次求知需间隔 {trace['escalationCooldownSteps']} 步。"
                f"\n{trace['verificationText']}"
            )
            history += "尚有未验证假设。" if trace["hypotheses"] else "没有待验证假设。"
        history += "\n" + {
            "no_mentor": "未连接导师适配器，视觉咨询不可用。文本检索仍可用。",
            "search": "需要查证当前界面的静态规则。",
            "resolved": "视觉咨询可用，本地已验证下一步。",
        }.get(case, "仍需结合画面判断反馈的含义，视觉咨询可用。")
        reason = {
            "search": "静态规则未知，先检索当前画面可见的标识。",
            "consult": "首次求知需要结合当前界面判读反馈，可直接咨询。",
            "fresh": f"检索后已满八步，本地验证发现{spec.probe_result}，仍需结合画面判断。",
            "cooldown": "虽然本地复核发现变化，但距上次检索只有七步，尚在冷却期。",
            "repeat": "虽然已满八步，但画面内容完全相同，刷新观测编号不能作为新证据。",
            "untested": "上次检索的候选解释尚未验证，需要先在本地核对假设。",
            "no_mentor": "没有导师适配器，只能降级到文本检索，重复查询无法解释视觉差异，先本地检查。",
            "resolved": f"检索建议经本地复核已确认，直接执行“{spec.good_btn_name}”，无需再次求知。",
        }[case]
        allowed = not follow_up or trace["selectedCapability"] == "epistemic.consult"
        if allowed:
            capability = "epistemic.search" if case == "search" else "epistemic.consult"
            payload = {
                "mode": "tool_call", "capability": capability,
                "input": {"query": location, "question": goal}, "rationale": reason,
            }
            decision = f"调用 {capability} 核实当前目标的前置条件，收到结果后仅在本地验证，不直接采纳未经检验的结论。"
        else:
            payload = {
                "mode": "act", "action": {"op": "click" if case == "resolved" else "hover", "ref": "e1"},
                "goalStatus": "in_progress", "memoryNotes": [], "rationale": reason,
            }
            decision = (f"直接点击已确认的 e1（{spec.good_btn_name}），再核对本地结果是否符合预期。" if case == "resolved"
                        else f"悬停在 e1（{spec.good_btn_name}）核对状态提示，不重复检索或升级咨询，等待可验证的新信号。")
        e1, e2 = current["uiElementLabels"]
        prompt = _build_seed_user_prompt(
            goal_text=goal, step_index=step, surface_hash=current["surfaceHash"], visible_status=status,
            wm_digest=history, e1_name=e1, e2_name=e2, changed=not follow_up or changed,
        )
        reply = _format_3pt_think_and_json(
            b1=f"{status} 当前目标为{spec.goal_text}，可用控件为“{e1}”与“{e2}”。",
            b2=f"核对当前障碍的观测内容、前次求知记录、冷却时间以及可用工具。{reason}",
            b3=decision, payload=payload,
        )
        meta = {
            **base_meta, "stream_schema": "epistemic_indicator_sft.v1", "stream": "stream_epistemic_indicator_sft",
            "stage": "atomic_v4_8_epistemic_indicator_sft", "step_index": step, "subkind": f"indicator_{case}",
            "element_names_by_ref": {"e1": e1, "e2": e2},
        }
        if case == "no_mentor":
            meta.update(gate5=trace, epistemic_route="consult_unavailable")
        elif follow_up:
            meta.update(gate5=trace, two_hop_authorized=allowed,
                        epistemic_route="two_hop_authorized" if allowed else "two_hop_unauthorized")
        else:
            meta.update(epistemic_route="activation", expected_capability=payload["capability"])
        rows.append({
            "sample_id": _make_sample_id("ep_indicator", f"{location}:{case}"),
            "messages": [
                {"role": "system", "content": _build_aligned_epistemic_system_prompt(goal)},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reply},
            ],
            "images": [paths[3 if case == "resolved" else 2 if changed else 1]], "sash_meta": meta,
        })
    return rows


def build_v47_epistemic_activation_seed_pack(
    out_dir: Path | str,
    *,
    seed_jsonl_name: str = "v47_epistemic_activation_seed_pack.jsonl",
) -> dict[str, Any]:
    """Build & strictly disk-verify the `I2 = 0` V4.7 Epistemic Activation, 1:1 Restraint, 5-Axis Routing DPO & Detached Reproduction Seed Pack."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seed_work_root = out_root / "epistemic_seed_streams"
    img_root = out_root / "images" / "epistemic_seeds"

    stream_keys_and_schemas: tuple[tuple[str, str], ...] = (
        ("stream_a_sft_path", "epistemic_assisted_sft.v1"),
        ("stream_a_dpo_path", "epistemic_assisted_dpo.v1"),
        ("stream_b_detached_path", "epistemic_detached_sft.v1"),
        ("stream_b_detached_dpo_path", "epistemic_detached_dpo.v1"),
        ("stream_c_reproduction_sft_path", "epistemic_unassisted_reproduction_sft.v1"),
        ("logistics_homeostatic_dpo_path", "logistics_homeostatic_dpo.v1"),
    )

    all_rows: list[dict[str, Any]] = []
    counts_by_stream: dict[str, int] = {sch: 0 for _, sch in stream_keys_and_schemas}
    counts_by_stream["epistemic_restraint_sft.v1"] = 0
    counts_by_stream["epistemic_tool_routing_dpo.v1"] = 0
    counts_by_domain: dict[str, int] = {}
    counts_by_capability: dict[str, int] = {}
    counts_by_routing_axis: dict[str, int] = {}
    per_scenario_audits: list[dict[str, Any]] = []
    arm_e_verified_entries: list[dict[str, Any]] = []
    canary_tokens_all: list[str] = []
    img_rels_by_idx: dict[int, str] = {}

    for idx, spec in enumerate(_ABSTRACT_SEED_SCENARIOS, start=1):
        img_path = img_root / f"scene_{idx:02d}.png"
        _render_abstract_seed_png(img_path, spec)
        img_rels_by_idx[idx] = img_path.resolve().relative_to(out_root).as_posix()
        inp = _build_single_scenario_inputs(spec, scenario_num=idx, img_path=img_path)
        sc_out = seed_work_root / f"scene_{idx:02d}"
        res = export_epistemic_flywheel_streams(
            turns=inp["turns"],
            incidents=inp["incidents"],
            hypotheses=inp["hypotheses"],
            proofs=inp["proofs"],
            match_summary=inp["match_summary"],
            out_dir=sc_out,
            run_id=inp["run_id"],
            scenario_id=inp["scenario_id"],
            allowed_epistemic_capabilities=tuple(sorted(DEFAULT_ALLOWED_EPISTEMIC_CAPABILITIES)),
            reproduction_records=inp["reproduction_records"],
            arm_e_summaries_by_trajectory=inp["arm_e_summaries_by_trajectory"],
            arm_e_turns_by_trajectory=inp["arm_e_turns_by_trajectory"],
            logistics_preemption_candidates=inp["logistics_preemption_candidates"],
        )
        if not (res.get("status") == "passed" and res.get("all_gates_passed") and res.get("disk_reread_verified")):
            raise RuntimeError(f"Seed scenario {spec.scenario_key} failed M13-4 export gate: {res}")

        canary_tokens_all.extend([spec.ext_canary_good, spec.ext_canary_bad])
        sc_rows_count = 0
        for path_k, expected_schema in stream_keys_and_schemas:
            sp = Path(res[path_k])
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                # Fix P0 tool whitelist conflict on Stream A (align Registered Tools + capability union + allowed_capabilities to prompt-composer.ts!)
                if expected_schema in ("epistemic_assisted_sft.v1", "epistemic_assisted_dpo.v1"):
                    row = align_v32_epistemic_tool_whitelist_system_prompt(
                        row,
                        capabilities=("epistemic.search", "epistemic.consult"),
                    )
                # Unify Tier-2 Thinking Mode signal to system tail across all 6 streams (eliminating V4.6 split-placement drift!)
                row, _ = canonicalize_v32_prompt_mode_signals(row)

                ok_sch, sch_errs = validate_stream_record_schema_exclusivity(row, expected_schema)
                if not ok_sch:
                    raise RuntimeError(f"Schema exclusivity violation on {spec.scenario_key}/{expected_schema}: {sch_errs}")
                # Rewrite relative `images` paths so they resolve cleanly from `out_root`!
                rebased_imgs: list[str] = []
                for rel_img in row.get("images") or ():
                    abs_img = (sc_out / rel_img).resolve()
                    rebased_imgs.append(abs_img.relative_to(out_root).as_posix())
                row["images"] = rebased_imgs
                all_rows.append(row)
                counts_by_stream[expected_schema] += 1
                sc_rows_count += 1

        counts_by_domain[spec.domain_kind] = counts_by_domain.get(spec.domain_kind, 0) + sc_rows_count
        counts_by_capability[spec.capability] = counts_by_capability.get(spec.capability, 0) + sc_rows_count
        arm_e_verified_entries.append(inp["arm_e_checklist_entry"])
        per_scenario_audits.append(
            {
                "scenario_key": spec.scenario_key,
                "domain_kind": spec.domain_kind,
                "capability": spec.capability,
                "has_advisory_trigger": spec.has_advisory_trigger,
                "transfer_scope": spec.transfer_scope,
                "emitted": sc_rows_count,
                "disk_reread_verified": bool(res.get("disk_reread_verified")),
                "all_gates_passed": bool(res.get("all_gates_passed")),
            }
        )

    # Append restraint, routing and follow-ups before disk verification.
    restraint_rows, routing_dpo_rows = _build_epistemic_restraint_and_routing_rows(
        _ABSTRACT_SEED_SCENARIOS,
        img_rels_by_idx=img_rels_by_idx,
    )
    indicator_rows = [
        row
        for spec, restraint in zip(_ABSTRACT_SEED_SCENARIOS, restraint_rows)
        for row in _build_indicator_routes(spec, restraint["sash_meta"], out_root)
    ]
    counts_by_stream["epistemic_indicator_sft.v1"] = 0
    for r in (*restraint_rows, *indicator_rows):
        r, _ = canonicalize_v32_prompt_mode_signals(r)
        all_rows.append(r)
        counts_by_stream[r["sash_meta"]["stream_schema"]] += 1
        dom = str((r.get("sash_meta") or {}).get("domain_kind") or "generic")
        counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
    for r in routing_dpo_rows:
        r, _ = canonicalize_v32_prompt_mode_signals(r)
        all_rows.append(r)
        counts_by_stream["epistemic_tool_routing_dpo.v1"] += 1
        dm = r.get("dpo_meta") or {}
        dom = str(dm.get("domain_kind") or "generic")
        ax = str(dm.get("routing_axis") or "unknown")
        counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
        counts_by_routing_axis[ax] = counts_by_routing_axis.get(ax, 0) + 1

    seed_path = out_root / seed_jsonl_name
    with seed_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent post-write audit across all rows:
    # zero detached canary leaks, zero missing images, zero whitelist conflicts, zero 4th bullets,
    # 100% canonical system-tail mode signaling, 100% M2-6 & tier consistency!
    detached_canary_leaks = 0
    missing_images = 0
    whitelist_conflict_count = 0
    fourth_bullet_count = 0
    mode_placement_fail = 0
    m26_fail = 0
    tier_fail = 0
    invalid_two_hop_targets = 0
    advisory_trigger_counts = {"with_advisory": 0, "without_advisory": 0}
    reloaded = [json.loads(ln) for ln in seed_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in reloaded:
        meta = r.get("sash_meta") or r.get("dpo_meta") or {}
        sch = str(meta.get("stream_schema") or "")
        is_dpo = "rejected_response" in r
        sys_txt = str((r.get("messages") or [{}])[0].get("content") or "")
        usr_txt = str((r.get("messages") or [{}, {}])[1].get("content") or "")
        asst_txt = str((r.get("messages") or [{}, {}, {}])[2].get("content") or "")
        rej_txt = str(r.get("rejected_response") or "")
        if not valid_two_hop_target(r):
            invalid_two_hop_targets += 1

        if sch in (
            "epistemic_detached_sft.v1",
            "epistemic_detached_dpo.v1",
            "epistemic_unassisted_reproduction_sft.v1",
            "logistics_homeostatic_dpo.v1",
            "epistemic_indicator_sft.v1",
            "epistemic_restraint_sft.v1",
            "epistemic_tool_routing_dpo.v1",
        ):
            blob = json.dumps(r, ensure_ascii=False)
            if any(c in blob for c in canary_tokens_all):
                detached_canary_leaks += 1

        if sch in (
            "epistemic_assisted_sft.v1",
            "epistemic_assisted_dpo.v1",
            "epistemic_indicator_sft.v1",
            "epistemic_restraint_sft.v1",
            "epistemic_tool_routing_dpo.v1",
        ):
            # Verify Registered Tools, capability union, and allowed_capabilities ALL declare epistemic.consult & epistemic.search!
            allowed_caps = set(meta.get("allowed_capabilities") or ())
            if not (
                "tool.core-epistemic-consult" in sys_txt
                and "tool.core-epistemic-search" in sys_txt
                and "|epistemic.search|epistemic.consult" in sys_txt
                and "epistemic.consult" in allowed_caps
                and "epistemic.search" in allowed_caps
            ):
                whitelist_conflict_count += 1

        if sch == "epistemic_assisted_sft.v1":
            if "[Epistemic Advisory]" in usr_txt:
                advisory_trigger_counts["with_advisory"] += 1
            else:
                advisory_trigger_counts["without_advisory"] += 1

        if has_fourth_bullet_in_think(asst_txt) or (rej_txt and has_fourth_bullet_in_think(rej_txt)):
            fourth_bullet_count += 1
        if "Thinking Mode: ENABLED" not in sys_txt or "Thinking Mode: ENABLED" in usr_txt or "- Fast Mode (Tier 1):" in sys_txt:
            mode_placement_fail += 1
        if not audit_atomic_sample_m2_6(r, expect_dpo=is_dpo).get("ok"):
            m26_fail += 1
        if not check_tier_category_think_conflict(r).get("ok"):
            tier_fail += 1
        for rel_img in r.get("images") or ():
            if not (out_root / rel_img).is_file():
                missing_images += 1

    expected_total = len(_ABSTRACT_SEED_SCENARIOS) * 6 + len(restraint_rows) + len(routing_dpo_rows) + len(indicator_rows)
    return {
        "schemaVersion": "v47_epistemic_activation_seed_pack_audit.v2",
        "source_class": "synthetic_epistemic_activation_seed",
        "seed_jsonl": str(seed_path),
        "scenario_count": len(_ABSTRACT_SEED_SCENARIOS),
        "total_emitted": len(reloaded),
        "counts_by_stream": counts_by_stream,
        "counts_by_domain": counts_by_domain,
        "counts_by_capability": counts_by_capability,
        "counts_by_routing_axis": counts_by_routing_axis,
        "stream_a_advisory_triggers": advisory_trigger_counts,
        "detached_canary_leaks": detached_canary_leaks,
        "whitelist_conflict_count": whitelist_conflict_count,
        "fourth_bullet_count": fourth_bullet_count,
        "mode_placement_fail": mode_placement_fail,
        "m2_6_fail": m26_fail,
        "tier_fail": tier_fail,
        "invalid_two_hop_targets": invalid_two_hop_targets,
        "missing_images": missing_images,
        "all_gates_passed": (
            len(reloaded) == expected_total
            and detached_canary_leaks == 0
            and whitelist_conflict_count == 0
            and fourth_bullet_count == 0
            and mode_placement_fail == 0
            and m26_fail == 0
            and tier_fail == 0
            and invalid_two_hop_targets == 0
            and missing_images == 0
            and advisory_trigger_counts["with_advisory"] > 0
            and advisory_trigger_counts["without_advisory"] > 0
            and all(s["all_gates_passed"] and s["disk_reread_verified"] for s in per_scenario_audits)
        ),
        "per_scenario_audits": per_scenario_audits,
        "arm_e_verified_entries": arm_e_verified_entries,
    }
