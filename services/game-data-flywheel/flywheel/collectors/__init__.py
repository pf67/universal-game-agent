"""Multi-source game data collectors."""

from flywheel.collectors.airi_importer import import_airi_artifacts
from flywheel.collectors.bilibili_harvester import harvest_bilibili_video
from flywheel.collectors.lumine2_harvester import harvest_lumine2, parse_lumine2_events
from flywheel.collectors.video_scene_gate import (
    apply_spectator_mask,
    classify_gameplay_frame,
    filter_gameplay_frames,
    save_mask_comparison,
)
from flywheel.collectors.walkthrough_extractor import extract_walkthrough_video, scan_inbox_videos
from flywheel.collectors.windows_recorder import record_whitelist_games

__all__ = [
    "apply_spectator_mask",
    "classify_gameplay_frame",
    "extract_walkthrough_video",
    "filter_gameplay_frames",
    "harvest_bilibili_video",
    "harvest_lumine2",
    "import_airi_artifacts",
    "parse_lumine2_events",
    "record_whitelist_games",
    "save_mask_comparison",
    "scan_inbox_videos",
]
