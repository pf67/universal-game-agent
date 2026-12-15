"""Idle-aware auto-annotation and quality gating pipeline."""

from flywheel.annotator.hindsight import (
    HindsightResult,
    build_hindsight_messages,
    parse_hindsight_response,
    sanitize_hindsight_thought,
)
from flywheel.annotator.idle_guard import check_local_gpu_idle
from flywheel.annotator.quality_gate import QualityDecision, evaluate_episode_quality
from flywheel.annotator.segmenter import classify_episode_steps
from flywheel.annotator.teacher_client import TeacherClient, create_teacher_client
from flywheel.annotator.worker import annotate_episode, run_annotation_worker

__all__ = [
    "HindsightResult",
    "QualityDecision",
    "TeacherClient",
    "annotate_episode",
    "build_hindsight_messages",
    "check_local_gpu_idle",
    "classify_episode_steps",
    "create_teacher_client",
    "evaluate_episode_quality",
    "parse_hindsight_response",
    "run_annotation_worker",
    "sanitize_hindsight_thought",
]
