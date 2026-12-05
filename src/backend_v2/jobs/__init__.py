"""Durable job queue and Worker-side scheduling primitives."""

from collections.abc import Mapping

DEEP_LEARNING_STEP_KINDS = frozenset({"detect", "ocr", "color", "repair", "upscale"})
MAX_DEEP_LEARNING_CONCURRENCY = 4
PARALLEL_STAGE_KINDS = (
    "detect", "ocr", "color", "auto_terms", "translate", "hq_translate",
    "image_translate", "proofread", "repair", "upscale", "render", "save", "publish_clean",
)
MAX_STAGE_CONCURRENCY = 8


def parallel_stage_limits(config: Mapping[str, object]) -> tuple[int, Mapping[str, int]]:
    """Read a stage limit and per-stage work limits from settings or a job snapshot."""
    stage_limit = config.get("maxActiveStages", 0)
    if type(stage_limit) is not int or not 0 <= stage_limit <= len(PARALLEL_STAGE_KINDS):
        raise ValueError(f"maxActiveStages must be an integer from 0 to {len(PARALLEL_STAGE_KINDS)}")
    concurrency = config.get("stageConcurrency", {})
    if not isinstance(concurrency, Mapping):
        raise ValueError("stageConcurrency must be an object")
    for kind, count in concurrency.items():
        if kind not in PARALLEL_STAGE_KINDS:
            raise ValueError(f"unknown parallel stage: {kind}")
        if type(count) is not int or not 1 <= count <= MAX_STAGE_CONCURRENCY:
            raise ValueError(f"stageConcurrency.{kind} must be an integer from 1 to {MAX_STAGE_CONCURRENCY}")
    return stage_limit, concurrency
