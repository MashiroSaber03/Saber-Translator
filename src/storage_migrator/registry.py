"""Fixed migration steps between storage versions, independent of app releases."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.version import parse_version
from .contracts import StorageError
from .v3_5_0 import stop_unfinished, validate
from .v3_5_1 import convert as directory_fonts, validate as validate_directory_fonts
from .v3_5_3 import convert as user_masks
from .v3_5_4 import convert as editor_documents
from .v3_5_5 import convert as manual_edit_marker
from .v3_5_6 import convert as font_matching_jobs
from .v3_5_7 import convert as online_models
from .v3_5_8 import convert as independent_model_cards
from .v3_5_9 import convert as upscale_assets
from .v3_5_10 import convert as atomic_model_cards
from .v3_5_11 import convert as page_reading_order
from .v3_5_12 import convert as continuation_episodes
from .v3_5_13 import convert as continuation_production
from .v3_5_14 import convert as page_review_feedback


@dataclass(frozen=True)
class Migration:
    source: str
    target: str
    convert: Callable[[Path], None] | None = None
    validate: Callable[[Path], None] | None = None


MIGRATIONS: tuple[Migration, ...] = (
    Migration("3.5.0", "3.5.1", directory_fonts),
    Migration("3.5.1", "3.5.2"),
    Migration("3.5.2", "3.5.3", user_masks),
    Migration("3.5.3", "3.5.4", editor_documents),
    Migration("3.5.4", "3.5.5", manual_edit_marker),
    Migration("3.5.5", "3.5.6", font_matching_jobs),
    Migration("3.5.6", "3.5.7", online_models),
    Migration("3.5.7", "3.5.8", independent_model_cards),
    Migration("3.5.8", "3.5.9", upscale_assets),
    Migration("3.5.9", "3.5.10", atomic_model_cards),
    Migration("3.5.10", "3.5.11", page_reading_order),
    Migration("3.5.11", "3.5.12", continuation_episodes),
    Migration("3.5.12", "3.5.13", continuation_production),
    Migration("3.5.13", "3.5.14", page_review_feedback),
)
SOURCE_PREPARERS = {"3.5.0": stop_unfinished, "3.5.1": stop_unfinished, "3.5.2": stop_unfinished, "3.5.3": stop_unfinished}
SOURCE_PREPARERS["3.5.4"] = stop_unfinished
SOURCE_PREPARERS["3.5.5"] = stop_unfinished
SOURCE_PREPARERS["3.5.6"] = stop_unfinished
SOURCE_PREPARERS["3.5.7"] = stop_unfinished
SOURCE_PREPARERS["3.5.8"] = stop_unfinished
SOURCE_PREPARERS["3.5.9"] = stop_unfinished
SOURCE_PREPARERS["3.5.10"] = stop_unfinished
SOURCE_PREPARERS["3.5.11"] = stop_unfinished
SOURCE_PREPARERS["3.5.12"] = stop_unfinished
SOURCE_PREPARERS["3.5.13"] = stop_unfinished
SOURCE_PREPARERS["3.5.14"] = stop_unfinished
VERSION_VALIDATORS = {"3.5.0": validate, "3.5.1": validate_directory_fonts, "3.5.2": validate_directory_fonts, "3.5.3": validate_directory_fonts}
VERSION_VALIDATORS["3.5.4"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.5"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.6"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.7"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.8"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.9"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.10"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.11"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.12"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.13"] = validate_directory_fonts
VERSION_VALIDATORS["3.5.14"] = validate_directory_fonts


def migration_chain(source: str, target: str, steps=MIGRATIONS) -> list[Migration]:
    if parse_version(source) > parse_version(target):
        raise StorageError(f"数据版本 {source} 高于目标存储版本 {target}，不支持降级")
    by_source = {}
    for step in steps:
        if step.source in by_source or parse_version(step.source) >= parse_version(step.target):
            raise StorageError("迁移注册表包含重复或非递增的版本")
        by_source[step.source] = step
    result = []
    while source != target:
        step = by_source.get(source)
        if step is None or parse_version(step.target) > parse_version(target):
            raise StorageError(f"缺少从 {source} 到 {target} 的完整迁移路径")
        result.append(step)
        source = step.target
    return result
