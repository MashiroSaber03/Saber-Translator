"""Apply sparse chapter and provider options without changing their defaults."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def merge_settings(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = merge_settings(current, value)
        else:
            result[key] = deepcopy(value)
    return result
