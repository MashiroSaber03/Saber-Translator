"""Validation and defaults shared by saved settings and native diagnostics."""

from pathlib import Path
from urllib.parse import urlsplit

DOMAIN = "font_matching"
CACHE_DIRECTORY = Path("runtime/font-match-cache")
GEMINI_DECISIONS = "gemini_decisions"
ONLINE_PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "gpt-6-luna"),
    "jev": ("https://api.typesafe.ai/v1", "jev-1.14.0"),
    GEMINI_DECISIONS: ("https://generativelanguage.googleapis.com/v1beta", "gemini-decision-1"),
}
VALEN_IDS = {
    "Valen-0.8B": "valen_08b",
    "Valen-2B": "valen_2b",
    "Valen-Decision-1.5-4B-Q8": "valen_1_5_4b_q8",
}
VALEN_SHARED_STATE_MODELS = frozenset({"Valen-Decision-1.5-4B-Q8"})
PROVIDERS = frozenset((*ONLINE_PROVIDERS, "valen"))


def valen_supports_shared_state(model: str) -> bool:
    return model in VALEN_SHARED_STATE_MODELS


def valen_protocol(model: str) -> str:
    return "valen-1.5-gguf-shared-v1" if valen_supports_shared_state(model) else "valen-native-single-v1"


def model_supported(provider: str, model: str) -> bool:
    if provider == "valen":
        return model in VALEN_IDS
    if provider == "openai":
        return model == "gpt-6-luna" or model.startswith("gpt-6-luna-")
    if provider == "jev":
        return model == "jev-latest" or model.startswith(("jev-1.13.", "jev-1.14."))
    if provider == GEMINI_DECISIONS:
        return model == ONLINE_PROVIDERS[GEMINI_DECISIONS][1]
    return False


def endpoint(provider: str, value: str) -> str:
    default = ONLINE_PROVIDERS[provider][0]
    base = value.strip().rstrip("/") or default
    try:
        url = urlsplit(base)
        port = url.port
        if (url.scheme not in {"http", "https"} or not url.hostname or
                url.username is not None or url.password is not None or url.query or url.fragment
                or (port is not None and port <= 0)):
            raise ValueError
    except ValueError:
        raise ValueError("字体匹配服务地址须为不含凭据、查询参数或片段的 HTTP(S) API 基础地址") from None
    return base if url.path else base + urlsplit(default).path
