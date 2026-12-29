"""Small, read-only views of the model catalog and saved workflow choices."""

from saber_cli.client import usage
from src.shared.translation_settings import merge_settings


INSIGHT_ROLES = ("vlm", "chat", "embedding", "reranker", "imageGen", "imageEdit")
TRANSLATION_ROLES = ("local", "translation", "hqTranslation", "proofreading", "imageTranslation", "aiVisionOcr", "baiduOcr")
PAGE_OPTIONS = ("targetLanguage", "textDetector", "enableAuxYoloDetection", "enableSaberYoloRefine",
                "ocrEngine", "paddleOcrVl", "hybridOcr", "removeTextWithOcr", "upscaleModel")


def local_models(client, args):
    catalog = client.call("getLocalModels")
    if args.model_ids:
        selected = set(args.model_ids)
        catalog["models"] = [row for row in catalog["models"] if row["id"] in selected]
        if unknown := selected.difference(row["id"] for row in catalog["models"]):
            usage("Unknown model ID: " + ", ".join(sorted(unknown)) + ". See models list.")
    return catalog


def model_cards(settings):
    catalog = next(row["payload"] for row in settings["settings"] if row["domain"] == "online_models")
    keys = {row["provider"] for row in settings["credentials"]
            if row["domain"] == "online_model_connection" and row["hasKey"]}
    return {
        model["id"]: {"onlineModelId": model["id"], "model": model["modelName"], "operation": model["operation"],
                      "provider": model["connection"]["provider"], "hasKey": model["connection"]["id"] in keys}
        for model in catalog["models"]
    }


def insight_profile(settings):
    book = next((row for row in settings["bookSettings"] if row["domain"] == "insight"), None)
    if book:
        return book["payload"], book["revision"]
    return next(row["payload"] for row in settings["settings"] if row["domain"] == "insight"), 0


def chapter_context(client, book_id, chapter_id):
    query = {"bookId": book_id, "chapterId": chapter_id}
    if "pageLimit" in client.operation("getTranslationBootstrap").query_names:
        query["pageLimit"] = 1
    return client.call("getTranslationBootstrap", arguments=query)


def bindings(client, args):
    roles = set(args.roles)
    insight = roles.intersection(INSIGHT_ROLES)
    translation = roles.intersection(TRANSLATION_ROLES)
    if args.book and translation:
        usage("For translation settings use --chapter BOOK_ID CHAPTER_ID or omit scope for global defaults.")
    if args.chapter and insight:
        usage("For analysis and drawing settings use --book BOOK_ID.")
    memory = {}
    if args.chapter:
        context = chapter_context(client, *args.chapter)
        settings = context["settings"]
        memory = context["chapter"]["settingsMemory"]
    else:
        domains = ["online_models"] if roles - {"local"} else []
        if translation:
            domains.append("translation")
        if "local" in roles:
            domains.append("text_style_defaults")
        if insight:
            domains.append("insight")
        query = {"domains": ",".join(domains)}
        if args.book:
            query["book_id"] = args.book
        settings = client.call("getSettings", arguments=query)

    cards = model_cards(settings) if roles - {"local"} else {}

    def summary(selection):
        # Chapter memory stores the card ID in provider. Settings responses project it to onlineModelId.
        key = selection.get("onlineModelId") or selection.get("provider")
        return cards.get(key, {"onlineModelId": None, "provider": selection.get("provider")})

    result = {}
    if insight:
        profile, revision = insight_profile(settings)
        for role in insight:
            result[role] = {"scope": "book" if revision else "global", **summary(profile[role])}
    if translation:
        defaults = {row["domain"]: row["payload"] for row in settings["settings"]}
        effective = merge_settings(defaults["translation"], memory)
        if "local" in translation:
            result["local"] = {k: effective[k] for k in PAGE_OPTIONS if k in effective}
            if not args.chapter:
                style = defaults["text_style_defaults"]
                result["local"]["newPageStyle"] = {k: style[k] for k in ("inpaintMethod", "fontFamily") if k in style}
        for role in translation - {"local"}:
            override = memory.get(role, {})
            if role == "proofreading":
                config = effective[role]
                result[role] = {"scope": "chapter" if "rounds" in override else "global",
                                "enabled": config["enabled"], "rounds": [summary(r) for r in config["rounds"]]}
            elif "provider" in override or "onlineModelId" in override:
                result[role] = {"scope": "chapter", **summary(override)}
            else:
                result[role] = {"scope": "global", **summary(defaults["translation"][role])}
    return {role: result[role] for role in args.roles}
