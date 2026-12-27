"""Read-only views for a continuation. Use the existing OpenAPI commands for edits."""

import json

from saber_cli.client import staged_output, usage
from saber_cli.review import asset_image, save_columns


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _book_settings(client, book_id, path):
    settings = client.call("getSettings", arguments={"book_id": book_id, "domains": "insight,online_models"})
    defaults = {s["domain"]: s["payload"] for s in settings["settings"]}
    book = next((row for row in settings["bookSettings"] if row["domain"] == "insight"), None)
    profile = book["payload"] if book else defaults["insight"]
    edit = {"bookId": book_id, "domain": "insight", "baseRevision": book["revision"] if book else 0,
            "payload": profile}
    with staged_output(path) as out:
        _write(out, {"bookSettings": [edit]})
    keys = {row["provider"] for row in settings["credentials"]
            if row["domain"] == "online_model_connection" and row["hasKey"]}
    cards = [
        {"onlineModelId": model["id"], "model": model["modelName"], "operation": model["operation"],
         "provider": model["connection"]["provider"], "hasKey": model["connection"]["id"] in keys}
        for model in defaults["online_models"]["models"]
        if model["operation"] in {"vision", "text", "textToImage", "imageToImage"}
    ]
    return {"scope": "book" if book else "global", "template": str(path), "cards": cards,
            "selected": {key: profile[key] for key in ("vlm", "chat", "imageGen", "imageEdit")}}


def status(client, args):
    state = client.call("getContinuationProject", arguments={"book_id": args.book_id})
    project = state.pop("project")
    if args.settings:
        state["settings"] = _book_settings(client, args.book_id, args.settings.expanduser().absolute())
    if project:
        state.update({key: project[key] for key in ("projectId", "episode", "sourceRunId", "revision", "config")})
        if "typesettingChapterId" in project:
            state["typesettingChapterId"] = project["typesettingChapterId"]
        state["scriptRevision"] = (project["script"] or {}).get("revision", 0)
        state["pages"] = []
        for page in project["pages"]:
            versions = page["imageVersions"]
            active = next((v for v in versions if v["active"]), {})
            row = {"page": page["ordinal"], "id": page["continuationPageId"], "revision": page["revision"],
                   "board": page["payload"].get("staleReason") or page["payload"]["status"],
                   "active": active.get("version"), "versions": [v["version"] for v in versions]}
            missing = [role["name"] for role in page.get("castReferences", []) if role.get("needsReference")]
            if missing:
                row["needsReference"] = missing
            if active:
                row["review"] = [i["severity"] for i in active["review"]["issues"]] if "review" in active else None
                row["reviewRedrawsRemaining"] = page["reviewRedrawsRemaining"]
                row["lettering"] = ("pending" if page.get("letteringPending") else
                                    "editable" if active.get("editableDialogue") else "embedded")
            state["pages"].append(row)
    return state


def _select(rows, numbers, key):
    if not numbers:
        return rows
    wanted = set(numbers)
    selected = [row for row in rows if row[key] in wanted]
    if len(selected) != len(wanted):
        usage(f"Unknown {key}. Check the requested pages or versions.")
    return selected


def _save_image(client, asset, path):
    with asset_image(client, asset, path.parent.parent / "image") as image:
        image.convert("RGB").save(path, "PNG", compress_level=2)


def source(client, args):
    material = client.call("getContinuationSource", arguments={"project_id": args.project_id})
    target = args.output.expanduser().absolute()
    with staged_output(target) as out:
        out.mkdir()
        (out / "book.md").write_text(material.pop("content"), encoding="utf-8")
        if ending := material.pop("previousEpisode", None):
            _write(out / "previous.json", ending)
            _save_image(client, ending["assetId"], out / "previous.png")
        _write(out / "source.json", material)
        if args.pages:
            for page in _select(material["pages"], args.pages, "pageNumber"):
                _save_image(client, page["assetId"], out / f'{page["pageNumber"]:04d}.png')
    return {"directory": str(target), "pages": len(material["pages"]), "tokenCount": material["tokenCount"],
            "previousEpisode": bool(ending), "revision": material["revision"]}


def _references(client, project, pages, out):
    assets = {}

    def add(label, asset):
        if asset not in assets:
            assets[asset] = f"ref-{len(assets) + 1:02d}.png"
            _save_image(client, asset, out / assets[asset])
        return f"- {label} [{asset}]({assets[asset]})"

    lines = [add("画风", asset) for asset in project["styleAssetIds"]]
    for ref in project.get("sceneReferences", []):
        lines.append(add(f'{ref["kind"]} {ref["name"]} · {ref["scene"] or "通用"}', ref["assetId"]))
    for page in pages:
        for role in page.get("castReferences", []):
            form = next((f for f in role["forms"] if f["formId"] == role["activeFormId"]), None)
            label = f'第 {page["ordinal"]} 页 · {role["name"]}'
            lines.append(add(f'{label} · {form["name"]}', form["assetId"]) if form else f"- {label} · 未选造型")
    (out / "references.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(assets)


def _page_views(client, page, size, versions, out):
    from PIL import Image, ImageOps
    from src.shared.continuation_guide import figure_labels, guide_png

    prefix = f'{page["ordinal"]:04d}'
    payload = page["payload"]
    _write(out / f"{prefix}.json", {"baseRevision": page["revision"], "payload": payload})
    views = []
    if panels := payload.get("panels"):
        path = out / f"{prefix}-guide.png"
        path.write_bytes(guide_png(panels, size))
        labels = " ".join(f"{letter}={name}" for name, letter in figure_labels(panels).items())
        views.append((f"当前草图 {labels}".strip(), path))
    active = [v for v in page["imageVersions"] if v["active"]]
    selected = _select(page["imageVersions"], versions, "version") if versions else []
    for version in active + [v for v in selected if not v["active"]]:
        path = out / f'{prefix}-v{version["version"]}.png'
        _save_image(client, version["assetId"], path)
        views.append((f'{"采用" if version["active"] else "候选"} v{version["version"]}', path))
    links = [f"[{label}]({path.name})" for label, path in views]
    if len(views) > 1:
        columns = []
        for _, path in views:
            with Image.open(path) as image:
                columns.append(ImageOps.pad(image.convert("RGB"), (640, round(640 * size[1] / size[0])),
                                            color="#e8e8e8"))
        save_columns(columns, out / f"{prefix}-compare.png")
        links.insert(0, f"[对照]({prefix}-compare.png)")
    return " · ".join(links).replace("|", "\\|").replace("\n", " ")


def proof(client, args):
    project = client.call("getContinuationProject", arguments={"book_id": args.book_id})["project"]
    if not project:
        usage("No continuation draft. Check continuation status first.")
    pages = _select(project["pages"], args.pages, "ordinal")
    target = args.output.expanduser().absolute()
    size = tuple(map(int, project["imageSize"].split("x")))
    headings = ["页与分镜版本", "图稿（从左到右）", "情节与动作", "人物与造型", "画风与构图", "跨页衔接", "对白与读序", "修订复看"]
    sheet = ["| " + " | ".join(headings) + " |", "|" + " --- |" * len(headings)]
    with staged_output(target) as out:
        out.mkdir()
        _write(out / "project.json", {**project, "pages": pages})
        if script := project["script"]:
            (out / "script.md").write_text(script["content"], encoding="utf-8")
        count = _references(client, project, pages, out) if args.with_references else 0
        for page in pages:
            views = _page_views(client, page, size, args.versions, out)
            label = f'[{page["ordinal"]}]({page["ordinal"]:04d}.json) r{page["revision"]}'
            sheet.append(f"| {label} | {views} |" + "   |" * (len(headings) - 2))
        (out / "review.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    return {"directory": str(target), "projectId": project["projectId"], "revision": project["revision"],
            "pages": len(pages), "reviewSheet": "review.md", "references": count}
