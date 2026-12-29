"""Continuation files and proofs backed by the workbench API."""

import json

from saber_cli.client import staged_output, usage
from saber_cli.review import SHEET_HEIGHT, as_rgb, asset_image, page_view_size, save_columns, save_page_views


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
        if model["operation"] in {"vision", "text", "embedding", "textToImage", "imageToImage"}
    ]
    return {"scope": "book" if book else "global", "template": str(path), "cards": cards,
            "selected": {key: profile[key] for key in ("vlm", "chat", "embedding", "imageGen", "imageEdit")}}


def status(client, args):
    state = client.call("getContinuationProject", arguments={"book_id": args.book_id})
    project = state.pop("project")
    state["canImportArtwork"] = "importContinuationPageImage" in client.operations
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
            cast = page.get("castReferences", [])
            unlinked = [role["name"] for role in cast if not role["characterId"]]
            missing = [role["name"] for role in cast if role["characterId"] and not role["activeFormId"]]
            if unlinked:
                row["unlinkedCharacters"] = unlinked
            if missing:
                row["needsReference"] = missing
            if active:
                row["review"] = [i["severity"] for i in active["review"]["issues"]] if "review" in active else None
                row["reviewRedrawsRemaining"] = page["reviewRedrawsRemaining"]
                row["lettering"] = ("pending" if page.get("letteringPending") else
                                    "editable" if active.get("editableDialogue") else "embedded")
            state["pages"].append(row)
    return state


def save_script(client, args):
    try:
        content = args.input.expanduser().read_text("utf-8-sig")
    except UnicodeDecodeError:
        usage("Expected a UTF-8 script.")
    saved = client.call("updateContinuationScript", arguments={"project_id": args.project_id},
                        body={"baseRevision": args.revision, "content": content})
    return {"projectId": saved["projectId"], "scriptRevision": saved["revision"]}


def _select(rows, numbers, key):
    if not numbers:
        return rows
    wanted = set(numbers)
    selected = [row for row in rows if row[key] in wanted]
    if len(selected) != len(wanted):
        usage(f"Unknown {key}. Check the requested pages or versions.")
    return selected


def _save_image(client, asset, path, *, max_side=None):
    with asset_image(client, asset, path.parent.parent / "image") as image:
        info = {"width": image.width, "height": image.height}
        if max_side:
            w, h = page_view_size(*image.size, max_side)
            if max_side <= SHEET_HEIGHT and h > max(2 * w, SHEET_HEIGHT):
                # Convert once, otherwise each sheet paste converts the entire strip.
                strip = image if image.size == (w, h) else image.resize((w, h))
                info["segments"] = save_page_views([as_rgb(strip)], path, image.height)
            image.thumbnail((max_side, max_side))
        as_rgb(image).save(path, "PNG", compress_level=2)
        return info


def source(client, args):
    if args.max_side is not None and (not args.pages or args.max_side < 1):
        usage("--max-side needs a positive pixel length and --pages.")
    material = client.call("getContinuationSource", arguments={"project_id": args.project_id})
    target = args.output.expanduser().absolute()
    with staged_output(target) as out:
        out.mkdir()
        (out / "book.md").write_text(material.pop("content"), encoding="utf-8")
        if ending := material.pop("previousEpisode", None):
            _write(out / "previous.json", ending)
            _save_image(client, ending["assetId"], out / "previous.png")
        if args.pages:
            for page in _select(material["pages"], args.pages, "pageNumber"):
                page.update(_save_image(
                    client, page["assetId"], out / f'{page["pageNumber"]:04d}.png', max_side=args.max_side,
                ))
        _write(out / "source.json", material)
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
            if form:
                lines.append(add(f'{label} · {form["name"]}', form["assetId"]))
            else:
                reason = "未选造型" if role["characterId"] else "未关联人物档案"
                lines.append(f"- {label} · {reason}")
    (out / "references.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(assets)


def _redraw_detail(original, candidate, output):
    """Show a local redraw at its native size, including the edges of the repair."""
    from PIL import Image, ImageChops

    with Image.open(original) as before, Image.open(candidate) as after:
        if before.size != after.size:
            return False
        box = ImageChops.difference(before, after).getbbox()
        if not box:
            return False
        left, top, right, bottom = box
        margin = max(16, min(before.size) // 24)
        crop = (max(0, left - margin), max(0, top - margin),
                min(before.width, right + margin), min(before.height, bottom + margin))
        if crop == (0, 0, *before.size):
            return False
        save_columns([before.crop(crop), after.crop(crop)], output)
        return True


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
    details = []
    adopted = None
    for version in active + [v for v in selected if not v["active"]]:
        number = version["version"]
        path = out / f"{prefix}-v{number}.png"
        _save_image(client, version["assetId"], path)
        views.append((f'{"采用" if version["active"] else "候选"} v{number}', path))
        if version["active"]:
            adopted = path
        elif adopted:
            detail = out / f"{adopted.stem}-v{number}-detail.png"
            if _redraw_detail(adopted, path, detail):
                details.append((f"局部对照 v{number}", detail))
    links = [f"[{label}]({path.name})" for label, path in views + details]
    if len(views) > 1:
        columns = []
        for _, path in views:
            with Image.open(path) as image:
                columns.append(ImageOps.pad(image.convert("RGB"), (640, round(640 * size[1] / size[0])),
                                            color="#e8e8e8"))
        save_columns(columns, out / f"{prefix}-compare.png")
        links.insert(0, f"[对照]({prefix}-compare.png)")
    return " · ".join(links).replace("|", "\\|").replace("\n", " ")


def _panel_script(pages):
    lines = []
    for page in pages:
        payload = page["payload"]
        if not (panels := payload.get("panels")):
            continue
        lines.append(f'## 第 {page["ordinal"]} 页 {payload.get("scene", "")}'.rstrip())
        if continuity := payload.get("continuityText"):
            lines.append(continuity)
        lines.extend(f"换装 · {name}：{outfit}" for name, outfit in payload.get("outfitChanges", {}).items())
        lines.append("")
        for i, panel in enumerate(panels, 1):
            lines.append(f'- P{i} {panel["action"]}')
            for j, line in enumerate(panel["dialogue"], 1):
                speaker = f'{line["speaker"]}：' if line["speaker"] else ""
                lines.append(f'  - {i}.{j} {speaker}{line["text"]}')
        lines.append("")
    return "\n".join(lines)


def proof(client, args):
    project = client.call("getContinuationProject", arguments={"book_id": args.book_id})["project"]
    if not project:
        usage("No continuation draft. Check continuation status first.")
    pages = _select(project["pages"], args.pages, "ordinal")
    target = args.output.expanduser().absolute()
    size = tuple(map(int, project["imageSize"].split("x")))
    headings = ["页与分镜版本", "图稿（从左到右）", "人物、动作与画面", "读序与声源", "前后页衔接", "取舍与复看"]
    sheet = ["| " + " | ".join(headings) + " |", "|" + " --- |" * len(headings)]
    with staged_output(target) as out:
        out.mkdir()
        _write(out / "project.json", {**project, "pages": pages})
        if script := project["script"]:
            (out / "script.md").write_text(script["content"], encoding="utf-8")
        if panel_script := _panel_script(pages):
            (out / "panels.md").write_text(panel_script, encoding="utf-8")
        count = _references(client, project, pages, out) if args.with_references else 0
        for page in pages:
            views = _page_views(client, page, size, args.versions, out)
            label = f'[{page["ordinal"]}]({page["ordinal"]:04d}.json) r{page["revision"]}'
            sheet.append(f"| {label} | {views} |" + "   |" * (len(headings) - 2))
        (out / "review.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    return {"directory": str(target), "projectId": project["projectId"], "revision": project["revision"],
            "pages": len(pages), "reviewSheet": "review.md", "references": count,
            "panelScript": "panels.md" if panel_script else None}
