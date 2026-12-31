"""Chapter proof sheets and corrections tied to the reviewed document revisions."""

from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import gettempdir
import time

from saber_cli.client import CommandError, SaberClient, staged_output, staging_directory, usage


TEXT_FIELDS = ("translatedText", "coords", "fontSize", "lineSpacing", "textDirection", "inlineAlign",
               "blockAlign", "textColor", "strokeEnabled", "strokeColor", "strokeWidth")
OMITTED_DEFAULTS = {"position": {"x": 0, "y": 0}, "rotationAngle": 0}
REVIEW_PATCH_FIELDS = ("originalText", *TEXT_FIELDS, "fontId", *OMITTED_DEFAULTS)
SHEET_HEIGHT = 1600


def image_status(page):
    return {"pageId": page.get("id"), "documentRevision": page["documentRevision"],
            "renderedRevision": page["renderedRevision"], "renderStatus": page["renderStatus"]}


def wait_for_image(client, page, kind, *, revision=None, timeout=30):
    """A repair reserves its revision before it replaces the previous background."""
    if revision is None:
        revision = page["documentRevision"]
    deadline = time.monotonic() + timeout
    while True:
        if page["documentRevision"] != revision:
            raise CommandError("revision_conflict", "Page changed. Review the current version.",
                               details=image_status(page))
        if kind == "source" or page["renderStatus"] not in ("awaiting_repair", "stale", "rendering"):
            return page
        if time.monotonic() >= deadline:
            raise CommandError("wait_timeout", "The image is not ready. Check the pending repair or render.",
                               details=image_status(page))
        time.sleep(0.3)
        page = client.call("getPageSummary", arguments={"page_id": page["id"]})


def image_asset(page: dict, kind: str) -> str:
    url = page.get(kind + "Url")
    current = page["renderStatus"] == "ready" and page["renderedRevision"] == page["documentRevision"]
    failed_repair = page["renderStatus"] == "repair_failed" and kind != "source"
    if not url or failed_repair or (kind == "translated" and not current):
        hint = " To inspect originals before lettering, use chapters review --source-only." if kind == "translated" else ""
        raise CommandError("image_unavailable", f"No current {kind} image for this page.{hint}", details=image_status(page))
    return url.rsplit("/", 1)[-1]


@contextmanager
def asset_image(client, asset_id, path):
    from PIL import Image, ImageOps

    client.call("getImmutableAsset", arguments={"asset_id": asset_id}, output=path, overwrite=True)
    with Image.open(path) as image:
        ImageOps.exif_transpose(image, in_place=True)
        yield image


@contextmanager
def _page_bitmap(client, asset_id, page, directory):
    size = page["width"], page["height"]
    if None in size:
        source_id = image_asset(page, "source")
        if source_id != asset_id:
            with asset_image(client, source_id, directory / "source") as source:
                size = source.size
    with asset_image(client, asset_id, directory / "asset") as image:
        yield image, image.size if None in size else size


def _image_box(image, size, region):
    """Map original page coordinates to the asset, including 2× renders."""
    width, height = size
    x, y, w, h = region
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        usage("Use a positive rectangle inside the original page.")
    sx, sy = image.width / width, image.height / height
    return round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)


def crop_image(client: SaberClient, asset_id, page, region, output, overwrite):
    target = output.expanduser().absolute()
    with staged_output(target, overwrite=overwrite) as result:
        with _page_bitmap(client, asset_id, page, result.parent) as (image, size):
            with image.crop(_image_box(image, size, region)) as crop:
                crop.save(result, "PNG")
    return {"path": str(target), "bytes": target.stat().st_size, "contentType": "image/png", "region": region}


def sample_colors(client, asset_id, page, regions):
    from PIL import ImageStat

    samples = []
    with staging_directory(Path(gettempdir())) as directory:
        with _page_bitmap(client, asset_id, page, directory) as (image, size):
            for region in regions:
                with image.crop(_image_box(image, size, region)) as crop:
                    rgb = ImageStat.Stat(crop.convert("RGB")).median
                    samples.append({"region": region, "color": "#%02x%02x%02x" % tuple(rgb)})
    return {"samples": samples}


def _lines(document, source_id, bounds):
    by_id = {b["bubbleId"]: b for b in sorted(document["bubbles"], key=lambda b: b["ordinal"])}
    for index, bubble_id in enumerate(document.get("readingOrder") or by_id, 1):
        bubble = by_id[bubble_id]
        p = bubble["payload"]
        row = {"n": index, "bubbleId": bubble_id, "fontId": bubble["fontId"]}
        for key in ("originalText", *TEXT_FIELDS):
            row[key] = p[key]
        for key, default in OMITTED_DEFAULTS.items():
            if p[key] != default:
                row[key] = p[key]
        if p.get("richText") and len(p["richText"]["runs"]) > 1:
            row["mixedStyles"] = True
        region = p.get("sourceRegion")
        if region and region["assetId"] == source_id:
            if region["coords"] != p["coords"] or region["rotationAngle"] != p["rotationAngle"]:
                row["sourceRegion"] = region
            if bubble_id in bounds and p["translatedText"].strip():
                # Compare the rendered layer with the original, even after moving its box.
                left, top, right, bottom = region["coords"]
                x, y, w, h = bounds[bubble_id]
                row["centerDelta"] = {"x": x + (w - left - right) / 2, "y": y + (h - top - bottom) / 2}
        yield row


def page_summary(document, source_id=None, layers=()):
    bounds = {layer["bubbleId"]: layer["bounds"] for layer in layers
              if layer.get("bubbleId") and layer["visible"] and layer.get("bounds")}
    return {"pageId": document["pageId"], "documentRevision": document["documentRevision"],
            "defaultFontId": document.get("defaultFontId"), "bubbles": list(_lines(document, source_id, bounds))}


def _fit_tile(width, height, side):
    scale = side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def reference_sheet(_client, args):
    """Use explicit crops from the viewed files, independent of page and storyboard coordinates."""
    from PIL import Image, ImageOps

    count = len(args.tile)
    columns = args.columns if args.columns is not None else math.ceil(math.sqrt(count))
    if not 1 <= columns <= count:
        usage("Use between one and the number of tiles for --columns.")
    side = 512
    size = (columns * side, math.ceil(count / columns) * side)
    target = args.output.expanduser().absolute()
    with staged_output(target) as result, Image.new("RGB", size, "white") as sheet:
        for i, (path, *values) in enumerate(args.tile):
            if values and (len(values) != 4 or not all(v.isdecimal() for v in values)):
                usage("Use --tile FILE [X Y WIDTH HEIGHT] in local pixels.")
            with Image.open(Path(path).expanduser()) as original:
                ImageOps.exif_transpose(original, in_place=True)
                crop = original.crop(_image_box(original, original.size, map(int, values))) if values else original
                tile = crop.convert("RGBA").resize(_fit_tile(*crop.size, side - 8), Image.Resampling.LANCZOS)
                x = i % columns * side + (side - tile.width) // 2
                y = i // columns * side + (side - tile.height) // 2
                sheet.paste(tile, (x, y), tile)
        sheet.save(result, "PNG", compress_level=2)
    return {"path": str(target), "tiles": count, "columns": columns, "width": size[0], "height": size[1]}


def _save_grid(path, tiles, columns, width, height):
    from PIL import Image, ImageDraw

    columns = min(columns, len(tiles))
    with Image.new("RGB", (columns * width, math.ceil(len(tiles) / columns) * height), "#f0f1f3") as sheet:
        draw = ImageDraw.Draw(sheet)
        for i, (page, row, views) in enumerate(tiles):
            x, y = i % columns * width, i // columns * height
            label = f'p.{page}  #{row["n"]}'
            if len(views) == 2:
                label += (f'   {row["fontSize"]:g}px {row["textDirection"][0].upper()}'
                          f'   inline {row["inlineAlign"]}   block {row["blockAlign"]}')
                if delta := row.get("centerDelta"):
                    label += f'   x{delta["x"]:+g} y{delta["y"]:+g}'
            draw.text((x + 6, y + 2), label, fill="#162530", font_size=18)
            group_width = sum(tile.width for tile in views) + 4 * (len(views) - 1)
            x += (width - group_width) // 2
            for tile in views:
                sheet.paste(tile, (x, y + 24 + (height - 30 - tile.height) // 2))
                x += tile.width + 4
        sheet.save(path, compress_level=2)


class _UnchangedSheets:
    """Show source evidence where the first draft repeated the OCR verbatim."""

    def __init__(self, output):
        self.output = output
        self.files = []
        self.tiles = []

    def add(self, image, page, rows):
        from PIL import Image, ImageOps
        from src.core.bubble_geometry import crop_bubble

        for row in rows:
            source = "".join(row["originalText"].split()).casefold()
            target = "".join(row["translatedText"].split()).casefold()
            if source != target or not any(c.isalnum() for c in source):
                continue
            region = row.get("sourceRegion", row)
            x, y, right, bottom = region["coords"]
            pad = round(min(right - x, bottom - y) / 3) + 4
            box = (max(0, x - pad), max(0, y - pad), min(image.width, right + pad), min(image.height, bottom + pad))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            with crop_bubble(image, box, region.get("rotationAngle", 0)) as crop:
                tile = ImageOps.contain(crop, (276, 202), Image.Resampling.LANCZOS)
            self.tiles.append((page, row, [tile]))
            if len(self.tiles) == 20:
                self.flush()

    def flush(self):
        if not self.tiles:
            return
        name = f"unchanged-{len(self.files) + 1:03}.png"
        _save_grid(self.output / name, self.tiles, 4, 288, 238)
        self.files.append(name)
        self.tiles.clear()


def _bubble_region(row, width, height):
    """Keep the same page-space window for both images so offsets remain visible."""
    from src.core.bubble_geometry import rotated_box_polygon

    position = row.get("position", {})
    dx, dy = position.get("x", 0), position.get("y", 0)
    original = row.get("sourceRegion", row)
    points = rotated_box_polygon(original["coords"], original.get("rotationAngle", 0))
    target = rotated_box_polygon(row["coords"], row.get("rotationAngle", 0))
    points.extend((x + dx, y + dy) for x, y in target)
    xs, ys = zip(*points)
    # Short replies still need enough context to see the space around them.
    pad = max((max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2, 2 * row["fontSize"])
    left, top = max(0, math.floor(min(xs) - pad)), max(0, math.floor(min(ys) - pad))
    right, bottom = min(width, math.ceil(max(xs) + pad)), min(height, math.ceil(max(ys) + pad))
    return left, top, right - left, bottom - top


def _bubble_tiles(rows, width, height):
    for row in rows:
        region = _bubble_region(row, width, height)
        rw, rh = region[2:]
        if min(rw, rh) > 0:
            yield row, region, _fit_tile(rw, rh, 276), []


def as_rgb(image):
    return image if image.mode == "RGB" else image.convert("RGB")


def save_columns(columns, path, top=0, bottom=None):
    from PIL import Image

    width, height = columns[0].size
    with Image.new("RGB", (len(columns) * width, (bottom or height) - top)) as sheet:
        for index, column in enumerate(columns):
            sheet.paste(column, (index * width, -top))
        sheet.save(path, "PNG", compress_level=2)


def compare_preview(client, page, params, body, files, args):
    """Keep the source and proposed composite at the same scale for lettering review."""
    from PIL import Image

    if body.get("baseRevision") != page["documentRevision"]:
        raise CommandError("revision_conflict", "Page changed. Review the current version before comparing.")
    x, y, w, h = args.region
    target = args.output.expanduser().absolute()
    with staged_output(target, overwrite=args.overwrite) as result:
        preview = result.parent / "preview"
        client.call("previewPageLayers", arguments=params, body=body, files=files, output=preview)
        with (
            asset_image(client, image_asset(page, "source"), result.parent / "source") as original,
            original.crop((x, y, x + w, y + h)) as crop,
            Image.open(preview) as draft,
        ):
            if draft.size != crop.size:
                raise CommandError("invalid_response", "Preview dimensions differ from the requested region.")
            save_columns([crop, draft], result)
    return {"path": str(target), "bytes": target.stat().st_size, "contentType": "image/png",
            "region": args.region, "documentRevision": page["documentRevision"], "views": ["source", "preview"]}


def rendered_pixels(width, height, samples):
    return {"width": width, "height": height, "rgbSha256": sha256(samples).hexdigest()}


def save_asset_view(client, asset, path, *, max_side=None):
    with asset_image(client, asset, path.parent.parent / "image") as original:
        # Palette and bilevel images otherwise use nearest-neighbour sampling even for previews.
        image = as_rgb(original)
        info = {"width": image.width, "height": image.height}
        if max_side:
            w, h = page_view_size(*image.size, max_side)
            if max_side <= SHEET_HEIGHT and h > max(2 * w, SHEET_HEIGHT):
                strip = image if image.size == (w, h) else image.resize((w, h))
                info["segments"] = save_page_views([strip], path, image.height)
            image.thumbnail((max_side, max_side))
        image.save(path, "PNG", compress_level=2)
        return info


def page_view_size(width, height, max_width):
    w = min(width, max_width)
    return w, max(1, round(height * w / width))


def save_page_views(columns, prefix, original_height):
    # Divide strips evenly, keeping enough shared context to read across cuts.
    h = columns[0].height
    overlap = 128
    count = max(1, math.ceil((h - overlap) / (SHEET_HEIGHT - overlap)))
    sheets = []
    for index in range(count):
        top = round(index * (h - overlap) / count)
        bottom = round((index + 1) * (h - overlap) / count) + overlap
        path = prefix.with_name(f"{prefix.stem}-{index + 1:02d}of{count:02d}.png")
        save_columns(columns, path, top, bottom)
        sheets.append({"file": path.name, "y": [round(top * original_height / h), round(bottom * original_height / h)]})
    return sheets


def _pairs(client, ordinal, assets, output, rows, checks, with_bubbles):
    from PIL import Image

    # The original always comes first. PageSummary dimensions are nullable.
    columns = []
    tiles = []
    rendered = None
    for kind, asset_id in assets.items():
        with asset_image(client, asset_id, output.parent / kind) as image:
            if kind == "source":
                width, height = image.size
                w, h = page_view_size(width, height, 960)
                if with_bubbles:
                    tiles = list(_bubble_tiles(rows, width, height))
            rgb = as_rgb(image)
            if kind == "translated":
                # Bind the review to the full-size result, before making proof thumbnails.
                rendered = rendered_pixels(rgb.width, rgb.height, rgb.tobytes())
            if kind == "source" and checks:
                checks.add(rgb, ordinal, rows)
            if kind != "clean":
                for _, region, size, views in tiles:
                    box = _image_box(rgb, (width, height), region)
                    views.append(rgb.resize(size, Image.Resampling.LANCZOS, box=box))
            columns.append(rgb.resize((w, h), Image.Resampling.LANCZOS))

    bubble_sheets = []
    for start in range(0, len(tiles), 8):
        name = f"{ordinal:04d}-bubbles-{len(bubble_sheets) + 1:02d}.png"
        group = [(ordinal, row, views) for row, _, _, views in tiles[start:start + 8]]
        cols = 2 if rendered else 4
        _save_grid(output / name, group, cols, 1152 // cols, 306)
        bubble_sheets.append(name)

    sheets = save_page_views(columns, output / f"{ordinal:04d}", height)
    return width, height, sheets, bubble_sheets, rendered


def download_checkpoint(client, page_id, output, *, overwrite=False):
    file = client.call("getEditorDocument", arguments={"page_id": page_id, "checkpoint": 1},
                       output=output, overwrite=overwrite)
    file["documentRevision"] = file.pop("revision")
    return {**file, "pageId": page_id}


def chapter_review_index(client, chapter_id, numbers):
    query = {"chapter_id": chapter_id}
    if numbers and "pages" in client.operation("getChapterReview").query_names:
        query["pages"] = ",".join(map(str, numbers))
    chapter = client.call("getChapterReview", arguments=query)
    chapter.setdefault("pageCount", len(chapter["items"]))
    return chapter


def import_text(client, args):
    """Preview the original Saber document. Apply only changes verified by the existing importer."""
    target = {"chapter_id": args.chapter_id}
    preview = client.call("previewChapterTextImport", arguments=target, files={"file": args.file.expanduser()})
    chapter = chapter_review_index(client, args.chapter_id, args.pages)
    pages = {i["page"]["id"]: i["page"] for i in chapter["items"]}
    wanted = set(args.pages or [])
    changes, conflicts = [], []
    unchanged = 0
    for entry in preview["pages"]:
        page_id = entry["pageId"]
        page = pages.get(page_id, {})
        number = page.get("ordinal")
        if args.pages and number not in wanted:
            continue
        wanted.discard(number)
        issues = entry["issues"]
        if not issues and not page:
            issues = ["missing_page"]
        if entry["changes"] and page.get("isImageTranslation"):
            issues = ["image_translation"]
        if issues or entry["status"] != "match":
            conflicts.append({"page": number, "pageId": page_id, "issues": issues})
        elif entry["changes"]:
            changes.append(entry)
        else:
            unchanged += 1
    if wanted:
        usage(f"No matching file page for current chapter page(s): {sorted(wanted)}.")
    if args.apply and conflicts:
        raise CommandError("revision_conflict", "No pages submitted. Review the conflicts or select matching pages.",
                           details={"conflicts": conflicts})
    if args.apply and changes:
        return client.call("commitChapterTextImport", arguments=target, body={"confirmedPages": changes},
                           key=args.idempotency_key)
    return {"conflicts": conflicts, "unchanged": unchanged,
            "changes": [{"page": pages[p["pageId"]]["ordinal"], "count": len(p["changes"]),
                         "fields": sorted({k for c in p["changes"] for k in c["fields"]})} for p in changes]}


def chapter_review(client: SaberClient, args):
    target = args.output.expanduser().absolute()
    chapter = chapter_review_index(client, args.chapter_id, args.pages)
    pages = [item["page"] for item in chapter["items"]]
    if args.pages:
        wanted = set(args.pages)
        pages = [p for p in pages if p["ordinal"] in wanted]
        if len(pages) != len(wanted):
            usage("Unknown page number. Check the chapter's one-based ordinals.")
    if not pages:
        usage("No pages to review.")
    continuation = chapter.get("continuation")
    if args.source_only:
        columns = ("页与版本", "原图与框号", "读序、分句及待核处")
    elif continuation:
        columns = ("排字页与版本 · 底图", "底图与成品", "台词与声源", "排版与画面字", "连读与复看")
    else:
        columns = ("页与版本", "原译对照", "完整", "译意", "位置", "字号", "断句", "字效", "画面")
    sheet = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    pairs = bubbles = bubble_sheets = 0
    with staged_output(target) as output:
        output.mkdir()
        checks = _UnchangedSheets(output) if args.check_unchanged else None
        with (output / "dialogue.jsonl").open("w", encoding="utf-8") as dialogue:
            for summary in sorted(pages, key=lambda p: p["ordinal"]):
                page = summary if args.source_only and not args.with_clean else wait_for_image(client, summary, "translated")
                doc = client.call("getPageDocument", arguments={"page_id": page["id"]})
                number = summary["ordinal"]
                revisions = {page["documentRevision"], doc["documentRevision"]}
                raster = page.get("isImageTranslation", False)
                if raster:
                    # Text from an older editable draft is not part of the raster result.
                    doc = dict(doc, bubbles=[], readingOrder=None)
                layers = ()
                if args.with_bubbles and doc["bubbles"] and not args.source_only:
                    snapshot = client.call("getPageLayers", arguments={"page_id": page["id"]})
                    revisions.add(snapshot["documentRevision"])
                    layers = snapshot["layers"]
                if args.with_checkpoints and not raster:
                    backup = download_checkpoint(client, page["id"], output / f"{number:04d}.zip")
                    revisions.add(backup["documentRevision"])
                if len(revisions) != 1:
                    raise CommandError("revision_conflict", "Page changed while collecting the review.",
                                       details={"pageId": page["id"], "ordinal": page["ordinal"]})
                views = ["source"] if args.source_only else ["source", "translated"]
                if args.with_clean and not raster and page.get("cleanUrl"):
                    views.insert(1, "clean")
                assets = {kind: image_asset(page, kind) for kind in views}
                detail = page_summary(doc, assets["source"], layers)
                rows = detail["bubbles"]
                width, height, images, details, rendered = _pairs(
                    client, number, assets, output, rows, checks, args.with_bubbles,
                )
                if args.with_bubbles:
                    detail["bubbleSheets"] = details
                    bubble_sheets += len(details)
                detail.update(page=number, chapterPageCount=chapter["pageCount"],
                              width=width, height=height, views=views, pairs=images, rendered=rendered,
                              logicalSourcePath=page.get("logicalSourcePath"), pageStyleDefaults=doc.get("pageStyleDefaults"),
                              isImageTranslation=raster,
                              isManuallyAnnotated=doc.get("isManuallyAnnotated", False))
                filename = f"{number:04d}.json"
                (output / filename).write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf-8")
                links = [f'[整{i}]({image["file"]})' for i, image in enumerate(images, 1)]
                links.extend(f"[框{i}]({name})" for i, name in enumerate(details, 1))
                label = f'[{number}]({filename}) v{doc["documentRevision"]}'
                if continuation:
                    label += f' · {summary["logicalSourcePath"]}'
                if raster:
                    label += "（含字画稿）" if continuation else "（生图，无分层工程）"
                sheet.append(f"| {label} | {' '.join(links)} |" + "   |" * (len(columns) - 2))
                lines = [[row["n"], row["originalText"], row["translatedText"]] for row in rows]
                entry = {"page": number, "file": filename, "lines": lines}
                if args.source_only:
                    entry.update(source=page.get("logicalSourcePath"), boxes=[row["coords"] for row in rows])
                dialogue.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                pairs += len(images)
                bubbles += len(rows)
        if checks:
            checks.flush()
        (output / "review.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    return {"directory": str(target), "dialogue": "dialogue.jsonl", "reviewSheet": "review.md", "pages": len(pages),
            "bubbles": bubbles, "pairs": pairs, "bubbleSheets": bubble_sheets,
            "unchangedSheets": checks.files if checks else []}


def _reviewed_bubbles(directory: Path, page: dict) -> tuple[dict, dict]:
    number = page["ordinal"]
    path = directory / f"{number:04d}.json"
    try:
        reviewed = json.loads(path.read_text(encoding="utf-8-sig"))
        if reviewed["pageId"] != page["id"] or reviewed["documentRevision"] != page["documentRevision"]:
            raise CommandError("revision_conflict", f"Page {number} changed or belongs to another chapter. Review it again.")
        rows = {str(row["n"]): {**OMITTED_DEFAULTS, **row} for row in reviewed["bubbles"]}
        if not all(row.get("bubbleId") for row in rows.values()):
            usage(f"Missing bubble ID in {path.name}. Review this page again.")
        return reviewed, rows
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        usage(f"Missing or invalid {path.name}. Review this page again.")


def _addition(page, style, fields, index):
    from src.core.bubble_geometry import bubble_fields, direction_from_coords, rotated_box_polygon

    if not style:
        usage("Collect a new review to inherit the page style for added boxes.")
    if not isinstance(fields, dict) or fields.keys() - REVIEW_PATCH_FIELDS:
        usage("Each entry in add must be a bubble with coords and supported text fields.")
    coords = fields.get("coords")
    if (not isinstance(coords, list) or len(coords) != 4 or not all(type(n) is int for n in coords)
            or coords[0] >= coords[2] or coords[1] >= coords[3]):
        usage("New boxes require coords: [left, top, right, bottom] in original pixels.")
    angle = fields.get("rotationAngle", 0)
    if not isinstance(angle, (float, int)) or not math.isfinite(angle):
        usage("rotationAngle must be a finite number.")
    initial = bubble_fields(style, coords, direction_from_coords(coords), polygon=rotated_box_polygon(coords, angle),
                            angle=angle, textlines=[], source_asset_id=image_asset(page, "source"))
    del initial["autoTextDirection"]  # Derived by updatePageDocument.
    return {"op": "create", "clientMutationId": f"add-{index}", "fields": {**initial, **fields}}


def revise_chapter(client: SaberClient, chapter_id: str, directory: Path, changes: dict, *, fit_new=False):
    """Translate reviewed numbers to ordinary versioned page patches."""
    if not changes:
        usage("Supply corrections by page and bubble number.")
    directory = directory.expanduser()
    chapter = chapter_review_index(client, chapter_id, changes)
    by_number = {str(item["page"]["ordinal"]): item["page"] for item in chapter["items"]}
    requests = []
    for number, edits in changes.items():
        page = by_number.get(number)
        if not page or not isinstance(edits, dict) or not edits:
            usage(f"Expected a reviewed page with numbered corrections, got page {number}.")
        reviewed, bubbles = _reviewed_bubbles(directory, page)
        if page.get("isImageTranslation"):
            usage(f"Page {number} is an image translation. Its text isn't editable as bubbles.")
        style = reviewed.get("pageStyleDefaults") or {}
        additions = edits.get("add", [])
        if not isinstance(additions, list):
            usage(f"Expected an array of new boxes on page {number}.")
        if additions and "readingOrder" in edits:
            usage("New boxes receive their IDs on save. Reorder them using the next review.")
        # The existing font-size action applies to a whole page, never to a hand-edited or partial draft.
        fit_page = (fit_new and style.get("autoFontSize") and not reviewed.get("isManuallyAnnotated")
                    and not any(row["translatedText"] for row in bubbles.values()))
        mutations = []
        for n, patch in edits.items():
            if n in {"readingOrder", "add"}:
                continue
            bubble = bubbles.get(n)
            if not bubble:
                usage(f"Unknown bubble {n} on reviewed page {number}.")
            target = {"clientMutationId": f"review-{n}", "bubbleId": bubble["bubbleId"]}
            if patch == {"op": "delete"}:
                mutations.append({**target, "op": "delete"})
                del bubbles[n]
                continue
            if isinstance(patch, str):
                patch = {"translatedText": patch}
            if not isinstance(patch, dict) or not patch:
                usage(f"Expected text or a nonempty patch for page {number}, bubble {n}.")
            if unknown := patch.keys() - REVIEW_PATCH_FIELDS:
                usage(f"Unsupported field(s) on page {number}, bubble {n}: {', '.join(sorted(unknown))}. "
                      "See chapters revise --help.")
            # Reapplying even an unchanged summary style would flatten mixed character runs.
            fields = {k: v for k, v in patch.items() if k not in bubble or bubble[k] != v}
            if fields:
                mutations.append({**target, "op": "patch", "fields": fields})
        mutations.extend(_addition(page, style, fields, i) for i, fields in enumerate(additions, 1))
        body = {"baseRevision": page["documentRevision"], "mutations": mutations}
        if (fit_page and any(m.get("fields", {}).get("translatedText") for m in mutations)
                and not any("fontSize" in f for f in [*edits.values(), *additions] if isinstance(f, dict))):
            body["propagateStyleFields"] = ["fontSize"]
        if "readingOrder" in edits:
            order = edits["readingOrder"]
            if not isinstance(order, list):
                usage(f"Expected an array of bubble numbers for readingOrder on page {number}.")
            numbers = [str(n) for n in order]
            if len(numbers) != len(bubbles) or set(numbers) != bubbles.keys():
                usage(f"List every remaining bubble number once in readingOrder on page {number}.")
            if numbers != list(bubbles):
                body["readingOrder"] = [bubbles[n]["bubbleId"] for n in numbers]
        if mutations or "readingOrder" in body:
            requests.append((page, body))

    saved = []
    for page, body in requests:
        try:
            result = client.call("updatePageDocument", arguments={"page_id": page["id"]}, body=body)
        except CommandError as error:
            error.details = {"page": page["ordinal"], "saved": saved, "cause": error.details}
            raise
        saved.append({"page": page["ordinal"], "documentRevision": result["document"]["documentRevision"],
                      "bubbles": len(body["mutations"])})
    return {"saved": saved}
