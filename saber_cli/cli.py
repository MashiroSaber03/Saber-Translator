"""Named workflows and OpenAPI operations for the Saber command line."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from getpass import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir
import time
from zipfile import BadZipFile, ZIP_STORED, ZipFile
import zlib

from saber_cli import analysis, continuation, models
from saber_cli.client import CommandError, SaberClient, check_output_path, staged_output, staging_directory, usage
from saber_cli.review import (
    REVIEW_PATCH_FIELDS, SHEET_HEIGHT, as_rgb, chapter_review, chapter_review_index, compare_preview,
    crop_image, download_checkpoint, image_asset, image_status, import_text, page_summary, rendered_pixels,
    reference_sheet, revise_chapter, sample_colors, wait_for_image,
)


DEFAULT_SERVER = "http://127.0.0.1:5000"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
CHAPTER_JOBS = {
    "translate": "createChapterTranslationJob",
    "remove-text": "createChapterRemoveTextJob",
    "upscale": "createChapterUpscaleJob",
    "detect": "createChapterDetectJob",
}
UNSUCCESSFUL_STATES = {"completed_with_errors", "failed", "cancelled", "interrupted"}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        usage(message)


def _input(source: str | None, label: str = "Input") -> dict | None:
    if source is None:
        return None
    try:
        if source == "-":
            source = sys.stdin.read()
        elif not source.lstrip().startswith("{"):
            source = Path(source).expanduser().read_text("utf-8-sig")
        data = json.loads(source)
    except UnicodeDecodeError:
        usage(f"{label} must be UTF-8.")
    except json.JSONDecodeError as error:
        usage(f"{label} must be a JSON object ({error.msg}).")
    if not isinstance(data, dict):
        usage(f"{label} must be a JSON object.")
    return data


def _files(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            usage("--file requires distinct FIELD=PATH values.")
        result[name] = Path(path).expanduser()
    return result


def _named(client: SaberClient, args: argparse.Namespace):
    return client.call(
        args.operation,
        arguments={name: getattr(args, name) for name in args.path_parameters},
        body=_input(args.input),
        key=args.idempotency_key,
        output=args.output,
        overwrite=args.overwrite,
    )


def _list_operations(client: SaberClient, args: argparse.Namespace):
    return [
        operation.summary()
        for operation in sorted(client.operations.values(), key=lambda value: value.id)
        if not args.tag or args.tag in operation.contract.get("tags", ())
    ]


def _call_operation(client: SaberClient, args: argparse.Namespace):
    return client.call(args.operation, arguments=_input(args.params.removeprefix("@"), "--params"),
                       body=_input(args.input), files=_files(args.file),
                       headers=_input(args.headers.removeprefix("@"), "--headers"),
                       key=args.idempotency_key, output=args.output, overwrite=args.overwrite)


def _login(client: SaberClient, args: argparse.Namespace):
    if args.password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    elif sys.stdin.isatty():
        password = getpass()
    else:
        usage("Use --password-stdin when signing in without a terminal.")
    return client.login(args.username, password)


def _chapter_info(client, args):
    data = models.chapter_context(client, args.book_id, args.chapter_id)
    settings = {row["domain"]: row["payload"] for row in data["settings"]["settings"]}
    translation = settings["translation"]
    defaults = {key: translation[key] for key in (*models.PAGE_OPTIONS, "aiLineBreaks", "preciseMask", "parallel")
                if key in translation}
    for key in ("translation", "hqTranslation"):
        defaults[key] = {name: translation[key].get(name) for name in (
            "onlineModelId", "provider", "modelName", "batchSize",
        ) if name in translation[key]}
    return {"chapter": data["chapter"], "defaults": defaults,
            "newPageStyle": settings["text_style_defaults"], "activeJobs": data["activeJobs"]}


def _chapter_pages(client, args):
    query = {"chapter_id": args.chapter_id}
    if args.start is not None:
        query["cursor"] = args.start - 1
    if args.limit is not None:
        query["limit"] = args.limit
    return client.call("listChapterPages", arguments=query)


def _user_review(client, args):
    chapter = chapter_review_index(client, args.chapter_id, [1] if args.action == "link" else None)
    items = chapter.pop("items")
    chapter["url"] = f"{client.origin}/review/{chapter['chapterId']}"
    if args.action == "feedback":
        notes = []
        for item in items:
            page, note = item["page"], item["feedback"]
            if note and note["text"].strip():
                notes.append({
                    "page": page["ordinal"], "pageId": page["id"], "text": note["text"],
                    "reviewedRevision": note["documentRevision"], "documentRevision": page["documentRevision"],
                    "pageChanged": page["documentRevision"] != note["documentRevision"],
                })
        chapter["feedback"] = notes
    return chapter


def _font_list(client, args):
    fonts = client.call("listEditorFonts")["items"]
    query = args.filter.casefold()
    return {"items": [{key: font[key] for key in ("id", "displayName", "isDefault")}
                      for font in fonts if query == font["id"].casefold() or query in font["displayName"].casefold()]}


def _font_preview(client, args):
    from base64 import b64decode

    target = args.output.expanduser().absolute()
    with staged_output(target) as directory:
        directory.mkdir()
        items = client.call("previewMatchedFonts", arguments={"job_id": args.job_id}, body={"text": args.text})["items"]
        for number, item in enumerate(items, 1):
            if "png" in item:
                name = f"{number}.png"
                (directory / name).write_bytes(b64decode(item.pop("png"), validate=True))
                item["file"] = name
    return {"directory": str(target), "items": items}


def _reviewed_images(directory):
    if not directory:
        return {}
    files = [f for f in directory.expanduser().glob("*.json") if f.stem.isdecimal()]
    images = {}
    try:
        for file in files:
            row = json.loads(file.read_text(encoding="utf-8-sig"))
            number = int(file.stem)
            if row["chapterPageCount"] != len(files) or row["page"] != number:
                usage("Incomplete or misnumbered proof. Run chapters review without --pages.")
            images[number] = {key: row["rendered"][key] for key in ("width", "height", "rgbSha256")}
        if images and set(images) == set(range(1, len(files) + 1)):
            return images
    except (OSError, ValueError, KeyError, TypeError):
        pass
    usage("Expected a current chapters review directory. Collect the final chapter again.")


def _require_pdf(pdf, path):
    if not pdf.is_pdf or not len(pdf) or pdf.needs_pass:
        usage(f"Expected a readable, non-empty PDF: {path}")


def _merge_pdf(_, args):
    import fitz

    target = args.output.expanduser().absolute()
    sources = [path.expanduser().resolve() for path in args.files]
    if len(sources) < 2 or target.suffix.lower() != ".pdf" or target.resolve() in sources:
        usage("Supply at least two PDFs in reading order and a separate --output book.pdf.")
    with staged_output(target, overwrite=args.overwrite) as out, fitz.open() as book:
        try:
            for path in sources:
                with fitz.open(path) as chapter:
                    _require_pdf(chapter, path)
                    book.insert_pdf(chapter)
            book.save(out)
            page_count = len(book)
        except (RuntimeError, ValueError) as exc:
            raise CommandError("invalid_pdf", f"Could not combine PDFs: {exc}") from exc
    return {"path": str(target), "pageCount": page_count, "bytes": target.stat().st_size}


def _check_pdf(path, out, longest, expected):
    import fitz

    pages, matched = [], set()
    try:
        with fitz.open(path) as pdf:
            _require_pdf(pdf, path)
            for index, page in enumerate(pdf, 1):
                rect = page.rect
                entry = {"page": index, "widthPt": rect.width, "heightPt": rect.height}
                # Original-size PDFs use one point per source pixel. Compare the
                # rendered page, including later overlays, not just its embedded image.
                reviewed = expected.get(index)
                if reviewed and (rect.width, rect.height) == (reviewed["width"], reviewed["height"]):
                    pix = page.get_pixmap()
                    if rendered_pixels(pix.width, pix.height, pix.samples_mv) == reviewed:
                        matched.add(index)
                if out or index not in matched:
                    scale = (longest if out else 160) / max(rect.width, rect.height)
                    bitmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
                    if out:
                        entry.update(file=f"{index:04d}.png", width=bitmap.width, height=bitmap.height)
                        bitmap.save(str(out / entry["file"]))
                pages.append(entry)
    except (RuntimeError, ValueError) as exc:
        raise CommandError("invalid_pdf", f"Could not render PDF: {exc}") from exc
    return pages, matched


def _check_archive(path, out, longest, expected):
    from PIL import Image

    pages, matched = [], set()
    try:
        with ZipFile(path) as package:
            for item in package.infolist():
                if item.is_dir():
                    continue
                with package.open(item) as stream, Image.open(stream) as image:
                    image.load()
                    # A decoder can stop before the ZIP reader reaches the CRC check.
                    while stream.read(1024 * 1024):
                        pass
                    index = len(pages) + 1
                    entry = {"file": item.filename, "width": image.width, "height": image.height}
                    if index in expected:
                        rgb = as_rgb(image)
                        if rendered_pixels(*rgb.size, rgb.tobytes()) == expected[index]:
                            matched.add(index)
                    if out:
                        entry["proof"] = f"{index:04d}.png"
                        image.thumbnail((longest, longest), Image.Resampling.LANCZOS)
                        image.save(out / entry["proof"], "PNG")
                    pages.append(entry)
    except (BadZipFile, OSError, RuntimeError, zlib.error) as exc:
        raise CommandError("invalid_export", f"Could not read the exported images: {exc}") from exc
    if not pages:
        raise CommandError("invalid_export", "Empty archive.")
    return pages, matched


def _check_export(_, args):
    from PIL import Image

    path = args.path.expanduser()
    if args.max_side is not None and (not args.output or args.max_side < 1):
        usage("--max-side needs a positive pixel length and --output.")
    if path.suffix.lower() not in (".pdf", ".zip", ".cbz"):
        if args.review or args.output:
            usage("--review and --output are for PDF, ZIP or CBZ files.")
        with Image.open(path) as image:
            image.load()
            return {"format": image.format, "width": image.width, "height": image.height}
    expected = _reviewed_images(args.review)
    destination = args.output.expanduser().absolute() if args.output else None
    check = _check_pdf if path.suffix.lower() == ".pdf" else _check_archive
    with staged_output(destination) if destination else nullcontext() as out:
        if out:
            out.mkdir()
        pages, matched = check(path, out, args.max_side or 1800, expected)
    result = {"count": len(pages), "pages": pages}
    if destination:
        result["directory"] = str(destination)
    if expected:
        result["differentPages"] = sorted((set(expected) | set(range(1, len(pages) + 1))) - matched)
    return result


def _import_chapter(client: SaberClient, args: argparse.Namespace):
    source = args.path.expanduser().resolve()
    style = _input(args.style)
    body = {"textStyle": style} if style is not None else None

    def submit(archive: Path):
        created = {}
        if args.command == "books":
            if not args.title.strip() or not args.chapter.strip():
                usage("Book and chapter titles cannot be empty.")
            book = client.call("createBook", body={"title": args.title})
            created["bookId"] = book["id"]
        try:
            if created:
                chapter = client.call("createChapter", arguments={"book_id": book["id"]}, body={"title": args.chapter})
                created["chapterId"] = chapter["id"]
            accepted = client.call("createContainerImportJob",
                                   arguments={"chapter_id": created["chapterId"] if created else args.chapter_id},
                                   files={"file": archive}, body=body, key=args.idempotency_key)
        except CommandError as error:
            if created:
                error.details = {**created, "cause": error.details}
            raise
        return {**created, **accepted}

    if source.is_dir():
        base = source
        images = sorted(path for path in source.rglob("*")
                        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file() and not path.is_symlink())
        if not images:
            usage("The directory contains no supported images.")
    elif source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            return submit(source)
        base, images = source.parent, [source]
    else:
        usage("Supply an image, an image directory, a PDF or a supported archive.")
    with staging_directory(Path(gettempdir())) as directory:
        archive = directory / f"{source.name or 'chapter'}.zip"
        with ZipFile(archive, "w", compression=ZIP_STORED) as package:
            for image in images:
                package.write(image, image.relative_to(base).as_posix())
        return submit(archive)


def _submit_job(client: SaberClient, args: argparse.Namespace):
    body = _input(args.input)
    if body is None:
        body = {"config": {}} if args.kind == "translate" else {}
    return client.call(CHAPTER_JOBS[args.kind], arguments={"chapter_id": args.chapter_id},
                       body=body, key=args.idempotency_key)


def _page_image(client: SaberClient, args: argparse.Namespace):
    if args.timeout < 0:
        usage("--timeout must be nonnegative.")
    summary = client.call("getPageSummary", arguments={"page_id": args.page_id})
    page = wait_for_image(client, summary, args.kind, revision=args.revision, timeout=args.timeout)
    asset_id = image_asset(page, args.kind)
    if args.sample:
        if args.region or args.overwrite:
            usage("--sample takes original page coordinates without --region or --overwrite.")
        file = sample_colors(client, asset_id, page, args.sample)
    elif args.region:
        file = crop_image(client, asset_id, page, args.region, args.output, args.overwrite)
    else:
        file = client.call("getImmutableAsset", arguments={"asset_id": asset_id},
                           output=args.output, overwrite=args.overwrite)
    return {**file, **image_status(page), "kind": args.kind, "assetId": asset_id}


def _repair_page(client: SaberClient, args: argparse.Namespace):
    if args.wait is not None and args.wait <= 0:
        usage("--wait must be positive.")
    body = {"target": "mask", "base_revision": args.revision, "method": args.method}
    if args.fill_color is not None:
        body["fill_color"] = args.fill_color

    def submit(mask):
        accepted = client.call("createPageRepairOperation", arguments={"page_id": args.page_id}, body=body,
                               files={"mask": mask}, key=args.idempotency_key)
        if args.wait is None:
            return accepted
        return _wait_for(client, "operation", accepted["operationId"], timeout=args.wait, brief=False)

    if args.mask:
        return submit(args.mask)
    # Rectangles use the same selection renderer as pages preview --selection.
    edits = []
    for x, y, width, height in args.region:
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            usage("--region needs non-negative coordinates and positive dimensions.")
        edits.append({"op": "command", "command": "select.rect", "params": {
            "x": x, "y": y, "width": width, "height": height, "mode": "add" if edits else "replace",
        }})
    with staging_directory(Path(gettempdir())) as directory:
        mask = directory / "selection.png"
        client.call("previewPageLayers", arguments={"page_id": args.page_id, "selection": 1},
                    body={"baseRevision": args.revision, "edits": edits}, output=mask)
        return submit(mask)


def _page_checkpoint(client: SaberClient, args: argparse.Namespace):
    if args.action == "restore":
        return client.call("saveEditorDocument", arguments={"page_id": args.page_id, "checkpoint": 1},
                           files={"file": args.checkpoint}, body={"baseRevision": args.revision},
                           key=args.idempotency_key)
    return download_checkpoint(client, args.page_id, args.output, overwrite=args.overwrite)


def _inspect_layers(client: SaberClient, args: argparse.Namespace):
    params = {"page_id": args.page_id}
    if args.layer is not None:
        params["layerId"] = args.layer
    if args.action == "layers":
        return client.call("getPageLayers", arguments=params, output=args.output, overwrite=args.overwrite)
    data = client.call("listPageLayerCommands", arguments=params)
    text = args.filter.casefold()
    data["commands"] = [
        {k: v for k, v in row.items() if text or k not in ("params", "disabledReason")}
        for row in data["commands"] if text in row["command"].casefold()
    ]
    return data


def _edit_layers(client: SaberClient, args: argparse.Namespace):
    params = {"page_id": args.page_id}
    body = _input(args.input)
    files = {"image": args.image} if args.image is not None else None
    if args.action == "edit-layers":
        return client.call("updatePageLayers", arguments=params, body=body, files=files, key=args.idempotency_key)
    if args.compare and (args.region is None or args.selection or args.layer is not None):
        usage("--compare requires a composite --region without --layer or --selection.")
    if args.compare or (body is None and args.revision is None):
        page = client.call("getPageSummary", arguments=params)
    if body is None:
        revision = args.revision if args.revision is not None else page["documentRevision"]
        body = {"baseRevision": revision, "edits": []}
    if args.layer is not None:
        params["layerId"] = args.layer
    if args.region is not None:
        params["region"] = ",".join(map(str, args.region))
    if args.compare:
        return compare_preview(client, page, params, body, files, args)
    if args.selection:
        params["selection"] = 1
    return client.call("previewPageLayers", arguments=params, body=body, files=files,
                       output=args.output, overwrite=args.overwrite)


def _job_summary(task):
    summary = {key: task[key] for key in (
        "jobId", "kind", "status", "counts", "artifacts", "error", "durationMs",
    ) if key in task}
    if progress := task.get("progress"):
        summary["progress"] = {"executionMode": progress["executionMode"]}
    return summary


def _brief_result(args, result):
    if args.command == "jobs":
        return _job_summary(result)
    if getattr(args, "output", None):
        return result
    if args.command == "chapters" and args.action == "pages":
        for page in result["items"]:
            page["hasClean"] = bool(page.get("cleanUrl"))
            page["previewIsClean"] = page["hasClean"] and page["cleanUrl"] == page.get("translatedUrl")
            for key in ("sourceUrl", "thumbnailSourceUrl", "translatedUrl", "cleanUrl", "upscaledUrl"):
                page.pop(key, None)
        return result
    if args.action == "get":
        return page_summary(result)
    if args.action == "layers":
        fields = ("id", "kind", "name", "parent", "visible", "bubbleId", "bounds", "locks")
        layers = [{key: layer[key] for key in fields if key in layer} for layer in result["layers"]]
        return {**result, "layers": layers}
    return {"pageId": args.page_id, "documentRevision": result["document"]["documentRevision"]}


def _wait_for(client, kind, task_id, *, timeout, brief):
    deadline = None if timeout is None else time.monotonic() + timeout
    path_parameters = {kind + "_id": task_id}
    previous = None
    while True:
        task = client.call("getJob" if kind == "job" else "getOperation", arguments=path_parameters)
        status = task["status"]
        progress = {kind + "Id": task_id, "status": status, "progress": task.get("progress")}
        if progress != previous and not brief:
            print(json.dumps(progress, ensure_ascii=False), file=sys.stderr, flush=True)
            previous = progress
        if status == "completed":
            return task
        if status in UNSUCCESSFUL_STATES:
            raise CommandError(f"{kind}_{status}", f"{kind.title()} ended with status {status}.",
                               details=_job_summary(task) if brief else task)
        if deadline is not None and time.monotonic() >= deadline:
            raise CommandError("wait_timeout", f"Stopped waiting. Query the existing {kind} to resume.",
                               details={**path_parameters, **_job_summary(task)} if brief else path_parameters)
        time.sleep(1)


def _wait(client: SaberClient, args: argparse.Namespace):
    if args.timeout is not None and args.timeout <= 0:
        usage("--timeout must be positive.")
    kind = "job" if args.command == "jobs" else "operation"
    return _wait_for(client, kind, args.task_id, timeout=args.timeout, brief=args.brief)


def _export_with_paper(client: SaberClient, args: argparse.Namespace):
    download = _named if args.action == "asset" else _export
    if not args.paper_from:
        return download(client, args)

    import fitz

    source = args.paper_from.expanduser().resolve()
    if not args.output or args.output.suffix.lower() != ".pdf" or not source.is_file():
        usage("Use --paper-from with an existing original PDF and --output result.pdf.")
    target = args.output.expanduser().absolute()
    if target.resolve() == source:
        usage("Choose a different output path from the original PDF.")

    # Only borrow paper geometry. Place the translated pages without rasterizing them again.
    with staged_output(target, overwrite=args.overwrite) as out:
        draft = out.with_name("translated.pdf")
        saved = download(client, argparse.Namespace(**{**vars(args), "output": draft}))
        try:
            with fitz.open(source) as original, fitz.open(draft) as translated, fitz.open() as result:
                if not original.is_pdf or not translated.is_pdf or len(original) != len(translated):
                    usage("--paper-from requires two PDFs with the same number of pages in the same order.")
                for index, page in enumerate(original):
                    rect = page.rect
                    output = result.new_page(width=rect.width, height=rect.height)
                    output.show_pdf_page(output.rect, translated, index)
                result.save(out)
        except (RuntimeError, ValueError) as exc:
            raise CommandError("invalid_pdf", f"Could not match the original PDF paper sizes: {exc}") from exc
    return {**saved, "path": str(target), "bytes": target.stat().st_size}


def _export(client: SaberClient, args: argparse.Namespace):
    if args.output is None:
        if args.input is None:
            usage("Supply --input to submit a job, or --output to download the result.")
        return _named(client, args)

    target = args.output.expanduser().absolute()
    check_output_path(target, overwrite=args.overwrite)
    if args.timeout <= 0:
        usage("--timeout must be positive.")
    fmt = target.suffix.lstrip(".").lower()
    body = {"preserveOriginalFilenames": True, "imageFormat": "png"}
    if args.action == "book":
        if fmt != "zip":
            usage("A book export needs a .zip path.")
        body["bookIds"] = [args.book_id]
        request = client.call("createBooksExportJob", body=body, key=args.idempotency_key)
    else:
        body = {**body, "format": fmt, **(_input(args.input) or {})}
        if fmt not in ("zip", "cbz", "pdf") or body.get("format") != fmt:
            usage("Use a .zip, .cbz or .pdf path matching the requested format.")
        request = client.call("createChapterExportJob", arguments={"chapter_id": args.chapter_id},
                              body=body, key=args.idempotency_key)

    job_id = request["jobIds"][0]
    print(json.dumps({"jobId": job_id}), file=sys.stderr, flush=True)
    task = _wait_for(client, "job", job_id, timeout=args.timeout, brief=True)
    asset = next((a for a in task["artifacts"] if a["kind"] == fmt), None)
    if not asset:
        raise CommandError("missing_export", "No matching export artifact.", details={"jobId": job_id})
    result = client.call("getImmutableAsset", arguments={"asset_id": asset["assetId"]},
                         output=target, overwrite=args.overwrite)
    return {**result, "jobId": job_id, "assetId": asset["assetId"]}


def _launcher_command(args: argparse.Namespace) -> list[str]:
    if getattr(sys, "frozen", False):
        executable = Path(sys.executable).with_name("Saber-Translator.exe")
        command = [str(executable)]
    else:
        executable = Path(__file__).resolve().parents[1] / "saber_v2.py"
        command = [sys.executable, str(executable)]
    if not executable.is_file():
        raise CommandError("launcher_missing", "Use serve from a Saber source or Windows package installation.")
    command.extend(("--role", "launcher", "--no-browser", "--host", args.host,
                    "--port", str(args.port), "--profile", args.profile))
    if args.data_dir:
        command.extend(("--data-dir", str(args.data_dir.expanduser().absolute())))
    return command


def _serve(args: argparse.Namespace) -> int:
    if args.json:
        usage("serve runs in the foreground. Use status with --json to inspect it.")
    command = _launcher_command(args)
    if os.name != "nt":
        os.execv(command[0], command)
    return subprocess.call(command)


def _output_flags(parser, *, required=False):
    parser.add_argument("--output", type=Path, required=required, help="Save the response to this client-side path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output.")


def _input_flag(parser, *, required=False, help_text="JSON file, inline JSON object or - for stdin."):
    parser.add_argument("--input", required=required, help=help_text)


def _parser() -> Parser:
    parser = Parser(prog="saber", description="Use the Saber-Translator service from the command line.")
    parser.add_argument("--server", default=os.environ.get("SABER_SERVER") or DEFAULT_SERVER)
    parser.add_argument("--json", action="store_true", help="Print a single JSON result to stdout.")
    sub = parser.add_subparsers(dest="command", required=True)

    def group(name, description):
        return sub.add_parser(name, help=description).add_subparsers(dest="action", required=True)

    def add_brief(command):
        command.add_argument("--brief", action="store_true", help="Return a summary without the full job or document.")

    def add_wait(actions, kind):
        wait = actions.add_parser("wait", help=f"Watch a {kind} until it finishes.")
        wait.add_argument("task_id", metavar=kind + "_id")
        wait.add_argument("--timeout", type=float, help="Maximum seconds to wait without affecting the task.")
        wait.set_defaults(run=_wait, brief=False)
        if kind == "job":
            add_brief(wait)

    def named(actions, name, operation, *, parameters=(), body=False, keyed=False, download=False, help_text=None):
        command = actions.add_parser(name, help=help_text or operation)
        command.set_defaults(run=_named, operation=operation, path_parameters=parameters,
                             input=None, idempotency_key=None, output=None, overwrite=False)
        for parameter in parameters:
            command.add_argument(parameter)
        if body:
            _input_flag(command, required=body == "required")
        if keyed:
            command.add_argument("--idempotency-key")
        if download:
            _output_flags(command)
        return command

    serve = sub.add_parser("serve", help="Start the installed service in the foreground.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=5000, type=int)
    serve.add_argument("--profile", choices=("local", "public"), default="local")
    serve.add_argument("--data-dir", type=Path)

    status = sub.add_parser("status", help="Read the server's health and available capabilities.")
    def status_details(client, _):
        return {"health": client.request("GET", "/health"),
                "capabilities": client.request("GET", "/system/capabilities")}
    status.set_defaults(run=status_details)

    auth = group("auth", "Sign in to a Saber deployment with accounts.")
    login = auth.add_parser("login")
    login.add_argument("username")
    login.add_argument("--password-stdin", action="store_true")
    login.set_defaults(run=_login)
    auth.add_parser("logout").set_defaults(run=lambda client, _: client.logout())
    auth.add_parser("whoami").set_defaults(run=lambda client, _: client.request("GET", "/auth/me"))

    model_commands = group("models", "Check model bindings and manage local weights.")
    bindings = model_commands.add_parser("bindings", help="Read selected models without testing any connection.")
    bindings.add_argument("roles", nargs="+", choices=models.TRANSLATION_ROLES + models.INSIGHT_ROLES)
    scope = bindings.add_mutually_exclusive_group()
    scope.add_argument("--book", metavar="BOOK_ID", help="Use this book's analysis and drawing profile.")
    scope.add_argument("--chapter", nargs=2, metavar=("BOOK_ID", "CHAPTER_ID"), help="Use chapter overrides.")
    bindings.set_defaults(run=models.bindings)
    listing = model_commands.add_parser("list", help="Show local model sizes, installation state and current task.")
    listing.add_argument("model_ids", nargs="*")
    listing.set_defaults(run=models.local_models)
    named(model_commands, "cancel", "cancelLocalModelInstall")
    verify = model_commands.add_parser("verify", help="Check selected local files without downloading or repairing.")
    verify.add_argument("model_ids", nargs="+")
    verify.set_defaults(run=lambda client, args: client.call(
        "installLocalModels", body={"modelIds": args.model_ids, "verify": True},
    ))
    install = model_commands.add_parser("install", help="Start or resume an approved model download or repair.")
    install.add_argument("model_ids", nargs="+")
    install.add_argument("--source", default="auto", choices=("auto", "modelscope", "github"))
    def install_models(client, args):
        return client.call("installLocalModels", body={"modelIds": args.model_ids, "source": args.source})
    install.set_defaults(run=install_models)

    settings = group("settings", "Read and apply the service's revisioned settings.")
    named(settings, "get", "getSettings")
    named(settings, "apply", "saveSettingsTransaction", body="required", keyed=True)

    fonts = group("fonts", "Find editor fonts and preview a completed match.")
    listing = fonts.add_parser("list", help="List font IDs, display names and defaults.")
    listing.add_argument("--filter", default="", help="Match the font ID or part of the display name.")
    listing.set_defaults(run=_font_list)
    samples = fonts.add_parser("preview", help="Save matched font samples as PNG files.")
    samples.add_argument("job_id")
    samples.add_argument("--text", required=True)
    samples.add_argument("--output", type=Path, required=True, help="New directory for the samples.")
    samples.set_defaults(run=_font_preview)

    books = group("books", "Manage the library.")
    book_list = books.add_parser("list", help="List books, optionally matching part of a title.")
    book_list.add_argument("--search")
    book_list.set_defaults(run=lambda client, args: client.call(
        "listBooks", arguments={"search": args.search} if args.search else {},
    ))
    named(books, "create", "createBook", body="required")
    new_book = books.add_parser("import", help="Create a book and chapter from an image, folder, PDF or archive.")
    new_book.add_argument("path", type=Path)
    new_book.add_argument("--title", required=True)
    new_book.add_argument("--chapter", required=True, help="Title of the new chapter.")
    new_book.add_argument("--style", help="JSON text style to apply to imported pages.")
    new_book.set_defaults(run=_import_chapter, idempotency_key=None)
    user_review = group("review", "Share a chapter review link and read the reader's per-page feedback.")
    for action, description in (
        ("link", "Get the review URL on the current Saber server."),
        ("feedback", "Read non-empty reader comments and compare page revisions."),
    ):
        command = user_review.add_parser(action, help=description)
        command.add_argument("chapter_id")
        command.set_defaults(run=_user_review)

    chapters = group("chapters", "Manage chapters and import images.")
    named(chapters, "list", "listBookChapters", parameters=("book_id",))
    named(chapters, "create", "createChapter", parameters=("book_id",), body="required")
    pages = named(chapters, "pages", "listChapterPages", parameters=("chapter_id",))
    pages.add_argument("--start", type=int, help="First one-based page number.")
    pages.add_argument("--limit", type=int, help="Page count (1–200, default 50).")
    add_brief(pages)
    pages.set_defaults(run=_chapter_pages)
    info = chapters.add_parser("info", help="Show translation defaults, chapter settings and active jobs.")
    info.add_argument("book_id")
    info.add_argument("chapter_id")
    info.set_defaults(run=_chapter_info)
    review = chapters.add_parser(
        "review", help="Save reading-order text and side-by-side source/translation sheets.",
        description="Save dialogue.jsonl (page, file and [n, source, translation] lines), one readable page "
                    "file per page (0001.json with bubbles, positions and styles) and side-by-side PNGs. "
                    "review.md links each page revision to its full bands and bubble sheets, with space for notes. "
                    "Bands overlap. Coordinates refer to the source image.",
    )
    review.add_argument("chapter_id")
    review.add_argument("--pages", nargs="+", type=int, help="One-based page numbers. Defaults to the whole chapter.")
    review.add_argument("--source-only", action="store_true",
                        help="Read originals and numbered boxes before lettering, without requiring a translated image.")
    review.add_argument("--with-clean", action="store_true", help="Include the clean background in the middle when available.")
    review.add_argument("--with-bubbles", action="store_true",
                        help="Pair bubbles with size, alignment and center offsets (requires editor access).")
    review.add_argument("--with-checkpoints", action="store_true",
                        help="Also save a restorable project ZIP for each selected editable page.")
    review.add_argument("--check-unchanged", action="store_true",
                        help="Group original crops with matching source and target text by page and bubble number.")
    review.add_argument("--output", type=Path, required=True, help="New local directory for this snapshot.")
    review.set_defaults(run=chapter_review)
    revise = chapters.add_parser(
        "revise", help="Apply corrections by page and bubble number from a review.",
        description='Patch changed fields, use {"op":"delete"} to remove a box or "add":[{"coords":[10,20,90,120],'
                    '"translatedText":"Text"}] for new boxes. Reorder after saving additions. '
                    f'Fields: {", ".join(REVIEW_PATCH_FIELDS)}. coords = [left, top, right, bottom] in source pixels. '
                    'To set readingOrder, list all remaining numbers from this review, e.g. {"1":{"readingOrder":[1,3,2]}}. '
                    "Each page saves separately. On error check saved pages before retrying.",
    )
    revise.add_argument("chapter_id")
    revise.add_argument("--review", type=Path, required=True, help="Directory produced by chapters review.")
    revise.add_argument("--fit-new", action="store_true",
                        help="Use page auto-sizing on the first fill. Skip manual, already lettered or explicitly sized pages.")
    _input_flag(revise, required=True, help_text='JSON file, inline object or - for stdin. Example: {"1":{"2":"Text","3":{"fontSize":24}}}')
    revise.set_defaults(run=lambda c, a: revise_chapter(c, a.chapter_id, a.review, _input(a.input), fit_new=a.fit_new))
    text_import = chapters.add_parser("import-text", help="Preview edits to a Saber text export from this chapter.")
    text_import.add_argument("chapter_id")
    text_import.add_argument("file", type=Path)
    text_import.add_argument("--pages", nargs="+", type=int, help="Limit to these current chapter page numbers.")
    text_import.add_argument("--apply", action="store_true", help="Submit changed pages if the selection has no conflicts.")
    text_import.add_argument("--idempotency-key")
    text_import.set_defaults(run=import_text)
    importer = chapters.add_parser("import", help="Import a local image, folder, PDF or archive.")
    importer.add_argument("chapter_id")
    importer.add_argument("path", type=Path)
    importer.add_argument("--style", help="Use a JSON text style file or - for stdin.")
    importer.add_argument("--idempotency-key")
    importer.set_defaults(run=_import_chapter)

    jobs = group("jobs", "Submit and track durable tasks.")
    named(jobs, "list", "listJobs")
    add_brief(named(jobs, "status", "getJob", parameters=("job_id",)))
    named(jobs, "log", "downloadJobLog", parameters=("job_id",), download=True,
          help_text="Download this task's diagnostic log with --output.")
    named(jobs, "cancel", "cancelJob", parameters=("job_id",))
    named(jobs, "retry-failed", "retryFailedJobItems", parameters=("job_id",), body=True, keyed=True,
          help_text="Retry failed items of a completed_with_errors job.")
    named(jobs, "retry-all", "retryFailedJob", parameters=("job_id",), body=True, keyed=True,
          help_text="Recreate an entire failed job.")
    submit = jobs.add_parser("submit", help="Start a chapter task using the server's saved settings.")
    submit.add_argument("kind", choices=tuple(CHAPTER_JOBS))
    submit.add_argument("chapter_id")
    submit.add_argument("--idempotency-key")
    _input_flag(submit)
    submit.set_defaults(run=_submit_job)
    add_wait(jobs, "job")

    pages = group("pages", "Read and edit canonical page documents.")
    add_brief(named(pages, "get", "getPageDocument", parameters=("page_id",), download=True,
                    help_text="Read a page. Use --brief for just the numbered text, positions and styles."))
    add_brief(named(pages, "edit", "updatePageDocument", parameters=("page_id",), body="required", keyed=True))
    layers = pages.add_parser("layers", help="List layers. Use --layer to inspect effects and rendered bounds.")
    add_brief(layers)
    _output_flags(layers)
    commands = pages.add_parser(
        "commands", help="Discover PhotoCraft commands available on this page.",
        description="Use op=command with the returned command ID. In Saber, supply layerId outside params "
                    "instead of native layer/layers. Omit it for canvas and create commands. "
                    "Use params.fontId from listEditorFonts instead of font.",
    )
    commands.add_argument("--filter", default="", help="Match a command ID substring and include native parameter docs.")
    for command in (layers, commands):
        command.add_argument("page_id")
        command.add_argument("--layer", type=int, help="Inspect a specific layer ID.")
        command.set_defaults(run=_inspect_layers)
    preview = pages.add_parser("preview", help="Preview a page or an edit batch as a PNG without saving.")
    source = preview.add_mutually_exclusive_group()
    source.add_argument("--input", help="JSON edit batch or - for stdin. Omit to inspect the saved page.")
    source.add_argument("--revision", type=int, help="Require this version when viewing the saved page.")
    preview.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Show a region at original resolution.")
    preview.add_argument("--compare", action="store_true", help="Show original (left) and composite (right) for --region.")
    preview.add_argument("--layer", type=int, help="Isolate one layer or group on transparency.")
    preview.add_argument("--selection", action="store_true", help="Export a full-page binary selection mask.")
    _output_flags(preview, required=True)
    edit = pages.add_parser("edit-layers", help="Commit the reviewed edit batch atomically.")
    _input_flag(edit, required=True)
    add_brief(edit)
    edit.add_argument("--idempotency-key")
    for command in (preview, edit):
        command.add_argument("page_id")
        command.add_argument("--image", type=Path, help="Local PNG, JPEG or WebP for the place edit.")
        command.set_defaults(run=_edit_layers)
    repair = pages.add_parser("repair", help="Submit a local repair on a mask or selected rectangles.")
    repair.add_argument("page_id")
    repair.add_argument("--revision", type=int, required=True, help="Reviewed document revision.")
    repair.add_argument("--method", required=True, help="Local repair method such as restore_source, solid or lama_manga.")
    repair.add_argument("--fill-color", help="Required for solid, in #RRGGBB format.")
    repair.add_argument("--wait", type=int, metavar="SECONDS",
                        help="Wait for this repair to finish. A timeout leaves it running.")
    repair.add_argument("--idempotency-key")
    area = repair.add_mutually_exclusive_group(required=True)
    area.add_argument("--mask", type=Path, help="Full-page 8-bit grayscale selection PNG.")
    area.add_argument("--region", type=int, nargs=4, action="append", metavar=("X", "Y", "W", "H"),
                      help="Rectangle to repair in original coordinates. Repeat for a union.")
    repair.set_defaults(run=_repair_page)
    checkpoint = pages.add_parser("checkpoint", help="Back up a page's project and matching business fields locally.")
    checkpoint.add_argument("page_id")
    _output_flags(checkpoint, required=True)
    checkpoint.set_defaults(run=_page_checkpoint)
    restore = pages.add_parser("restore", help="Restore a checkpoint to its original page and source.")
    restore.add_argument("page_id")
    restore.add_argument("checkpoint", type=Path)
    restore.add_argument("--revision", type=int, required=True, help="Expected current document revision.")
    restore.add_argument("--idempotency-key")
    restore.set_defaults(run=_page_checkpoint)
    image = pages.add_parser(
        "image", help="Download one page image, waiting for the matching revision.",
        description="Download original bytes without transcoding. For source use the suffix from "
                    "logicalSourcePath and check contentType. Crops (--region) are always PNG.",
    )
    image.add_argument("page_id")
    image.add_argument("kind", choices=("source", "clean", "translated", "upscaled"))
    image.add_argument("--revision", type=int, help="Require this document revision.")
    image.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                       help="Save a PNG crop in original page coordinates. Keeps the actual image resolution.")
    image.add_argument("--timeout", type=float, default=30, help="Seconds to wait for rendering (default 30).")
    result = image.add_mutually_exclusive_group(required=True)
    result.add_argument("--output", type=Path, help="Save the image to this client-side path.")
    result.add_argument("--sample", type=int, nargs=4, action="append", metavar=("X", "Y", "W", "H"),
                        help="Read the median RGB of a source-coordinate rectangle. Repeat for more colors.")
    image.add_argument("--overwrite", action="store_true", help="Allow replacing the output.")
    image.set_defaults(run=_page_image)
    named(pages, "psd", "exportPagePsd", parameters=("page_id",), download=True)

    insight = group("analysis", "Read originals and publish page analyses without model jobs.")
    for name, op, body in (("status", "getInsightDraft", False), ("begin", "beginInsightDraft", True),
                           ("recover", "recoverInsightDraft", "required")):
        command = named(insight, name, op, parameters=("book_id",), body=body, keyed=bool(body))
        command.set_defaults(run=lambda client, args: analysis.progress(_named(client, args)))
    read = insight.add_parser("read", help="Save selected originals and their draft or published analysis.")
    read.add_argument("book_id")
    read.add_argument("--pages", nargs="+", required=True, help="One-based page numbers or ranges, e.g. 2 5-8.")
    read.add_argument("--max-side", type=int)
    read.add_argument("--text-only", action="store_true", help="Save details without downloading images.")
    read.add_argument("--output", type=Path, required=True)
    read.set_defaults(run=analysis.read)
    for name, op in (("save", "saveInsightDraftPages"), ("publish", "publishInsightDraft")):
        named(insight, name, op, parameters=("book_id",), body="required", keyed=True)

    stories = group("continuation", "Read original material, save a script and review storyboard proofs.")
    state = stories.add_parser("status", help="Check analysis, episode, page versions and review status.")
    state.add_argument("book_id")
    state.add_argument("--with-notes", action="store_true", help="Include the editorial handoff for this series.")
    state.add_argument("--settings", type=Path, metavar="FILE",
                       help="Show model selections and write a book-only settings template without applying it.")
    state.set_defaults(run=continuation.status)
    save_script = stories.add_parser("save-script", help="Save a UTF-8 script directly from a text or Markdown file.")
    save_script.add_argument("project_id")
    save_script.add_argument("--input", type=Path, required=True)
    save_script.add_argument("--revision", type=int, required=True, help="Reviewed scriptRevision, 0 for a new script.")
    save_script.set_defaults(run=continuation.save_script)
    originals = stories.add_parser("originals", help="Read the original page index and selected images before analysis.")
    originals.add_argument("book_id")
    originals.add_argument("--through", type=int, help="Stop the index at this one-based original page.")
    originals.set_defaults(run=continuation.source)
    reading = stories.add_parser("save-reading", help="Bind original reading notes to a continuation project.")
    reading.add_argument("book_id")
    reading.add_argument("--source", type=Path, required=True, help="Directory from originals or source.")
    reading.add_argument("--project-id", help="Existing project when rebinding changed originals.")
    reading.add_argument("--revision", type=int, help="Reviewed project revision when rebinding.")
    _input_flag(reading, required=True, help_text="JSON with sections of {endPage, text} and optional characters by name.")
    reading.set_defaults(run=lambda client, args: continuation.save_reading(
        client, args, _input(args.input), _input(str(args.source / "source.json"), "Original page index"),
    ))
    source = stories.add_parser("source", help="Read the project's book context and optionally selected originals.")
    source.add_argument("project_id")
    for command in (source, originals):
        command.add_argument("--max-side", type=int, help="Limit overview size in pixels. For previews up to "
                             f"{SHEET_HEIGHT}px, tall strips also get sections with original y ranges in source.json.")
    source.set_defaults(run=continuation.source)
    sheet = stories.add_parser("sheet", help="Compare local references and artwork or group crops for drawing.")
    sheet.add_argument("--tile", action="append", nargs="+", required=True, metavar="FILE",
                       help="Repeat in reading order. Optionally follow each path with pixel X Y WIDTH HEIGHT.")
    sheet.add_argument("--columns", type=int, help="Number of images per row.")
    sheet.add_argument("--output", type=Path, required=True, help="New PNG file.")
    sheet.set_defaults(run=reference_sheet, local=True)
    proof = stories.add_parser("proof", help="Save panel scripts, storyboard guides, artwork, edits and a review sheet.")
    proof.add_argument("book_id")
    proof.add_argument("--with-references", action="store_true", help="Include style, scene and selected cast images.")
    proof.add_argument("--versions", type=int, nargs="+", help="Compare candidates with the adopted image.")
    proof.set_defaults(run=continuation.proof)
    for command in (source, originals, proof):
        command.add_argument("--pages", type=int, nargs="+", help="One-based page numbers in this source or episode.")
        command.add_argument("--output", type=Path, required=True, help="New directory for this snapshot.")

    exports = group("export", "Create, download and check chapter exports.")
    merge = exports.add_parser("merge-pdf", help="Join local chapter PDFs in reading order without rendering again.")
    merge.add_argument("files", type=Path, nargs="+", metavar="PDF")
    _output_flags(merge, required=True)
    merge.set_defaults(run=_merge_pdf, local=True)
    check = exports.add_parser("check", help="Read PDF, ZIP or CBZ pages in order, or inspect an image or PSD.")
    check.add_argument("path", type=Path)
    check.add_argument("--output", type=Path, help="Save numbered PNG proofs from a PDF, ZIP or CBZ.")
    check.add_argument("--max-side", type=int, help="Long edge in pixels for proofs (default 1800).")
    check.add_argument("--review", type=Path, help="Compare actual pages with a complete chapters review directory "
                       "at original RGB resolution (for original-size PDFs and lossless archives).")
    check.set_defaults(run=_check_export, local=True)
    chapter = named(exports, "chapter", "createChapterExportJob", parameters=("chapter_id",),
                    body=True, keyed=True, help_text="Submit chapter export, or save a ZIP, CBZ or PDF with --output.")
    asset = named(exports, "asset", "getImmutableAsset", parameters=("asset_id",), download=True)
    for command in (chapter, asset):
        command.add_argument("--paper-from", type=Path, metavar="ORIGINAL.pdf",
                             help="Match each output PDF page to the corresponding original paper size.")
        command.set_defaults(run=_export_with_paper)
    book = exports.add_parser("book", help="Export all chapters of one book to a ZIP with PNG pages.")
    book.set_defaults(run=_export)
    book.add_argument("book_id")
    book.add_argument("--idempotency-key")
    for command in (chapter, book):
        _output_flags(command, required=command is book)
        command.add_argument("--timeout", type=float, default=300, help="Seconds to wait for the download.")
    named(exports, "text", "exportChapterText", parameters=("chapter_id",), download=True)

    ops = group("ops", "Discover and invoke a current OpenAPI business operation.")
    add_wait(ops, "operation")
    listing = ops.add_parser("list")
    listing.add_argument("--tag")
    listing.set_defaults(run=_list_operations)
    describe = ops.add_parser("describe")
    describe.add_argument("operation")
    describe.add_argument("--request-only", action="store_true", help="Omit response schemas.")
    describe.set_defaults(run=lambda client, args: client.describe(args.operation, request_only=args.request_only))
    call = ops.add_parser("call")
    call.add_argument("operation")
    call.add_argument("--params", default="{}", help="Path and query parameters as a JSON object, file.json or @file.json.")
    call.add_argument("--headers", default="{}", help="Documented operation headers as a JSON object, file.json or @file.json.")
    call.add_argument("--file", action="append", default=[], help="Multipart FIELD=PATH. Repeat for more files.")
    call.add_argument("--idempotency-key")
    _input_flag(call)
    _output_flags(call)
    call.set_defaults(run=_call_operation)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    machine = "--json" in arguments
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    try:
        args = _parser().parse_args(arguments)
        if args.command == "serve":
            return _serve(args)
        signing_in = args.command == "auth" and args.action == "login"
        session = (nullcontext() if getattr(args, "local", False)
                   else SaberClient(args.server, load_session=not signing_in))
        with session as client:
            result = args.run(client, args)
            if getattr(args, "brief", False):
                result = _brief_result(args, result)
    except KeyboardInterrupt:
        error = CommandError("interrupted", "Command interrupted.", exit_code=130)
    except CommandError as caught:
        error = caught
    except OSError as caught:
        error = CommandError("io_error", str(caught))
    else:
        payload = {"ok": True, "data": result} if machine else result
        print(json.dumps(payload, ensure_ascii=False, indent=None if machine else 2))
        return 0
    if machine:
        print(json.dumps(error.result(), ensure_ascii=False))
    else:
        print(f"{error.code}: {error}", file=sys.stderr)
    return error.exit_code
