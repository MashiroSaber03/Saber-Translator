"""Named workflows and OpenAPI operations for the Saber command line."""

from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_STORED, ZipFile

from saber_cli.client import CommandError, SaberClient, usage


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


def _object(value: str, label: str) -> dict:
    try:
        data = json.loads(value)
    except ValueError as error:
        usage(f"{label} must be a JSON object ({error.msg}).")
    if not isinstance(data, dict):
        usage(f"{label} must be a JSON object.")
    return data


def _input(source: str | None) -> dict | None:
    if source is None:
        return None
    content = sys.stdin.read() if source == "-" else Path(source).expanduser().read_text("utf-8-sig")
    return _object(content, "Input")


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
    return client.call(args.operation, arguments=_object(args.params, "--params"),
                       body=_input(args.input), files=_files(args.file),
                       headers=_object(args.headers, "--headers"),
                       key=args.idempotency_key, output=args.output, overwrite=args.overwrite)


def _login(client: SaberClient, args: argparse.Namespace):
    if args.password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    elif sys.stdin.isatty():
        password = getpass()
    else:
        usage("Use --password-stdin when signing in without a terminal.")
    return client.login(args.username, password)


def _import_chapter(client: SaberClient, args: argparse.Namespace):
    source = args.path.expanduser().resolve()
    style = _input(args.style)
    body = {"textStyle": style} if style is not None else None

    def submit(archive: Path):
        return client.call("createContainerImportJob", arguments={"chapter_id": args.chapter_id},
                           files={"file": archive}, body=body, key=args.idempotency_key)

    if source.is_file():
        return submit(source)
    if not source.is_dir():
        usage("The import path must be a local image directory or supported archive.")
    images = sorted(path for path in source.rglob("*")
                    if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file() and not path.is_symlink())
    if not images:
        usage("The directory contains no supported images.")
    with TemporaryDirectory(prefix="saber-import-") as directory:
        archive = Path(directory) / (source.name or "chapter")
        archive = archive.with_name(archive.name + ".zip")
        with ZipFile(archive, "w", compression=ZIP_STORED) as package:
            for image in images:
                package.write(image, image.relative_to(source).as_posix())
        return submit(archive)


def _submit_job(client: SaberClient, args: argparse.Namespace):
    body = _input(args.input)
    if body is None:
        body = {"config": {}} if args.kind == "translate" else {}
    return client.call(CHAPTER_JOBS[args.kind], arguments={"chapter_id": args.chapter_id},
                       body=body, key=args.idempotency_key)


def _page_image(client: SaberClient, args: argparse.Namespace):
    """Pin the requested document while waiting. A stale page can still have a translatedUrl."""
    if args.timeout < 0:
        usage("--timeout must be nonnegative.")
    deadline = time.monotonic() + args.timeout
    revision = args.revision
    while True:
        page = client.call("getPageSummary", arguments={"page_id": args.page_id})
        if revision is None:
            revision = page["documentRevision"]
        status = page["renderStatus"]
        details = {"pageId": args.page_id, "documentRevision": page["documentRevision"],
                   "renderedRevision": page["renderedRevision"], "renderStatus": status}
        if page["documentRevision"] != revision:
            raise CommandError("revision_conflict", "Page changed. Read the current document before reviewing it.", details=details)
        if args.kind == "source" or status not in ("stale", "rendering"):
            break
        if time.monotonic() >= deadline:
            raise CommandError("wait_timeout", "Page is still rendering. No edits were submitted.", details=details)
        time.sleep(0.3)
    url = page.get(args.kind + "Url")
    if not url or (args.kind == "translated" and (status != "ready" or page["renderedRevision"] != revision)):
        raise CommandError("image_unavailable", f"No current {args.kind} image for this page.", details=details)
    asset_id = url.rsplit("/", 1)[-1]
    file = client.call("getImmutableAsset", arguments={"asset_id": asset_id},
                       output=args.output, overwrite=args.overwrite)
    return {**file, **details, "kind": args.kind, "assetId": asset_id}


def _page_checkpoint(client: SaberClient, args: argparse.Namespace):
    params = {"page_id": args.page_id, "checkpoint": 1}
    if args.action == "restore":
        return client.call("saveEditorDocument", arguments=params, files={"file": args.checkpoint},
                           body={"baseRevision": args.revision}, key=args.idempotency_key)
    file = client.call("getEditorDocument", arguments=params, output=args.output, overwrite=args.overwrite)
    file["documentRevision"] = file.pop("revision")
    return {**file, "pageId": args.page_id}


def _inspect_layers(client: SaberClient, args: argparse.Namespace):
    params = {"page_id": args.page_id}
    if args.layer is not None:
        params["layerId"] = args.layer
    if args.action == "layers":
        return client.call("getPageLayers", arguments=params)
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
    if body is None:
        revision = args.revision
        if revision is None:
            revision = client.call("getPageSummary", arguments=params)["documentRevision"]
        body = {"baseRevision": revision, "edits": []}
    if args.layer is not None:
        params["layerId"] = args.layer
    if args.region is not None:
        params["region"] = ",".join(map(str, args.region))
    if args.selection:
        params["selection"] = 1
    return client.call("previewPageLayers", arguments=params, body=body, files=files,
                       output=args.output, overwrite=args.overwrite)


def _wait(client: SaberClient, args: argparse.Namespace):
    if args.timeout is not None and args.timeout <= 0:
        usage("--timeout must be positive.")
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    kind = "job" if args.command == "jobs" else "operation"
    path_parameters = {kind + "_id": args.task_id}
    previous = None
    while True:
        task = client.call("getJob" if kind == "job" else "getOperation", arguments=path_parameters)
        status = task["status"]
        progress = {kind + "Id": args.task_id, "status": status, "progress": task.get("progress")}
        if progress != previous:
            print(json.dumps(progress, ensure_ascii=False), file=sys.stderr, flush=True)
            previous = progress
        if status == "completed":
            return task
        if status in UNSUCCESSFUL_STATES:
            raise CommandError(f"{kind}_{status}", f"{kind.title()} ended with status {status}.", details=task)
        if deadline is not None and time.monotonic() >= deadline:
            raise CommandError("wait_timeout", f"Stopped waiting. Query the existing {kind} to resume.",
                               details=path_parameters)
        time.sleep(1)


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


def _input_flag(parser, *, required=False, help_text="Read a JSON body from a file or - for stdin."):
    parser.add_argument("--input", required=required, help=help_text)


def _parser() -> Parser:
    parser = Parser(prog="saber", description="Use the Saber-Translator service from the command line.")
    parser.add_argument("--server", default=os.environ.get("SABER_SERVER") or DEFAULT_SERVER)
    parser.add_argument("--json", action="store_true", help="Print a single JSON result to stdout.")
    sub = parser.add_subparsers(dest="command", required=True)

    def group(name, description):
        return sub.add_parser(name, help=description).add_subparsers(dest="action", required=True)

    def add_wait(actions, kind):
        wait = actions.add_parser("wait", help=f"Watch a {kind} until it finishes.")
        wait.add_argument("task_id", metavar=kind + "_id")
        wait.add_argument("--timeout", type=float, help="Maximum seconds to wait without affecting the task.")
        wait.set_defaults(run=_wait)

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

    models = group("models", "List and install local models.")
    named(models, "list", "getLocalModels")
    named(models, "cancel", "cancelLocalModelInstall")
    install = models.add_parser("install")
    install.add_argument("model_ids", nargs="+")
    install.add_argument("--source", default="auto", choices=("auto", "modelscope", "github"))
    def install_models(client, args):
        return client.call("installLocalModels", body={"modelIds": args.model_ids, "source": args.source})
    install.set_defaults(run=install_models)

    settings = group("settings", "Read and apply the service's revisioned settings.")
    named(settings, "get", "getSettings")
    named(settings, "apply", "saveSettingsTransaction", body="required", keyed=True)

    books = group("books", "Manage the library.")
    named(books, "list", "listBooks")
    named(books, "create", "createBook", body="required")
    chapters = group("chapters", "Manage chapters and import images.")
    named(chapters, "list", "listBookChapters", parameters=("book_id",))
    named(chapters, "create", "createChapter", parameters=("book_id",), body="required")
    named(chapters, "pages", "listChapterPages", parameters=("chapter_id",))
    importer = chapters.add_parser("import", help="Import a client-side directory or archive.")
    importer.add_argument("chapter_id")
    importer.add_argument("path", type=Path)
    importer.add_argument("--style", help="Use a JSON text style file or - for stdin.")
    importer.add_argument("--idempotency-key")
    importer.set_defaults(run=_import_chapter)

    jobs = group("jobs", "Submit and track durable tasks.")
    named(jobs, "list", "listJobs")
    named(jobs, "status", "getJob", parameters=("job_id",))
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
    named(pages, "get", "getPageDocument", parameters=("page_id",))
    named(pages, "edit", "updatePageDocument", parameters=("page_id",), body="required", keyed=True)
    layers = pages.add_parser("layers", help="List layers. Use --layer to inspect effects and rendered bounds.")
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
    preview.add_argument("--layer", type=int, help="Isolate one layer or group on transparency.")
    preview.add_argument("--selection", action="store_true", help="Export a full-page binary selection mask.")
    _output_flags(preview, required=True)
    edit = pages.add_parser("edit-layers", help="Commit the reviewed edit batch atomically.")
    _input_flag(edit, required=True)
    edit.add_argument("--idempotency-key")
    for command in (preview, edit):
        command.add_argument("page_id")
        command.add_argument("--image", type=Path, help="Local PNG, JPEG or WebP for the place edit.")
        command.set_defaults(run=_edit_layers)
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
    image = pages.add_parser("image", help="Download one page image, waiting for the matching revision.")
    image.add_argument("page_id")
    image.add_argument("kind", choices=("source", "clean", "translated", "upscaled"))
    image.add_argument("--revision", type=int, help="Require this document revision.")
    image.add_argument("--timeout", type=float, default=30, help="Seconds to wait for rendering (default 30).")
    _output_flags(image, required=True)
    image.set_defaults(run=_page_image)
    named(pages, "psd", "exportPagePsd", parameters=("page_id",), download=True)

    exports = group("export", "Create and download chapter exports.")
    named(exports, "chapter", "createChapterExportJob", parameters=("chapter_id",),
          body="required", keyed=True)
    named(exports, "text", "exportChapterText", parameters=("chapter_id",), download=True)
    named(exports, "asset", "getImmutableAsset", parameters=("asset_id",), download=True)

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
    call.add_argument("--params", default="{}", help="JSON object with path and query parameters.")
    call.add_argument("--headers", default="{}", help="JSON object with documented operation headers.")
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
        with SaberClient(args.server, load_session=not signing_in) as client:
            result = args.run(client, args)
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
