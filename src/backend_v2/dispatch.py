"""Command-line role dispatch for the isolated v2 runtime."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from src.backend_v2.local_models import LOCAL_MODEL_IDS
from src.backend_v2.runtime_profile import PROFILE_NAMES
from src.shared.user_logging import user_log


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Saber Translator backend-first v2")
    parser.add_argument(
        "--role",
        choices=("desktop", "launcher", "api", "worker", "storage-migrator", "flux3", "valen"),
        default="desktop",
        help="Process role. The packaged executable defaults to the desktop shell.",
    )
    from src.version import APP_VERSION
    parser.add_argument("--version", action="version", version=APP_VERSION)
    parser.add_argument("--action", choices=("check", "upgrade"), default="check")
    parser.add_argument("--data-dir", help="Explicit v2 data root.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--profile",
        choices=PROFILE_NAMES,
        default="local",
        help="Fixed runtime policy profile.",
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Allow direct API/Worker startup without Launcher-issued epoch identity.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Initialize the selected role, print a JSON smoke result, and exit.",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--flux3-work-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--valen-model-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--valen-weight-bytes", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console log level. Detailed DEBUG logs are always kept in log files.",
    )
    parser.add_argument(
        "--resident-model",
        action="append",
        choices=LOCAL_MODEL_IDS,
        default=[],
        help=(
            "Preload a built-in local model and keep it resident in the Worker. "
            "Repeat this option to select multiple models."
        ),
    )
    return parser


def dispatch(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.resident_model and args.role not in {"launcher", "worker"}:
        parser.error("--resident-model is only supported by launcher and worker roles")

    if args.role == "storage-migrator":
        from src.storage_migrator.entrypoint import run_migrator
        return run_migrator(args)

    if args.role in {"api", "worker", "flux3", "valen"}:
        if args.role == "flux3" and args.flux3_work_dir is None:
            parser.error("--role flux3 requires --flux3-work-dir")
        try:
            if args.role == "valen":
                if args.valen_model_dir is None or args.valen_weight_bytes is None:
                    parser.error("--role valen requires --valen-model-dir and --valen-weight-bytes")
                from src.backend_v2.font_matching.valen_child import run_valen

                run_valen(args.valen_model_dir, args.valen_weight_bytes)
                return 0
            if args.role == "flux3":
                from src.interfaces.flux3_child import run_page

                logging.basicConfig(level=logging.INFO)
                run_page(args.flux3_work_dir)
                return 0
            if args.role == "api":
                from src.backend_v2.api.entrypoint import run_api as run_child
            else:
                from src.backend_v2.worker.entrypoint import run_worker as run_child
            return run_child(args)
        except Exception as error:
            # Background roles must exit instead of opening a frozen-runtime dialog.
            message = f"{args.role.upper()} 进程启动或运行失败：{error}"
            logging.getLogger(f"saber.{args.role}").exception(message)
            user_log("error", message, level=logging.ERROR)
            return 1

    if args.role == "desktop":
        if args.profile != "local":
            parser.error("the desktop role only supports the local profile")
        from src.backend_v2.desktop.entrypoint import run_desktop

        return run_desktop(args)

    from src.backend_v2.launcher.entrypoint import run_launcher

    return run_launcher(args)
