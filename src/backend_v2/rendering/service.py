"""Prepare immutable translated assets for a fenced render request."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

from PIL import Image
from sqlalchemy import Engine, select
from sqlalchemy.engine import Connection

from src.backend_v2.operations.repository import OperationFenced, RenderFence
from src.backend_v2.editing.native import NativeEditor, RenderSuperseded, time_edit
from src.backend_v2.storage.assets import AssetRecord, AssetStorageService
from src.backend_v2.storage.database import read_transaction
from src.backend_v2.storage.schema import pages


def publish_png_asset(
    storage: AssetStorageService,
    image: Image.Image | bytes,
    *,
    mode: str | None = None,
    bind: Callable[[Connection, str], None] | None = None,
) -> AssetRecord:
    if isinstance(image, bytes):
        with Image.open(BytesIO(image), formats=["PNG"]) as encoded:
            width, height = encoded.size
            # Pillow also reports 16-bit RGB PNGs as RGB. The IHDR bit depth
            # distinguishes them so the requested 8-bit output remains intact.
            if mode is not None and (encoded.mode != mode or image[24] != 8):
                return publish_png_asset(storage, encoded, mode=mode, bind=bind)
        payload = image
    else:
        width, height = image.size
        converted = image if mode is None or image.mode == mode else image.convert(mode)
        try:
            with BytesIO() as output:
                converted.save(output, format="PNG")
                payload = output.getvalue()
        finally:
            if converted is not image:
                converted.close()
    return storage.publish_bytes(
        payload,
        extension="png",
        mime_type="image/png",
        width=width,
        height=height,
        bind=bind,
    )


class AuthoritativeRenderService:
    def __init__(self, *, data_root: Path, engine: Engine) -> None:
        self.engine = engine
        self.storage = AssetStorageService(data_root, engine)

    def prepare(self, fence: RenderFence, stopping: Callable[[], bool] | None = None):
        revision = select(pages.c.document_revision).where(pages.c.id == fence.page_id)

        def superseded() -> bool:
            if stopping and stopping():
                # Epoch recovery requeues interrupted work, even if the page
                # revision did not change. Never publish a cancelled preview.
                raise OperationFenced("render executor stopping")
            # The render's read transaction is pinned to the original WAL snapshot.
            with self.engine.connect() as latest:
                return latest.scalar(revision) != fence.rendering_revision

        native = NativeEditor(self.storage)
        try:
            with time_edit("preview", fence.page_id, fence.rendering_revision), read_transaction(self.engine) as connection:
                if connection.scalar(revision) != fence.rendering_revision:
                    raise RenderSuperseded
                result = native.prepare(connection, fence.page_id, render=True, superseded=superseded)
        except RenderSuperseded:
            # complete() rechecks the fence and requeues the latest revision.
            return lambda _connection: None

        def publish(connection: Connection) -> None:
            native.publish(connection, fence.page_id, fence.rendering_revision, result, render_request_id=fence.render_request_id)

        return publish
