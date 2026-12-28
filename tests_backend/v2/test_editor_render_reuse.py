"""Exercise native font fallback and clean-image reuse against the real kernel."""

from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from threading import Event
from unittest.mock import Mock
import uuid

from PIL import Image, ImageDraw
import pytest
from sqlalchemy import insert, select

from src.backend_v2.editing import native
from src.backend_v2.editing.native import NativeEditor
from src.backend_v2.operations.executor import DurableRenderExecutor
from src.backend_v2.operations.repository import RenderRequestRepository
from src.backend_v2.rendering.service import AuthoritativeRenderService
from src.backend_v2.storage.epochs import EpochRegistration, ProcessEpochRepository
from src.backend_v2.rendering.fonts import character_font_style
from src.backend_v2.storage import font_files
from src.backend_v2.storage.defaults import DEFAULT_FONT_ID, DEFAULT_TEXT_STYLE
from src.backend_v2.storage.schema import page_assets
from tests_backend.v2.test_native_editor import _text_page, _native_edit, _project_asset
from tests_backend.v2.test_stage2_content import content_platform, _bubble_fields, _image_bytes


@pytest.fixture(autouse=True)
def small_font_bundle(monkeypatch):
    from src.backend_v2.storage import seeding
    # Keep real Chinese/Latin/fallback fonts, without copying 887 MB per page test.
    bundle = tuple(item for item in font_files.bundled_font_files()
                   if item.id == DEFAULT_FONT_ID or item.path.name in {'simhei.ttf', 'ALGER.TTF', 'STXIHEI.TTF', 'msyh.ttc'})
    monkeypatch.setattr(font_files, 'bundled_font_files', lambda: bundle)
    monkeypatch.setattr(seeding, 'bundled_font_files', lambda: bundle)


def clean_pointer(engine, page):
    with engine.connect() as conn:
        return conn.execute(select(page_assets).where(page_assets.c.page_id == page,
                            page_assets.c.role == 'clean')).mappings().one_or_none()


def test_editor_respects_locale_override(monkeypatch):
    monkeypatch.setenv("PHOTOCRAFT_LOCALE", "ja-JP")
    assert native._editor_env()["PHOTOCRAFT_LOCALE"] == "ja-JP"
    monkeypatch.delenv("PHOTOCRAFT_LOCALE")
    if os.name == "nt":
        monkeypatch.setattr(native, "_windows_locale", lambda: "zh-TW")
        assert native._editor_env()["PHOTOCRAFT_LOCALE"] == "zh-TW"
        monkeypatch.setattr(native, "_windows_locale", lambda: None)
    assert "PHOTOCRAFT_LOCALE" not in native._editor_env()


@pytest.fixture
def previews(content_platform):
    root, engine, *_ = content_platform
    epoch = EpochRegistration(str(uuid.uuid4()), "token", "api", os.getpid())
    ProcessEpochRepository(engine).register(epoch)
    queue = RenderRequestRepository(engine)
    service = AuthoritativeRenderService(data_root=root, engine=engine)
    executor = DurableRenderExecutor(queue, api_epoch_id=epoch.epoch_id, handler=service.prepare, poll_seconds=0.01)
    return epoch, queue, service, executor


def test_saturated_preview_slots_do_not_queue_obsolete_documents(monkeypatch):
    release = Event()
    monkeypatch.setattr(native, 'PREVIEW_CHECK_SECONDS', 0.02)

    def blocked():
        assert release.wait(5)
        return {}

    def obsolete():
        raise native.RenderSuperseded

    active = [native._start_preview(blocked, obsolete) for _ in range(native.PREVIEW_WORKERS)]
    try:
        with pytest.raises(native.RenderSuperseded):
            native._start_preview(blocked, obsolete)
    finally:
        release.set()
        for task in active:
            task.result(timeout=5)


def test_blocked_launch_does_not_hold_other_pages_or_the_next_revision(content_platform, previews, monkeypatch):
    page, document, *_ = _text_page(content_platform)
    _, _, repository, _, importer, _, chapter = content_platform
    other, _ = importer.import_page(chapter_id=chapter['id'], logical_path='other.png',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=BytesIO(_image_bytes((200, 200))),
        idempotency_key='other')
    second = other['page']['id']
    _, queue, _, executor = previews
    launching, release, reaped = Event(), Event(), Event()
    published = {page: Event(), second: Event()}
    owned, complete = native.owned_process, queue.complete
    children = []

    @contextmanager
    def slow_start(cmd, **kwargs):
        monkeypatch.setattr(native, 'owned_process', owned)
        launching.set()
        assert release.wait(15)
        try:
            with owned(cmd, **kwargs) as child:
                child.communicate = Mock(wraps=child.communicate)
                children.append(child)
                yield child
        finally:
            reaped.set()

    def track_publication(fence, *, publisher):
        saved = complete(fence, publisher=publisher)
        if saved:
            published[fence.page_id].set()
        return saved

    monkeypatch.setattr(native, 'owned_process', slow_start)
    monkeypatch.setattr(queue, 'complete', track_publication)
    executor.start()
    try:
        assert launching.wait(5)
        repository.mutate_page_document(page_id=second, base_revision=1, idempotency_key='other-text',
            mutations=[dict(op='create', clientMutationId='other', fields=_bubble_fields(translatedText='B'))])
        # Even without another edit on A, page B can finish.
        assert published[second].wait(5)
        assert not published[page].is_set()
        revision = document['documentRevision']
        repository.mutate_page_document(page_id=page, base_revision=revision, idempotency_key='latest',
            mutations=[dict(op='patch', clientMutationId='edit', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'translatedText': 'latest'})])
        assert published[page].wait(5)
        assert repository.get_page_summary(page)['renderedRevision'] == revision + 1
    finally:
        release.set()
        executor.close()
    assert reaped.wait(5)
    assert len(children) == 1 and children[0].returncode is not None
    children[0].communicate.assert_not_called()
    assert all(pipe.closed for pipe in (children[0].stdin, children[0].stdout, children[0].stderr))
    assert repository.get_page_document(page)['bubbles'][0]['payload']['translatedText'] == 'latest'
    assert repository.get_page_summary(page)['renderedRevision'] == revision + 1


@pytest.mark.parametrize("starting", [True, False], ids=["during-launch", "during-communication"])
def test_shutdown_releases_render_and_restart_finishes_the_saved_revision(
    content_platform, previews, monkeypatch, starting,
):
    page, document, *_ = _text_page(content_platform)
    _, engine, repository, *_ = content_platform
    epoch, queue, service, executor = previews
    entered, release, reaped = Event(), Event(), Event()
    owned = native.owned_process

    @contextmanager
    def stalled(cmd, **kwargs):
        if starting:
            entered.set()
            assert release.wait(10)
        try:
            with owned([sys.executable, "-c", "import time; time.sleep(12)"], **kwargs) as child:
                entered.set()
                yield child
        finally:
            reaped.set()

    with monkeypatch.context() as patch:
        patch.setattr(native, "owned_process", stalled)
        executor.start()
        try:
            assert entered.wait(5)
            executor.close()
            assert not executor._thread.is_alive()
            if not starting:
                assert reaped.is_set()
        finally:
            release.set()
    assert reaped.wait(5)
    epochs = ProcessEpochRepository(engine)
    epochs.close(epoch)
    assert repository.get_page_summary(page)["renderStatus"] == "stale"
    new_epoch = str(uuid.uuid4())
    epochs.register(EpochRegistration(new_epoch, "next", "api", os.getpid()))
    pending = queue.claim_next(api_epoch_id=new_epoch)
    assert pending.rendering_revision == document["documentRevision"]
    assert queue.complete(pending, publisher=service.prepare(pending))
    assert repository.get_page_summary(page)["renderedRevision"] == document["documentRevision"]


def test_superseded_preview_releases_child_and_requeues_latest_revision(content_platform, previews, monkeypatch):
    page, document, *_ = _text_page(content_platform)
    _, _, repository, *_ = content_platform
    epoch, queue, service, _ = previews
    first = queue.claim_next(api_epoch_id=epoch.epoch_id)
    owned = native.owned_process
    children = []

    @contextmanager
    def blocked_preview(cmd, **kwargs):
        with owned([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs) as process:
            children.append(process)
            # Commit a new save while the old preview still holds its original snapshot.
            monkeypatch.setattr(native, "owned_process", owned)
            repository.mutate_page_document(page_id=page, base_revision=first.rendering_revision,
                mutations=[dict(op="patch", clientMutationId="edit", bubbleId=document["bubbles"][0]["bubbleId"],
                                fields={"translatedText": "latest"})], idempotency_key="edit")
            yield process

    monkeypatch.setattr(native, "owned_process", blocked_preview)
    assert not queue.complete(first, publisher=service.prepare(first))
    assert len(children) == 1 and children[0].returncode not in (None, 0)
    latest = queue.claim_next(api_epoch_id=epoch.epoch_id)
    assert latest.rendering_revision == first.rendering_revision + 1
    assert queue.complete(latest, publisher=service.prepare(latest))
    assert repository.get_page_summary(page)["renderedRevision"] == latest.rendering_revision
    assert repository.get_page_document(page)["bubbles"][0]["payload"]["translatedText"] == "latest"


def render(platform, page):
    _, engine, repository, storage, *_ = platform
    with engine.connect() as conn:
        result = NativeEditor(storage).prepare(conn, page, render=True)
    with engine.begin() as conn:
        NativeEditor(storage).publish(conn, page, repository.get_page_document(page)['documentRevision'], result)
    return result


@pytest.mark.parametrize('direction', ['vertical', 'horizontal'])
def test_native_catalog_keeps_mixed_fonts_compound_marks_and_reopened_pixels(content_platform, tmp_path, direction):
    _, engine, _, storage, *_ = content_platform
    editor = NativeEditor(storage)
    with engine.connect() as conn:
        catalog = editor.font_files(conn)
        faces = {item['id']: character_font_style(item['path']) for item in catalog}
        latin = next(item for item in catalog if item['path'].endswith('ALGER.TTF'))
        chinese = next(item for item in catalog if item['path'].endswith('simhei.ttf'))
        text = '青梅竹马……‼⁉！！！？123'
        mixed = '标题ABC'
        documents = [
            dict(bubbleId='one', fontId=DEFAULT_FONT_ID,
                 payload=_bubble_fields(translatedText=text, textDirection=direction, coords=[30, 20, 130, 330])),
            dict(bubbleId='two', fontId=chinese['id'], payload=_bubble_fields(translatedText=mixed,
                 textDirection=direction, coords=[150, 20, 320, 330], richText={'runs': [
                     dict(len=6, style={**faces[chinese['id']], 'size_pt': 30}),
                     dict(len=3, style={**faces[latin['id']], 'size_pt': 30})], 'paragraphs': []})),
        ]
        Image.new('RGB', (380, 380), 'white').save(tmp_path / 'source.png')
        request = dict(pageId='fonts', source=str(tmp_path / 'source.png'), bubbles=documents,
                       defaultFontId=DEFAULT_FONT_ID)
        full_catalog = [dict(id=item['id'], path=item['path']) for item in catalog]
        for name, fonts in [('all', full_catalog), ('selected', catalog)]:
            editor.invoke(dict(request, fonts=fonts, png=str(tmp_path / f'{name}.png'),
                               output=str(tmp_path / f'{name}.pcraft')))
        project = editor._project_document((tmp_path / 'selected.pcraft').read_bytes())
        registered = json.loads(dict(project['metadata']['text'])['saber.page'])['fonts']
        for item in catalog:
            assert (item['id'] in registered) == (not item['path'].endswith('STXIHEI.TTF'))
        with Image.open(tmp_path / 'all.png') as full, Image.open(tmp_path / 'selected.png') as subset:
            assert full.convert('RGBA').tobytes() == subset.convert('RGBA').tobytes()
        editor.invoke(dict(pageId='fonts', fonts=catalog, project=str(tmp_path / 'selected.pcraft'),
                           png=str(tmp_path / 'reopened.png')))
        with Image.open(tmp_path / 'all.png') as full, Image.open(tmp_path / 'reopened.png') as reopened:
            assert full.convert('RGBA').tobytes() == reopened.convert('RGBA').tobytes()


def test_native_catalog_still_uses_fallback_for_real_missing_characters(content_platform, tmp_path):
    _, engine, _, storage, *_ = content_platform
    editor = NativeEditor(storage)
    with engine.connect() as conn:
        catalog = editor.font_files(conn)
    latin = next(item for item in catalog if item['path'].endswith('ALGER.TTF'))
    Image.new('RGB', (250, 300), 'white').save(tmp_path / 'source.png')
    documents = [dict(bubbleId='box', fontId=latin['id'], payload=_bubble_fields(
        translatedText='汉化', coords=[20, 20, 220, 280], fontSize=40))]
    pixels = {}
    full_catalog = [dict(id=item['id'], path=item['path']) for item in catalog]
    for name, fonts in [('all', full_catalog), ('selected', catalog), ('without-fallback', [latin])]:
        editor.invoke(dict(pageId='fallback', source=str(tmp_path / 'source.png'), fonts=fonts,
            bubbles=documents, png=str(tmp_path / f'{name}.png')))
        with Image.open(tmp_path / f'{name}.png') as image:
            pixels[name] = image.convert('RGBA').tobytes()
    assert pixels['selected'] == pixels['all'] != pixels['without-fallback']


def test_removed_font_only_blocks_pages_using_it(content_platform):
    page, document, _, catalog = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    editor = NativeEditor(storage)
    unused = next(f for f in catalog if f['path'].endswith('STXIHEI.TTF'))
    Path(unused['path']).unlink()
    with engine.connect() as conn:
        assert editor.prepare(conn, page, render=True).translated
        assert editor.export_psd(conn, page).startswith(b'8BPS')

    with pytest.raises(LookupError, match='STXIHEI.TTF'):
        repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
            mutations=[dict(op='patch', clientMutationId='font', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'fontId': unused['id']})], idempotency_key='missing-font')
    assert repository.get_page_document(page) == document

    used = next(f for f in catalog if f['id'] == document['bubbles'][0]['fontId'])
    Path(used['path']).unlink()
    with engine.connect() as conn, pytest.raises(LookupError, match='字体文件已移除'):
        editor.prepare(conn, page, render=True)


@pytest.mark.parametrize('fine', [False, True])
def test_text_commit_reuses_clean_but_still_renders_saved_text(content_platform, tmp_path, fine):
    page, document, initial, fonts = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    first = render(content_platform, page)
    original = clean_pointer(engine, page)
    if fine:
        document = _native_edit(content_platform, page, initial, fonts, tmp_path, {'size': 38})
    else:
        result, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
            mutations=[dict(op='patch', clientMutationId='size', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'fontSize': 38, 'position': {'x': 3, 'y': 2}})], idempotency_key='size')
        document = result['document']
    pointer = clean_pointer(engine, page)
    assert pointer['asset_id'] == original['asset_id']
    assert pointer['input_document_revision'] == document['documentRevision']
    rendered = render(content_platform, page)
    assert rendered.clean is None
    assert rendered.translated != first.translated
    assert repository.get_page_document(page) == document
    assert _project_asset(content_platform, page)[1] is not None
    assert clean_pointer(engine, page)['asset_id'] == original['asset_id']


@pytest.mark.parametrize('image_format', ['PNG', 'JPEG'])
def test_first_text_render_keeps_standalone_upscale_of_unchanged_source(content_platform, image_format):
    _, engine, repository, storage, importer, _, chapter = content_platform
    source = BytesIO()
    with Image.new('RGB', (200, 200), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((13, 19, 143, 177), fill='#D62B77')
        draw.line((5, 23, 144, 187), fill='#0CBC80', width=3)
        image.save(source, format=image_format)
    source.seek(0)
    imported, _ = importer.import_page(chapter_id=chapter['id'], logical_path=f'page.{image_format.lower()}',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=source, idempotency_key='import')
    page = imported['page']['id']
    before = repository.get_page_summary(page)
    assert before['cleanUrl'] is None
    source_id = before['sourceUrl'].rsplit('/', 1)[-1]
    with engine.begin() as connection:
        upscale = storage.publish_bytes(_image_bytes((400, 400)), extension='png', mime_type='image/png',
                                        width=400, height=400, connection=connection)
        connection.execute(insert(page_assets).values(
            page_id=page, role='upscaled', asset_id=upscale.id, parent_asset_id=source_id,
        ))

    repository.mutate_page_document(page_id=page, base_revision=1,
        mutations=[dict(op='create', clientMutationId='text', fields=_bubble_fields(translatedText='ABCD'))],
        idempotency_key='create')
    result = render(content_platform, page)

    after = repository.get_page_summary(page)
    assert result.translated_size == (200, 200)
    assert after['translatedUrl']
    assert after['cleanUrl'] == before['sourceUrl']
    assert after['upscaledUrl'] == f'/api/v2/assets/{upscale.id}'


def test_pending_background_change_cannot_reuse_old_clean_after_a_text_edit(content_platform):
    page, document, *_ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    first = render(content_platform, page)
    original = clean_pointer(engine, page)
    with engine.connect() as conn:
        changed = NativeEditor(storage).prepare(conn, page, background=_image_bytes((200, 200), color=(100, 20, 50)))
    assert changed.clean_asset_id is None
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[], editor_document=changed.document, idempotency_key='background')
    revision = saved['document']['documentRevision']
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=revision,
        mutations=[dict(op='patch', clientMutationId='size', bubbleId=document['bubbles'][0]['bubbleId'],
                        fields={'fontSize': 40})], idempotency_key='size-after-background')
    assert clean_pointer(engine, page)['input_document_revision'] == original['input_document_revision']
    rendered = render(content_platform, page)
    assert rendered.clean is not None and rendered.clean != first.clean
    assert clean_pointer(engine, page)['input_document_revision'] == saved['document']['documentRevision']


def test_missing_clean_is_regenerated_and_failed_render_does_not_lose_document(content_platform, monkeypatch):
    page, document, *_ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    first = render(content_platform, page)
    pointer = clean_pointer(engine, page)
    from src.backend_v2.storage.schema import assets
    with engine.connect() as conn:
        relative = conn.execute(select(assets.c.relative_path).where(assets.c.id == pointer['asset_id'])).scalar_one()
    storage.resolve_relative_path(relative).unlink()
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='text', bubbleId=document['bubbles'][0]['bubbleId'],
                        fields={'translatedText': '保存后失败仍可重试'})], idempotency_key='saved')
    before = _project_asset(content_platform, page)
    invoke = NativeEditor.invoke
    def fail(_request, **_kwargs):
        raise RuntimeError('test renderer failed')
    monkeypatch.setattr(NativeEditor, 'invoke', staticmethod(fail))
    with pytest.raises(RuntimeError, match='renderer failed'):
        render(content_platform, page)
    assert repository.get_page_document(page) == saved['document']
    assert _project_asset(content_platform, page) == before
    monkeypatch.setattr(NativeEditor, 'invoke', staticmethod(invoke))
    retried = render(content_platform, page)
    assert retried.clean == first.clean
    assert retried.translated != first.translated
