"""Integration tests against the real Rust executable, not a rendering mock."""

from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import uuid
from zipfile import ZipFile

from PIL import Image
import pytest
from sqlalchemy import event, insert, select, update

from tests_backend.v2.test_stage2_content import content_platform, _image_bytes, _bubble_fields
from src.backend_v2.content.repository import ContentConflict
from src.backend_v2.api.app import ApiSettings, create_api_app
from src.backend_v2.runtime_identity import RuntimeIdentity
from src.backend_v2.auth.ownership import owner_scope
from tests_backend.v2.test_public_profile import public_platform, _login, ALICE_PASSWORD, BOB_PASSWORD, PUBLIC_BASE
from src.backend_v2.editing.native import NATIVE_BUBBLE_FIELDS, NativeEditor
from src.backend_v2.storage.defaults import DEFAULT_TEXT_STYLE
from src.backend_v2.storage.schema import assets, bubbles, page_assets, pages


def import_page(platform):
    _, _, _, _, importer, _, chapter = platform
    result, _ = importer.import_page(chapter_id=chapter['id'], logical_path='page.png',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=BytesIO(_image_bytes((200, 200))),
        idempotency_key=str(uuid.uuid4()))
    return result['page']['id']


@pytest.mark.parametrize('mode', ['text', 'native', 'mask'])
def test_manual_edit_marker_is_committed_with_each_editor_and_survives_reload(content_platform, mode):
    from src.backend_v2.content.repository import ContentRepository

    _, engine, repository, storage, _, _, chapter = content_platform
    page = import_page(content_platform)
    document = repository.get_page_document(page)
    assert document['isManuallyAnnotated'] is False
    with pytest.raises(ContentConflict):
        repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'] + 1,
            mutations=[], page_style_defaults_patch={'fontSize': 25}, idempotency_key='failed-manual-marker')
    assert repository.get_page_document(page)['isManuallyAnnotated'] is False
    with pytest.raises(ValueError):
        repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
            mutations=[], idempotency_key='unchanged-manual-marker')
    assert repository.get_page_document(page) == document
    command = dict(page_id=page, base_revision=document['documentRevision'], mutations=[],
        idempotency_key='manual-marker')
    if mode == 'text':
        command['mutations'] = [dict(op='create', clientMutationId='manual',
            fields=_bubble_fields(translatedText='手动校对'))]
    elif mode == 'native':
        with engine.connect() as connection:
            command['editor_document'] = NativeEditor(storage).read_document(connection, page)
    else:
        with Image.new('L', (200, 200), 127) as mask, BytesIO() as output:
            mask.putpixel((10, 10), 255)
            mask.save(output, format='PNG')
            command['user_mask'] = output.getvalue()
    saved, replayed = repository.mutate_page_document(**command)
    assert not replayed and saved['document']['isManuallyAnnotated'] is True
    loaded = ContentRepository(engine)
    assert loaded.get_page_document(page)['isManuallyAnnotated'] is True
    assert loaded.get_page_summary(page)['isManuallyAnnotated'] is True
    assert next(item for item in loaded.list_pages(chapter_id=chapter['id'])['items'] if item['id'] == page)['isManuallyAnnotated'] is True
    again, replayed = repository.mutate_page_document(**command)
    assert replayed and again == saved


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_font_fit_measures_character_scale_and_keeps_the_frame(tmp_path, direction):
    from copy import deepcopy

    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/simhei.ttf'
    payload = _bubble_fields(translatedText='字', coords=[80, 60, 180, 160], fontSize=80,
        textDirection=direction, strokeEnabled=False)
    payload['richText'] = {'runs': [{'len': 3, 'style': {
        'font_family': 'SimHei', 'size_pt': 80, 'horizontal_scale': 4, 'vertical_scale': 2,
    }}], 'paragraphs': []}
    original = deepcopy(payload)
    size = NativeEditor.fit_payloads([{**payload, 'fontFamily': str(font)}])['0']
    assert 1 <= size < 40
    assert payload == original
    for run in payload['richText']['runs']:
        run['style']['size_pt'] *= size / 80
    source, text = tmp_path / 'source.png', tmp_path / 'text.png'
    Image.new('RGB', (256, 256), 'white').save(source)
    projection = NativeEditor.invoke(dict(pageId='fit', source=str(source), fonts=[dict(id='font', path=str(font))],
        bubbles=[dict(bubbleId='box', fontId='font', payload=payload)], text=str(text)))
    assert projection['bubbles'][0]['payload']['coords'] == [80, 60, 180, 160]
    with Image.open(text) as image:
        bounds = image.getchannel('A').getbbox()
    assert bounds is not None
    assert bounds[2] - bounds[0] <= 100 and bounds[3] - bounds[1] <= 100


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_upscaled_projection_keeps_editing_geometry_and_doubles_rendered_type(tmp_path, direction):
    from PIL import ImageChops

    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/simhei.ttf'
    source, upscaled = tmp_path / 'source.png', tmp_path / 'upscaled.png'
    standard, doubled, project = tmp_path / 'standard.png', tmp_path / 'doubled.png', tmp_path / 'page.pcraft'
    source_color, upscaled_color = (240, 240, 240), (224, 224, 224)
    Image.new('RGB', (200, 160), source_color).save(source)
    Image.new('RGB', (400, 320), upscaled_color).save(upscaled)
    payload = _bubble_fields(translatedText='排版測試，第二行', coords=[26, 20, 136, 140],
        fontSize=24, textDirection=direction, strokeEnabled=True, strokeWidth=2, lineSpacing=1.12)
    command = dict(pageId='upscale', source=str(source), fonts=[dict(id='font', path=str(font))],
        bubbles=[dict(bubbleId='box', fontId='font', payload=payload)])
    original = NativeEditor.invoke({**command, 'png': str(standard)})
    rendered = NativeEditor.invoke({**command, 'png': str(doubled), 'output': str(project),
                                   'upscaledBase': str(upscaled)})
    assert rendered == original
    assert (rendered['width'], rendered['height']) == (200, 160)
    manifest = NativeEditor._project_document(project.read_bytes())
    assert manifest['size'] == {'width': 200, 'height': 160}

    def ink_bounds(path, size, color):
        with Image.open(path) as image:
            assert image.size == size
            return ImageChops.difference(image.convert('RGB'), Image.new('RGB', size, color)).getbbox()

    one = ink_bounds(standard, (200, 160), source_color)
    two = ink_bounds(doubled, (400, 320), upscaled_color)
    assert one and two
    assert all(abs(a * 2 - b) <= 3 for a, b in zip(one, two, strict=True))


def test_render_reuses_upscale_only_for_its_clean_asset(content_platform):
    _, engine, _, storage, *_ = content_platform
    page_id = import_page(content_platform)
    editor = NativeEditor(storage)

    def background(size, color):
        with Image.new('RGB', size, color) as image, BytesIO() as stream:
            image.save(stream, 'PNG')
            return stream.getvalue()

    with engine.begin() as connection:
        revision = connection.execute(
            select(pages.c.document_revision).where(pages.c.id == page_id),
        ).scalar_one()
        initial = editor.prepare(connection, page_id, background=background((200, 200), 'white'), clean_only=True)
        editor.publish(connection, page_id, revision, initial)
        clean_id = connection.execute(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == page_id, page_assets.c.role == 'clean',
        )).scalar_one()
        enlarged = storage.publish_bytes(
            background((400, 400), 'white'), extension='png', mime_type='image/png',
            width=400, height=400, connection=connection,
        )
        connection.execute(insert(page_assets).values(
            page_id=page_id, role='upscaled_clean', asset_id=enlarged.id, parent_asset_id=clean_id,
        ))
        assert editor.prepare(connection, page_id, render=True).translated_size == (400, 400)

        # Translation can replace the clean image before it reaches its save step.
        replacement = editor.prepare(connection, page_id, background=background((200, 200), 'red'), clean_only=True)
        editor.publish(connection, page_id, revision, replacement)
        result = editor.prepare(connection, page_id, render=True)
        with Image.open(BytesIO(result.translated)) as rendered:
            assert rendered.size == (200, 200)
            assert rendered.convert('RGB').getpixel((0, 0)) == (255, 0, 0)
        editor.publish(connection, page_id, revision, result)
        assert connection.execute(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == page_id, page_assets.c.role == 'upscaled_clean',
        )).scalar_one_or_none() is None


def test_font_fit_keeps_readable_size_when_a_wrapped_line_fills_the_frame():
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/汉仪正圆-75W.TTF'
    text = '……「阳莉，」听我说。前作「双子爱」的主人公啊，正为了与他一起长大的阳莉四处奔走！'
    payloads = [
        {**_bubble_fields(translatedText=text, coords=[25, 25, 25 + width, 143],
            fontSize=26, textDirection='horizontal', inlineAlign='start', blockAlign='center', lineSpacing=1.2),
         'fontFamily': str(font)}
        for width in (380, 382)
    ]
    assert NativeEditor.fit_payloads(payloads) == {'0': 27, '1': 27}


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_exact_fit_is_independent_of_the_starting_size(direction):
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/simhei.ttf'
    width, height = (84, 36) if direction == 'horizontal' else (36, 84)
    payloads = [
        {**_bubble_fields(translatedText='天地人', coords=[0, 0, width, height],
            fontSize=size, textDirection=direction, strokeEnabled=False), 'fontFamily': str(font)}
        for size in (26, 28, 32)
    ]
    assert NativeEditor.fit_payloads(payloads) == {'0': 28, '1': 28, '2': 28}


def test_font_fit_tries_larger_sizes_after_italic_glyphs_overflow():
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/汉仪正圆-75W.TTF'
    text = '甲乙丙丁戊己庚辛壬癸'
    payload = _bubble_fields(translatedText=text, coords=[25, 25, 105, 143],
        fontSize=26, textDirection='horizontal', inlineAlign='start', blockAlign='center', lineSpacing=1.2)
    payload['richText'] = {
        'runs': [{'len': len(text.encode('utf-8')), 'style': {
            'font_family': 'HYZhengYuan', 'size_pt': 26, 'weight': 600, 'faux_italic': True,
        }}],
        'paragraphs': [],
    }
    assert NativeEditor.fit_payloads([{**payload, 'fontFamily': str(font)}]) == {'0': 23}


def test_ordinary_history_restores_deleted_box_metadata_in_the_native_commit(content_platform):
    from copy import deepcopy

    page, original, _, _ = _text_page(content_platform)
    _, _, repository, *_ = content_platform
    _, binary = _project_asset(content_platform, page)
    bubble_id = original['bubbles'][0]['bubbleId']
    removed, _ = repository.mutate_page_document(page_id=page, base_revision=original['documentRevision'],
        mutations=[dict(op='delete', clientMutationId='delete', bubbleId=bubble_id)], idempotency_key='delete-history')
    snapshot = deepcopy(original)
    # The metadata companion must never replace the native text/style projection.
    snapshot['bubbles'][0]['payload']['translatedText'] = 'ignored companion text'
    snapshot['bubbles'][0]['payload']['originalText'] = '恢复原文与 OCR 业务数据'
    command = dict(page_id=page, base_revision=removed['document']['documentRevision'], mutations=[],
        editor_document=binary, editor_metadata=snapshot, idempotency_key='restore-history')
    restored, replayed = repository.mutate_page_document(**command)
    assert not replayed
    bubble = restored['document']['bubbles'][0]
    assert bubble['bubbleId'] == bubble_id
    assert bubble['payload']['originalText'] == '恢复原文与 OCR 业务数据'
    assert bubble['payload']['translatedText'] == original['bubbles'][0]['payload']['translatedText']
    again, replayed = repository.mutate_page_document(**command)
    assert replayed and again == restored
    invalid = deepcopy(snapshot)
    invalid['bubbles'] = []
    with pytest.raises(ValueError, match='文本框与工程不匹配'):
        repository.mutate_page_document(page_id=page, base_revision=restored['document']['documentRevision'],
            mutations=[], editor_document=binary, editor_metadata=invalid, idempotency_key='bad-history')
    assert repository.get_page_document(page) == restored['document']


@pytest.mark.parametrize('font_name', ['msyh.ttc', 'Arial_Unicode.ttf'])
def test_editor_font_metadata_matches_native_first_face(tmp_path, font_name):
    from src.backend_v2.rendering.fonts import character_font_style

    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts' / font_name
    source = tmp_path / 'font-source.png'
    Image.new('RGB', (100, 100), 'white').save(source)
    result = NativeEditor.invoke(dict(pageId='face', source=str(source), fonts=[dict(id='font', path=str(font))],
        bubbles=[dict(bubbleId='box', fontId='font', payload=_bubble_fields(translatedText='测试', coords=[0, 0, 100, 100]))]))
    style = result['bubbles'][0]['payload']['richText']['runs'][0]['style']
    assert {key: style[key] for key in character_font_style(str(font))} == character_font_style(str(font))


def test_rich_editor_catalog_matches_every_bundled_native_face(tmp_path):
    from src.backend_v2.rendering.fonts import character_font_style

    root = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts'
    catalog = [dict(id=str(index), path=str(path)) for index, path in enumerate(sorted(root.iterdir()))
        if path.suffix.lower() in {'.ttf', '.otf', '.ttc'}]
    source = tmp_path / 'all-fonts.png'
    Image.new('RGB', (100, 100), 'white').save(source)
    result = NativeEditor.invoke(dict(pageId='faces', source=str(source), fonts=catalog,
        bubbles=[dict(bubbleId=font['id'], fontId=font['id'], payload=_bubble_fields(translatedText='Aa文字', coords=[0, 0, 100, 100])) for font in catalog]))
    for font, bubble in zip(catalog, result['bubbles'], strict=True):
        expected = character_font_style(font['path'])
        style = bubble['payload']['richText']['runs'][0]['style']
        assert {key: style[key] for key in expected} == expected, font['path']


@pytest.mark.parametrize('font_name', ['msyh.ttc', 'Arial_Unicode.ttf'])
def test_native_punctuation_keeps_source_and_direction_after_project_reopen(tmp_path, font_name):
    marks = '!！?？¡¿؟‼⁇⁈⁉﹖﹗ǃ❢❕❗'
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts' / font_name
    fonts = [dict(id='font', path=str(font))]
    source = tmp_path / 'source.png'
    Image.new('RGB', (len(marks) * 100, 200), 'white').save(source)
    rendered = {}
    for direction in ('horizontal', 'vertical'):
        project, output = tmp_path / f'{direction}.pcraft', tmp_path / f'{direction}.png'
        bubbles_input = [dict(bubbleId=str(i), fontId='font', payload=_bubble_fields(
            translatedText=mark, coords=[i * 100, 10, (i + 1) * 100, 190], fontSize=48,
            textDirection=direction, rotationAngle=0, strokeEnabled=False)) for i, mark in enumerate(marks)]
        projection = NativeEditor.invoke(dict(pageId='emphasis', source=str(source), fonts=fonts,
            bubbles=bubbles_input, output=str(project), text=str(output)))
        with Image.open(output) as image:
            rendered[direction] = image.getchannel('A')
        reopened = NativeEditor.invoke(dict(pageId='emphasis', project=str(project), fonts=fonts, text=str(output)))
        assert reopened['bubbles'] == projection['bubbles']
        assert [item['payload']['translatedText'] for item in reopened['bubbles']] == list(marks)
        assert [item['payload']['coords'] for item in reopened['bubbles']] == [item['payload']['coords'] for item in bubbles_input]
        with Image.open(output) as image:
            assert image.getchannel('A').tobytes() == rendered[direction].tobytes()
    for i, mark in enumerate(marks):
        sizes = []
        for direction in ('horizontal', 'vertical'):
            bbox = rendered[direction].crop((i * 100, 0, (i + 1) * 100, 200)).getbbox()
            assert bbox, (font_name, mark, direction)
            sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))
        if mark in '!?':
            assert all(abs(a - b) <= 2 for a, b in zip(*sizes)), (font_name, mark, sizes)


@pytest.mark.parametrize('font_name', ['msyh.ttc', 'simhei.ttf', 'STSONG.TTF', '思源黑体SourceHanSansK-Bold.TTF'])
def test_vertical_digits_and_punctuation_keep_text_and_reload_pixels(tmp_path, font_name):
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts' / font_name
    source, output, project = tmp_path / 'source.png', tmp_path / 'text.png', tmp_path / 'comic.pcraft'
    samples = ['9', '19', '９９', 'OK', '<H>19</H>', '!!', '!?', '?!', '??',
               '!!!', '！！！', '？？？', '！！！！', '！！', '！？', '？！', '？？', '！?', '‼', '⁉', '⁈', '⁇']
    sample_width = 150
    Image.new('RGB', (len(samples) * sample_width, 240), 'white').save(source)
    fonts = [dict(id='font', path=str(font))]
    rendered = {}
    for direction in ('horizontal', 'vertical'):
        inputs = [dict(bubbleId=str(i), fontId='font', payload=_bubble_fields(
            translatedText=text, coords=[i * sample_width + 5, 20, (i + 1) * sample_width - 5, 220],
            fontSize=56, textDirection=direction, rotationAngle=0, strokeEnabled=False, blockAlign='center'))
            for i, text in enumerate(samples)]
        result = NativeEditor.invoke(dict(pageId='comic', source=str(source), fonts=fonts,
            bubbles=inputs, output=str(project), text=str(output)))
        assert [b['payload']['translatedText'] for b in result['bubbles']] == samples
        assert [b['payload']['coords'] for b in result['bubbles']] == [b['payload']['coords'] for b in inputs]
        with Image.open(output) as image:
            rendered[direction] = image.getchannel('A')
        reopened = NativeEditor.invoke(dict(pageId='comic', project=str(project), fonts=fonts, text=str(output)))
        assert reopened['bubbles'] == result['bubbles']
        with Image.open(output) as image:
            assert image.getchannel('A').tobytes() == rendered[direction].tobytes()
    vertical_ink = {}
    for i, text in enumerate(samples):
        region = (i * sample_width, 0, (i + 1) * sample_width, 240)
        h, v = (rendered[d].crop(region) for d in ('horizontal', 'vertical'))
        assert (hb := h.getbbox()) and (vb := v.getbbox()), (font_name, text)
        h, v = h.crop(hb), v.crop(vb)
        vertical_ink[text] = v
        if text == '9':
            assert abs(h.width - v.height) <= 2 and abs(h.height - v.width) <= 2, (font_name, h.size, v.size)
            continue
        if text in ('19', '９９', 'OK'):
            assert v.width <= 57 and abs(h.height - v.height) <= 2, (font_name, text, h.size, v.size)
        # Narrow punctuation can fit three marks in one cell. Wider shapes use two.
        count = max(2, len(text)) if text != '<H>19</H>' else 2
        assert v.height <= (114 if count > 2 else 57), (font_name, text, v.size)
        bands = (0, v.height // 2, v.height) if v.height > 57 else (0, v.height)
        groups = 0
        for top, bottom in zip(bands, bands[1:]):
            columns = v.crop((0, top, v.width, bottom)).getprojection()[0]
            groups += sum(painted and (x == 0 or not columns[x - 1]) for x, painted in enumerate(columns))
        assert groups == count, (font_name, text, v.size, groups)
    actual, expected = vertical_ink['<H>19</H>'], vertical_ink['19']
    assert (actual.size, actual.tobytes()) == (expected.size, expected.tobytes()), font_name


@pytest.mark.parametrize('font_name', ['msyh.ttc', 'simhei.ttf', 'STSONG.TTF', '思源黑体SourceHanSansK-Bold.TTF'])
def test_vertical_punctuation_centres_visible_ink_after_font_fallback(tmp_path, font_name):
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts' / font_name
    source, output = tmp_path / 'source.png', tmp_path / 'text.png'
    marks = '中！？❗❕'
    Image.new('RGB', (len(marks) * 100, 200), 'white').save(source)
    projection = NativeEditor.invoke(dict(pageId='centre', source=str(source), fonts=[dict(id='font', path=str(font))],
        text=str(output), bubbles=[dict(bubbleId=str(i), fontId='font', payload=_bubble_fields(
            translatedText=mark, coords=[i * 100, 10, (i + 1) * 100, 190], fontSize=56,
            textDirection='vertical', rotationAngle=0, strokeEnabled=False, blockAlign='center')) for i, mark in enumerate(marks)]))
    assert ''.join(b['payload']['translatedText'] for b in projection['bubbles']) == marks
    with Image.open(output) as image:
        alpha = image.getchannel('A')
    bounds = [alpha.crop((i * 100, 0, (i + 1) * 100, 200)).getbbox() for i in range(len(marks))]
    assert all(bounds)
    centres = [(b[0] + b[2]) / 2 for b in bounds]
    assert all(abs(c - centres[0]) <= 2 for c in centres[1:]), (font_name, centres)


@pytest.mark.parametrize(('font_name', 'mark_advance'), [
    ('汉仪旗黑 65S.TTF', 48),
    ('[toolbox]宋体-简繁-Medium(v2.4).ttf', 24),
])
def test_native_punctuation_uses_direction_and_font_without_rewriting_text(tmp_path, font_name, mark_advance):
    fonts_dir = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts'
    fonts = [dict(id='font', path=str(fonts_dir / font_name)), dict(id='fallback', path=str(fonts_dir / 'msyh.ttc'))]
    source, overlay, project = tmp_path / 'source.png', tmp_path / 'text.png', tmp_path / 'page.pcraft'
    marks = ['“', '”', '‘', '’', '『', '』', '：', '；', '～', '…', '︙', '甲，甲', '甲。甲', '甲、甲']
    Image.new('RGB', (len(marks) * 100, 240), 'white').save(source)
    rendered = {}
    for direction in ('horizontal', 'vertical'):
        inputs = [dict(bubbleId=str(i), fontId='font', payload=_bubble_fields(
            translatedText=mark, coords=[i * 100 + 10, 20, (i + 1) * 100 - 10, 220],
            fontSize=48, textDirection=direction, strokeEnabled=False, blockAlign='center', rotationAngle=0))
            for i, mark in enumerate(marks)]
        saved = NativeEditor.invoke(dict(pageId='punctuation', source=str(source), fonts=fonts,
            bubbles=inputs, text=str(overlay), output=str(project)))
        assert [b['payload']['translatedText'] for b in saved['bubbles']] == marks
        with Image.open(overlay) as image:
            alpha = image.getchannel('A')
        rendered[direction] = {mark: alpha.crop((i * 100, 0, (i + 1) * 100, 240)) for i, mark in enumerate(marks)}
        assert NativeEditor.invoke(dict(pageId='punctuation', project=str(project), fonts=fonts, text=str(overlay)))['bubbles'] == saved['bubbles']
        with Image.open(overlay) as image:
            assert image.getchannel('A').tobytes() == alpha.tobytes()

    def ink(mask):
        bounds = mask.getbbox()
        assert bounds
        return mask.crop(bounds)

    def ink_rows(mask):
        visible = [row for row in range(mask.height) if mask.crop((0, row, mask.width, row + 1)).getbbox()]
        return [row for i, row in enumerate(visible) if i == 0 or visible[i - 1] != row - 1]

    vertical, horizontal = rendered['vertical'], rendered['horizontal']
    for mark in '“”‘’':
        v, h = ink(vertical[mark]), ink(horizontal[mark])
        assert abs(v.width - h.height) <= 2 and abs(v.height - h.width) <= 2, (mark, v.size, h.size)
    for mark in '『』':
        shape = ink(vertical[mark])
        assert shape.width > shape.height, (mark, shape.size)
    assert ink(vertical['～']).width > ink(vertical['～']).height
    colon = ink(vertical['：'])
    assert (colon.height > colon.width) == (mark_advance == 48), colon.size
    semicolon = ink(vertical['；'])
    assert semicolon.height > semicolon.width, semicolon.size
    assert len(ink_rows(horizontal['︙'])) == 3

    # These marks use their font's top-right vertical forms, relative to the Han
    # characters in the same column. This avoids mistaking block alignment for glyph placement.
    for sample in marks[-3:]:
        mask = vertical[sample]
        starts = ink_rows(mask)
        assert len(starts) == 3, (sample, starts)
        assert abs(starts[-1] - starts[0] - 48 - mark_advance) <= 2, (font_name, sample, starts)
        han = mask.crop((0, starts[0], mask.width, starts[1])).getbbox()
        mark = mask.crop((0, starts[1], mask.width, starts[2])).getbbox()
        assert mark[0] + mark[2] > han[0] + han[2] + 6, (sample, han, mark)


@pytest.mark.parametrize('uploaded', [False, True])
@pytest.mark.parametrize('superseded', [False, True])
def test_document_preparation_does_not_hold_writer_and_rechecks_revision(content_platform, monkeypatch, uploaded, superseded):
    from src.backend_v2.storage.database import immediate_transaction

    page, document, _, _ = _text_page(content_platform)
    _, engine, repository, _, *_ = content_platform
    other_page = import_page(content_platform)
    before_asset, payload = _project_asset(content_platform, page)
    prepare = NativeEditor.prepare
    writes = []

    def prepare_with_concurrent_writer(editor, connection, page_id, **kwargs):
        with immediate_transaction(engine) as writer:
            writer.execute(update(pages).where(pages.c.id == other_page).values(detection_state='processed'))
            if superseded:
                writer.execute(update(pages).where(pages.c.id == page).values(document_revision=document['documentRevision'] + 1))
        writes.append(page_id)
        return prepare(editor, connection, page_id, **kwargs)

    monkeypatch.setattr(NativeEditor, 'prepare', prepare_with_concurrent_writer)
    command = dict(page_id=page, base_revision=document['documentRevision'], idempotency_key='prepare-unlocked',
        mutations=[] if uploaded else [dict(op='patch', clientMutationId='text',
            bubbleId=document['bubbles'][0]['bubbleId'], fields={'translatedText': '准备期间允许其他页面保存'})])
    if uploaded:
        command['editor_document'] = payload
    if superseded:
        with pytest.raises(ContentConflict, match='revision changed'):
            repository.mutate_page_document(**command)
        assert _project_asset(content_platform, page)[0] == before_asset
        assert repository.get_page_document(page)['bubbles'] == document['bubbles']
    else:
        result, replayed = repository.mutate_page_document(**command)
        assert not replayed
        again, replayed = repository.mutate_page_document(**command)
        assert replayed and again == result
    assert writes == [page]


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('direction,coords', [
    ('horizontal', [80, 80, 170, 98]),
    ('vertical', [80, 40, 98, 160]),
])
def test_oversized_text_remains_visible_without_resizing_the_repair_frame(content_platform, direction, coords, legacy):
    _, engine, repository, storage, _, _, _ = content_platform
    page = import_page(content_platform)
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=1,
        mutations=[dict(op='create', clientMutationId='overflow', fields=_bubble_fields(
            translatedText='测试文字完整显示', coords=coords, textDirection=direction, fontSize=54,
            rotationAngle=0, strokeEnabled=False))], idempotency_key='overflow')
    assert saved['document']['bubbles'][0]['payload']['coords'] == coords
    def text_layers(layer):
        content = layer['content']
        if content['kind'] == 'text':
            return [content]
        return [text for child in content.get('children', []) for text in text_layers(child)]
    with engine.connect() as connection:
        project = NativeEditor(storage).read_document(connection, page)
        if legacy:
            output = BytesIO()
            with ZipFile(BytesIO(project)) as source, ZipFile(output, 'w') as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == 'manifest.json':
                        manifest = json.loads(data)
                        for layer in manifest['document']['layers']:
                            for text in text_layers(layer):
                                text.pop('overflow_visible', None)
                        data = json.dumps(manifest).encode()
                    target.writestr(name, data)
            result = NativeEditor(storage).prepare(connection, page, uploaded=output.getvalue(), render=True, text_only=True)
            project = result.document
        else:
            result = NativeEditor(storage).prepare(connection, page, render=True, text_only=True)
    assert result.bubbles[0]['payload']['coords'] == coords
    assert result.bubbles[0]['payload']['translatedText'] == '测试文字完整显示'
    with Image.open(BytesIO(result.text)) as text:
        alpha = text.getchannel('A')
        assert alpha.getbbox(), 'large text must not disappear'
        alpha.paste(0, tuple(coords))
        assert alpha.getbbox(), 'the visible text must extend outside the unchanged frame'
    with ZipFile(BytesIO(project)) as archive:
        manifest = json.loads(archive.read('manifest.json'))
    assert all(text['overflow_visible'] for layer in manifest['document']['layers'] for text in text_layers(layer))


@pytest.mark.parametrize('legacy', [False, True])
def test_gray_manga_supports_colour_without_changing_background(content_platform, legacy):
    _, engine, repository, storage, importer, _, chapter = content_platform
    source = Image.linear_gradient('L').resize((200, 200))
    upload = BytesIO()
    source.save(upload, format='PNG')
    upload.seek(0)
    imported, _ = importer.import_page(chapter_id=chapter['id'], logical_path='gray.png',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=upload, idempotency_key=str(uuid.uuid4()))
    page = imported['page']['id']
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=1,
        mutations=[dict(op='create', clientMutationId='create', fields=_bubble_fields(
            translatedText='ABC', coords=[20, 20, 180, 160], textDirection='horizontal', fontSize=40,
            textColor='#cc2233', strokeColor='#2266ff', strokeWidth=3))], idempotency_key='colour')
    editor = NativeEditor(storage)
    expected_background = source.convert('RGB')
    if legacy:
        patch = BytesIO()
        Image.new('RGB', source.size, (100, 150, 110)).save(patch, format='PNG')
        expected_background = Image.new('L', source.size, 130).convert('RGB')
        with engine.connect() as connection:
            project = editor.prepare(connection, page, repair=patch.getvalue()).document
        with ZipFile(BytesIO(project)) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            manifest['document']['mode'] = 'Grayscale'
            old = BytesIO()
            with ZipFile(old, 'w') as output:
                for name in archive.namelist():
                    output.writestr(name, json.dumps(manifest).encode() if name == 'manifest.json' else archive.read(name))
        saved, _ = repository.mutate_page_document(page_id=page, base_revision=saved['document']['documentRevision'],
            mutations=[], editor_document=old.getvalue(), idempotency_key='old-project')
    with engine.connect() as connection:
        rendered = editor.prepare(connection, page, render=True, text_only=True)
        repaired = editor.prepare(connection, page, repair=upload.getvalue())
    layers = _manifest(repaired.document)['document']['layers']
    assert layers[0]['content']['surface']['format']['mode'] == 'Rgb'
    text_layer = next(layer for layer in layers if layer['content']['kind'] == 'text')
    assert text_layer['effects']['items'][0]['Stroke']['position'] == 'Outside'
    with Image.open(BytesIO(rendered.text)) as overlay:
        pixels = list(overlay.convert('RGBA').get_flattened_data())
        assert any(r > g + 60 and r > b + 60 and a > 200 for r, g, b, a in pixels)
        assert any(b > r + 60 and b > g + 60 and a > 200 for r, g, b, a in pixels)
    with Image.open(BytesIO(rendered.clean)) as clean:
        assert clean.convert('RGB').tobytes() == expected_background.tobytes()


def test_native_character_styles_roundtrip_and_ordinary_patch(content_platform, tmp_path):
    _, engine, repository, storage, _, _, _ = content_platform
    page = import_page(content_platform)
    response, _ = repository.mutate_page_document(page_id=page, base_revision=1,
        mutations=[dict(op='create', clientMutationId='create', fields=_bubble_fields(
            translatedText='A中😀B', coords=[10, 10, 190, 190], textDirection='horizontal', fontSize=24))],
        idempotency_key='create')
    editor = NativeEditor(storage)
    with engine.connect() as connection:
        original = editor.prepare(connection, page)
        fonts = editor.font_files(connection)
    source = tmp_path / 'input.pcraft'
    output = tmp_path / 'edited.pcraft'
    source.write_bytes(original.document)
    layer = original.bubbles[0]['layer']
    NativeEditor.invoke(dict(pageId=page, project=str(source), fonts=fonts, output=str(output),
        commands=[dict(id='type.setStyle', params=dict(layer=layer, range=[1, 3], size=48, color='#ff0000'))]))
    edited = output.read_bytes()
    saved, replayed = repository.mutate_page_document(page_id=page, base_revision=2,
        mutations=[], editor_document=edited, idempotency_key='fine')
    assert not replayed
    replay, replayed = repository.mutate_page_document(page_id=page, base_revision=2,
        mutations=[], editor_document=edited, idempotency_key='fine')
    assert replayed and replay == saved
    rich = saved['document']['bubbles'][0]['payload']['richText']
    assert sum(run['len'] for run in rich['runs']) == len('A中😀B'.encode())
    assert len(rich['runs']) == 3
    with pytest.raises(ContentConflict):
        repository.mutate_page_document(page_id=page, base_revision=2,
            mutations=[], editor_document=edited, idempotency_key='stale')
    bubble = saved['document']['bubbles'][0]['bubbleId']
    moved, _ = repository.mutate_page_document(page_id=page, base_revision=3,
        mutations=[dict(op='patch', clientMutationId='move', bubbleId=bubble, fields={'coords': [12, 12, 192, 192]})],
        idempotency_key='move')
    assert moved['document']['bubbles'][0]['payload']['richText'] == rich
    sized, _ = repository.mutate_page_document(page_id=page, base_revision=4,
        mutations=[dict(op='patch', clientMutationId='size', bubbleId=bubble, fields={'fontSize': 32})],
        idempotency_key='size')
    runs = sized['document']['bubbles'][0]['payload']['richText']['runs']
    assert all(run['style']['size_pt'] == 32 for run in runs)
    assert runs[0]['style']['color'] != runs[1]['style']['color']
    with engine.connect() as connection:
        rendered = editor.prepare(connection, page, render=True, text_only=True)
    with Image.open(BytesIO(rendered.text)) as overlay:
        assert overlay.mode == 'RGBA' and overlay.getchannel('A').getbbox()


def test_document_and_projection_rollback_together(content_platform, monkeypatch):
    _, engine, repository, storage, _, _, _ = content_platform
    page = import_page(content_platform)
    before = repository.get_page_document(page)
    original_publish = NativeEditor.publish
    def fail_after_assets(self, connection, page_id, revision, result, **kwargs):
        original_publish(self, connection, page_id, revision, result, **kwargs)
        raise RuntimeError('simulated commit failure')
    monkeypatch.setattr(NativeEditor, 'publish', fail_after_assets)
    with pytest.raises(RuntimeError, match='simulated'):
        repository.mutate_page_document(page_id=page, base_revision=1,
            mutations=[dict(op='create', clientMutationId='new', fields=_bubble_fields(translatedText='测试'))],
            idempotency_key='fail')
    assert repository.get_page_document(page) == before
    with engine.connect() as connection:
        assert connection.execute(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == page, page_assets.c.role == 'editor_document')).first() is None


def test_legacy_upgrade_does_not_change_published_images(content_platform):
    _, engine, repository, storage, _, _, _ = content_platform
    page = import_page(content_platform)
    with engine.connect() as connection:
        before = connection.execute(select(page_assets).where(page_assets.c.page_id == page)).all()
        NativeEditor(storage).prepare(connection, page)
        after = connection.execute(select(page_assets).where(page_assets.c.page_id == page)).all()
    assert before == after


def test_native_http_roundtrip_and_invalid_upload_preserve_the_page(content_platform):
    data_root, engine, repository, _, _, _, _ = content_platform
    page = import_page(content_platform)
    client = create_api_app(ApiSettings(data_root=data_root, engine=engine,
        identity=RuntimeIdentity(epoch_id='native-http', epoch_token='test', test_mode=True))).test_client()
    loaded = client.get(f'/api/v2/pages/{page}/editor-document')
    assert loaded.status_code == 200
    assert loaded.mimetype == 'application/x-photocraft'
    assert loaded.headers['X-Document-Revision'] == '1'
    assert repository.get_page_document(page)['documentRevision'] == 1

    def upload(payload, key):
        return client.put(f'/api/v2/pages/{page}/editor-document',
            headers={'Idempotency-Key': key}, data={'baseRevision': '1',
            'file': (BytesIO(payload), 'page.pcraft')})

    saved = upload(loaded.data, 'native-save')
    assert saved.status_code == 200
    assert saved.get_json()['document']['renderStatus'] == 'stale', 'a graphics-only page still needs a composite'
    replayed = upload(loaded.data, 'native-save')
    assert replayed.get_json() == saved.get_json()
    assert replayed.headers['Idempotency-Replayed'] == 'true'
    assert upload(loaded.data, 'stale-save').status_code == 409
    before = repository.get_page_document(page)
    invalid = client.put(f'/api/v2/pages/{page}/editor-document',
        headers={'Idempotency-Key': 'invalid'}, data={'baseRevision': '2',
        'file': (BytesIO(b'not a document'), 'page.pcraft')})
    assert invalid.status_code == 422
    assert repository.get_page_document(page) == before

    other_page = import_page(content_platform)
    rejected = client.put(f'/api/v2/pages/{other_page}/editor-document',
        headers={'Idempotency-Key': 'wrong-page'}, data={'baseRevision': '1',
        'file': (BytesIO(loaded.data), 'page.pcraft')})
    assert rejected.status_code == 422
    assert repository.get_page_document(other_page)['documentRevision'] == 1


@pytest.mark.parametrize('image_format', ['JPEG', 'PNG', 'WEBP', 'GIF', 'BMP', 'TIFF'])
def test_native_source_formats_keep_the_page_dimensions(content_platform, image_format):
    _, engine, _, storage, importer, _, chapter = content_platform
    imported, _ = importer.import_page(chapter_id=chapter['id'], logical_path='source',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=BytesIO(_image_bytes((40, 60), image_format=image_format)),
        idempotency_key='format')
    with engine.connect() as connection:
        result = NativeEditor(storage).prepare(connection, imported['page']['id'], render=True)
    assert (result.width, result.height) == (40, 60)
    with Image.open(BytesIO(result.clean)) as clean:
        assert clean.size == (40, 60)


def test_native_rotated_jpeg_uses_the_imported_orientation(content_platform):
    _, engine, _, storage, importer, _, chapter = content_platform
    image = Image.new('RGB', (40, 60), '#ca5544')
    exif = image.getexif()
    exif[274] = 6
    upload = BytesIO()
    image.save(upload, format='JPEG', exif=exif)
    upload.seek(0)
    imported, _ = importer.import_page(chapter_id=chapter['id'], logical_path='rotated.jpg',
        text_style=dict(DEFAULT_TEXT_STYLE), upload=upload, idempotency_key='rotation')
    with engine.connect() as connection:
        result = NativeEditor(storage).prepare(connection, imported['page']['id'], render=True)
    assert (result.width, result.height) == (60, 40)


def test_native_routes_keep_public_ownership_and_csrf_checks(public_platform):
    from src.backend_v2.content.repository import ContentRepository
    from src.backend_v2.content.image_import import ImageImportService
    from src.backend_v2.storage.assets import AssetStorageService

    platform = public_platform
    repository = ContentRepository(platform['engine'])
    storage = AssetStorageService(platform['data_root'], platform['engine'])
    importer = ImageImportService(data_root=platform['data_root'], repository=repository, storage=storage)
    with owner_scope(platform['alice']['id']):
        book = repository.create_book(title='Private editor')
        chapter = repository.create_chapter(book_id=book['id'], title='Chapter')
        imported, _ = importer.import_page(chapter_id=chapter['id'], logical_path='manga.png',
            text_style=dict(DEFAULT_TEXT_STYLE), upload=BytesIO(_image_bytes((40, 60))), idempotency_key='private')
    page = imported['page']['id']
    alice, _ = _login(platform['app'], 'alice', ALICE_PASSWORD)
    bob, csrf = _login(platform['app'], 'bob', BOB_PASSWORD)
    loaded = alice.get(f'/api/v2/pages/{page}/editor-document', base_url=PUBLIC_BASE)
    assert loaded.status_code == 200
    assert bob.get(f'/api/v2/pages/{page}/editor-document', base_url=PUBLIC_BASE).status_code == 404
    layers = f'/api/v2/pages/{page}/layers'
    body = {'baseRevision': 1, 'edits': [{'op': 'create', 'name': 'Review'}]}
    assert bob.get(layers, base_url=PUBLIC_BASE).status_code == 404
    assert bob.post(layers + '/preview', base_url=PUBLIC_BASE, json=body, headers={'X-CSRF-Token': csrf}).status_code == 404
    assert bob.patch(layers, base_url=PUBLIC_BASE, json=body,
                     headers={'X-CSRF-Token': csrf, 'Idempotency-Key': 'unauthorized'}).status_code == 404
    assert alice.patch(layers, base_url=PUBLIC_BASE, json=body, headers={'Idempotency-Key': 'no-csrf'}).status_code == 403
    denied = bob.put(f'/api/v2/pages/{page}/editor-document', base_url=PUBLIC_BASE,
        headers={'X-CSRF-Token': csrf, 'Idempotency-Key': 'not-owned'},
        data={'baseRevision': '1', 'file': (BytesIO(loaded.data), 'page.pcraft')})
    assert denied.status_code == 404
    missing_csrf = alice.put(f'/api/v2/pages/{page}/editor-document', base_url=PUBLIC_BASE,
        headers={'Idempotency-Key': 'no-csrf'},
        data={'baseRevision': '1', 'file': (BytesIO(loaded.data), 'page.pcraft')})
    assert missing_csrf.status_code == 403
    assert platform['app'].test_client().get('/api/v2/editor/fonts', base_url=PUBLIC_BASE).status_code == 401
    fonts = alice.get('/api/v2/editor/fonts', base_url=PUBLIC_BASE).get_json()['items']
    assert fonts and all(font['style']['font_family'] in font['names'] for font in fonts)


def test_editor_wasm_policy_does_not_relax_other_pages(public_platform, tmp_path, monkeypatch):
    from src.backend_v2.api import web

    static = tmp_path / 'src' / 'backend_v2' / 'static'
    for name in ('photocraft', 'vue'):
        (static / name).mkdir(parents=True)
        (static / name / 'index.html').write_text('<!doctype html><title>test</title>')
    (static / 'photocraft' / 'editor.wasm').write_bytes(b'\0asm\1\0\0\0')
    monkeypatch.setattr(web, 'project_root', lambda: tmp_path)
    client = public_platform['app'].test_client()
    editor = client.get('/photocraft/index.html', base_url=PUBLIC_BASE)
    assert editor.status_code == 200
    assert editor.headers['X-Frame-Options'] == 'SAMEORIGIN'
    assert "frame-ancestors 'self'" in editor.headers['Content-Security-Policy']
    assert "'wasm-unsafe-eval'" in editor.headers['Content-Security-Policy']
    wasm = client.get('/photocraft/editor.wasm', base_url=PUBLIC_BASE)
    assert wasm.status_code == 200 and wasm.mimetype == 'application/wasm'
    ordinary = client.get('/', base_url=PUBLIC_BASE)
    assert ordinary.headers['X-Frame-Options'] == 'DENY'
    assert "'wasm-unsafe-eval'" not in ordinary.headers['Content-Security-Policy']


def _text_page(platform):
    _, engine, repository, storage, *_ = platform
    page = import_page(platform)
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=1,
        mutations=[dict(op='create', clientMutationId='text', fields=_bubble_fields(
            translatedText='ABCD', coords=[10, 10, 190, 190], textDirection='horizontal', fontSize=24,
            textColor='#000000'))], idempotency_key='create')
    with engine.connect() as conn:
        result = NativeEditor(storage).prepare(conn, page)
        fonts = NativeEditor(storage).font_files(conn)
    return page, saved['document'], result, fonts


def test_layer_commands_only_load_used_fonts(tmp_path):
    source = tmp_path / 'source.png'
    source.write_bytes(_image_bytes((160, 160)))
    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/simhei.ttf'
    result = NativeEditor.invoke(dict(pageId='layers', source=str(source), inspectLayers=True,
        fonts=[dict(id='main', path=str(font), names=['simhei']),
               dict(id='unused', path=str(tmp_path / 'absent.ttf'), names=['unused face'])],
        bubbles=[dict(bubbleId='word', fontId='main', payload=_bubble_fields(translatedText='漫画'))],
        commands=[dict(id='layer.new.layer', params={'name': 'ink'})]))
    assert result['bubbles'][0]['fontId'] == 'main'
    assert any(layer['name'] == 'ink' for layer in result['layers'])


def test_layer_first_edit_does_not_require_translated_text(content_platform):
    _, engine, repository, storage, *_ = content_platform
    page = import_page(content_platform)
    native = NativeEditor(storage)
    paint = [{'op': 'paint', 'newLayer': '补线', 'points': [[10, 80], [60, 80]], 'size': 5, 'color': '#abcdef'}]
    with engine.connect() as conn:
        background, = native.prepare(conn, page, inspect_layers=True).layers
        assert background['background'] and background['bubbleId'] is None
        preview = native.prepare(conn, page, render=True, layer_edits=paint)
        assert conn.execute(select(page_assets.c.role).where(page_assets.c.page_id == page,
            page_assets.c.role.in_(['translated', 'editor_document', 'clean']))).first() is None
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=1, mutations=[],
                                               layer_edits=paint, idempotency_key='ink')
    assert saved['document']['bubbles'] == []
    assert saved['document']['renderStatus'] == 'stale'
    with engine.connect() as conn:
        rendered = native.prepare(conn, page, render=True)
        assert rendered.translated == preview.translated
        assert rendered.clean is not None


@pytest.fixture
def layer_page(content_platform):
    root, engine, *_ = content_platform
    page, document, _, _ = _text_page(content_platform)
    app = create_api_app(ApiSettings(data_root=root, engine=engine,
        identity=RuntimeIdentity(epoch_id='layer-http', epoch_token='test', test_mode=True)))
    try:
        yield app.test_client(), page, document
    finally:
        app.extensions['saber_v2_runtime'].close()


def test_checkpoint_restores_detection_and_can_recover_failed_repair(layer_page, content_platform, monkeypatch):
    from src.backend_v2.editing import checkpoint

    client, _, _ = layer_page
    _, engine, repo, storage, *_ = content_platform
    page = import_page(content_platform)
    url = f'/api/v2/pages/{page}/editor-document?checkpoint=1'

    def restore(data, revision, key):
        return client.put(url, headers={'Idempotency-Key': key},
                          data={'baseRevision': str(revision), 'file': (BytesIO(data), 'before.zip')})

    before = client.get(url)
    assert before.status_code == 200 and before.mimetype == 'application/zip'
    assert before.headers['X-Document-Revision'] == '1'
    repo.mutate_page_document(page_id=page, base_revision=1, idempotency_key='detect',
        mutations=[dict(op='create', clientMutationId='text', fields=_bubble_fields(originalText='初见'))])
    mask = BytesIO()
    Image.new('L', (200, 200), 255).save(mask, 'PNG')
    with engine.begin() as conn:
        asset = storage.publish_bytes(mask.getvalue(), extension='png', mime_type='image/png', width=200, height=200, connection=conn)
        conn.execute(insert(page_assets).values(page_id=page, role='text_mask', asset_id=asset.id,
                                                input_source_revision=1, input_document_revision=2))
    detected = client.get(url)
    assert checkpoint.PageCheckpoint.decode(detected.data).text_mask == mask.getvalue()
    with engine.begin() as conn:
        conn.execute(update(pages).where(pages.c.id == page).values(render_status='awaiting_repair'))
    assert client.get(url).status_code == 409
    assert client.post(f'/api/v2/pages/{page}/layers/preview', json={'baseRevision': 2, 'edits': []}).status_code == 409
    assert restore(before.data, 2, 'pending').status_code == 409
    with engine.begin() as conn:
        conn.execute(update(pages).where(pages.c.id == page).values(render_status='repair_failed'))
    assert client.patch(f'/api/v2/pages/{page}/layers', headers={'Idempotency-Key': 'blocked'},
        json={'baseRevision': 2, 'edits': [{'op': 'create', 'name': '待修复'}]}).status_code == 409
    assert restore(before.data, 1, 'stale').status_code == 409
    undone = restore(before.data, 2, 'undo').get_json()['document']
    assert undone['documentRevision'] == 3 and undone['renderStatus'] == 'stale'
    assert not undone['bubbles'] and not undone['isManuallyAnnotated']
    assert repo.get_page_summary(page)['detectionState'] == 'unprocessed'
    assert checkpoint.PageCheckpoint.decode(client.get(url).data).text_mask is None
    assert restore(before.data, 2, 'undo').headers['Idempotency-Replayed'] == 'true'
    assert restore(detected.data, 3, 'redo').status_code == 200
    restored = checkpoint.PageCheckpoint.decode(client.get(url).data)
    assert restored.detection_state == 'processed' and restored.text_mask == mask.getvalue()
    assert restored.document['bubbles'][0]['payload']['originalText'] == '初见'
    assert restore(b'bad data', 4, 'invalid').status_code == 422
    with engine.begin() as conn:
        conn.execute(update(pages).where(pages.c.id == page).values(source_revision=2))
    assert restore(before.data, 4, 'wrong-source').status_code == 409
    monkeypatch.setattr(checkpoint, 'EDITOR_UPLOAD_LIMIT', 512)
    assert client.get(url).status_code == 422


@pytest.mark.parametrize('change', ['project', 'flat'])
def test_layer_commit_rechecks_project_and_flat_image_at_same_revision(layer_page, content_platform, monkeypatch, change):
    from src.backend_v2.storage.database import immediate_transaction

    client, page, doc = layer_page
    _, engine, repo, storage, *_ = content_platform
    revision = doc['documentRevision']
    prefix = f'/api/v2/pages/{page}'
    url = prefix + '/editor-document?checkpoint=1'
    backup = client.get(url).data
    prepare = NativeEditor.prepare
    with engine.connect() as conn:
        fresh = prepare(NativeEditor(storage), conn, page, background=_image_bytes((200, 200), color=(245, 190, 70)))

    def concurrent_publish(*args, **kwargs):
        result = prepare(*args, **kwargs)
        with immediate_transaction(engine) as writer:
            if change == 'project':
                NativeEditor(storage).publish(writer, page, revision, fresh)
            else:
                source = writer.scalar(select(page_assets.c.asset_id).where(page_assets.c.page_id == page, page_assets.c.role == 'source'))
                writer.execute(insert(page_assets).values(page_id=page, role='translated', asset_id=source,
                                                          parent_asset_id=source, input_source_revision=1))
        return result

    monkeypatch.setattr(NativeEditor, 'prepare', concurrent_publish)
    if change == 'project':
        response = client.patch(prefix + '/layers', headers={'Idempotency-Key': 'edit'},
            json={'baseRevision': revision, 'edits': [{'op': 'create', 'name': '新建'}]})
        assert response.status_code == 409
        assert _project_asset(content_platform, page)[1] == fresh.document
    else:
        response = client.put(url, headers={'Idempotency-Key': 'restore'},
            data={'baseRevision': str(revision), 'file': (BytesIO(backup), 'undo.zip')})
        assert response.status_code == 422
        assert repo.get_page_summary(page)['isImageTranslation']
        assert client.get(url).status_code == 422
    assert repo.get_page_document(page)['documentRevision'] == revision


def test_layer_preview_commit_and_ordinary_edit_round_trip(layer_page, content_platform):
    client, page, document = layer_page
    prefix = f'/api/v2/pages/{page}'
    url = prefix + '/layers'
    initial = client.get(url).get_json()
    assert initial['width'] == initial['height'] == 200
    text, background = initial['layers']
    assert background['background'] and background['kind'] == 'Pixel' and background['locks']['position']
    bubble = document['bubbles'][0]
    assert text['kind'] == 'Type' and text['bubbleId'] == bubble['bubbleId'] and text['bounds']
    assert initial['documentRevision'] == document['documentRevision']
    layer = text['id']
    body = {'baseRevision': initial['documentRevision'], 'edits': [
        {'op': 'move', 'layerId': layer, 'dx': 3, 'dy': -4},
        {'op': 'replace', 'layerId': layer, 'range': [1, 3], 'text': '甲\n乙'},
        {'op': 'style', 'layerId': layer, 'range': [3, 4], 'color': '#d03040', 'size': 29},
        {'op': 'set', 'layerId': layer, 'name': '跨行', 'opacity': 0.75},
        {'op': 'paint', 'newLayer': '标记', 'points': [[5, 8], [70, 8]], 'color': '#ff0000', 'size': 6, 'hardness': 1},
    ]}
    before = _project_asset(content_platform, page)
    preview = client.post(url + '/preview', json=body)
    assert preview.status_code == 200, preview.get_json()
    with Image.open(BytesIO(preview.data)) as image:
        assert image.size == (200, 200)
        assert image.convert('RGB').getpixel((36, 8)) == (255, 0, 0)
    assert _project_asset(content_platform, page) == before
    assert client.get(prefix + '/document').get_json() == document
    headers = {'Idempotency-Key': 'review'}
    saved = client.patch(url, json=body, headers=headers)
    assert saved.status_code == 200, saved.get_json()
    changed = saved.get_json()['document']
    assert changed['documentRevision'] == initial['documentRevision'] + 1
    assert changed['renderStatus'] == 'stale' and changed['isManuallyAnnotated']
    assert client.get(prefix + '/document').get_json() == changed
    new = changed['bubbles'][0]
    assert new['bubbleId'] == bubble['bubbleId']
    assert new['payload']['coords'] == [13, 6, 193, 186]
    origin = new['payload']['sourceRegion']
    assert origin['coords'] == bubble['payload']['coords']
    assert origin['rotationAngle'] == bubble['payload']['rotationAngle']
    assert content_platform[2].get_page_summary(page)['sourceUrl'].endswith(origin['assetId'])
    assert new['payload']['translatedText'] == 'A甲\n乙D'
    assert new['payload']['originalText'] == bubble['payload']['originalText']
    runs = new['payload']['richText']['runs']
    assert any(r['len'] == 3 and r['style']['size_pt'] == 29 for r in runs)
    again = client.patch(url, json=body, headers=headers)
    assert again.headers['Idempotency-Replayed'] == 'true' and again.get_json() == saved.get_json()
    assert client.patch(url, json=body, headers={'Idempotency-Key': 'stale'}).status_code == 409
    assert client.post(url + '/preview', json=body).status_code == 409
    assert client.patch(url, json={**body, 'edits': body['edits'][1:]}, headers=headers).status_code == 409
    layers = client.get(url).get_json()['layers']
    assert len(layers) == 3
    assert any(item['name'] == '跨行' and item['opacity'] == 0.75 for item in layers)
    with content_platform[1].connect() as conn:
        result = NativeEditor(content_platform[3]).prepare(conn, page, render=True)
    with Image.open(BytesIO(result.translated)) as rendered, Image.open(BytesIO(preview.data)) as image:
        assert rendered.tobytes() == image.tobytes()
    ordinary = client.patch(prefix + '/document', headers={'Idempotency-Key': 'ordinary'},
        json={'baseRevision': changed['documentRevision'], 'mutations': [
            {'op': 'patch', 'clientMutationId': 'color', 'bubbleId': bubble['bubbleId'], 'fields': {'strokeWidth': 2}}]})
    assert ordinary.status_code == 200, ordinary.get_json()
    assert ordinary.get_json()['document']['bubbles'][0]['payload']['richText']['runs'] == runs
    assert any(item['name'] == '标记' for item in client.get(url).get_json()['layers'])
    assert client.get(prefix + '/export.psd').data.startswith(b'8BPS')


def test_layer_transform_stack_group_and_erase(layer_page, content_platform):
    client, page, document = layer_page
    url = f'/api/v2/pages/{page}/layers'

    def composite():
        with content_platform[1].connect() as conn:
            result = NativeEditor(content_platform[3]).prepare(conn, page, render=True)
        with Image.open(BytesIO(result.translated)) as image:
            return image.convert('RGB')

    def edit(*actions):
        resp = client.patch(url, headers={'Idempotency-Key': str(uuid.uuid4())},
                            json={'baseRevision': current['documentRevision'], 'edits': actions})
        assert resp.status_code == 200, resp.get_json()
        current.update(client.get(url).get_json())
        return {item['name']: item for item in current['layers']}

    current = client.get(url).get_json()
    text_id = current['layers'][0]['id']
    with composite() as original:
        underlying_pixel = original.getpixel((20, 20))
    rows = edit({'op': 'duplicate', 'layerId': text_id, 'name': '副本'},
                {'op': 'create', 'name': '校稿', 'kind': 'group'},
                {'op': 'paint', 'newLayer': '笔迹', 'size': 8, 'color': '#ff0000', 'points': [[20, 20], [80, 20]]})
    copy, group, mark = (rows[name]['id'] for name in ('副本', '校稿', '笔迹'))
    assert rows['副本']['bubbleId'] != document['bubbles'][0]['bubbleId']
    rows = edit({'op': 'transform', 'layerId': copy, 'rotate': 8, 'scaleX': 90, 'scaleY': 90},
                {'op': 'reorder', 'layerId': copy, 'position': 'into', 'target': group},
                {'op': 'set', 'layerId': copy, 'visible': False, 'blend': 'multiply'},
                {'op': 'paint', 'layerId': mark, 'erase': True, 'size': 24, 'points': [[20, 20], [37, 20]]})
    assert not rows['副本']['visible'] and rows['副本']['parent'] == group
    assert rows['副本']['blend'].lower() == 'multiply'
    assert rows['笔迹']['bounds'][0] > 20
    with composite() as image:
        assert image.getpixel((20, 20)) == underlying_pixel
        assert image.getpixel((65, 20)) == (255, 0, 0)
    page_doc = client.get(f'/api/v2/pages/{page}/document').get_json()
    duplicate = next(b for b in page_doc['bubbles'] if b['bubbleId'] == rows['副本']['bubbleId'])
    assert abs(duplicate['payload']['rotationAngle']) == pytest.approx(8, abs=0.01)
    rows = edit({'op': 'delete', 'layerId': copy})
    assert '副本' not in rows
    assert any(item['id'] == text_id for item in current['layers'])


def test_failed_layer_batch_never_publishes_partial_changes(layer_page, content_platform):
    client, page, document = layer_page
    url = f'/api/v2/pages/{page}/layers'
    text, bg = client.get(url).get_json()['layers']
    old = _project_asset(content_platform, page)
    first = {'op': 'set', 'layerId': text['id'], 'visible': False}
    for bad in (
        {'op': 'file.open', 'path': 'test'},
        {'op': 'duplicate', 'layerId': text['id'], 'document': 'new'},
        {'op': 'delete', 'layerId': bg['id']},
        {'op': 'delete', 'layerId': 99999},
        {'op': 'move', 'layerId': True, 'dx': 1, 'dy': 1},
        {'op': 'paint', 'layerId': bg['id'], 'size': 2, 'color': '#000000', 'points': [[1, 1]]},
        {'op': 'style', 'layerId': text['id'], 'range': [1, 8], 'size': 14},
        {'op': 'replace', 'layerId': text['id'], 'range': [1, 5], 'text': '不可写入'},
    ):
        response = client.patch(url, json={'baseRevision': document['documentRevision'], 'edits': [first, bad]},
                                headers={'Idempotency-Key': 'unchanged'})
        assert response.status_code == 422, (bad, response.get_json())
    assert _project_asset(content_platform, page) == old
    assert client.get(f'/api/v2/pages/{page}/document').get_json() == document


def _native_edit(platform, page, result, fonts, tmp_path, params):
    project, output = tmp_path / 'in.pcraft', tmp_path / 'out.pcraft'
    project.write_bytes(result.document)
    NativeEditor.invoke(dict(pageId=page, project=str(project), fonts=fonts, output=str(output),
        commands=[dict(id='type.setStyle', params={'layer': result.bubbles[0]['layer'], **params})]))
    repository = platform[2]
    saved, _ = repository.mutate_page_document(page_id=page,
        base_revision=repository.get_page_document(page)['documentRevision'],
        mutations=[], editor_document=output.read_bytes(), idempotency_key=str(uuid.uuid4()))
    return saved['document']


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_block_position_round_trips_between_editors_and_page_defaults(content_platform, tmp_path, direction):
    page, initial, _, _ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    bubble = initial['bubbles'][0]
    saved, _ = repository.mutate_page_document(
        page_id=page, base_revision=initial['documentRevision'], idempotency_key='ordinary-align',
        mutations=[dict(op='patch', clientMutationId='align', bubbleId=bubble['bubbleId'],
                        fields=dict(textDirection=direction, translatedText='ABCD\nA', inlineAlign='end', blockAlign='top-right'))],
    )
    editor = NativeEditor(storage)
    with engine.connect() as connection:
        native = editor.prepare(connection, page)
        fonts = editor.font_files(connection)
    assert native.bubbles[0]['payload']['blockAlign'] == 'top-right'
    fine = _native_edit(content_platform, page, native, fonts, tmp_path, {'blockAlign': 'bottom-left'})
    assert fine['bubbles'][0]['payload']['blockAlign'] == 'bottom-left'
    repository.mutate_page_document(
        page_id=page, base_revision=fine['documentRevision'], idempotency_key='propagate-position',
        mutations=[], page_style_defaults_patch={'blockAlign': 'center-center'}, propagate_style_fields=['blockAlign'],
    )
    reopened = repository.get_page_document(page)
    payload = reopened['bubbles'][0]['payload']
    assert payload['blockAlign'] == reopened['pageStyleDefaults']['blockAlign'] == 'center-center'
    assert payload['inlineAlign'] == 'end'
    for key in ('coords', 'position', 'fontSize', 'translatedText', 'richText'):
        assert payload[key] == saved['document']['bubbles'][0]['payload'][key]


def test_vertical_orientation_survives_ordinary_and_fine_edits(content_platform, tmp_path):
    page, original, _, _ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    bubble = original['bubbles'][0]
    before, selected, after = '甲12乙', '2026', '丙OK丁OpenAI戊'
    text = before + selected + after
    style = bubble['payload']['richText']['runs'][0]['style']
    runs = [
        {'len': len(chunk.encode()), 'style': dict(style, **properties)}
        for chunk, properties in (
            (before, {}), (selected, {'vertical_orientation': 'combined'}), (after, {}),
        )
    ]
    repository.mutate_page_document(
        page_id=page, base_revision=original['documentRevision'], idempotency_key='ordinary-orientation',
        mutations=[dict(op='patch', clientMutationId='orientation', bubbleId=bubble['bubbleId'],
            fields={'textDirection': 'vertical', 'translatedText': text, 'richText': {'runs': runs, 'paragraphs': []}})],
    )
    editor = NativeEditor(storage)
    with engine.connect() as connection:
        result = editor.prepare(connection, page)
        fonts = editor.font_files(connection)
    start = text.index('OpenAI')
    saved = _native_edit(content_platform, page, result, fonts, tmp_path,
                         {'range': [start, start + len('OpenAI')], 'verticalOrientation': 'upright'})
    with engine.connect() as connection:
        reopened = editor.prepare(connection, page).bubbles[0]['payload']
    assert reopened['translatedText'] == text
    assert reopened['richText'] == saved['bubbles'][0]['payload']['richText']
    remaining = text.encode()
    overrides = {}
    for run in reopened['richText']['runs']:
        chunk, remaining = remaining[:run['len']], remaining[run['len']:]
        if mode := run['style'].get('vertical_orientation'):
            overrides[chunk.decode()] = mode
    assert not remaining
    assert overrides == {'2026': 'combined', 'OpenAI': 'upright'}


def test_size_only_edit_and_fit_keep_the_spacing_multiplier_from_native_text(content_platform, tmp_path):
    page, _, result, fonts = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    document = _native_edit(content_platform, page, result, fonts, tmp_path, {'leading': 60})
    bubble = document['bubbles'][0]['bubbleId']
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='size', bubbleId=bubble,
                        fields={'fontSize': 40, 'translatedText': '甲\n乙', 'coords': [10, 10, 190, 90]})], idempotency_key='size')
    payload = saved['document']['bubbles'][0]['payload']
    assert payload['lineSpacing'] == 2.5
    assert all(r['style']['leading_pt'] == 100 for r in payload['richText']['runs'])
    before = _project_asset(content_platform, page)
    with engine.connect() as connection:
        fitted = NativeEditor(storage).fit_text(connection, page, [bubble])[0]['fontSize']
    assert repository.get_page_document(page) == saved['document']
    assert _project_asset(content_platform, page) == before
    resized, _ = repository.mutate_page_document(page_id=page, base_revision=saved['document']['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='fit', bubbleId=bubble, fields={'fontSize': fitted})], idempotency_key='fit')
    value = resized['document']['bubbles'][0]['payload']
    assert value['lineSpacing'] == 2.5
    assert value['coords'] == payload['coords']
    assert value['translatedText'] == payload['translatedText']
    assert all(abs(r['style']['leading_pt'] / r['style']['size_pt'] - 2.5) < 1e-5 for r in value['richText']['runs'])


def _project_asset(platform, page):
    _, engine, _, storage, *_ = platform
    with engine.connect() as conn:
        row = conn.execute(select(assets.c.id, assets.c.relative_path).join(page_assets,
            page_assets.c.asset_id == assets.c.id).where(
                page_assets.c.page_id == page, page_assets.c.role == 'editor_document')).one()
    return row.id, storage.resolve_relative_path(row.relative_path).read_bytes()


def _pre_native_page(platform, direction):
    page, document, _, _ = _text_page(platform)
    _, engine, *_ = platform
    bubble = document['bubbles'][0]
    payload = dict(bubble['payload'], translatedText='青梅\n\n竹马', fontSize=40,
                   textDirection=direction, lineSpacing=1.0, richText=None)
    with engine.begin() as connection:
        connection.execute(update(bubbles).where(bubbles.c.id == bubble['bubbleId']).values(payload_json=json.dumps(payload)))
        connection.execute(page_assets.delete().where(page_assets.c.page_id == page, page_assets.c.role == 'editor_document'))
    return page, bubble['bubbleId'], payload


def test_first_edit_can_duplicate_a_legacy_text_box(content_platform):
    page, source, fields = _pre_native_page(content_platform, 'vertical')
    fields.pop('autoTextDirection')
    fields['coords'] = [value + 5 for value in fields['coords']]
    result, _ = content_platform[2].mutate_page_document(
        page_id=page, base_revision=2, idempotency_key='duplicate-legacy',
        mutations=[dict(op='create', clientMutationId='copy', sourceBubbleId=source, fields=fields)],
    )
    original, copy = result['document']['bubbles']
    assert original['bubbleId'] == source
    assert copy['bubbleId'] == result['mutationResults'][0]['bubbleId']
    assert copy['payload']['translatedText'] == original['payload']['translatedText']
    assert copy['payload']['richText'] == original['payload']['richText']
    assert copy['payload']['coords'] == fields['coords']


@pytest.fixture
def layer_style_fonts(monkeypatch):
    from src.backend_v2.storage import font_files, seeding
    from src.backend_v2.storage.defaults import DEFAULT_FONT_ID

    bundle = tuple(font for font in font_files.bundled_font_files() if font.id == DEFAULT_FONT_ID)
    monkeypatch.setattr(font_files, 'bundled_font_files', lambda: bundle)
    monkeypatch.setattr(seeding, 'bundled_font_files', lambda: bundle)


def test_apply_manga_style_to_legacy_page_and_preserve_the_native_effect_stack(layer_style_fonts, content_platform, tmp_path):
    page, target, legacy = _pre_native_page(content_platform, 'vertical')
    data_root, engine, _, storage, *_ = content_platform
    app = create_api_app(ApiSettings(data_root=data_root, engine=engine,
        identity=RuntimeIdentity(epoch_id='manga-styles', epoch_token='test-token', test_mode=True)))
    prefix = f'/api/v2/pages/{page}'
    triple = '三层漫画冲击（白黑红）'
    hollow = '镂空黑边字（空心）'

    def patch(revision, key, **options):
        return client.patch(prefix + '/document', json={'baseRevision': revision, 'mutations': [], **options},
                            headers={'Idempotency-Key': key})

    def apply(revision, key, preset, ids=None):
        return patch(revision, key, layerStyle={'bubbleIds': ids or [target], 'presetName': preset})

    def text_layer():
        with ZipFile(BytesIO(client.get(prefix + '/editor-document').data)) as archive:
            document = json.loads(archive.read('manifest.json'))['document']
        identity = json.loads(dict(document['metadata']['text'])['saber.page'])['bubbles'][target]['layer']
        return next(layer for layer in document['layers'] if layer['id'] == identity)

    with closing(app.extensions['saber_v2_runtime']), app.test_client() as client:
        groups = client.get('/api/v2/editor/layer-styles').get_json()['groups']
        assert [len(group['items']) for group in groups] == [11, 9, 8]
        assert len({item['name'] for group in groups for item in group['items']}) == 28
        assert apply(2, 'missing', triple, [str(uuid.uuid4())]).status_code == 404
        assert apply(2, 'invalid', '不存在的样式').status_code == 422
        first = apply(2, 'first-style', triple)
        assert first.status_code == 200, first.get_json()
        replay = apply(2, 'first-style', triple)
        assert replay.get_json() == first.get_json()
        assert replay.headers['Idempotency-Replayed'] == 'true'
        assert apply(2, 'stale', hollow).status_code == 409
        state = first.get_json()['document']
        assert state['renderStatus'] == 'stale'
        payload = state['bubbles'][0]['payload']
        for field in ('translatedText', 'coords', 'fontSize', 'textDirection'):
            assert payload[field] == legacy[field]
        effects = text_layer()['effects']['items']
        assert [list(effect) for effect in effects] == [['ColorOverlay'], ['Stroke'], ['Stroke'], ['Stroke']]

        width = patch(3, 'adjust-stroke', mutations=[dict(op='patch', clientMutationId='adjust', bubbleId=target,
            fields={'translatedText': '改字，保留三重描边', 'strokeWidth': 4})])
        assert width.status_code == 200, width.get_json()
        effects[1]['Stroke']['size'] = 4
        assert text_layer()['effects']['items'] == effects
        assert width.get_json()['document']['bubbles'][0]['payload']['translatedText'] == '改字，保留三重描边'

        project, output = tmp_path / 'styled.pcraft', tmp_path / 'multiply.pcraft'
        project.write_bytes(client.get(prefix + '/editor-document').data)
        with engine.connect() as connection:
            fonts = NativeEditor(storage).font_files(connection)
        NativeEditor.invoke(dict(pageId=page, project=str(project), fonts=fonts, output=str(output),
            commands=[dict(id='layer.layerStyle.blendingOptions', params={'layer': text_layer()['id'], 'blend': 'multiply'})]))
        fine = client.put(prefix + '/editor-document', content_type='multipart/form-data',
            data={'baseRevision': '4', 'file': (BytesIO(output.read_bytes()), 'page.pcraft')},
            headers={'Idempotency-Key': 'fine-blend'})
        assert fine.status_code == 200, fine.get_json()
        assert apply(5, 'hollow', hollow).status_code == 200
        layer = text_layer()
        assert layer['blend'] == 'Multiply'
        assert layer['fill_opacity'] == 0
        assert client.get(prefix + '/export.psd').data[:4] == b'8BPS'
        assert apply(6, 'clear-effects', None).status_code == 200
        layer = text_layer()
        assert layer['blend'] == 'Multiply'
        assert layer['fill_opacity'] == 1
        assert layer['effects']['items'] == []


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_pre_native_sidebar_fit_uses_the_same_prepared_typography_as_ordinary_fit(content_platform, direction):
    page, bubble, payload = _pre_native_page(content_platform, direction)
    _, engine, repository, storage, *_ = content_platform
    payload.update(translatedText='甲\n乙\n丙',
                   coords=[10, 10, 190, 90] if direction == 'horizontal' else [10, 10, 90, 190])
    with engine.begin() as connection:
        connection.execute(update(bubbles).where(bubbles.c.id == bubble).values(payload_json=json.dumps(payload)))
    with engine.connect() as connection:
        expected = NativeEditor(storage).fit_text(connection, page, [bubble])[0]['fontSize']
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=2, mutations=[],
        idempotency_key='sidebar-fit', page_style_defaults_patch={'autoFontSize': True}, propagate_style_fields=['fontSize'])
    value = saved['document']['bubbles'][0]['payload']
    assert value['fontSize'] == expected
    assert value['translatedText'] == payload['translatedText']
    assert value['coords'] == payload['coords']
    with engine.connect() as connection:
        reopened = NativeEditor(storage).prepare(connection, page, render=True, text_only=True)
    assert reopened.bubbles[0]['payload']['richText'] == value['richText']


def test_automatic_style_reapplication_keeps_detected_scale_and_translated_word_flow(content_platform):
    page, bubble, payload = _pre_native_page(content_platform, 'vertical')
    _, engine, repository, *_ = content_platform
    payload.update(originalText='继续', translatedText='Go on', coords=[10, 10, 190, 190],
                   autoTextDirection='vertical', textlines=[{
                       'polygon': [[80, 20], [94, 20], [94, 158], [80, 158]], 'direction': 'v', 'confidence': 0.95,
                   }])
    with engine.begin() as connection:
        connection.execute(update(bubbles).where(bubbles.c.id == bubble).values(payload_json=json.dumps(payload)))
    saved, _ = repository.mutate_page_document(
        page_id=page, base_revision=2, mutations=[], idempotency_key='auto-style',
        page_style_defaults_patch={'autoFontSize': True, 'layoutDirection': 'auto'},
        propagate_style_fields=['fontSize', 'layoutDirection'])
    value = saved['document']['bubbles'][0]['payload']
    assert value['textDirection'] == 'horizontal' and value['autoTextDirection'] == 'vertical'
    assert value['fontSize'] == 22
    assert value['coords'] == payload['coords']


@pytest.mark.parametrize('direction,spacing', [('horizontal', 1.125), ('vertical', 1.075)])
def test_pre_native_spacing_is_imported_once_without_rewriting_text_or_published_assets(content_platform, direction, spacing):
    page, bubble, payload = _pre_native_page(content_platform, direction)
    _, engine, repository, storage, *_ = content_platform
    editor = NativeEditor(storage)
    with engine.connect() as connection:
        before = connection.execute(select(page_assets).where(page_assets.c.page_id == page)).all()
        result = editor.prepare(connection, page, render=True, text_only=True)
        assert connection.execute(select(page_assets).where(page_assets.c.page_id == page)).all() == before
    projected = result.bubbles[0]['payload']
    assert projected['translatedText'] == payload['translatedText']
    assert projected['coords'] == payload['coords']
    assert projected['lineSpacing'] == spacing
    assert all(run['style']['leading_pt'] is None for run in projected['richText']['runs'])
    assert all(abs(p['style']['auto_leading'] - spacing) < 1e-6 for p in projected['richText']['paragraphs'])
    assert repository.get_page_document(page)['bubbles'][0]['payload'] == payload
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=2, mutations=[],
        editor_document=result.document, idempotency_key='import-pre-native')
    assert saved['document']['bubbles'][0]['payload']['lineSpacing'] == spacing
    with engine.connect() as connection:
        reopened = editor.prepare(connection, page, render=True, text_only=True)
    # Render-only preparation does not load business metadata; the saved document remains
    # authoritative for OCR/auto-direction, while all native typography must agree.
    assert {k: reopened.bubbles[0]['payload'][k] for k in NATIVE_BUBBLE_FIELDS} == {
        k: projected[k] for k in NATIVE_BUBBLE_FIELDS}
    assert repository.get_page_document(page) == saved['document']
    assert reopened.text == result.text
    assert reopened.translated == result.translated
    # An explicit scalar edit switches to the requested relative value, without another conversion.
    changed, _ = repository.mutate_page_document(page_id=page, base_revision=saved['document']['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='spacing', bubbleId=bubble, fields={'lineSpacing': 1.4})],
        idempotency_key='explicit-spacing')
    assert changed['document']['bubbles'][0]['payload']['lineSpacing'] == 1.4


@pytest.mark.parametrize('direction,spacing', [('horizontal', 1.125), ('vertical', 1.075)])
@pytest.mark.parametrize('rich_edit', [False, True])
def test_first_pre_native_size_edit_preserves_the_imported_spacing(content_platform, direction, spacing, rich_edit):
    page, bubble, payload = _pre_native_page(content_platform, direction)
    _, engine, repository, storage, *_ = content_platform
    if rich_edit:
        with engine.connect() as connection:
            rich = NativeEditor(storage).prepare(connection, page).bubbles[0]['payload']['richText']
        # The ordinary editor started from the still-unconverted database projection.
        for paragraph in rich['paragraphs']:
            paragraph['style']['auto_leading'] = payload['lineSpacing']
        for run in rich['runs']:
            run['style']['size_pt'] = 48
            run['style']['color'] = {'mode': 'Rgb', 'c': [1, 0, 0, 0], 'alpha': 1}
        fields = {'richText': rich}
    else:
        fields = {'fontSize': 48}
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=2,
        mutations=[dict(op='patch', clientMutationId='size', bubbleId=bubble, fields=fields)],
        idempotency_key='first-edit')
    value = saved['document']['bubbles'][0]['payload']
    assert value['fontSize'] == 48
    assert value['lineSpacing'] == spacing
    assert value['translatedText'] == payload['translatedText']
    assert value['coords'] == payload['coords']
    if rich_edit:
        assert value['textColor'] == '#ff0000'


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_ordinary_character_metrics_share_native_style_and_reopen(content_platform, tmp_path, direction):
    from copy import deepcopy

    page, document, _, fonts = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    bubble_id = document['bubbles'][0]['bubbleId']
    with engine.connect() as connection:
        before = NativeEditor(storage).prepare(connection, page, render=True, text_only=True)
    rich = deepcopy(document['bubbles'][0]['payload']['richText'])
    for run in rich['runs']:
        run['style'].update(tracking=150, horizontal_scale=0.65, vertical_scale=1.2, emphasis=True)
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='metrics', bubbleId=bubble_id,
            fields=dict(richText=rich, textDirection=direction))], idempotency_key='ordinary-metrics')
    with engine.connect() as connection:
        ordinary = NativeEditor(storage).prepare(connection, page, render=True, text_only=True)
    assert ordinary.clean == before.clean
    assert ordinary.user_mask == before.user_mask
    assert ordinary.text != before.text
    assert saved['document']['bubbles'][0]['payload']['coords'] == document['bubbles'][0]['payload']['coords']
    # Fine editing and the translation sidebar must retain the ordinary controls'
    # character data, even when they change another aspect of the same text.
    ordinary.document = _project_asset(content_platform, page)[1]
    fine = _native_edit(content_platform, page, ordinary, fonts, tmp_path,
        dict(range=[1, 3], color='#ff0000', tracking=250))
    sidebar, _ = repository.mutate_page_document(page_id=page, base_revision=fine['documentRevision'],
        mutations=[], page_style_defaults_patch={'autoFontSize': False, 'fontSize': 36}, propagate_style_fields=['fontSize'],
        idempotency_key='sidebar-metrics')
    reopened = repository.get_page_document(page)
    assert reopened == sidebar['document']
    payload = reopened['bubbles'][0]['payload']
    assert [run['style']['tracking'] for run in payload['richText']['runs']] == [150, 250, 150]
    for run in payload['richText']['runs']:
        assert run['style']['horizontal_scale'] == pytest.approx(0.65)
        assert run['style']['vertical_scale'] == pytest.approx(1.2)
        assert run['style']['emphasis'] is True
        assert run['style']['size_pt'] == 36
    with engine.connect() as connection:
        result = NativeEditor(storage).prepare(connection, page, render=True, text_only=True)
    assert result.bubbles[0]['payload']['richText'] == payload['richText']
    assert result.clean == ordinary.clean
    assert result.user_mask == ordinary.user_mask


@pytest.mark.parametrize('direction', ['horizontal', 'vertical'])
def test_redetection_reopens_mixed_typesetting_without_changing_render(tmp_path, direction):
    from src.backend_v2.translation.pipeline import _preserve_detected_text

    font = Path(__file__).resolve().parents[2] / 'src/backend_v2/resources/fonts/msyh.ttc'
    fonts = [dict(id='font', path=str(font))]
    source, initial, styled, refreshed = [tmp_path / name for name in ('source.png', 'initial.pcraft', 'styled.pcraft', 'refreshed.pcraft')]
    before, after = tmp_path / 'before.png', tmp_path / 'after.png'
    Image.new('RGB', (240, 320), 'white').save(source)
    detected = _bubble_fields(translatedText='汉字排版！', coords=[20, 20, 220, 300],
        fontSize=26, textDirection=direction, strokeWidth=1.5)
    created = NativeEditor.invoke(dict(pageId='detect', source=str(source), fonts=fonts, output=str(initial),
        bubbles=[dict(bubbleId='old', fontId='font', payload=detected)]))
    edited = NativeEditor.invoke(dict(pageId='detect', project=str(initial), fonts=fonts, output=str(styled), text=str(before),
        commands=[dict(id='type.setStyle', params=dict(layer=created['bubbles'][0]['layer'],
            range=[0, 2], size=48, color='#d03040', fauxBold=True, tracking=150, horizontalScale=85))]))
    previous = edited['bubbles'][0]['payload']
    default_detection = _bubble_fields(coords=detected['coords'], textDirection=direction)
    payload, = _preserve_detected_text([default_detection], (previous,))
    result = NativeEditor.invoke(dict(pageId='detect', project=str(styled), fonts=fonts, output=str(refreshed), text=str(after),
        bubbles=[dict(bubbleId='new', fontId='font', payload=payload)]))
    assert result['bubbles'][0]['payload']['richText'] == previous['richText']
    with Image.open(before) as x, Image.open(after) as y:
        assert x.tobytes() == y.tobytes()
    reopened = NativeEditor.invoke(dict(pageId='detect', project=str(refreshed), fonts=fonts))
    assert reopened['bubbles'] == result['bubbles']


def _manifest(payload):
    with ZipFile(BytesIO(payload)) as archive:
        return json.loads(archive.read('manifest.json'))


@pytest.mark.parametrize('point', [False, True])
def test_ordinary_duplicate_reuses_native_text_shape_transform_and_effects(content_platform, tmp_path, point):
    from copy import deepcopy
    from src.backend_v2.content.repository import ContentNotFound

    page, document, initial, fonts = _text_page(content_platform)
    source, edited = tmp_path / 'source.pcraft', tmp_path / 'edited.pcraft'
    source.write_bytes(initial.document)
    NativeEditor.invoke(dict(pageId=page, project=str(source), fonts=fonts, output=str(edited), commands=[
        dict(id='type.edit', params=dict(layer=initial.bubbles[0]['layer'],
            **({'point': [20, 80]} if point else {'box': [10, 10, 180, 180]}),
            transform=[1.1, 0.1, 0.2, 0.9, 15, 25])),
        dict(id='type.setStyle', params=dict(layer=initial.bubbles[0]['layer'], tracking=150, horizontalScale=70, verticalScale=125)),
    ]))
    repository = content_platform[2]
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[], editor_document=edited.read_bytes(), idempotency_key='fine-source')
    original = saved['document']['bubbles'][0]
    fields = deepcopy(original['payload'])
    fields.pop('autoTextDirection')
    fields['fontId'] = original['fontId']
    fields['coords'] = [value + 20 for value in fields['coords']]
    command = dict(page_id=page, base_revision=saved['document']['documentRevision'],
        mutations=[dict(op='create', clientMutationId='copy', sourceBubbleId=original['bubbleId'], fields=fields)],
        idempotency_key='copy-native')
    copied, replayed = repository.mutate_page_document(**command)
    assert not replayed
    again, replayed = repository.mutate_page_document(**command)
    assert replayed and again == copied
    copy_id = copied['mutationResults'][0]['bubbleId']
    values = {value['bubbleId']: value for value in copied['document']['bubbles']}
    assert values[copy_id]['payload']['richText'] == original['payload']['richText']
    assert values[original['bubbleId']]['payload'] == original['payload']
    manifest = _manifest(_project_asset(content_platform, page)[1])
    page_meta = json.loads(dict(manifest['document']['metadata']['text'])['saber.page'])
    layers = {layer['id']: layer for layer in manifest['document']['layers']}
    old = layers[page_meta['bubbles'][original['bubbleId']]['layer']]
    new = layers[page_meta['bubbles'][copy_id]['layer']]
    for key in ('shape', 'runs', 'paragraphs', 'orientation', 'warp', 'overflow_visible'):
        assert new['content'][key] == old['content'][key], key
    assert new['effects'] == old['effects']
    assert new['content']['transform']['m'][:4] == pytest.approx(old['content']['transform']['m'][:4])
    assert new['content']['transform']['m'][4:] == pytest.approx([v + 20 for v in old['content']['transform']['m'][4:]])
    assert all('sourceBubbleId' not in value for value in page_meta['bubbles'].values())
    foreign = dict(command, base_revision=copied['document']['documentRevision'], idempotency_key='foreign-copy',
        mutations=[dict(op='create', clientMutationId='foreign', sourceBubbleId=str(uuid.uuid4()), fields=fields)])
    with pytest.raises(ContentNotFound, match='not found on this page'):
        repository.mutate_page_document(**foreign)
    assert repository.get_page_document(page) == copied['document']


def test_sidebar_and_ordinary_same_value_styles_apply_to_all_characters(content_platform, tmp_path):
    page, _, initial, fonts = _text_page(content_platform)
    document = _native_edit(content_platform, page, initial, fonts, tmp_path,
        dict(range=[1, 3], size=48, color='#ff0000'))
    repository = content_platform[2]
    assert [r['style']['size_pt'] for r in document['bubbles'][0]['payload']['richText']['runs']] == [24, 48, 24]
    sized, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[], page_style_defaults_patch={'autoFontSize': False, 'fontSize': 24},
        propagate_style_fields=['fontSize'], idempotency_key='sidebar')
    payload = sized['document']['bubbles'][0]['payload']
    assert all(r['style']['size_pt'] == 24 for r in payload['richText']['runs'])
    assert len(payload['richText']['runs']) > 1, 'unrelated per-character colors survive'
    colored, _ = repository.mutate_page_document(page_id=page, base_revision=sized['document']['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='ordinary', bubbleId=document['bubbles'][0]['bubbleId'],
                        fields={'textColor': '#000000'})], idempotency_key='ordinary')
    assert all(r['style']['color']['c'][:3] == [0, 0, 0]
               for r in colored['document']['bubbles'][0]['payload']['richText']['runs'])


def test_business_edits_do_not_rewrite_native_text_or_leak_back_from_an_old_snapshot(content_platform):
    page, document, initial, _ = _text_page(content_platform)
    _, _, repository, *_ = content_platform
    before = _project_asset(content_platform, page)
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='ocr', bubbleId=document['bubbles'][0]['bubbleId'],
                        fields={'originalText': 'new OCR text', 'inpaintMethod': 'solid'})], idempotency_key='business')
    assert _project_asset(content_platform, page) == before
    metadata = json.loads(dict(_manifest(before[1])['document']['metadata']['text'])['saber.page'])
    native = next(iter(metadata['bubbles'].values()))
    assert set(native['payload']) <= {'strokeColor', 'strokeWidth'}
    restored, _ = repository.mutate_page_document(page_id=page, base_revision=saved['document']['documentRevision'],
        mutations=[], editor_document=initial.document, idempotency_key='fine')
    assert restored['document']['bubbles'][0]['payload']['originalText'] == 'new OCR text'
    assert restored['document']['bubbles'][0]['payload']['inpaintMethod'] == 'solid'


@pytest.mark.parametrize('background_locks', [None, dict(all=True, position=False, transparency=False)])
def test_render_reads_native_text_and_does_not_republish_the_document_or_projection(content_platform, background_locks):
    page, document, _, _ = _text_page(content_platform)
    _, engine, _, storage, *_ = content_platform
    if background_locks is not None:
        _, original = _project_asset(content_platform, page)
        manifest = _manifest(original)
        manifest['document']['layers'][0]['locks'].update(background_locks)
        changed = BytesIO()
        with ZipFile(BytesIO(original)) as source, ZipFile(changed, 'w') as target:
            for name in source.namelist():
                target.writestr(name, json.dumps(manifest).encode() if name == 'manifest.json' else source.read(name))
        assert not NativeEditor._legacy_document(manifest['document'])
        with engine.begin() as connection:
            asset = storage.publish_bytes(changed.getvalue(), extension='pcraft', mime_type='application/x-photocraft', connection=connection)
            connection.execute(update(page_assets).where(page_assets.c.page_id == page,
                page_assets.c.role == 'editor_document').values(asset_id=asset.id))
    before = _project_asset(content_platform, page)
    payload = dict(document['bubbles'][0]['payload'], fontSize=77)
    # A stale/corrupted cache must never become the input authority for rendering.
    with engine.begin() as conn:
        conn.execute(update(bubbles).where(bubbles.c.page_id == page).values(payload_json=json.dumps(payload)))
    with engine.connect() as conn:
        result = NativeEditor(storage).prepare(conn, page, render=True)
    assert result.document is None
    assert result.bubbles[0]['payload']['fontSize'] == 24
    with engine.begin() as conn:
        NativeEditor(storage).publish(conn, page, document['documentRevision'], result)
    assert _project_asset(content_platform, page) == before
    with engine.connect() as conn:
        assert json.loads(conn.execute(select(bubbles.c.payload_json).where(bubbles.c.page_id == page)).scalar_one()) == payload


@pytest.mark.parametrize('entry', ['ordinary', 'sidebar', 'task'])
def test_native_save_ignores_unedited_cached_styles_and_geometry(content_platform, entry):
    page, document, _, fonts = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    original = document['bubbles'][0]
    bubble_id, revision = original['bubbleId'], document['documentRevision']
    native = original['payload']
    stale = json.loads(json.dumps(native))
    stale.update(translatedText='WXYZ', fontSize=77, coords=[30, 40, 145, 166], position={'x': 9, 'y': 7},
                 strokeEnabled=not native['strokeEnabled'], originalText='保留 OCR 原文')
    stale['richText']['runs'][0]['style']['size_pt'] = 77
    stale_font = next(font['id'] for font in fonts if font['id'] != original['fontId'])
    with engine.begin() as connection:
        connection.execute(update(bubbles).where(bubbles.c.id == bubble_id)
                           .values(font_id=stale_font, payload_json=json.dumps(stale)))

    if entry == 'ordinary':
        repository.mutate_page_document(page_id=page, base_revision=revision, idempotency_key='rotate-only',
            mutations=[dict(op='patch', clientMutationId='rotate', bubbleId=bubble_id, fields={'rotationAngle': 5})])
    elif entry == 'sidebar':
        repository.mutate_page_document(page_id=page, base_revision=revision, idempotency_key='page-style',
            mutations=[], page_style_defaults_patch={'blockAlign': 'end'}, propagate_style_fields=['blockAlign'])
    else:
        editor = NativeEditor(storage)
        with engine.connect() as connection:
            documents = editor.page_bubbles(connection, page)
            documents[0]['payload']['strokeWidth'] = 6
            publish = editor.prepare_commit(connection, page, revision + 1, documents)
        with engine.begin() as connection:
            publish(connection)
            connection.execute(update(pages).where(pages.c.id == page).values(document_revision=revision + 1))

    bubble = repository.get_page_document(page)['bubbles'][0]
    assert bubble['fontId'] == original['fontId']
    saved = bubble['payload']
    with engine.connect() as connection:
        rendered = NativeEditor(storage).prepare(connection, page, render=True).bubbles[0]['payload']
    for key in NATIVE_BUBBLE_FIELDS:
        assert saved[key] == rendered[key], key
    for key in ('translatedText', 'fontSize', 'richText', 'coords', 'position', 'strokeEnabled'):
        assert saved[key] == native[key], key
    assert saved['originalText'] == '保留 OCR 原文'
    if entry == 'ordinary':
        assert saved['rotationAngle'] == pytest.approx(5)
    elif entry == 'sidebar':
        assert saved['blockAlign'] == 'end'
    else:
        assert saved['strokeWidth'] == 6


@pytest.mark.parametrize('export_format', ['saber', 'labelplus'])
def test_text_export_keeps_one_snapshot_during_a_concurrent_edit(content_platform, export_format):
    from src.backend_v2.runtime_profile import resolve_runtime_profile
    from src.backend_v2.translation.auxiliary import AuxiliaryTranslationCommands

    page_id, document, _, _ = _text_page(content_platform)
    _, engine, repository, _, _, _, chapter = content_platform
    exporter = AuxiliaryTranslationCommands(engine, profile=resolve_runtime_profile('local'))
    revision = document['documentRevision']
    committed = False

    def commit_before_bubble_read(_conn, _cursor, statement, _parameters, _context, _many):
        nonlocal committed
        if committed or 'FROM bubbles JOIN pages' not in statement:
            return
        committed = True
        repository.mutate_page_document(page_id=page_id, base_revision=revision, idempotency_key='during-export',
            mutations=[dict(op='patch', clientMutationId='new-text', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'translatedText': 'new text'})])

    event.listen(engine, 'before_cursor_execute', commit_before_bubble_read)
    try:
        if export_format == 'saber':
            exported = exporter.export_text(chapter['id'])['pages'][0]
            assert exported['document_revision'] == revision
            assert exported['bubbles'][0]['translated_text'] == 'ABCD'
        else:
            exported = exporter.export_labelplus(chapter['id'])
            assert 'ABCD' in exported
            assert 'new text' not in exported
    finally:
        event.remove(engine, 'before_cursor_execute', commit_before_bubble_read)

    assert committed
    current = repository.get_page_document(page_id)
    assert current['documentRevision'] == revision + 1
    assert current['bubbles'][0]['payload']['translatedText'] == 'new text'


def test_editor_document_and_psd_download_skip_the_cached_bubbles(content_platform):
    page, document, _, _ = _text_page(content_platform)
    data_root, engine, *_ = content_platform
    app = create_api_app(ApiSettings(data_root=data_root, engine=engine,
        identity=RuntimeIdentity(epoch_id='editor-download', epoch_token='test', test_mode=True)))
    statements = []

    def record(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(engine, 'before_cursor_execute', record)
    try:
        client = app.test_client()
        editor = client.get(f'/api/v2/pages/{page}/editor-document')
        psd = client.get(f'/api/v2/pages/{page}/export.psd')
        assert editor.status_code == psd.status_code == 200
        assert editor.headers['X-Document-Revision'] == str(document['documentRevision'])
        assert psd.data.startswith(b'8BPS')
        assert not any('FROM bubbles' in statement for statement in statements)
    finally:
        event.remove(engine, 'before_cursor_execute', record)
        app.extensions['saber_v2_runtime'].close()


def test_editor_read_uses_one_snapshot_for_revision_and_file(content_platform, tmp_path, monkeypatch):
    page, document, _, fonts = _text_page(content_platform)
    data_root, engine, repository, *_ = content_platform
    client = create_api_app(ApiSettings(data_root=data_root, engine=engine,
        identity=RuntimeIdentity(epoch_id='native-read', epoch_token='test', test_mode=True))).test_client()
    original = NativeEditor.read_document
    def concurrent_write(self, conn, target):
        repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
            mutations=[dict(op='patch', clientMutationId='concurrent', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'fontSize': 44})], idempotency_key='concurrent')
        return original(self, conn, target)
    monkeypatch.setattr(NativeEditor, 'read_document', concurrent_write)
    response = client.get(f'/api/v2/pages/{page}/editor-document')
    assert response.status_code == 200
    project = tmp_path / 'served.pcraft'
    project.write_bytes(response.data)
    served = NativeEditor.invoke(dict(pageId=page, project=str(project), fonts=fonts))
    assert response.headers['X-Document-Revision'] == str(document['documentRevision'])
    assert served['bubbles'][0]['payload']['fontSize'] == 24
    assert repository.get_page_document(page)['bubbles'][0]['payload']['fontSize'] == 44


def test_partial_character_font_is_protected_until_the_whole_box_changes_font(content_platform, tmp_path):
    from fontTools.ttLib import TTFont
    from src.backend_v2.storage.platform_repositories import FontRepository, RevisionConflict
    page, document, initial, fonts = _text_page(content_platform)
    font = TTFont(next(f['path'] for f in fonts if f['id'] != document['bubbles'][0]['fontId']), fontNumber=0)
    for name in font['name'].names:
        if name.nameID in {1, 4, 6, 16}:
            name.string = 'AuditSecondaryFace'.encode(name.getEncoding())
    payload = BytesIO()
    font.save(payload)
    font.close()
    _, engine, repository, storage, *_ = content_platform
    catalog = FontRepository(engine)
    uploaded, _ = catalog.upload(filename='audit.ttf', payload=payload.getvalue(), display_name='Audit', idempotency_key='font')
    with engine.connect() as conn:
        fonts = NativeEditor(storage).font_files(conn)
    document = _native_edit(content_platform, page, initial, fonts, tmp_path,
        dict(range=[1, 3], font='AuditSecondaryFace', postscriptName='AuditSecondaryFace'))
    assert document['bubbles'][0]['fontId'] != uploaded['id']
    with pytest.raises(RevisionConflict, match='字符样式'):
        catalog.delete(font_id=uploaded['id'], idempotency_key='used')
    changed, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='font', bubbleId=document['bubbles'][0]['bubbleId'],
                        fields={'fontId': document['bubbles'][0]['fontId']})], idempotency_key='same-font')
    assert all(r['style']['font_family'] != 'AuditSecondaryFace'
               for r in changed['document']['bubbles'][0]['payload']['richText']['runs'])
    original_bubble = document['bubbles'][0]
    original_rich = original_bubble['payload']['richText']
    restored, _ = repository.mutate_page_document(page_id=page, base_revision=changed['document']['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='undo-font', bubbleId=original_bubble['bubbleId'],
                        fields={'fontId': original_bubble['fontId'], 'richText': original_rich})],
        idempotency_key='restore-mixed-font')
    assert repository.get_page_document(page)['bubbles'][0]['payload']['richText'] == original_rich
    repository.mutate_page_document(page_id=page, base_revision=restored['document']['documentRevision'],
        mutations=[dict(op='patch', clientMutationId='clear-font', bubbleId=original_bubble['bubbleId'],
                        fields={'fontId': original_bubble['fontId']})], idempotency_key='clear-mixed-font')
    assert catalog.delete(font_id=uploaded['id'], idempotency_key='unused')[0]['deleted']


def test_legacy_native_metadata_is_read_compatibly_and_converted_only_on_save(content_platform):
    page, document, _, _ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    _, payload = _project_asset(content_platform, page)
    manifest = _manifest(payload)
    texts = manifest['document']['metadata']['text']
    metadata = json.loads(dict(texts)['saber.page'])
    for entry in metadata['bubbles'].values():
        entry['payload'] = document['bubbles'][0]['payload']
    manifest['document']['metadata']['text'] = [[key, json.dumps(metadata) if key == 'saber.page' else value] for key, value in texts]
    rewritten = BytesIO()
    with ZipFile(BytesIO(payload)) as source, ZipFile(rewritten, 'w') as dest:
        for name in source.namelist():
            dest.writestr(name, json.dumps(manifest).encode() if name == 'manifest.json' else source.read(name))
    with engine.begin() as conn:
        asset = storage.publish_bytes(rewritten.getvalue(), extension='pcraft', mime_type='application/x-photocraft', connection=conn)
        conn.execute(update(page_assets).where(page_assets.c.page_id == page, page_assets.c.role == 'editor_document').values(asset_id=asset.id))
    before = _project_asset(content_platform, page)
    with engine.connect() as conn:
        converted = NativeEditor(storage).read_document(conn, page)
        editor = NativeEditor(storage)
        layers = editor.prepare(conn, page, inspect_layers=True).layers
        assert layers[0]['bubbleId'] == document['bubbles'][0]['bubbleId']
        preview = editor.prepare(conn, page, render=True, layer_edits=[
            {'op': 'replace', 'layerId': layers[0]['id'], 'range': [0, 2], 'text': '修改'},
        ])
        assert preview.bubbles[0]['payload']['translatedText'] == '修改CD'
    assert _project_asset(content_platform, page) == before
    assert not NativeEditor._legacy_document(_manifest(converted)['document'])
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[], editor_document=converted, idempotency_key='convert')
    assert saved['document']['bubbles'][0]['payload']['richText'] == document['bubbles'][0]['payload']['richText']
    assert not NativeEditor._legacy_document(_manifest(_project_asset(content_platform, page)[1])['document'])


@pytest.mark.parametrize('stale_cache', [False, True])
def test_legacy_repair_layers_are_compacted_on_read_and_persisted_only_on_save(content_platform, stale_cache):
    page, document, _, _ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    _, payload = _project_asset(content_platform, page)
    manifest = _manifest(payload)
    background = manifest['document']['layers'][0]
    children = []
    for index in range(4):
        child = json.loads(json.dumps(background))
        child.update(id=10000 + index, name='原图' if index == 0 else '背景修复')
        child['locks']['all'] = index == 0
        children.append(child)
    background['content'] = dict(kind='group', children=children, expanded=True, artboard=None)
    background['name'] = '背景'
    background['locks']['all'] = False
    old = BytesIO()
    with ZipFile(BytesIO(payload)) as source, ZipFile(old, 'w') as target:
        for name in source.namelist():
            target.writestr(name, json.dumps(manifest).encode() if name == 'manifest.json' else source.read(name))
    with engine.begin() as connection:
        asset = storage.publish_bytes(old.getvalue(), extension='pcraft', mime_type='application/x-photocraft', connection=connection)
        old_parent = connection.execute(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == page, page_assets.c.role == 'source')).scalar_one()
        connection.execute(update(page_assets).where(page_assets.c.page_id == page,
            page_assets.c.role == 'editor_document').values(asset_id=asset.id, parent_asset_id=old_parent))
        if stale_cache:
            cached = dict(document['bubbles'][0]['payload'], fontSize=77, translatedText='stale cache')
            connection.execute(update(bubbles).where(bubbles.c.page_id == page).values(payload_json=json.dumps(cached)))
    before = _project_asset(content_platform, page)
    with engine.connect() as connection:
        pointers = list(connection.execute(select(page_assets).where(page_assets.c.page_id == page)))
        converted = NativeEditor(storage).read_document(connection, page)
        assert list(connection.execute(select(page_assets).where(page_assets.c.page_id == page))) == pointers
    assert _project_asset(content_platform, page) == before
    assert repository.get_page_document(page)['documentRevision'] == document['documentRevision']
    layers = _manifest(converted)['document']['layers']
    assert len(layers) == len(manifest['document']['layers'])
    assert layers[0]['content']['kind'] == 'raster'
    assert layers[0]['locks']['position'] and layers[0]['locks']['transparency'] and not layers[0]['locks']['all']
    assert not NativeEditor._legacy_document(_manifest(converted)['document'])
    saved, _ = repository.mutate_page_document(page_id=page, base_revision=document['documentRevision'],
        mutations=[], editor_document=converted, idempotency_key='compact-background')
    assert saved['document']['bubbles'][0]['payload']['fontSize'] == 24
    assert saved['document']['bubbles'][0]['payload']['translatedText'] == 'ABCD'
    assert saved['document']['bubbles'][0]['payload']['richText'] == document['bubbles'][0]['payload']['richText']
    with engine.connect() as connection:
        assert NativeEditor(storage).read_document(connection, page) == _project_asset(content_platform, page)[1]
        assert connection.execute(select(page_assets.c.parent_asset_id).where(
            page_assets.c.page_id == page, page_assets.c.role == 'editor_document')).scalar_one() is None


@pytest.mark.parametrize('field,value', [('translatedText', '任务直接提交'), ('originalText', '仅更新原文')])
def test_task_commit_writes_the_projection_once_without_staging_sql(content_platform, monkeypatch, field, value):
    page, before, _, _ = _text_page(content_platform)
    _, engine, repository, storage, *_ = content_platform
    previous_asset = _project_asset(content_platform, page)
    editor = NativeEditor(storage)
    original_prepare = editor.prepare
    calls, writes = [], []
    other_page = import_page(content_platform)

    def prepare(connection, page_id, **kwargs):
        from src.backend_v2.storage.database import immediate_transaction

        with immediate_transaction(engine) as writer:
            writer.execute(update(pages).where(pages.c.id == other_page).values(detection_state='processed'))
        assert editor.page_bubbles(connection, page_id)[0]['payload'] == before['bubbles'][0]['payload']
        calls.append(page_id)
        return original_prepare(connection, page_id, **kwargs)

    def record(_conn, _cursor, statement, _params, _context, _many):
        if statement.startswith('UPDATE bubbles SET') and 'payload_json=' in statement:
            writes.append(statement)

    monkeypatch.setattr(editor, 'prepare', prepare)
    event.listen(engine, 'before_cursor_execute', record)
    try:
        with engine.connect() as connection:
            documents = editor.page_bubbles(connection, page)
            documents[0]['payload'][field] = value
            publish = editor.prepare_commit(connection, page, before['documentRevision'] + 1, documents)
        with engine.begin() as connection:
            publish(connection)
            connection.execute(update(pages).where(pages.c.id == page).values(document_revision=before['documentRevision'] + 1))
    finally:
        event.remove(engine, 'before_cursor_execute', record)
    assert len(writes) == 1
    assert bool(calls) == (field == 'translatedText')
    assert repository.get_page_document(page)['bubbles'][0]['payload'][field] == value
    if field == 'originalText':
        assert _project_asset(content_platform, page) == previous_asset


@pytest.mark.parametrize('superseded', [False, True])
def test_interactive_preparation_allows_writers_and_rejects_a_stale_result(content_platform, monkeypatch, superseded):
    from src.backend_v2.operations.repository import OperationRepository
    from src.backend_v2.storage.database import immediate_transaction
    from src.backend_v2.translation.interactive_operations import InteractivePageOperationService

    page, document, _, _ = _text_page(content_platform)
    root, engine, repository, *_ = content_platform
    service = InteractivePageOperationService(data_root=root, engine=engine, repository=OperationRepository(engine))
    before = _project_asset(content_platform, page)
    other_page = import_page(content_platform)
    prepare = NativeEditor.prepare

    def unlocked(editor, connection, page_id, **kwargs):
        with immediate_transaction(engine) as writer:
            writer.execute(update(pages).where(pages.c.id == other_page).values(detection_state='processed'))
        return prepare(editor, connection, page_id, **kwargs)

    monkeypatch.setattr(NativeEditor, 'prepare', unlocked)
    payload = dict(document['bubbles'][0]['payload'], translatedText='交互任务')
    publish = service._prepare_one_bubble(page_id=page, bubble_id=document['bubbles'][0]['bubbleId'],
        base_revision=document['documentRevision'], new_revision=document['documentRevision'] + 1,
        payload=payload, expected_bubble_count=1)
    if superseded:
        with engine.begin() as connection:
            connection.execute(update(pages).where(pages.c.id == page).values(document_revision=document['documentRevision'] + 1))
        with pytest.raises(RuntimeError, match='page revision changed'):
            with immediate_transaction(engine) as connection:
                publish(connection, render_changed=True)
        assert _project_asset(content_platform, page) == before
        assert repository.get_page_document(page)['bubbles'] == document['bubbles']
    else:
        with immediate_transaction(engine) as connection:
            publish(connection, render_changed=True)
        assert repository.get_page_document(page)['bubbles'][0]['payload']['translatedText'] == '交互任务'


def test_task_commit_same_value_style_changes_every_character(content_platform, tmp_path):
    page, _, initial, fonts = _text_page(content_platform)
    document = _native_edit(content_platform, page, initial, fonts, tmp_path, dict(range=[1, 3], size=48, color='#ff0000'))
    _, engine, repository, storage, *_ = content_platform
    editor = NativeEditor(storage)
    with engine.connect() as connection:
        documents = editor.page_bubbles(connection, page)
        publish = editor.prepare_commit(connection, page, document['documentRevision'] + 1, documents,
                      fields={documents[0]['bubbleId']: {'fontSize'}})
    with engine.begin() as connection:
        publish(connection)
        connection.execute(update(pages).where(pages.c.id == page).values(document_revision=document['documentRevision'] + 1))
    runs = repository.get_page_document(page)['bubbles'][0]['payload']['richText']['runs']
    assert all(run['style']['size_pt'] == 24 for run in runs)
    assert len(runs) > 1, 'unrelated per-character colors survive'


@pytest.mark.parametrize('entry', ['ordinary', 'task'])
@pytest.mark.parametrize('text,lengths,style_indices', [
    ('ABCD-追加😀', [1, 2, len('D-追加😀'.encode())], [0, 1, 2]),
    ('AB中😀CD', [1, 9, 1], [0, 1, 2]),
    ('ACD', [1, 1, 1], [0, 1, 2]),
    ('', [0], [0]),
])
def test_text_changes_keep_unmodified_character_styles(content_platform, tmp_path, entry, text, lengths, style_indices):
    page, _, initial, fonts = _text_page(content_platform)
    document = _native_edit(content_platform, page, initial, fonts, tmp_path, dict(range=[1, 3], size=48, color='#ff0000'))
    _, engine, repository, storage, *_ = content_platform
    revision = document['documentRevision']
    if entry == 'ordinary':
        repository.mutate_page_document(page_id=page, base_revision=revision,
            mutations=[dict(op='patch', clientMutationId='append', bubbleId=document['bubbles'][0]['bubbleId'],
                            fields={'translatedText': text})], idempotency_key='append')
    else:
        with engine.connect() as connection:
            editor = NativeEditor(storage)
            documents = editor.page_bubbles(connection, page)
            documents[0]['payload']['translatedText'] = text
            publish = editor.prepare_commit(connection, page, revision + 1, documents)
        with engine.begin() as connection:
            publish(connection)
            connection.execute(update(pages).where(pages.c.id == page).values(document_revision=revision + 1))
    runs = repository.get_page_document(page)['bubbles'][0]['payload']['richText']['runs']
    previous = document['bubbles'][0]['payload']['richText']['runs']
    assert [run['style'] for run in runs] == [previous[i]['style'] for i in style_indices]
    assert [run['len'] for run in runs] == lengths
