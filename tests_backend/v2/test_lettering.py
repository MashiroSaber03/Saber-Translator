"""Agent lettering goes through the same page service and real native editor as the UI."""

from io import BytesIO
import json
import uuid

from PIL import Image
import pytest

from tests_backend.v2.test_native_editor import layer_page
from tests_backend.v2.test_stage2_content import content_platform


def command(command_id, target=None, **params):
    return dict(op='command', command=command_id, params=params, **({} if target is None else {'layerId': target}))


class Page:
    def __init__(self, client, page_id, doc):
        self.client = client
        self.path = f'/api/v2/pages/{page_id}'
        self.url = self.path + '/layers'
        self.doc = doc
        self.text, self.background = self.layers()

    @property
    def revision(self):
        return self.doc['documentRevision']

    def layers(self, target=None):
        result = self.client.get(self.url, query_string={} if target is None else {'layerId': target})
        assert result.status_code == 200, result.get_json()
        assert result.get_json()['documentRevision'] == self.revision
        return result.get_json()['layers']

    def apply(self, edits, *, preview=False, params=None, image=None, key=None, status=200):
        body = dict(baseRevision=self.revision, edits=edits)
        args = {'json': body} if image is None else {'data': {
            'baseRevision': str(self.revision), 'edits': json.dumps(edits), 'image': (BytesIO(image), 'logo.png')}}
        if preview:
            response = self.client.post(self.url + '/preview', query_string=params, **args)
        else:
            response = self.client.patch(self.url, headers={'Idempotency-Key': key or str(uuid.uuid4())}, **args)
        assert response.status_code == status, response.get_json()
        if status != 200:
            return response.get_json()['error']
        if preview:
            assert self.client.get(self.path + '/document').get_json() == self.doc
            return Image.open(BytesIO(response.data))
        self.doc = response.get_json()['document']
        assert self.doc == self.client.get(self.path + '/document').get_json()
        return self.doc


@pytest.fixture
def page(layer_page):
    return Page(*layer_page)


def test_command_catalog_and_rejected_commands(page):
    layer_id = page.text['id']
    result = page.client.get(page.path + '/layer-commands', query_string={'layerId': layer_id}).get_json()
    rows = {item['command']: item for item in result['commands']}
    assert result['documentRevision'] == page.revision
    assert rows['type.warpText']['enabled'] and 'bend' in rows['type.warpText']['params']
    assert not rows['shape.edit']['enabled'] and rows['shape.edit']['scope'] == 'shape'
    assert not rows['paint.cloneStamp']['enabled'] and rows['paint.cloneStamp']['disabledReason']
    assert not any(key.startswith(('file.', 'document.')) for key in rows)
    for invalid in (
        command('file.open'), command('file.placeEmbedded'), command('layer.delete', layer_id),
        command('path.set', path='source.png'), command('shape.create', addTo=layer_id),
        command('shape.edit', layer_id, fill='#112233'),
        command('type.warpText', layer_id, layers=[page.background['id']]),
        command('type.setStyle', layer_id, range=[0, 12], size=20),
        command('type.setStyle', layer_id, rang=[0, 1], size=36),
        command('layer.layerMask.hideAll', page.background['id']),
        command('type.setStyle', 'last', size=20),
        command('type.setStyle', layer_id, fontId=str(uuid.uuid4())),
        dict(op='transform', layerId=layer_id, matrix=[1, 2]),
        dict(op='effect', layerId=layer_id, index=0, kind='innerGlow', params={'size': 10}),
    ):
        page.apply([dict(op='set', layerId=layer_id, visible=False), invalid], status=422)
    assert page.layers()[0] == page.text
    page.apply([], status=422)
    page.apply([], preview=True, params={'region': '150,0,100,20'}, status=422)


def test_registered_type_style_applies_paragraph_alignment_and_relative_leading(page):
    before = page.doc['bubbles'][0]['payload']
    page.apply([command('type.setStyle', page.text['id'], align='right', blockAlign='bottom-left', leadingBy=4)])
    after = page.doc['bubbles'][0]['payload']
    assert after['inlineAlign'] == 'end'
    assert after['blockAlign'] == 'bottom-left'
    assert after['lineSpacing'] > before['lineSpacing']
    assert after['translatedText'] == before['translatedText']


def test_title_warp_effect_patch_copy_and_ordinary_edit(page):
    font = page.client.get('/api/v2/editor/fonts').get_json()['items'][0]
    effects = [
        dict(kind='stroke', params=dict(size=2, color='#AA2233', position='outside')),
        dict(kind='stroke', params=dict(size=6, color='#FFFFFF', position='outside')),
        dict(kind='dropShadow', params=dict(distance=8, size=2, opacity=80)),
    ]
    edits = [
        command('type.create', name='扉页', text='初见', fontId=font['id'], box=[30, 70, 140, 90], size=42, align='center'),
        command('type.warpText', 'last', style='arc', bend=24),
        command('type.setStyle', 'last', range=[1, 2], horizontalScale=90, baselineShift=3),
        command('layer.layerStyle.replace', 'last', effects=effects),
    ]
    preview = page.apply(edits, preview=True)
    page.apply(edits)
    first = next(b for b in page.doc['bubbles'] if b['payload']['translatedText'] == '初见')
    assert first['fontId'] == font['id']
    assert page.apply([], preview=True).tobytes() == preview.tobytes()
    layer = next(l for l in page.layers() if l['bubbleId'] == first['bubbleId'])
    target = layer['id']
    assert layer['warp'] and len(layer['effects']) == 3
    assert 'settings' not in layer['effects'][0]
    before, = page.layers(target)
    x, y, w, h = before['visualBounds']
    assert w > before['bounds'][2] and h > before['bounds'][3]
    isolated = page.apply([], preview=True, params={'layerId': target})
    assert isolated.getchannel('A').getbbox() == (x, y, x + w, y + h)
    mask = page.apply([command('type.createSelection', target)], preview=True, params={'selection': 1})
    left, top, right, bottom = mask.getbbox()
    assert x <= left < right <= x + w and y <= top < bottom <= y + h
    page.apply([dict(op='effect', layerId=target, index=1, kind='stroke', params={'size': 4}),
                command('layer.layerStyle.copyLayerStyle', target),
                command('layer.layerStyle.pasteLayerStyle', page.text['id'])])
    after, = page.layers(target)
    for index in (0, 2):
        assert after['effects'][index] == before['effects'][index]
    assert after['effects'][1]['settings']['Stroke']['size'] == 4
    assert page.layers(page.text['id'])[0]['effects'] == after['effects']
    response = page.client.patch(page.path + '/document', headers={'Idempotency-Key': 'ordinary'},
        json={'baseRevision': page.revision, 'mutations': [
            dict(op='patch', clientMutationId='word', bubbleId=first['bubbleId'], fields={'translatedText': '初遇'})]})
    assert response.status_code == 200
    page.doc = response.get_json()['document']
    edited, = page.layers(target)
    assert edited['warp'] == after['warp'] and edited['effects'] == after['effects']
    psd = page.client.get(page.path + '/export.psd').data
    assert psd.count(b'8BIMTySh') == 2 and b'warpArc' in psd and '初遇'.encode('utf-16-be') in psd


def test_selection_mask_and_exact_region(page):
    edits = [dict(op='paint', newLayer='线条', color='#D01E24', size=10, points=[[10, 130], [170, 130]])]
    page.apply(edits)
    mark = next(l['id'] for l in page.layers() if l['name'] == '线条')
    selection = [command('select.lasso', points=[[2, 110], [80, 110], [80, 150], [2, 150]]),
                 command('select.modify.feather', radius=2)]
    mask = page.apply(selection, preview=True, params={'selection': 1})
    assert mask.mode == 'L' and mask.size == (200, 200)
    assert mask.getpixel((20, 130)) == 255 and mask.getpixel((120, 130)) == 0
    changes = [*selection, command('layer.layerMask.hideSelection', mark)]
    local = page.apply(changes, preview=True, params={'region': '12,120,150,30'})
    assert local.size == (150, 30)
    page.apply(changes)
    layer, = page.layers(mark)
    assert layer['hasMask'] and layer['maskEnabled'] and layer['visualBounds'][0] > layer['bounds'][0]
    full = page.apply([], preview=True)
    assert local.convert('RGB').tobytes() == full.crop((12, 120, 162, 150)).convert('RGB').tobytes()
    page.apply([command('layer.layerMask.enabled', mark, enabled=False)])
    assert not page.layers(mark)[0]['maskEnabled']


def test_flip_targets_the_requested_layer_without_an_explicit_engine_parameter(page):
    page.apply([
        dict(op='paint', newLayer='双色', size=16, hardness=1, color='#FF0000', points=[[30, 110]]),
        dict(op='paint', layerId='last', size=16, hardness=1, color='#0000FF', points=[[110, 150]]),
        dict(op='paint', newLayer='另一层', size=12, color='#FFEE00', points=[[50, 120], [65, 124]]),
    ])
    other, target, *_ = page.layers()
    flip = [command('edit.transform.flipHorizontal', target['id']), command('edit.transform.flipVertical', target['id'])]
    before = page.apply([], preview=True, params={'layerId': other['id']})
    draft = page.apply(flip[:1], preview=True, params={'layerId': target['id']})
    assert draft.getpixel((110, 110)) == (255, 0, 0, 255)
    page.apply(flip)
    result = page.apply([], preview=True, params={'layerId': target['id']})
    assert result.getpixel((110, 150)) == (255, 0, 0, 255)
    assert result.getpixel((30, 110)) == (0, 0, 255, 255)
    assert page.apply([], preview=True, params={'layerId': other['id']}).tobytes() == before.tobytes()


def test_shape_details_support_further_edits_without_the_original_script(page):
    path = dict(subpaths=[dict(closed=True, knots=[[12, 91], [40, 119], [52, 97]])])
    page.apply([command('shape.create', kind='path', path=path, name='标志', fill='#EBBA46')])
    shape = next(item for item in page.layers() if item['name'] == '标志')
    assert 'shape' not in shape
    layer = shape['id']
    response = page.client.get(page.path + '/layer-commands', query_string={'layerId': layer})
    assert next(c for c in response.get_json()['commands'] if c['command'] == 'shape.edit')['enabled']
    before = page.layers(layer)[0]['shape']
    assert before['path']['subpaths'][0]['knots'][0]['anchor'] == [12, 91]
    page.apply([command('shape.edit', layer, fill='#7139DA')])
    after = page.layers(layer)[0]['shape']
    assert after['fill'] != before['fill']
    assert after['path'] == before['path']


def test_path_text_and_manga_style(page):
    groups = page.client.get('/api/v2/editor/layer-styles').get_json()['groups']
    preset = groups[0]['items'][0]['name']
    layer = page.text['id']
    path = dict(subpaths=[dict(closed=False, knots=[[20, 100], [95, 70], [180, 100]])])
    page.apply([command('path.set', path=path),
                command('type.attachToPath', layer, start=10),
                command('style.presets.apply', layer, preset=preset)])
    attached, = page.layers(layer)
    assert attached['effects'] and attached['visualBounds'] != page.text['bounds']
    before = page.apply([], preview=True)
    page.apply([command('type.detachFromPath', layer)])
    assert before.tobytes() != page.apply([], preview=True).tobytes()
    assert page.layers(layer)[0]['effects'] == attached['effects']
    assert page.doc['bubbles'][0]['payload']['translatedText'] == 'ABCD'


@pytest.mark.parametrize('pick', [
    command('select.magicWand', x=35, y=137, sampleAllLayers=True, contiguous=False, tolerance=8, mode='intersect'),
    command('select.colorRange', points=[[35, 137]], fuzziness=20, mode='intersect'),
])
def test_sampled_selection_stays_within_the_work_area(page, pick):
    red = [dict(op='paint', newLayer='前景', size=16, hardness=1, color='#BE2634', points=[[x, 137]]) for x in (35, 91)]
    clip = command('select.rect', x=5, y=105, width=60, height=70)
    mask = page.apply([*red, clip, pick], preview=True, params={'selection': 1})
    assert [mask.getpixel((x, 137)) for x in (15, 35, 55, 91)] == [0, 255, 0, 0]


@pytest.fixture
def cli(layer_page, monkeypatch):
    import httpx

    from saber_cli.cli import main
    from saber_cli.client import SaberClient

    server, _, _ = layer_page
    monkeypatch.setattr('saber_cli.cli.SaberClient', lambda origin, **kwargs: SaberClient(
        origin, transport=httpx.WSGITransport(app=server.application), load_session=False))
    return main


def test_numbered_cli_edits_preserve_source_and_detect_new_versions(cli, layer_page, content_platform,
                                                                 tmp_path, capsys):
    server, page_id, document = layer_page
    book, chapter = content_platform[-2:]
    assert cli(['--json', 'chapters', 'info', book['id'], chapter['id']]) == 0
    info = json.loads(capsys.readouterr().out)['data']
    assert info['chapter']['id'] == chapter['id']
    assert {'ocrEngine', 'preciseMask'} <= info['defaults'].keys() and 'credentials' not in info
    original = document['bubbles'][0]
    assert cli(['--json', 'pages', 'get', page_id, '--brief']) == 0
    details = json.loads(capsys.readouterr().out)['data']
    assert details['bubbles'][0]['bubbleId'] == original['bubbleId']
    assert 'payload' not in details['bubbles'][0]
    (tmp_path / '0001.json').write_text(json.dumps(details), encoding='utf8')
    args = ['--json', 'chapters', 'revise', chapter['id'], '--review', str(tmp_path),
            '--input', json.dumps({'1': {'1': {'translatedText': '风\n声', 'fontSize': 20}}})]
    assert cli(args) == 0
    result = json.loads(capsys.readouterr().out)['data']['saved']
    saved = server.get(f'/api/v2/pages/{page_id}/document').get_json()
    assert result == [dict(page=1, documentRevision=saved['documentRevision'], bubbles=1)]
    assert saved['bubbles'][0]['payload']['translatedText'] == '风\n声'
    assert saved['bubbles'][0]['payload']['fontSize'] == 20
    assert saved['bubbles'][0]['payload']['originalText'] == original['payload']['originalText']
    assert cli(args) == 1
    assert json.loads(capsys.readouterr().out)['error']['code'] == 'revision_conflict'
    assert server.get(f'/api/v2/pages/{page_id}/document').get_json() == saved

    checkpoint = tmp_path / 'before.zip'
    assert cli(['--json', 'pages', 'checkpoint', page_id, '--output', str(checkpoint)]) == 0
    assert json.loads(capsys.readouterr().out)['data']['documentRevision'] == saved['documentRevision']
    assert cli(['--json', 'pages', 'get', page_id, '--brief']) == 0
    latest = json.loads(capsys.readouterr().out)['data']
    (tmp_path / '0001.json').write_text(json.dumps(latest), encoding='utf8')
    assert cli(args[:-1] + ['{"1":{"1":{"op":"delete"}}}']) == 0
    deleted = server.get(f'/api/v2/pages/{page_id}/document').get_json()
    assert not deleted['bubbles']
    assert cli(['--json', 'pages', 'restore', page_id, str(checkpoint),
                '--revision', str(deleted['documentRevision'])]) == 0
    restored = server.get(f'/api/v2/pages/{page_id}/document').get_json()
    assert restored['bubbles'][0]['bubbleId'] == original['bubbleId']
    # Recreating a deleted text layer records its original position for future OCR.
    expected = saved['bubbles'][0]['payload']
    source = content_platform[2].get_page_summary(page_id)['sourceUrl'].rsplit('/', 1)[-1]
    region = dict(assetId=source, coords=expected['coords'], rotationAngle=expected['rotationAngle'])
    assert restored['bubbles'][0]['payload'] == {**expected, 'sourceRegion': region}


def test_numbered_correction_moves_mixed_text_without_restyling(cli, page, content_platform, tmp_path):
    from saber_cli.review import page_summary

    doc = page.apply([command('type.setStyle', page.text['id'], range=[1, 3], size=32, color='#663399')])
    bubble = doc['bubbles'][0]
    rich = bubble['payload']['richText']
    assert len(rich['runs']) > 1

    def revise(review, patch):
        (tmp_path / '0001.json').write_text(json.dumps(review), encoding='utf8')
        assert cli(['--json', 'chapters', 'revise', content_platform[-1]['id'], '--review', str(tmp_path),
                    '--input', json.dumps({'1': {'1': patch}})]) == 0
        return page.client.get(page.path + '/document').get_json()

    # Echoing the displayed size and colour together with a move must not
    # apply those summary values to every character in the layer.
    details = page_summary(doc)
    assert details['bubbles'][0]['mixedStyles']
    patch = {key: details['bubbles'][0][key] for key in ('fontSize', 'textColor')}
    patch['position'] = {'x': 3, 'y': 4}
    moved = revise(details, patch)
    saved = moved['bubbles'][0]['payload']
    left, top, right, bottom = bubble['payload']['coords']
    assert saved['coords'] == [left + 3, top + 4, right + 3, bottom + 4]
    assert saved['richText'] == rich

    resized = [left + 3, top + 4, right + 8, bottom + 10]
    payload = revise(page_summary(moved), {'coords': resized})['bubbles'][0]['payload']
    assert payload['coords'] == resized
    assert payload['sourceRegion'] == saved['sourceRegion']
    assert payload['richText'] == rich


def test_cli_repairs_use_native_selection_and_review_version(cli, layer_page, monkeypatch, capsys):
    from src.backend_v2.operations.repair import PageRepairService

    server, page_id, document = layer_page
    sent = []

    def capture(service, **request):
        with Image.open(request.pop('upload')) as image:
            assert image.mode == 'L' and image.size == (200, 200)
            assert [image.getpixel((x, 15)) for x in (5, 15, 25, 35, 45)] == [0, 255, 0, 255, 0]
        sent.append(request)
        return {'operationId': 'accepted'}, False

    monkeypatch.setattr(PageRepairService, 'create_for_mask', capture)
    args = ['--json', 'pages', 'repair', page_id, '--method', 'solid', '--fill-color', '#304050',
            '--region', '10', '10', '10', '10', '--region', '30', '10', '10', '10', '--revision']
    assert cli(args + [str(document['documentRevision'])]) == 0
    assert json.loads(capsys.readouterr().out)['data']['operationId'] == 'accepted'
    assert sent[0]['page_id'] == page_id and sent[0]['base_revision'] == document['documentRevision']
    assert sent[0]['fill_color'] == '#304050' and sent[0]['method'] == 'solid' and not sent[0]['from_source']
    assert cli(args + [str(document['documentRevision'] + 1)]) == 1
    assert len(sent) == 1
    assert server.get(f'/api/v2/pages/{page_id}/document').get_json() == document


def test_clone_from_visible_surface_onto_separate_layer(page):
    page.apply([dict(op='paint', newLayer='样本', size=24, color='#DE3248', hardness=1, points=[[50, 120]])])
    old = page.apply([], preview=True)
    draft = [dict(op='create', name='纹理'),
             command('paint.cloneStamp', 'last', source=[50, 120], points=[[130, 120]], size=16,
                     hardness=100, sampleLayer='currentAndBelow')]
    local = page.apply(draft, preview=True, params={'region': '120,110,20,20'}).convert('RGB')
    assert local.getpixel((10, 10)) == old.getpixel((50, 120)) != old.getpixel((130, 120))
    page.apply(draft)
    clone = next(l['id'] for l in page.layers() if l['name'] == '纹理')
    assert page.apply([], preview=True).crop((120, 110, 140, 130)).tobytes() == local.tobytes()
    page.apply([dict(op='set', layerId=clone, visible=False)])
    assert page.apply([], preview=True).tobytes() == old.tobytes()


def test_perspective_never_replaces_the_editable_source(page):
    original = page.text
    target = original['id']
    page.apply([dict(op='transform', layerId=target, matrix=[1, 0, -0.15, 1, 9, 0])])
    sheared, = page.layers(target)
    assert sheared['transform'][2] == pytest.approx(-0.15)
    quad = dict(op='transform', layerId=target, quad=[[10, 25], [160, 20], [181, 91], [12, 69]])
    page.apply([quad], status=422)
    page.apply([{**quad, 'asSmartCopy': True}])
    assert len(page.doc['bubbles']) == 1
    assert page.doc['bubbles'][0]['bubbleId'] == original['bubbleId']
    assert page.doc['bubbles'][0]['payload']['translatedText'] == 'ABCD'
    layers = page.layers()
    smart, = [layer for layer in layers if layer['kind'] == 'Smart Object']
    assert smart['visible'] and not page.layers(target)[0]['visible']
    page.apply([dict(op='delete', layerId=smart['id']), dict(op='set', layerId=target, visible=True)])
    assert page.layers(target)[0] == sheared


def test_place_uses_uploaded_pixels_and_binds_idempotency_to_file(page):
    def png(color):
        stream = BytesIO()
        Image.new('RGBA', (20, 12), color).save(stream, 'PNG')
        return stream.getvalue()

    edits = [dict(op='place', name='标志', center=[100, 155], scale=100)]
    red = png('#FF0000')
    page.apply(edits, status=422)
    page.apply(edits, image=b'not an image', status=422)
    preview = page.apply(edits, preview=True, image=red)
    assert preview.convert('RGB').getpixel((100, 155)) == (255, 0, 0)
    old = page.revision
    page.apply(edits, image=red, key='placed')
    assert page.layers()[0]['name'] == '标志'
    assert page.apply([], preview=True).tobytes() == preview.tobytes()
    conflict = page.client.patch(page.url, headers={'Idempotency-Key': 'placed'}, data={
        'baseRevision': str(old), 'edits': json.dumps(edits), 'image': (BytesIO(png('#ffffff')), 'logo.png')})
    assert conflict.status_code == 409


def test_place_respects_image_orientation_and_editor_upload_limit(page, monkeypatch):
    stream = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (40, 12), 'red').save(stream, 'JPEG', exif=exif)
    image = stream.getvalue()
    edits = [dict(op='place', center=[100, 155], scale=100)]
    preview = page.apply(edits, preview=True, image=image).convert('RGB')
    assert preview.getpixel((100, 170))[1] < 5
    assert preview.getpixel((115, 155))[1] > 5
    monkeypatch.setattr('src.backend_v2.content.routes.EDITOR_UPLOAD_LIMIT', len(image) - 1)
    page.apply(edits, image=image, status=422)
    assert page.layers() == [page.text, page.background]
