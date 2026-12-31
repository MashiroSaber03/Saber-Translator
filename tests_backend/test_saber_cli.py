import json
from io import StringIO
from pathlib import Path
import re

import httpx
import pytest
import yaml

from saber_cli.cli import main
from saber_cli.client import CommandError, SaberClient


@pytest.fixture(scope="module")
def contract():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "openapi" / "v2.yaml").read_text("utf-8"))


def test_skill_guides_are_reachable_and_use_current_operations(contract):
    skill = Path(__file__).resolve().parents[1] / "skills" / "saber-translator"
    operations = {op["operationId"] for path in contract["paths"].values()
                  for op in path.values() if isinstance(op, dict) and "operationId" in op}
    pending = {skill / "SKILL.md"}
    visited = set()
    while pending:
        guide = pending.pop()
        visited.add(guide)
        text = guide.read_text("utf-8")
        for link in re.findall(r"\]\(([^)]+\.md)(?:#[^)]*)?\)", text):
            target = (guide.parent / link).resolve()
            assert target.is_relative_to(skill) and target.is_file(), (guide, link)
            if target not in visited:
                pending.add(target)
        for name in re.findall(r"ops (?:call|describe) (\w+)", text):
            assert name in operations, (guide, name)
    assert visited == set(skill.rglob("*.md"))


def test_discovers_existing_settings_and_editing_contracts(contract):
    def handle(request):
        assert request.url.path == "/api/v2/openapi.json"
        return httpx.Response(200, json=contract)

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.operation("createContainerImportJob").idempotent
        assert not client.operation("createBook").idempotent
        details = client.describe("updatePageDocument")
        assert details["method"] == "PATCH"
        assert details["requestBody"]["content"]["application/json"]["schema"]["required"]
        catalog = client.describe("fetchModelCatalog")
        schema = catalog["requestBody"]["content"]["application/json"]["schema"]
        assert schema["required"] == ["provider"]
        assert set(schema["properties"]) == {"provider", "domain", "baseUrl", "secret"}
        studio = client.describe("createStudioDocument")
        studio_schema = studio["requestBody"]["content"]["application/json"]["schema"]
        manual, candidate = studio_schema["anyOf"]
        assert manual["required"] == ["title"] and manual["properties"]["title"]["minLength"] == 1
        assert candidate["required"] == ["candidateId"] and candidate["properties"]["candidateId"]["format"] == "uuid"
        assert client.operation("getSettings").target({"domains": "translation"}) == (
            "/settings", {"domains": "translation"},
        )
        with pytest.raises(CommandError, match="requires the path parameter"):
            client.operation("getPageDocument").target({"page_id": ".."})


@pytest.mark.parametrize("operation", ["getSettings", "saveSettingsTransaction", "getTranslationBootstrap"])
def test_cli_only_exports_credential_metadata(contract, operation, tmp_path):
    metadata = {"provider": "example", "hasKey": True, "revision": 3, "credentialVersionId": "v3"}
    providers = [
        {"provider": name, "payload": {"modelName": "fixture-app-secret", "rpmLimit": 4}}
        for name in ("baidu_translate", "youdao_translate")
    ]
    ordinary = {"provider": "openai", "payload": {"modelName": "configured-model"}}
    expected = {"credentials": [metadata], "providerSettings": [
        *({"provider": row["provider"], "payload": {"rpmLimit": 4}} for row in providers), ordinary,
    ]}

    def result(settings):
        return {"settings": settings, "chapter": {"id": "chapter"}} if operation == "getTranslationBootstrap" else settings

    def handle(request):
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        return httpx.Response(200, json=result({"credentials": [
            {**metadata, "secret": {"api_key": "fixture-key", "headers": {"Cookie": "fixture-cookie"}}}
        ], "providerSettings": [*providers, ordinary]}))

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.call(operation) == result(expected)
        destination = tmp_path / "settings.json"
        client.call(operation, output=destination)
        assert json.loads(destination.read_text("utf-8")) == result(expected)


def test_lost_response_reuses_idempotency_key_and_request(contract):
    writes = []
    payload = {"settings": [{"domain": "workflow_preferences", "baseRevision": 1, "payload": {}}]}

    def handle(request):
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        writes.append((request.headers["idempotency-key"], json.loads(request.read())))
        if len(writes) == 1:
            raise httpx.ReadError("response lost", request=request)
        return httpx.Response(200, json={"revision": 2})

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.call("saveSettingsTransaction", body=payload) == {"revision": 2}
    assert writes[0] == writes[1]
    assert writes[1][1] == payload


def test_studio_revision_header_uses_the_operation_contract(contract):
    def handle(request):
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        assert request.headers["If-Match"] == "7"
        assert request.headers["Idempotency-Key"]
        return httpx.Response(200, json={"revision": 8})

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.call("importStudioWorldbook", arguments={"document_id": "example"},
                           headers={"If-Match": 7}, body={"entries": []}) == {"revision": 8}
        with pytest.raises(CommandError, match="does not accept the header"):
            client.call("importStudioWorldbook", arguments={"document_id": "example"},
                        headers={"Authorization": "example"})


def test_lost_mutation_without_idempotency_is_not_replayed(contract):
    writes = []

    def handle(request):
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        writes.append(request.url.path)
        raise httpx.ReadError("response lost", request=request)

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(CommandError) as error:
            client.call("createBook", body={"title": "Example"})
    assert error.value.code == "request_unknown"
    assert writes == ["/api/v2/books"]


def test_public_session_is_origin_scoped_and_csrf_is_private(monkeypatch, tmp_path):
    monkeypatch.setenv("SABER_CLI_CONFIG_DIR", str(tmp_path))
    sent = []

    def handle(request):
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"user": {"id": "test"}, "csrfToken": "test-csrf"},
                                  headers={"Set-Cookie": "saber_session=test-session; Secure; Path=/"})
        sent.append((request.headers.get("cookie"), request.headers.get("X-CSRF-Token")))
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(handle)
    with SaberClient("https://saber.example", transport=transport) as client:
        assert client.login("test", "test-password") == {"user": {"id": "test"}}
    with SaberClient("https://other.example", transport=transport) as client:
        client.request("GET", "/health")
    with SaberClient("https://saber.example", transport=transport) as client:
        client.logout()
    assert sent == [(None, None), ("saber_session=test-session", "test-csrf")]
    assert list(tmp_path.iterdir()) == []


def test_sign_in_replaces_invalid_saved_session(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SABER_CLI_CONFIG_DIR", str(tmp_path))
    server = "https://saber.example"
    with SaberClient(server) as client:
        session_file = client.session_file
    session_file.write_text("{}", encoding="utf-8")

    def handle(request):
        assert request.url.path == "/api/v2/auth/login"
        assert "Cookie" not in request.headers
        return httpx.Response(200, json={"user": {"id": "test"}, "csrfToken": "replacement"},
                              headers={"Set-Cookie": "saber_session=replacement; Secure; Path=/"})

    monkeypatch.setattr("saber_cli.cli.SaberClient", lambda origin, **kwargs: SaberClient(
        origin, transport=httpx.MockTransport(handle), **kwargs,
    ))
    monkeypatch.setattr("sys.stdin", StringIO("test-password\n"))
    assert main(["--server", server, "--json", "auth", "login", "test", "--password-stdin"]) == 0
    assert json.loads(capsys.readouterr().out)["data"] == {"user": {"id": "test"}}
    assert json.loads(session_file.read_text("utf-8"))["session"] == "replacement"


@pytest.mark.parametrize("operation, param", [
    ("askInsightQuestion", "book_id"), ("streamStudioAgent", "document_id"),
])
@pytest.mark.parametrize("terminal, code", [
    ('event: done\ndata: {}\n\n', None),
    ('event: error\ndata: {"code":"QA_FAILED",\ndata: "message":"failed"}\n\n', "QA_FAILED"),
    ('event: error\ndata: {"message":"failed"}\n\n', "stream_error"),
    ("", "stream_incomplete"),
])
def test_answer_stream_reports_its_terminal_event(contract, tmp_path, capsys, monkeypatch,
                                                  operation, param, terminal, code):
    stream = ': heartbeat\n\nevent: chunk\ndata: {"text":"one"}\n\n' + terminal

    def handle(request):
        return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream; charset=utf-8"})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "ops", "call", operation, "--params", json.dumps({param: "example"})]
    dest = tmp_path / "answer.sse"
    dest.write_bytes(b"saved")
    for options in ([], ["--output", str(dest), "--overwrite"]):
        assert main(args + options) == (1 if code else 0)
        result = json.loads(capsys.readouterr().out)
        assert result["ok"] == (code is None)
        if code:
            assert result["error"]["code"] == code
            assert dest.read_bytes() == b"saved"
        elif options:
            assert dest.read_bytes() == stream.encode()
        else:
            assert result["data"]["events"] == 2
    assert list(tmp_path.iterdir()) == [dest]


def test_event_subscription_does_not_require_an_answer_terminal():
    def handle(request):
        return httpx.Response(200, content="id: 1\nevent: updated\ndata: {}\n\n",
                              headers={"Content-Type": "text/event-stream"})

    with SaberClient("http://localhost:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.request("GET", "/jobs/events") == {"events": 1}


def test_staging_denied_or_interrupted_keeps_the_previous_output(tmp_path, monkeypatch):
    from saber_cli.client import staged_output

    output = tmp_path / "previous.png"
    output.write_bytes(b"original")
    with pytest.raises(OSError, match="interrupted"):
        with staged_output(output, overwrite=True) as part:
            part.write_bytes(b"partial")
            raise OSError("interrupted")
    assert output.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [output]

    mkdir = Path.mkdir
    attempts = []

    def deny(path, *args, **kwargs):
        if path.parent == tmp_path:
            attempts.append(path)
            raise PermissionError("read-only workspace")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny)
    with pytest.raises(PermissionError, match="read-only workspace"):
        with staged_output(tmp_path / "review"):
            pytest.fail("Should not have started writing")
    assert len(attempts) == 1


def test_binary_output_does_not_overwrite_without_request(tmp_path):
    response = b"image bytes"
    destination = tmp_path / "image.png"

    with SaberClient("http://localhost:5000", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, content=response, headers={"Content-Type": "image/png"}),
    )) as client:
        result = client.request("GET", "/assets/sample", output=destination)
        assert result["bytes"] == len(response) and destination.read_bytes() == response
        destination.write_bytes(b"local edit")
        with pytest.raises(CommandError, match="already exists"):
            client.request("GET", "/assets/sample", output=destination)
        assert destination.read_bytes() == b"local edit"
        client.request("GET", "/assets/sample", output=destination, overwrite=True)
        assert destination.read_bytes() == response
    assert list(tmp_path.iterdir()) == [destination]


def test_output_conflict_is_reported_before_mutating_the_project(contract, monkeypatch, tmp_path, capsys):
    writes = []

    def handle(request):
        writes.append(request.method)
        return httpx.Response(200, json={"revision": 2})

    _mock_cli(monkeypatch, contract, handle)
    destination = tmp_path / "saved.json"
    destination.write_text('{"revision":1}', encoding="utf-8")
    args = ["--json", "ops", "call", "updateContinuationPage", "--params", '{"page_id":"page"}',
            "--input", '{"baseRevision":1,"payload":{}}', "--output", str(destination)]
    assert main(args) != 0
    assert "already exists" in capsys.readouterr().out
    assert main([*args[:-1], str(tmp_path), "--overwrite"]) != 0
    assert "already exists" in capsys.readouterr().out
    assert not writes
    assert json.loads(destination.read_text("utf-8"))["revision"] == 1
    assert main([*args, "--overwrite"]) == 0
    assert writes == ["PATCH"]
    assert json.loads(destination.read_text("utf-8"))["revision"] == 2


def test_json_argument_errors_are_machine_readable(capsys):
    assert main(["--json", "ops", "call"]) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
    assert output["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("prefix", ["", "@"])
def test_call_accepts_utf8_parameter_files_without_shell_json_quoting(contract, monkeypatch, tmp_path, capsys, prefix):
    def handle(request):
        assert request.url.path.endswith("/chapters/c/pages") and request.url.params["all"] == "1"
        return httpx.Response(200, json={"items": []})

    _mock_cli(monkeypatch, contract, handle)
    path = tmp_path / "章节 1.json"
    path.write_text('{"chapter_id":"c","all":1}', encoding="utf-8-sig")
    args = ["--json", "ops", "call", "listChapterPages", "--params", f"{prefix}{path}"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"]["items"] == []
    path.write_text('[]', encoding="utf-8")
    assert main(args) == 2


def test_multipart_repair_without_file_and_optional_json(contract):
    from flask import Flask, request

    app = Flask(__name__)

    @app.get("/api/v2/openapi.json")
    def spec():
        return contract

    @app.post("/api/v2/pages/p/repairs")
    def repair():
        return {"type": request.mimetype, "fields": dict(request.form), "files": list(request.files)}

    @app.post("/api/v2/books")
    def create():
        return request.get_json()

    with SaberClient("http://localhost", transport=httpx.WSGITransport(app=app), load_session=False) as client:
        body = {"base_revision": 4, "target": "bubble", "bubble_id": "b"}
        assert client.call("createPageRepairOperation", arguments={"page_id": "p"}, body=body) == {
            "type": "multipart/form-data", "fields": {**body, "base_revision": "4"}, "files": [],
        }
        assert client.call("createBook", body={"title": "书"}) == {"title": "书"}


def _mock_cli(monkeypatch, contract, handle):
    def serve(request):
        if request.url.path == "/api/v2/openapi.json":
            return httpx.Response(200, json=contract)
        return handle(request)

    monkeypatch.setattr("saber_cli.cli.SaberClient", lambda origin, **kwargs: SaberClient(
        origin, transport=httpx.MockTransport(serve), load_session=False,
    ))


def test_analysis_cli_reads_only_selected_material_and_preserves_revisions(monkeypatch, contract, tmp_path, capsys):
    def handle(request):
        if request.url.path == "/api/v2/insight/books/b/analysis-draft/recover":
            assert request.method == "POST" and request.headers["Idempotency-Key"]
            assert json.loads(request.content) == {"runId": "r", "baseRevision": 2}
            return httpx.Response(200, json={"runId": "new", "revision": 1, "pendingPages": [9, 10]})
        assert request.url.path == "/api/v2/insight/books/b/analysis-draft"
        if request.method == "GET":
            assert request.url.params["pages"] == "8-9"
            return httpx.Response(200, json={
                "pageCount": 2000, "missingPages": [3, 4, 6],
                "draft": {"pendingPages": [9], "revision": 2, "runId": "r"},
                "pages": [{"pageNumber": 8, "analysis": {"page_summary": "雨停了"}}, {"pageNumber": 9}],
            })
        assert request.headers["Idempotency-Key"]
        if request.method == "POST":
            return httpx.Response(200, json={"runId": "r", "revision": 1, "pendingPages": [8, 9]})
        assert request.method == "PUT" and json.loads(request.content) == batch
        return httpx.Response(200, json={"revision": 2})

    _mock_cli(monkeypatch, contract, handle)
    batch = {"runId": "r", "baseRevision": 1, "pages": [{"page_number": 8, "page_summary": "雨停了"}]}

    def run(*args):
        assert main(["--json", "analysis", *args]) == 0
        return json.loads(capsys.readouterr().out)["data"]

    assert run("begin", "b")["pendingPages"] == "8-9"
    assert run("save", "b", "--input", json.dumps(batch))["revision"] == 2
    work = tmp_path / "resume"
    result = run("read", "b", "--pages", "8-9", "--text-only", "--output", str(work))
    assert result["missingPages"] == "3-4, 6" and result["draft"]["pendingPages"] == "9"
    assert json.loads((work / "pages.json").read_text("utf8"))[0]["analysis"]["page_summary"] == "雨停了"
    assert run("recover", "b", "--input", '{"runId":"r","baseRevision":2}')["pendingPages"] == "9-10"


def test_continuation_originals_and_reading_need_no_analysis_or_settings(monkeypatch, contract, tmp_path, capsys):
    from io import BytesIO
    from PIL import Image

    pages = [{"pageId": f"p{i}", "pageNumber": i, "assetId": f"photo{i}"} for i in (1, 2, 3)]
    notes = {"sections": [{"endPage": 2, "text": "首格和最后一格照应。"}]}

    def handle(request):
        path = request.url.path
        if path.endswith("/books/b/pages"):
            i = int(request.url.params["cursor"])
            assert i < 2
            return httpx.Response(200, json={"items": [
                {"displayPageNumber": i + 1, "pageId": f"p{i + 1}", "sourceAssetId": f"photo{i + 1}"},
            ], "nextCursor": i + 1})
        if path.endswith("/assets/photo2"):
            # Alternating black and white dots should blend on downsampling, not turn solid black.
            dots = BytesIO()
            Image.frombytes("1", (32, 32), b"\xaa" * 128).save(dots, "PNG")
            return httpx.Response(200, content=dots.getvalue(), headers={"Content-Type": "image/png"})
        if path.endswith("/projects/pr/source"):
            return httpx.Response(200, json={
                "content": "原作", "bookId": "b", "reading": notes["sections"], "pages": pages[:2],
                "projectId": "pr", "revision": 4, "tokenCount": 5,
            })
        assert request.method == "PUT" and path.endswith("/books/b/continuation/reading")
        data = json.loads(request.content)
        expected = ({"projectId": "pr", "baseRevision": 4} if "projectId" in data else
                    {"characters": {"旅人": "第 2 页，持伞。"}})
        assert data == dict(notes, pages=pages[:2], **expected)
        return httpx.Response(200, json={"projectId": "pr", "revision": 5 if "projectId" in data else 1,
                                         "characters": [{"name": "旅人", "characterId": "traveller"}],
                                         "sourceKind": "reading", "config": {"pageCount": 10}})

    _mock_cli(monkeypatch, contract, handle)
    cli = ["--json", "continuation"]
    raw, reread = tmp_path / "raw", tmp_path / "reread"
    assert main([*cli, "originals", "b", "--through", "2", "--pages", "2", "--max-side", "8", "--output", str(raw)]) == 0
    assert (raw / "0002.png").is_file() and not (raw / "book.md").exists()
    with Image.open(raw / "0002.png") as preview:
        assert 110 < preview.getpixel((4, 4))[0] < 145
    capsys.readouterr()
    initial = {**notes, "characters": {"旅人": "第 2 页，持伞。"}}
    assert main([*cli, "save-reading", "b", "--source", str(raw), "--input", json.dumps(initial)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["characters"] == {"旅人": "traveller"}
    assert main([*cli, "source", "pr", "--output", str(reread)]) == 0
    capsys.readouterr()
    assert main([*cli, "save-reading", "b", "--source", str(reread), "--input", str(reread / "reading.json")]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["revision"] == 5


@pytest.mark.parametrize("limit,expected_size", [(None, (17, 5)), (10, (10, 3))])
def test_continuation_reads_frozen_context_and_selected_originals(
    monkeypatch, contract, tmp_path, capsys, limit, expected_size,
):
    from PIL import Image

    def handle(request):
        assert request.method == "GET"
        if request.url.path.endswith("/projects/project/source"):
            return httpx.Response(200, json={
                "content": "已采用的上文", "pages": [{"pageNumber": i, "assetId": f"src{i}"} for i in (1, 2)],
                "previousEpisode": {"episode": 1, "assetId": "end"}, "tokenCount": 72, "revision": 3,
            })
        assert request.url.path.split("/")[-1] in {"src2", "end"}
        return _png(17, 5, "blue")

    _mock_cli(monkeypatch, contract, handle)
    target = tmp_path / "source"
    args = ["--json", "continuation", "source", "project", "--output", str(target)]
    if limit:
        args += ["--max-side", str(limit)]
    args.append("--pages")
    assert main([*args, "3"]) != 0
    assert not target.exists()
    capsys.readouterr()
    assert main([*args, "2"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["pages"] == 2
    assert (target / "book.md").read_text("utf-8") == "已采用的上文"
    assert (target / "previous.png").exists() and (target / "0002.png").exists()
    assert not (target / "0001.png").exists()
    with Image.open(target / "0002.png") as preview:
        assert preview.size == expected_size
    assert json.loads((target / "source.json").read_text("utf-8"))["pages"] == [
        {"pageNumber": 1, "assetId": "src1"},
        {"pageNumber": 2, "assetId": "src2", "width": 17, "height": 5},
    ]


@pytest.mark.parametrize("limit", [600, 4000])
def test_continuation_strip_preview_keeps_readable_sections_and_original_offsets(
    monkeypatch, contract, tmp_path, limit,
):
    from io import BytesIO
    from PIL import Image

    def handle(request):
        if request.url.path.endswith("/projects/project/source"):
            return httpx.Response(200, json={
                "content": "原稿", "pages": [{"pageNumber": 1, "assetId": "long"}],
                "tokenCount": 2, "revision": 1,
            })
        assert request.url.path.endswith("/assets/long")
        with BytesIO() as stream, Image.new("L", (900, 7500)) as image:
            image.paste(255, (0, 3750, 900, 7500))
            image.save(stream, "PNG")
            return httpx.Response(200, content=stream.getvalue(), headers={"Content-Type": "image/png"})

    _mock_cli(monkeypatch, contract, handle)
    target = tmp_path / "source"
    assert main(["--json", "continuation", "source", "project", "--pages", "1",
                 "--max-side", str(limit), "--output", str(target)]) == 0
    page, = json.loads((target / "source.json").read_text("utf-8"))["pages"]
    assert (page["width"], page["height"]) == (900, 7500)
    with Image.open(target / "0001.png") as overview:
        assert overview.size == (round(limit * 900 / 7500), limit)
    if limit == 4000:
        assert "segments" not in page
        assert list(target.glob("*.png")) == [target / "0001.png"]
        return
    segments = page["segments"]
    assert segments[0]["y"][0] == 0 and segments[-1]["y"][1] == 7500
    for before, after in zip(segments, segments[1:]):
        assert before["y"][0] < after["y"][0] < before["y"][1] < after["y"][1]
    for segment in segments:
        with Image.open(target / segment["file"]) as view:
            assert view.width == 600 and view.height <= 1600
            top, bottom = segment["y"]
            assert abs(view.height * 1.5 - (bottom - top)) <= 1
            assert view.getpixel((0, 0)) == ((0, 0, 0) if top < 3750 else (255, 255, 255))
            assert view.getpixel((0, view.height - 1)) == ((255, 255, 255) if bottom > 3750 else (0, 0, 0))


def test_book_title_search_uses_the_library_filter(monkeypatch, contract, capsys):
    def handle(request):
        assert request.method == "GET"
        assert request.url.path.endswith("/books") and request.url.params["search"] == "同名 · 续写"
        return httpx.Response(200, json={"items": []})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "books", "list", "--search", "同名 · 续写"]) == 0
    assert json.loads(capsys.readouterr().out)["data"] == {"items": []}


def test_local_settings_for_new_pages_do_not_need_online_models(monkeypatch, contract, capsys):
    def handle(request):
        assert request.method == "GET" and request.url.path.endswith("/settings")
        assert set(request.url.params["domains"].split(",")) == {"translation", "text_style_defaults"}
        return httpx.Response(200, json={"settings": [
            {"domain": "translation", "payload": {"ocrEngine": "manga_ocr", "removeTextWithOcr": True,
                                                   "translatePrompt": "private"}},
            {"domain": "text_style_defaults", "payload": {"inpaintMethod": "lama_manga", "fontFamily": "demo"}},
        ]})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "models", "bindings", "local"]) == 0
    result = json.loads(capsys.readouterr().out)["data"]["local"]
    assert result == {"ocrEngine": "manga_ocr", "removeTextWithOcr": True,
                      "newPageStyle": {"inpaintMethod": "lama_manga", "fontFamily": "demo"}}


def test_model_bindings_follow_chapter_selection_without_exposing_other_cards(monkeypatch, contract, capsys):
    memory = {"translation": {"provider": "local-card"}, "hqTranslation": {"batchSize": 4},
              "hybridOcr": {"enabled": False}, "removeTextWithOcr": False}
    settings = {
        "settings": [
            {"domain": "translation", "payload": {
                "hybridOcr": {"enabled": True, "secondaryEngine": "48px_ocr"}, "removeTextWithOcr": True,
                "translation": {"onlineModelId": "global-card"},
                "hqTranslation": {"onlineModelId": "global-card"},
            }},
            {"domain": "text_style_defaults", "payload": {"inpaintMethod": "litelama"}},
            {"domain": "online_models", "payload": {"models": [
                {"id": "global-card", "modelName": "same", "operation": "vision",
                 "connection": {"id": "a", "provider": "one"}},
                {"id": "local-card", "modelName": "same", "operation": "text",
                 "connection": {"id": "b", "provider": "two", "baseUrl": "private"}},
                {"id": "unused", "modelName": "private", "operation": "embedding",
                 "connection": {"id": "c", "provider": "three"}},
            ]}},
        ],
        "credentials": [{"domain": "online_model_connection", "provider": "a", "hasKey": True}],
    }

    def handle(request):
        assert request.method == "GET" and request.url.path.endswith("/translation/bootstrap")
        assert dict(request.url.params) == {"bookId": "b", "chapterId": "c", "pageLimit": "1"}
        return httpx.Response(200, json={"settings": settings, "chapter": {"settingsMemory": memory}})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "models", "bindings", "local", "translation", "hqTranslation", "--chapter", "b", "c"]
    assert main(args) == 0
    raw = capsys.readouterr().out
    assert "private" not in raw
    selected = json.loads(raw)["data"]
    assert selected["local"]["hybridOcr"] == {"enabled": False, "secondaryEngine": "48px_ocr"}
    assert not selected["local"]["removeTextWithOcr"]
    assert "newPageStyle" not in selected["local"]
    assert selected["translation"] == {"scope": "chapter", "provider": "two", "operation": "text",
                                       "onlineModelId": "local-card", "model": "same", "hasKey": False}
    assert selected["hqTranslation"]["scope"] == "global" and selected["hqTranslation"]["hasKey"]
    memory["translation"] = {"provider": "online"}
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"]["translation"]["onlineModelId"] is None


def test_empty_catalog_and_local_provider_are_not_reported_as_bound_cards(monkeypatch, contract, capsys):
    def handle(request):
        assert request.method == "GET" and request.url.path.endswith("/settings")
        assert set(request.url.params["domains"].split(",")) == {"translation", "online_models", "insight"}
        return httpx.Response(200, json={"bookSettings": [], "credentials": [], "settings": [
            {"domain": "online_models", "payload": {"models": []}},
            {"domain": "insight", "payload": {"imageEdit": {"provider": "gpt2api"}}},
            {"domain": "translation", "payload": {
                "translation": {"provider": "sakura"},
                "proofreading": {"enabled": True, "rounds": [{"provider": "online", "prompt": "private"}]},
            }},
        ]})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "models", "bindings", "translation", "proofreading", "imageEdit"]) == 0
    selected = json.loads(capsys.readouterr().out)["data"]
    assert selected["translation"] == {"scope": "global", "provider": "sakura", "onlineModelId": None}
    assert selected["imageEdit"]["onlineModelId"] is None
    assert selected["proofreading"]["rounds"] == [{"provider": "online", "onlineModelId": None}]


def test_model_install_verification_and_progress_use_existing_installer(monkeypatch, contract, capsys):
    def handle(request):
        if request.method == "POST":
            assert request.url.path.endswith("/system/models/install")
            assert json.loads(request.content) == {"modelIds": ["manga_ocr"], "verify": True}
            return httpx.Response(202, json={"status": "running"})
        assert request.url.path.endswith("/system/models")
        return httpx.Response(200, json={"task": {"status": "failed", "modelIds": ["manga_ocr"]},
            "models": [{"id": "manga_ocr", "installed": False, "partialBytes": 12}, {"id": "other"}]})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "models", "verify", "manga_ocr"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["status"] == "running"
    assert main(["--json", "models", "list", "manga_ocr"]) == 0
    state = json.loads(capsys.readouterr().out)["data"]
    assert state["models"] == [{"id": "manga_ocr", "installed": False, "partialBytes": 12}]
    assert state["task"]["status"] == "failed"


@pytest.mark.parametrize("can_import", [False, True])
def test_continuation_status_detects_old_server_before_reading_or_drawing(monkeypatch, contract, capsys, can_import):
    paths = dict(contract["paths"])
    del paths["/insight/books/{book_id}/continuation/reading"]
    if not can_import:
        del paths["/insight/continuation/pages/{page_id}/image-versions"]

    def handle(request):
        assert request.method == "GET" and request.url.path.endswith("/books/book/continuation")
        return httpx.Response(200, json={"project": None, "ready": True, "missing": []})

    _mock_cli(monkeypatch, {**contract, "paths": paths}, handle)
    assert main(["--json", "continuation", "status", "book"]) == 0
    state = json.loads(capsys.readouterr().out)["data"]
    assert state["ready"] and not state["canSaveReading"]
    assert state["canImportArtwork"] is can_import


def test_continuation_status_uses_book_profile_and_keeps_secrets_out(monkeypatch, contract, tmp_path, capsys):
    profile = {role: {"provider": "configured"} for role in ("chat", "vlm", "embedding", "imageGen", "imageEdit")}
    profile["imageEdit"]["onlineModelId"] = "edit"

    def handle(request):
        assert request.method == "GET"
        if request.url.path.endswith("/continuation"):
            return httpx.Response(200, json={"project": None, "ready": False, "missing": ["analysis", "timeline"]})
        assert request.url.params["book_id"] == "book"
        return httpx.Response(200, json={
            "bookSettings": [{"domain": "insight", "payload": profile, "revision": 3}],
            "settings": [{"domain": "insight", "payload": {}}, {"domain": "online_models", "payload": {
                "models": [{"id": "edit", "operation": "imageToImage", "modelName": "example",
                            "connection": {"id": "key", "provider": "configured", "baseUrl": "private"}},
                           {"id": "index", "operation": "embedding", "modelName": "example-index",
                            "connection": {"id": "key", "provider": "configured"}}],
            }}],
            "credentials": [{"domain": "online_model_connection", "provider": "key",
                             "secret": "private", "hasKey": True}],
        })

    _mock_cli(monkeypatch, contract, handle)
    path = tmp_path / "book.json"
    assert main(["--json", "continuation", "status", "book", "--settings", str(path)]) == 0
    raw = capsys.readouterr().out
    assert "private" not in raw
    settings = json.loads(raw)["data"]["settings"]
    assert settings["scope"] == "book" and settings["cards"][0]["hasKey"]
    assert settings["selected"]["embedding"] == profile["embedding"]
    assert settings["cards"][1]["operation"] == "embedding"
    assert json.loads(path.read_text("utf-8")) == {"bookSettings": [
        {"bookId": "book", "baseRevision": 3, "domain": "insight", "payload": profile}
    ]}
    assert main(["--json", "models", "bindings", "imageEdit", "chat", "--book", "book"]) == 0
    bindings = json.loads(capsys.readouterr().out)["data"]
    assert set(bindings) == {"imageEdit", "chat"}
    assert bindings["imageEdit"] == {"scope": "book", **settings["cards"][0]}
    assert bindings["chat"]["scope"] == "book" and bindings["chat"]["onlineModelId"] is None


def test_continuation_saves_utf8_script_with_its_own_revision(monkeypatch, contract, tmp_path, capsys):
    path = tmp_path / "分镜 剧本.md"
    text = '第 1 页\n她说："再来一次。"\n\n第 2 页\n静默。'
    path.write_text(text, encoding="utf-8-sig")

    def handle(request):
        assert request.method == "PATCH" and request.url.path.endswith("/projects/p/script")
        assert request.headers["idempotency-key"]
        assert json.loads(request.content) == {"content": text, "baseRevision": 3}
        return httpx.Response(200, json={"projectId": "p", "scriptId": "s", "revision": 4, "content": text})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "continuation", "save-script", "p", "--input", str(path), "--revision", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["data"] == {"projectId": "p", "scriptRevision": 4}


def test_continuation_sheet_local_crops_order_and_protection(tmp_path, capsys, monkeypatch):
    from PIL import Image

    monkeypatch.setattr("saber_cli.cli.SaberClient", lambda *a, **kw: pytest.fail("Local sheet opened a client"))
    source = tmp_path / "参考 图.png"
    with Image.new("RGBA", (120, 80), "red") as image:
        image.paste("blue", (60, 0, 90, 80))
        image.paste((0, 0, 0, 0), (90, 0, 120, 80))
        image.save(source)
    before = source.read_bytes()
    out = tmp_path / "sheet.png"
    base = ["--json", "continuation", "sheet", "--output", str(out), "--tile", str(source)]
    for bad in (["1", "2"], ["--tile", str(source), "50", "0", "80", "60"], ["--columns", "0"]):
        assert main(base + bad) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_arguments"
        assert not out.exists()
    assert main(base + ["60", "0", "60", "80", "--tile", str(source), "--tile", str(source), "0", "0", "60", "80"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["columns"] == 2
    with Image.open(out) as sheet:
        assert sheet.size == (1024, 1024)
        assert sheet.getpixel((160, 256)) == (0, 0, 255)
        assert sheet.getpixel((355, 256)) == (255, 255, 255)
        assert sheet.getpixel((256, 768)) == (255, 0, 0)
        assert sheet.getpixel((768, 768)) == sheet.getpixel((10, 256)) == (255, 255, 255)
    assert main(base) == 2
    assert "already exists" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert main(["--json", "continuation", "sheet", "--tile", str(source), "--output", str(source)]) == 2
    assert "already exists" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert source.read_bytes() == before


def test_continuation_proof_before_and_after_drawing(monkeypatch, contract, tmp_path, capsys):
    from PIL import Image
    from src.shared.continuation_guide import guide_png

    panels = [{"action": "转身", "frame": [30, 30, 970, 970], "dialogue": [
                   {"speaker": "甲", "text": "等等！", "direction": "vertical", "box": [670, 70, 840, 250]},
                   {"speaker": "", "text": "嘭", "direction": "horizontal", "box": [150, 750, 330, 900]},
               ],
               "figures": [{"character": "甲", "box": [50, 80, 480, 600], "facing": "right"}]}]
    payload = {"status": "ready", "panels": panels, "scene": "窗边", "continuityText": "朝门外看。",
               "outfitChanges": {"甲": "深色正装"}, "characterFormIds": {"a": "f"}}
    page = {"ordinal": 1, "revision": 7, "continuationPageId": "pg", "payload": payload, "imageVersions": [],
            "castReferences": [{"name": "甲", "characterId": "a", "activeFormId": "f", "needsReference": True,
                                "forms": [{"formId": "f", "name": "正装", "assetId": "ref"}]},
                               {"name": "乙", "characterId": None, "activeFormId": None, "forms": []},
                               {"name": "丙", "characterId": "c", "activeFormId": None,
                                "forms": [], "needsReference": True}]}
    project = {"projectId": "pr", "pages": [page], "script": {"content": "第一幕", "revision": 1}, "revision": 9,
               "config": {"pageCount": 1}, "episode": 1, "sourceRunId": "run",
               "styleAssetIds": ["ref"], "imageSize": "1024x1536"}
    downloads = []

    def handle(request):
        assert request.method == "GET"
        if request.url.path.endswith("/continuation"):
            return httpx.Response(200, json={"project": project})
        asset = request.url.path.split("/")[-1]
        downloads.append(asset)
        return _png(12, 18, "red" if asset == "first" else "blue")

    _mock_cli(monkeypatch, contract, handle)
    project["sceneReferences"] = [
        {"scene": "门外", "kind": "location", "name": "路灯", "assetId": "outside"},
        {"scene": "窗边", "kind": "location", "name": "窗台", "assetId": "ref"},
        {"scene": "", "kind": "prop", "name": "怀表", "assetId": "ref"},
    ]
    intro, proof = tmp_path / "boards", tmp_path / "proof"
    args = ["--json", "continuation", "proof", "b", "--output"]
    assert main([*args, str(intro), "--with-references"]) == 0
    assert downloads == ["ref"]
    refs = (intro / "references.md").read_text("utf-8")
    row = (intro / "review.md").read_text("utf-8").splitlines()[-1]
    assert "窗台" in row and "怀表" in row and "路灯" not in row + refs
    assert "甲 · 正装](ref-01.png)" in row and "乙 · 未关联人物档案" in row and "丙 · 未选造型" in row
    assert "核对换装" in row
    assert "正装" in refs and "乙 · 未关联人物档案" in refs and "丙 · 未选造型" in refs
    assert (intro / "0001-guide.png").read_bytes() == guide_png(panels, (1024, 1536))
    assert (intro / "panels.md").read_text("utf-8").splitlines() == [
        "## 第 1 页 窗边", "朝门外看。", "换装 · 甲：深色正装", "", "- P1 转身", "  - 1.1 甲：等等！", "  - 1.2 嘭",
    ]
    assert json.loads((intro / "0001.json").read_text("utf-8")) == {"baseRevision": 7, "payload": payload}
    project["typesettingChapterId"] = "lettered"
    page["reviewRedrawsRemaining"] = 4
    page["imageVersions"] = [{"active": False, "version": 2, "assetId": "new"},
                             {"active": True, "version": 1, "assetId": "first", "review": {"issues": []},
                              "editableDialogue": True}]
    capsys.readouterr()
    assert main(["--json", "continuation", "status", "b"]) == 0
    status = json.loads(capsys.readouterr().out)["data"]
    assert status["canImportArtwork"]
    assert status["typesettingChapterId"] == "lettered"
    assert status["pages"][0]["unlinkedCharacters"] == ["乙"]
    assert status["pages"][0]["needsReference"] == ["丙"]
    assert status["pages"][0]["lettering"] == "editable"
    assert status["pages"][0]["active"] == 1 and status["pages"][0]["review"] == []
    assert main(["--json", "continuation", "status", "b", "--with-notes"]) == 0
    assert "seriesNotes" not in json.loads(capsys.readouterr().out)["data"]
    project["seriesNotes"] = "后续设想"
    assert main(["--json", "continuation", "status", "b"]) == 0
    assert "seriesNotes" not in json.loads(capsys.readouterr().out)["data"]
    assert main(["--json", "continuation", "status", "b", "--with-notes"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["seriesNotes"] == "后续设想"
    assert downloads == ["ref"]
    assert main([*args, str(proof), "--pages", "1", "--versions", "2"]) == 0
    assert downloads == ["ref", "first", "new"]
    with Image.open(proof / "0001-compare.png") as image:
        assert image.getpixel((960, 480)) == (255, 0, 0)
        assert image.getpixel((1600, 480)) == (0, 0, 255)
    sheet = (proof / "review.md").read_text("utf-8")
    assert "当前草图 A=甲" in sheet and "采用 v1" in sheet and "候选 v2" in sheet
    assert main([*args, str(proof)]) != 0
    assert (proof / "review.md").read_text("utf-8") == sheet


def test_continuation_proof_selected_pages_keep_prior_clothing_and_only_matching_images(
    monkeypatch, contract, tmp_path, capsys,
):
    def board(n, scene, outfit=None):
        panel = {"action": f"动作{n}", "frame": [10, 10, 990, 990], "figures": [], "dialogue": []}
        payload = {"scene": scene, "panels": [panel]}
        if outfit:
            payload["outfitChanges"] = {"小林": outfit}
        return {"ordinal": n, "revision": 1, "payload": payload, "imageVersions": []}

    project = {
        "projectId": "pr", "revision": 1, "imageSize": "1024x1536", "script": None,
        "pages": [board(1, "Hall", "穿外套"), board(2, "HALL"), board(3, "Park"), board(4, "屋内", "换睡衣")],
        "styleAssetIds": ["ink"],
        "sceneReferences": [
            {"scene": "hall", "kind": "location", "name": "东|西", "assetId": "hall"},
            {"scene": "Park", "kind": "location", "name": "长椅", "assetId": "park"},
            {"scene": "", "kind": "prop", "name": "伞", "assetId": "shared"},
            {"scene": "屋内", "kind": "prop", "name": "台灯", "assetId": "lamp"},
        ],
    }
    downloads = []

    def handle(request):
        assert request.method == "GET"
        if request.url.path.endswith("/continuation"):
            return httpx.Response(200, json={"project": project})
        downloads.append(request.url.path.split("/")[-1])
        return _png(12, 18, "red")

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "selected"
    assert main(["--json", "continuation", "proof", "b", "--pages", "2", "3",
                 "--with-references", "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["references"] == 4
    assert sorted(downloads) == ["hall", "ink", "park", "shared"]
    hall, park = (out / "review.md").read_text("utf-8").splitlines()[2:]
    assert r"东\|西" in hall and "长椅" not in hall and "长椅" in park and "东" not in park
    assert all("伞" in row and "画风" in row for row in (hall, park))
    panels = (out / "panels.md").read_text("utf-8")
    assert "小林：穿外套" in panels and "睡衣" not in panels
    assert "动作1" not in panels and "动作2" in panels and "动作3" in panels and "动作4" not in panels
    assert not (out / "0001.json").exists()

    project["pages"] = []
    downloads.clear()
    inherited = tmp_path / "next"
    assert main(["--json", "continuation", "proof", "b", "--with-references", "--output", str(inherited)]) == 0
    assert sorted(downloads) == ["hall", "ink", "lamp", "park", "shared"]
    assert "台灯" in (inherited / "references.md").read_text("utf-8")


def test_continuation_version_detail_keeps_context_and_ignores_whole_page_changes(tmp_path):
    from PIL import Image
    from saber_cli.continuation import _redraw_detail

    left, right, detail = (tmp_path / name for name in ("before.png", "after.png", "detail.png"))
    with Image.new("RGB", (360, 480), "white") as image:
        image.save(left)
        assert not _redraw_detail(left, left, detail)
        image.paste("black", (170, 250, 190, 270))
        image.save(right)
        assert _redraw_detail(left, right, detail)
        with Image.open(detail) as pair:
            assert 40 < pair.width < 720 and 20 < pair.height < 480
            assert pair.getpixel((pair.width // 4, pair.height // 2)) == (255, 255, 255)
            assert pair.getpixel((3 * pair.width // 4, pair.height // 2)) == (0, 0, 0)
        image.paste("black", (0, 0, *image.size))
        image.save(right)
        assert not _redraw_detail(left, right, tmp_path / "whole.png")


def test_check_pdf_renders_file_order(tmp_path, capsys, monkeypatch):
    import fitz
    from PIL import Image

    monkeypatch.setenv("SABER_SERVER", "offline")
    path = tmp_path / "chapter.pdf"
    with fitz.open() as doc:
        doc.new_page(width=200, height=300)
        doc.new_page(width=300, height=200)
        doc.save(path)
    output = tmp_path / "pages"
    assert main(["--json", "export", "check", str(path), "--output", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert [row["file"] for row in result["pages"]] == ["0001.png", "0002.png"]
    with Image.open(output / "0002.png") as page:
        assert page.width > page.height
    assert main(["--json", "export", "check", str(path), "--output", str(tmp_path / "small"),
                 "--max-side", "900"]) == 0
    small = json.loads(capsys.readouterr().out)["data"]["pages"]
    assert [(p["width"], p["height"]) for p in small] == [(600, 900), (900, 600)]
    assert small[0]["widthPt"] == result["pages"][0]["widthPt"]
    assert main(["--json", "export", "check", str(path), "--max-side", "900"]) != 0


def test_pdf_collection_respects_supplied_order_and_keeps_originals(tmp_path, capsys, monkeypatch):
    import fitz

    monkeypatch.setenv("SABER_SERVER", "offline")
    first, second, output = [tmp_path / name for name in ("z.pdf", "a.pdf", "合订.pdf")]
    for path, widths in ((first, [100, 120]), (second, [90])):
        with fitz.open() as doc:
            for width in widths:
                doc.new_page(width=width, height=150).insert_text((10, 25), str(width))
            doc.save(path)
    args = ["--json", "export", "merge-pdf", str(first), str(second), "--output"]
    before = first.read_bytes()
    assert main([*args, str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["pageCount"] == 3
    with fitz.open(output) as doc:
        assert [(page.rect.width, page.get_text().strip()) for page in doc] == [(100, "100"), (120, "120"), (90, "90")]
    assert main([*args, str(first), "--overwrite"]) != 0
    assert first.read_bytes() == before
    published = output.read_bytes()
    assert main([*args, str(output)]) != 0
    assert output.read_bytes() == published
    second.write_bytes(b"broken pdf")
    assert main([*args, str(output), "--overwrite"]) != 0
    assert output.read_bytes() == published


def test_reader_review_link_and_feedback(monkeypatch, contract, capsys):
    origin = {"sourceBookId": "original", "projectId": "pr", "episode": 2}

    def handle(request):
        assert request.method == "GET"
        assert request.url.path == "/api/v2/chapters/c/review"
        if request.url.params.get("pages") == "1":
            return httpx.Response(200, json={
                "bookId": "b", "bookTitle": "书", "chapterId": "c", "chapterTitle": "章",
                "continuation": origin, "pageCount": 4, "items": [{"page": {"id": "p1", "ordinal": 1}}],
            })
        return httpx.Response(200, json={
            "bookId": "b", "bookTitle": "书", "chapterId": "c", "chapterTitle": "章",
            "continuation": origin,
            "items": [{
                "page": {"id": f"p{i}", "ordinal": i, "documentRevision": 5},
                "feedback": {"revision": 2, "documentRevision": rev, "text": note} if note else None,
            } for i, (note, rev) in enumerate([(None, 1), ("  ", 1), ("对白", 3), ("修底", 5)], 1)],
        })

    _mock_cli(monkeypatch, contract, handle)
    args = ["--server", "http://localhost:5000/", "--json", "review"]
    assert main([*args, "link", "c"]) == 0
    link = json.loads(capsys.readouterr().out)["data"]
    assert link["continuation"] == origin
    assert link["url"] == "http://localhost:5000/review/c"
    assert link["pageCount"] == 4 and "items" not in link and "feedback" not in link
    assert main([*args, "feedback", "c"]) == 0
    feedback = json.loads(capsys.readouterr().out)["data"]
    assert feedback == {**link, "feedback": [
        dict(page=3, pageId="p3", text="对白", reviewedRevision=3, documentRevision=5, pageChanged=True),
        dict(page=4, pageId="p4", text="修底", reviewedRevision=5, documentRevision=5, pageChanged=False),
    ]}


def test_directory_import_stages_only_images_and_preserves_subfolders(monkeypatch, tmp_path, capsys):
    from zipfile import ZipFile
    from src.backend_v2.storage.defaults import DEFAULT_TEXT_STYLE

    source = tmp_path / "漫画"
    chapter = source / "第一话"
    chapter.mkdir(parents=True)
    (chapter / "002.jpeg").write_bytes(b"second")
    (source / "001.PNG").write_bytes(b"first")
    (source / "notes.md").write_text("private", encoding="utf-8")
    style = {**DEFAULT_TEXT_STYLE, "inlineAlign": "center", "blockAlign": "center"}
    (source / "style.json").write_text(json.dumps(style), encoding="utf-8")

    def submit(client, operation, *, arguments, body, files, key):
        assert operation == "createContainerImportJob" and arguments == {"chapter_id": "c"}
        assert body == {"textStyle": style}
        assert files["file"].name == "漫画.zip"
        with ZipFile(files["file"]) as archive:
            assert archive.namelist() == ["001.PNG", "第一话/002.jpeg"]
            assert archive.read("第一话/002.jpeg") == b"second"
        return {"jobIds": ["import"]}

    monkeypatch.setattr("saber_cli.cli.gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(SaberClient, "call", submit)
    assert main(["--json", "chapters", "import", "c", str(source), "--style", str(source / "style.json")]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["jobIds"] == ["import"]
    assert list(tmp_path.iterdir()) == [source]


def test_books_import_prepares_images_and_reports_created_ids(contract, tmp_path, capsys, monkeypatch):
    from zipfile import ZipFile
    from io import BytesIO

    requests = []
    accept = False

    def handle(request):
        path = request.url.path
        assert request.method == "POST"
        requests.append(path)
        if path.endswith("/books"):
            assert json.loads(request.content)["title"] == "My Book"
            return httpx.Response(201, json={"id": "b"})
        if path.endswith("/books/b/chapters"):
            assert json.loads(request.content)["title"] == "Opening"
            return httpx.Response(201, json={"id": "c"})
        assert "/chapters/c/" in path and request.headers["Idempotency-Key"]
        archive = request.content[request.content.index(b"PK\x03\x04"):]
        with ZipFile(BytesIO(archive)) as z:
            assert z.namelist() == ["001.png"]
        if not accept:
            return httpx.Response(409, json={"error": {"code": "busy", "message": "busy"}})
        return httpx.Response(202, json={"jobIds": ["job"]})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "books", "import", str(tmp_path), "--title", "My Book", "--chapter", "Opening"]
    assert main(args) == 2
    capsys.readouterr()
    assert requests == []
    (tmp_path / "001.png").write_bytes(_png(12, 18, "red").content)
    assert main(args) == 1
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    assert details["bookId"] == "b" and details["chapterId"] == "c"
    assert len(requests) == 3
    accept = True
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"] == {"bookId": "b", "chapterId": "c", "jobIds": ["job"]}
    # Single-page commissions must not pick up siblings in the same folder.
    (tmp_path / "002.png").write_bytes(_png(12, 18, "blue").content)
    args[3] = str(tmp_path / "001.png")
    assert main(args) == 0
    assert main(["--json", "chapters", "import", "c", args[3]]) == 0


@pytest.mark.parametrize("scope", ["book", "chapter"])
def test_direct_export_follows_its_own_task_and_protects_saved_result(contract, tmp_path, capsys, monkeypatch, scope):
    requests = []
    exports = []

    def handle(request):
        path = request.url.path
        requests.append(path)
        if request.method == "POST":
            body = json.loads(request.content)
            exports.append(body)
            assert body["imageFormat"] == "png" and body["preserveOriginalFilenames"] is True
            if scope == "book":
                assert path.endswith("/books/export-jobs") and body["bookIds"] == ["source"]
            else:
                assert "/chapters/source/" in path and body["format"] == "zip"
            return httpx.Response(202, json={"jobIds": ["accepted"]})
        if path.endswith("/jobs/accepted"):
            return httpx.Response(200, json={"status": "completed", "artifacts": [{"kind": "zip", "assetId": "file"}]})
        assert path.endswith("/assets/file")
        return httpx.Response(200, content=b"package", headers={"Content-Type": "application/zip"})

    _mock_cli(monkeypatch, contract, handle)
    path = tmp_path / "result.zip"
    args = ["--json", "export", scope, "source", "--output", str(path)]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["assetId"] == "file" and data["jobId"] == "accepted" and path.read_bytes() == b"package"
    assert main(args) == 2 and len(requests) == 3
    if scope == "chapter":
        capsys.readouterr()
        assert main(args[:-2] + ["--input", '{"format":"zip","imageFormat":"png","preserveOriginalFilenames":true}']) == 0
        assert json.loads(capsys.readouterr().out)["data"] == {"jobIds": ["accepted"]}
        assert main([*args[:-1], str(tmp_path / "part.zip"), "--input", '{"pageIds":["p"]}']) == 0
        assert exports[-1] == {**exports[0], "pageIds": ["p"]}
        assert main([*args[:-1], str(tmp_path / "wrong.zip"), "--input", '{"format":"pdf"}']) == 2
        assert len(exports) == 3


@pytest.mark.parametrize("scope", ["chapter", "asset"])
def test_pdf_export_keeps_original_paper_and_only_translated_content(contract, tmp_path, capsys, monkeypatch, scope):
    import fitz

    original, result = tmp_path / "原稿.pdf", tmp_path / "translated.pdf"
    with fitz.open() as source, fitz.open() as draft:
        for index, (w, h) in enumerate([(595.22, 842), (400, 600)]):
            page = source.new_page(width=w, height=h)
            page.insert_text((40, 40), "source")
            if index:
                page.set_rotation(90)
            draft.new_page(width=page.rect.width * 2, height=page.rect.height * 2).insert_text(
                (50, 50), f"translation {index}")
        source.save(original)
        payload = draft.tobytes()

    def handle(request):
        if request.method == "POST":
            assert json.loads(request.content)["format"] == "pdf"
            assert b"paper" not in request.content
            return httpx.Response(202, json={"jobIds": ["j"]})
        if request.url.path.endswith("/jobs/j"):
            return httpx.Response(200, json={"status": "completed", "artifacts": [{"kind": "pdf", "assetId": "a"}]})
        assert request.url.path.endswith("/assets/a")
        return httpx.Response(200, content=payload, headers={"Content-Type": "application/pdf"})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "export", scope, "a", "--paper-from", str(original), "--output", str(result)]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["path"] == str(result) and data["bytes"] == result.stat().st_size
    if scope == "chapter":
        assert data["jobId"] == "j" and data["assetId"] == "a"
    with fitz.open(original) as source, fitz.open(result) as translated:
        assert [p.rect for p in translated] == [p.rect for p in source]
        assert [p.get_text().strip() for p in translated] == ["translation 0", "translation 1"]

    saved = result.read_bytes()
    with fitz.open() as short:
        short.new_page()
        payload = short.tobytes()
    assert main(args + ["--overwrite"]) == 2
    assert "same number" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert result.read_bytes() == saved
    assert main(args[:-1] + [str(original), "--overwrite"]) == 2
    assert not list(tmp_path.glob(".saber-*"))


def test_page_image_waits_for_the_reviewed_revision(contract, tmp_path, capsys, monkeypatch):
    page = dict(id="p", documentRevision=5, renderedRevision=4, renderStatus="rendering",
                translatedUrl="/api/v2/assets/old", cleanUrl="/api/v2/assets/before-repair")
    downloads = []

    def handle(request):
        if request.url.path.endswith("/pages/p"):
            return httpx.Response(200, json=page)
        downloads.append(request.url.path)
        return httpx.Response(200, content=b"render", headers={"Content-Type": "image/png"})

    _mock_cli(monkeypatch, contract, handle)
    file = tmp_path / "result.png"
    args = ["--json", "pages", "image", "p", "translated", "--revision", "5", "--output", str(file)]
    assert main(args + ["--timeout", "0"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "wait_timeout"
    monkeypatch.setattr("saber_cli.cli.time.sleep", lambda _: page.update(documentRevision=6))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "revision_conflict"
    page.update(documentRevision=5, renderStatus="render_failed")
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "image_unavailable"
    page.update(renderStatus="awaiting_repair")
    assert main(["--json", "pages", "image", "p", "clean", "--timeout", "0", "--output", str(file)]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "wait_timeout"
    assert downloads == [] and not file.exists()
    page.update(renderStatus="stale")
    monkeypatch.setattr("saber_cli.cli.time.sleep", lambda _: page.update(
        renderStatus="ready", renderedRevision=5, translatedUrl="/api/v2/assets/current"))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"]["assetId"] == "current"
    assert downloads == ["/api/v2/assets/current"] and file.read_bytes() == b"render"


def _png(width, height, color):
    from io import BytesIO
    from PIL import Image

    with BytesIO() as stream, Image.new("RGB", (width, height), color) as image:
        image.save(stream, "PNG")
        return httpx.Response(200, content=stream.getvalue(), headers={"Content-Type": "image/png"})


def _review_bubble(n):
    return dict(bubbleId=f"b{n}", ordinal=n, fontId="font", payload=dict(
        coords=[1, 6, 19, 22], rotationAngle=0, fontSize=16, textDirection="vertical", lineSpacing=1.2,
        inlineAlign="start", blockAlign="end", position=dict(x=n-1, y=0),
        richText={"runs": [{}, {}]} if n == 2 else None,
        strokeEnabled=True, strokeWidth=3, strokeColor="#ffffff", textColor="#ee3333",
        originalText="原1" if n == 1 else "多行 文字", translatedText="多行\n文字", sourceRegion=dict(
            assetId="a" if n == 2 else "replaced", coords=[3, 6, 15, 22], rotationAngle=0)))


@pytest.mark.parametrize("with_clean", [False, True])
def test_review_preserves_manual_order_empty_pages_and_strip_edges(contract, tmp_path, capsys, monkeypatch, with_clean):
    from PIL import Image

    def page(n):
        return dict(id=f"p{n}", ordinal=n, width=None, height=None, documentRevision=7,
                    renderStatus="ready", renderedRevision=7, sourceUrl="/assets/a", translatedUrl="/assets/b",
                    cleanUrl="/assets/clean" if n == 1 else None)

    sources = []

    def handle(request):
        path = request.url.path
        assert request.method == "GET"
        if path.endswith("/chapters/c/review"):
            return httpx.Response(200, json={"items": [{"page": page(i)} for i in (1, 2, 3)]})
        if path.endswith("/editor-document"):
            assert with_clean and request.url.params["checkpoint"] == "1"
            return httpx.Response(200, content=b"backup", headers={"X-Document-Revision": "7", "Content-Type": "application/zip"})
        if path.endswith("/layers"):
            assert with_clean and "/pages/p1/" in path
            return httpx.Response(200, json=dict(documentRevision=7, layers=[
                dict(bubbleId="b1", visible=True, bounds=[0, 0, 5, 10]),
                dict(bubbleId="b2", visible=True, bounds=[8, 4, 9, 10])]))
        if "/pages/p1/" in path:
            return httpx.Response(200, json=dict(pageId="p1", documentRevision=7, isManuallyAnnotated=True,
                                                  bubbles=[_review_bubble(1), _review_bubble(2)],
                                                  readingOrder=["b2", "b1"]))
        if "/pages/p3/" in path:
            return httpx.Response(200, json=dict(pageId="p3", documentRevision=7, bubbles=[]))
        if path.endswith("/assets/a"):
            sources.append(path)
            return _png(20, 3300, "blue")
        if path.endswith("/assets/clean"):
            assert with_clean
            return _png(20, 3300, "white")
        assert path.endswith("/assets/b")
        return _png(40, 6600, "red")

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "审稿"
    args = ["--json", "chapters", "review", "c", "--pages", "3", "1", "--output", str(out)]
    if with_clean:
        args.extend(["--with-clean", "--check-unchanged", "--with-checkpoints", "--with-bubbles"])
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert (result["pages"], result["bubbles"]) == (2, 2)
    bands = [f"0001-{i:02d}of03.png" for i in range(1, 4)]
    sheet = (out / result["reviewSheet"]).read_text("utf-8").splitlines()
    assert len(sheet) == 4
    assert "原译对照" in sheet[0]
    assert "[1](0001.json) v7" in sheet[2]
    assert [re.findall(r"\]\(([^)]+)\)", line) for line in sheet[2:]] == [
        ["0001.json", *bands] + (["0001-bubbles-01.png"] if with_clean else []),
        ["0003.json", *(f"0003-{i:02d}of03.png" for i in range(1, 4))],
    ]
    assert all(len(line.split("|")) == 11 for line in sheet)
    assert all(not cell.strip() for line in sheet[2:] for cell in line.split("|")[3:-1])
    dialogue = (out / result["dialogue"]).read_text("utf-8").splitlines()
    assert list(map(json.loads, dialogue)) == [
        {"page": 1, "file": "0001.json", "lines": [[1, "多行 文字", "多行\n文字"], [2, "原1", "多行\n文字"]]},
        {"page": 3, "file": "0003.json", "lines": []},
    ]
    a, empty = (json.loads((out / row["file"]).read_text("utf-8")) for row in map(json.loads, dialogue))
    assert (a["page"], empty["page"], empty["bubbles"]) == (1, 3, [])
    assert a["chapterPageCount"] == empty["chapterPageCount"] == 3
    b2, b1 = a["bubbles"]
    assert (b2["n"], b2["fontId"], b2["lineSpacing"]) == (1, "font", 1.2)
    assert (a["width"], a["height"]) == (20, 3300)
    assert (b2["bubbleId"], b1["bubbleId"], b1["translatedText"]) == ("b2", "b1", "多行\n文字")
    assert b2["sourceRegion"]["coords"] != b2["coords"]
    assert "sourceRegion" not in b1
    assert "centerDelta" not in b1
    assert b2.get("centerDelta") == ({"x": 3.5, "y": -5} if with_clean else None)
    assert (b2["inlineAlign"], b2["blockAlign"], b2["position"]["x"]) == ("start", "end", 1)
    assert b2["mixedStyles"] and "mixedStyles" not in b1 and "position" not in b1
    assert (b2["textColor"], b2["strokeEnabled"], b2["strokeWidth"], b2["strokeColor"]) == (
        "#ee3333", True, 3, "#ffffff")
    assert len(sources) == 2
    assert result["unchangedSheets"] == (["unchanged-001.png"] if with_clean else [])
    assert result["bubbleSheets"] == (1 if with_clean else 0)
    assert sorted(p.name for p in out.glob("*.zip")) == (["0001.zip", "0003.zip"] if with_clean else [])
    if with_clean:
        assert a["bubbleSheets"] == ["0001-bubbles-01.png"] and empty["bubbleSheets"] == []
        with Image.open(out / a["bubbleSheets"][0]) as sheet:
            for x in [sheet.width // 4, 3 * sheet.width // 4]:
                assert sheet.getpixel((x - 10, sheet.height // 2)) == (0, 0, 255)
                assert sheet.getpixel((x + 10, sheet.height // 2)) == (255, 0, 0)
        with Image.open(out / result["unchangedSheets"][0]) as sheet:
            assert sheet.getpixel((sheet.width // 2, sheet.height // 2)) == (0, 0, 255)
    else:
        assert "bubbleSheets" not in a and not list(out.glob("*-bubbles-*"))
    for header in [a, empty]:
        middle = with_clean and header["page"] == 1
        assert header["views"] == (["source", "clean", "translated"] if middle else ["source", "translated"])
        end = 0
        for i, item in enumerate(header["pairs"]):
            assert item["file"] == f'{header["page"]:04d}-{i + 1:02d}of03.png'
            top, bottom = item["y"]
            assert (top == 0 if i == 0 else top < end) and bottom > end
            with Image.open(out / item["file"]) as pair:
                assert pair.size == (60 if middle else 40, bottom - top)
                assert pair.getpixel((19, 0)) == (0, 0, 255)
                if middle:
                    assert pair.getpixel((20, 0)) == (255, 255, 255)
                assert pair.getpixel((pair.width - 1, pair.height - 1)) == (255, 0, 0)
            end = bottom
        assert end == 3300
    assert main(args) == 2


@pytest.mark.parametrize("continuation", [False, True])
def test_review_image_translation_skips_old_text_layers(contract, tmp_path, capsys, monkeypatch, continuation):
    def handle(request):
        path = request.url.path
        if path.endswith("/chapters/c/review"):
            image_page = dict(id="p", ordinal=1, documentRevision=2, isImageTranslation=True,
                              renderStatus="ready", renderedRevision=2, sourceUrl="/assets/a",
                              translatedUrl="/assets/b", cleanUrl="/assets/old-clean")
            editable = dict(image_page, id="e", ordinal=2, isImageTranslation=False, cleanUrl=None)
            data = {"items": [{"page": image_page}, {"page": editable}]}
            if continuation:
                data["continuation"] = {"sourceBookId": "source", "projectId": "pr", "episode": 1}
                image_page["logicalSourcePath"], editable["logicalSourcePath"] = "first.png", "second.png"
            return httpx.Response(200, json=data)
        if path.endswith("/e/editor-document"):
            return httpx.Response(200, content=b"backup", headers={"X-Document-Revision": "2"})
        if path.endswith("/e/layers"):
            return httpx.Response(200, json=dict(documentRevision=2, layers=[]))
        if path.endswith("/e/document"):
            return httpx.Response(200, json=dict(pageId="e", documentRevision=2, bubbles=[_review_bubble(1)]))
        if path.endswith("/document"):
            return httpx.Response(200, json=dict(pageId="p", documentRevision=2, readingOrder=["b2"],
                                                bubbles=[_review_bubble(2)]))
        assert path.endswith(("/assets/a", "/assets/b"))
        return _png(10, 20, "white")

    _mock_cli(monkeypatch, contract, handle)
    target = tmp_path / "image"
    assert main(["--json", "chapters", "review", "c", "--with-bubbles", "--check-unchanged",
                 "--with-checkpoints", "--with-clean", "--output", str(target)]) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert (result["pairs"], result["bubbleSheets"]) == (2, 1)
    assert not result["unchangedSheets"] and result["bubbles"] == 1
    first, second = map(json.loads, (target / "dialogue.jsonl").read_text("utf-8").splitlines())
    assert first["lines"] == [] and second["lines"] == [[1, "原1", "多行\n文字"]]
    assert json.loads((target / "0001.json").read_text("utf-8"))["bubbles"] == []
    row = (target / result["reviewSheet"]).read_text("utf-8").splitlines()[-2]
    assert ("含字画稿" if continuation else "生图") in row and not (target / "0001.zip").exists()
    assert (target / "0002.zip").read_bytes() == b"backup"
    assert re.findall(r"\]\(([^)]+)\)", row) == ["0001.json", "0001-01of01.png"]


def test_bubble_sheets_keep_the_offsets_of_rotated_moved_text_at_double_resolution(tmp_path):
    from PIL import Image
    from saber_cli.review import _pairs

    class Images:
        def call(self, operation, *, arguments, output, overwrite):
            scale = 2 if arguments["asset_id"] == "target" else 1
            with Image.new("RGB", (400 * scale, 200 * scale), "white") as image:
                # A page landmark must line up even when the text layer moved.
                image.paste("black", tuple(value * scale for value in (190, 50, 210, 150)))
                image.save(output, "PNG")

    rows = [dict(n=n, fontSize=12, textDirection="vertical", inlineAlign="start", blockAlign="center",
                 coords=[235, 90, 325, 110], rotationAngle=90,
                 position=dict(x=20, y=0), sourceRegion=dict(coords=[80, 80, 110, 120], rotationAngle=0))
            for n in range(1, 10)]
    _, _, _, files, rendered = _pairs(Images(), 3, {"source": "original", "translated": "target"}, tmp_path,
                                       rows, None, True)
    assert (rendered["width"], rendered["height"]) == (800, 400)
    assert files == ["0003-bubbles-01.png", "0003-bubbles-02.png"]
    with Image.open(tmp_path / files[-1]) as sheet:
        y = sheet.height // 2
        ink = [x for x in range(sheet.width) if sheet.getpixel((x, y))[0] < 128]
        left = [x for x in ink if x < sheet.width // 2]
        right = [x for x in ink if x > sheet.width // 2]
        assert len(left) == len(right) > 0
        assert left[0] + right[-1] == sheet.width - 1


def test_unchanged_sheets_use_original_regions_and_exclude_punctuation(tmp_path):
    from PIL import Image
    from saber_cli.review import _UnchangedSheets

    rows = [dict(n=n, originalText="a B", translatedText="AB", coords=[60, 60, 80, 80],
                 sourceRegion=dict(coords=[20, 20, 35, 35], rotationAngle=15)) for n in range(1, 21)]
    extra = [dict(n=1, originalText="！！", translatedText="！！"),
             dict(n=2, originalText="猫", translatedText="Cat"),
             dict(n=3, originalText="123", translatedText="123", coords=[60, 60, 80, 80])]
    sheets = _UnchangedSheets(tmp_path)
    with Image.new("RGB", (100, 100), "white") as image:
        image.paste("blue", (0, 0, 50, 50))
        sheets.add(image, 1, rows)
        sheets.add(image, 2, extra)
        sheets.flush()
    assert sheets.files == ["unchanged-001.png", "unchanged-002.png"]
    with Image.open(tmp_path / sheets.files[0]) as sheet:
        assert sheet.getpixel((144, 120)) == (0, 0, 255)
    with Image.open(tmp_path / sheets.files[1]) as sheet:
        assert sheet.size == (288, 238)
        assert sheet.getpixel((144, 120)) == (255, 255, 255)


def test_review_rejects_stale_missing_and_conflicting_pages(contract, tmp_path, capsys, monkeypatch):
    page = dict(id="p", ordinal=2, sourceUrl="/assets/a", translatedUrl="/assets/b",
                renderStatus="ready", renderedRevision=1, documentRevision=2)

    def handle(request):
        if request.url.path.endswith("/chapters/c/review"):
            return httpx.Response(200, json={"items": [{"page": page}]})
        assert "/pages/p/" in request.url.path
        if request.url.path.endswith("/editor-document"):
            return httpx.Response(200, content=b"changed",
                                  headers={"X-Document-Revision": "3", "Content-Type": "application/zip"})
        if request.url.path.endswith("/layers"):
            return httpx.Response(200, json=dict(documentRevision=3, layers=[]))
        return httpx.Response(200, json=dict(documentRevision=2, bubbles=[_review_bubble(1)]))

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "review"
    args = ["--json", "chapters", "review", "c", "--output", str(out)]
    assert main(args + ["--pages", "3"]) == 2
    capsys.readouterr()
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "image_unavailable"
    assert main(args + ["--with-checkpoints"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "revision_conflict"
    assert main(args + ["--with-bubbles"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "revision_conflict"
    assert not out.exists()
    page["documentRevision"] = 3
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "revision_conflict"
    assert not out.exists()


def test_review_waits_for_repair_and_only_downloads_the_accepted_revision(contract, tmp_path, capsys, monkeypatch):
    page = dict(id="p", ordinal=1, documentRevision=4, renderedRevision=3, renderStatus="awaiting_repair",
                logicalSourcePath="续写-000004.png", sourceUrl="/assets/source",
                cleanUrl="/assets/old-clean", translatedUrl="/assets/old")
    downloads = []

    def handle(request):
        path = request.url.path
        if path.endswith("/chapters/c/review"):
            return httpx.Response(200, json={"items": [{"page": page}], "continuation": {
                "sourceBookId": "source", "projectId": "episode", "episode": 1,
            }})
        if path.endswith("/pages/p"):
            return httpx.Response(200, json=page)
        if path.endswith("/document"):
            return httpx.Response(200, json=dict(pageId="p", documentRevision=4, bubbles=[]))
        downloads.append(path.rsplit("/", 1)[-1])
        return _png(40, 60, "white")

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "chapters", "review", "c", "--with-clean", "--output", str(tmp_path / "review")]
    monkeypatch.setattr("saber_cli.review.time.sleep", lambda _: page.update(documentRevision=5))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "revision_conflict"
    assert not downloads
    page.update(documentRevision=4, renderStatus="stale")
    monkeypatch.setattr("saber_cli.review.time.sleep", lambda _: page.update(
        renderStatus="ready", renderedRevision=4, cleanUrl="/assets/clean", translatedUrl="/assets/new"))
    assert main(args) == 0
    assert downloads == ["source", "clean", "new"]
    sheet = (tmp_path / "review" / "review.md").read_text("utf-8")
    assert "台词与声源" in sheet and "原译对照" not in sheet
    # The first available drawing can belong to a later storyboard page.
    assert "[1](0001.json) v4" in sheet and "续写-000004.png" in sheet


@pytest.mark.parametrize("size", [(20, 55), (None, None)])
def test_image_region_uses_source_coordinates_and_pins_revision(contract, tmp_path, capsys, monkeypatch, size):
    from PIL import Image

    source_requests = []

    def handle(request):
        if request.url.path.endswith("/pages/p"):
            return httpx.Response(200, json=dict(
                id="p", documentRevision=2, renderedRevision=2, renderStatus="ready",
                width=size[0], height=size[1], sourceUrl="/assets/a", translatedUrl="/assets/b"))
        if request.url.path.endswith("/assets/a"):
            assert size[0] is None
            source_requests.append(request)
            return _png(20, 55, "blue")
        assert request.url.path.endswith("/assets/b")
        return _png(40, 110, "red")

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "crop.png"
    args = ["--json", "pages", "image", "p", "translated", "--output", str(out)]
    assert main(args + ["--region", "1", "49", "15", "8"]) == 2
    region = ["--region", "1", "49", "15", "6"]
    assert main(args + region + ["--revision", "1"]) == 1
    assert not out.exists()
    assert main(args + region) == 0
    with Image.open(out) as crop:
        assert crop.format == "PNG" and crop.size == (30, 12)
    assert main(args + region) == 2
    capsys.readouterr()
    colors = args[:-2] + ["--sample", "0", "0", "2", "2", "--sample", "19", "54", "1", "1"]
    assert main(colors) == 0
    reply = json.loads(capsys.readouterr().out)["data"]
    assert [sample["color"] for sample in reply["samples"]] == ["#ff0000", "#ff0000"]
    assert reply["documentRevision"] == 2
    assert main(colors + ["--revision", "1"]) == 1
    if size[0] is None:
        source_requests.clear()
        capsys.readouterr()
        assert main(["--json", "pages", "image", "p", "source", "--sample", "0", "0", "1", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["data"]["samples"][0]["color"] == "#0000ff"
        assert len(source_requests) == 1


def test_source_only_review_and_first_fill_work_without_render_or_ocr(contract, tmp_path, capsys, monkeypatch):
    from src.backend_v2.storage.defaults import DEFAULT_TEXT_STYLE

    page = dict(id="p", ordinal=87, documentRevision=2, sourceUrl="/assets/source", logicalSourcePath="scan.jpg",
                renderStatus="not_rendered", translatedUrl=None, renderedRevision=None)
    bubble = _review_bubble(1)
    bubble["payload"].update(originalText="", translatedText="")
    doc = dict(pageId="p", documentRevision=2, bubbles=[bubble],
               pageStyleDefaults={**DEFAULT_TEXT_STYLE, "autoFontSize": True, "layoutDirection": "auto"})
    sent = []

    def handle(request):
        if request.url.path.endswith("/review"):
            assert request.url.params["pages"] == "87"
            return httpx.Response(200, json={"items": [{"page": page}], "pageCount": 100})
        if request.url.path.endswith("/assets/source"):
            return _png(100, 3200, "orange")
        assert request.url.path.endswith("/pages/p/document")
        if request.method == "GET":
            return httpx.Response(200, json=doc)
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"document": {"documentRevision": 3}})

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "base"
    assert main(["--json", "chapters", "review", "c", "--pages", "87", "--source-only", "--with-bubbles",
                 "--output", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["bubbleSheets"] == 1 and result["pairs"] == 3
    entry = json.loads((out / "dialogue.jsonl").read_text("utf-8"))
    assert entry["source"] == "scan.jpg" and entry["boxes"] == [[1, 6, 19, 22]]
    record = out / "0087.json"
    review = json.loads(record.read_text("utf-8"))
    assert review["chapterPageCount"] == 100 and review["views"] == ["source"] and review["rendered"] is None
    fields = {"originalText": "Yes!", "translatedText": "好！"}
    edits = {"87": {"1": fields, "add": [{"coords": [10, 65, 60, 78], "translatedText": "嗯"}]}}
    cmd = ["--json", "chapters", "revise", "c", "--review", str(out), "--fit-new", "--input"]
    assert main([*cmd, json.dumps(edits)]) == 0
    assert sent[0]["propagateStyleFields"] == ["fontSize"]
    first, added = sent[0]["mutations"]
    assert first["fields"] == fields and first["bubbleId"] == "b1"
    assert added["op"] == "create" and "autoTextDirection" not in added["fields"]
    assert added["fields"]["textDirection"] == "horizontal"
    assert added["fields"]["sourceRegion"]["assetId"] == "source"
    assert added["fields"]["blockAlign"] == DEFAULT_TEXT_STYLE["blockAlign"]
    for changes in ({"87": {"1": {**fields, "fontSize": 25}}}, {"87": {"1": {"originalText": "source"}}}):
        assert main([*cmd, json.dumps(changes)]) == 0
        assert "propagateStyleFields" not in sent[-1]
    review["isManuallyAnnotated"] = True
    record.write_text(json.dumps(review), encoding="utf-8")
    assert main([*cmd, json.dumps(edits)]) == 0
    assert "propagateStyleFields" not in sent[-1]
    assert main([*cmd, '{"87":{"add":[{"coords":[12,2,10,9]}]}}']) == 2
    assert len(sent) == 4


def test_lettered_review_uses_source_region_without_ocr():
    from saber_cli.review import page_summary

    bubble = _review_bubble(2)
    bubble["payload"]["originalText"] = ""
    doc = dict(pageId="p", documentRevision=3, bubbles=[bubble])
    layers = [dict(bubbleId="b2", visible=True, bounds=[8, 4, 9, 10])]
    assert page_summary(doc, "a", layers)["bubbles"][0]["centerDelta"] == {"x": 3.5, "y": -5}


def test_chapter_text_import_previews_before_writing_and_respects_current_order(contract, tmp_path, capsys, monkeypatch):
    export = tmp_path / "draft.json"
    export.write_text("{}", encoding="utf8")
    edited = {"pageId": "pA", "status": "match", "issues": [], "baseDocumentRevision": 6,
              "changes": [{"fields": {"translatedText": "新稿"}}]}
    conflict = {"pageId": "pB", "status": "conflict", "issues": ["revision_conflict"], "changes": []}
    edited_page = {"id": "pA", "ordinal": 2}
    submitted = []

    def handle(request):
        if request.method == "GET":
            assert request.url.path.endswith("/review")
            return httpx.Response(200, json={"items": [{"page": {"id": "pB", "ordinal": 1}},
                                                      {"page": edited_page}]})
        if request.url.path.endswith("/preview"):
            assert b'name="file"' in request.content
            return httpx.Response(200, json={"chapterId": "c", "pages": [edited, conflict]})
        assert request.url.path.endswith("/commit") and request.headers["Idempotency-Key"]
        submitted.append(json.loads(request.content))
        return httpx.Response(202, json={"jobIds": ["j"]})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "chapters", "import-text", "c", str(export)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["conflicts"][0]["page"] == 1 and result["changes"][0]["page"] == 2
    assert main([*args, "--apply"]) == 1
    assert main([*args, "--apply", "--pages", "3"]) == 2
    assert not submitted
    assert main([*args, "--apply", "--pages", "2"]) == 0
    assert submitted == [{"confirmedPages": [edited]}]
    capsys.readouterr()
    edited_page["isImageTranslation"] = True
    assert main([*args, "--apply", "--pages", "2"]) == 1
    assert "image_translation" in capsys.readouterr().out
    assert len(submitted) == 1


def test_revise_maps_review_numbers_and_checks_every_page_before_writing(contract, tmp_path, capsys, monkeypatch):
    index = tmp_path / "0001.json"
    index.write_text(json.dumps(dict(page=1, pageId="A", documentRevision=2, bubbles=[
        dict(n=1, bubbleId="last", translatedText="old"),
        dict(n=2, bubbleId="first", translatedText="hello", textColor="#000000"),
    ])), encoding="utf-8")
    (tmp_path / "0002.json").write_text(json.dumps(dict(page=2, pageId="B", documentRevision=4,
        bubbles=[dict(n=1, bubbleId="b", translatedText="ok")])), encoding="utf-8")
    a = dict(id="A", ordinal=1, documentRevision=2)
    b = dict(id="B", ordinal=2, documentRevision=4)
    sent = []

    def handle(request):
        if request.method == "GET":
            assert request.url.path.endswith("/chapters/c/review")
            return httpx.Response(200, json={"items": [{"page": b}, {"page": a}]})
        assert request.method == "PATCH" and request.headers["Idempotency-Key"]
        sent.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/B/document"):
            return httpx.Response(409, json={"error": {"code": "revision_conflict", "message": "changed"}})
        return httpx.Response(200, json={"document": {"documentRevision": 3}})

    _mock_cli(monkeypatch, contract, handle)

    def apply(changes, code):
        assert main(["--json", "chapters", "revise", "c", "--review", str(tmp_path),
                     "--input", json.dumps(changes)]) == code
        return json.loads(capsys.readouterr().out)

    aligned = {"translatedText": "new\ntext", "coords": [10, 12, 55, 61],
               "inlineAlign": "center", "blockAlign": "center-center"}
    edits = {"1": {"1": aligned, "2": {"textColor": "#eeeeee"}}, "2": {"1": "done"}}
    for bad in ({"documentRevision": 5}, {"id": "other"}):
        b.update(bad)
        assert apply(edits, 1)["error"]["code"] == "revision_conflict"
        b.update(id="B", documentRevision=4)
    b.update(isImageTranslation=True)
    apply(edits, 2)
    b.update(isImageTranslation=False)
    for invalid in ({"1": {"1": {"unknown": "change"}}},
                    {"1": {"1": "new"}, "2": {"readingOrder": [2]}},
                    {"1": {"readingOrder": [1, 1]}}, {"1": {"readingOrder": [2]}},
                    {"1": {"readingOrder": "21"}},
                    {"1": {"2": {"op": "delete"}, "readingOrder": [2, 1]}},
                    {"3": {"1": "unknown page"}}, {"1": {"1": "new"}, "2": {"2": "unknown bubble"}}):
        assert apply(invalid, 2)["error"]["code"] == "invalid_arguments"
    assert apply({"2": {"1": "ok"}}, 0)["data"]["saved"] == []
    assert apply({"1": {"2": {"rotationAngle": 0, "position": {"x": 0, "y": 0}}}}, 0)["data"]["saved"] == []
    assert apply({"1": {"readingOrder": [1, 2]}}, 0)["data"]["saved"] == []
    assert not sent
    result = apply(edits, 1)["error"]
    assert result["code"] == "revision_conflict" and result["details"]["page"] == 2
    assert result["details"]["saved"] == [{"page": 1, "documentRevision": 3, "bubbles": 2}]
    assert len(sent) == 2 and sent[0][0].endswith("/A/document")
    assert sent[0][1]["baseRevision"] == 2 and sent[1][1]["baseRevision"] == 4
    patches = sent[0][1]["mutations"]
    assert len({m["clientMutationId"] for m in patches}) == 2
    assert [(m["bubbleId"], m["fields"]) for m in patches] == [
        ("last", aligned), ("first", {"textColor": "#eeeeee"}),
    ]
    apply({"1": {"readingOrder": [2, 1]}}, 0)
    assert sent[-1][1] == {"baseRevision": 2, "mutations": [], "readingOrder": ["first", "last"]}
    apply({"1": {"readingOrder": [2, 1], "1": "new"}}, 0)
    assert sent[-1][1]["readingOrder"] == ["first", "last"]
    assert sent[-1][1]["mutations"][0]["bubbleId"] == "last"
    apply({"1": {"2": {"op": "delete"}, "readingOrder": [1]}}, 0)
    assert "readingOrder" not in sent[-1][1]
    deleted = apply({"1": {"2": {"op": "delete"}}}, 0)
    assert deleted["data"]["saved"][0]["bubbles"] == 1
    assert sent[-1][1]["mutations"] == [{"op": "delete", "bubbleId": "first", "clientMutationId": "review-2"}]
    index.write_text('{"page":1,"bubbles":2}\n', encoding="utf-8")
    assert apply(edits, 2)["error"]["code"] == "invalid_arguments"
    assert apply({"2": {"1": "ok"}}, 0)["data"]["saved"] == []


def test_export_check_compares_final_pixels_in_order_independent_of_proof_scale(tmp_path, capsys):
    from zipfile import ZipFile
    from PIL import Image
    from reportlab.pdfgen import canvas
    from saber_cli.review import rendered_pixels

    approved = tmp_path / "approved"
    approved.mkdir()
    images = []
    for n, color in enumerate(("red", "blue"), 1):
        path = tmp_path / f"page-{n}.png"
        images.append(path)
        with Image.new("RGB", (120, 100), color) as im:
            im.save(path)
            row = {"page": n, "chapterPageCount": 2, "rendered": rendered_pixels(*im.size, im.tobytes())}
            (approved / f"{n:04d}.json").write_text(json.dumps(row), encoding="utf-8")

    def check(file, *args):
        assert main(["--json", "export", "check", str(file), "--review", str(approved), *args]) == 0
        return json.loads(capsys.readouterr().out)["data"]["differentPages"]

    path = tmp_path / "pages.pdf"
    pdf = canvas.Canvas(str(path), pagesize=(120, 100))
    for i, image in enumerate(images):
        pdf.drawImage(str(image), 0, 0, 120, 100)
        if i:
            pdf.rect(0, 0, 8, 8, fill=1)
        pdf.showPage()
    pdf.save()
    assert check(path, "--output", str(tmp_path / "proof"), "--max-side", "30") == [2]
    package = tmp_path / "pages.zip"
    for order, different in (((1, 2), []), ((2, 1), [1, 2]), ((1,), [2]), ((1, 2, 1), [3])):
        with ZipFile(package, "w") as archive:
            for i, index in enumerate(order):
                archive.write(images[index - 1], f"nested/{i}.png")
        assert check(package, "--output", str(tmp_path / str(order))) == different
        assert (tmp_path / str(order) / "0001.png").is_file()

    # A partial proof and a truncated export can match each other perfectly.
    (approved / "0002.json").unlink()
    with ZipFile(package, "w") as archive:
        archive.write(images[0], "first.png")
    assert main(["--json", "export", "check", str(package), "--review", str(approved)]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_arguments"


def test_cli_verify_archive_in_file_order_and_reject_non_images(tmp_path, capsys):
    from zipfile import ZipFile

    image = _png(13, 7, "red").content
    archive = tmp_path / "out.zip"
    with ZipFile(archive, "w") as pack:
        pack.writestr("b.png", image)
        pack.writestr("a.png", image)
    args = ["--json", "export", "check", str(archive)]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["count"] == 2
    assert [item["file"] for item in data["pages"]] == ["b.png", "a.png"]
    assert data["pages"][0]["width"] == 13
    with ZipFile(archive, "a") as pack:
        pack.writestr("broken.png", b"not an image")
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_export"


def test_export_check_reads_until_crc_even_after_the_image_ends(tmp_path, capsys):
    from zipfile import ZipFile

    archive = tmp_path / "damaged.cbz"
    with ZipFile(archive, "w") as pack:
        pack.writestr("page.png", _png(8, 8, "red").content + b"x" * 65536 + b"trailer")
    archive.write_bytes(archive.read_bytes().replace(b"trailer", b"changed"))
    assert main(["--json", "export", "check", str(archive)]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_export"


def test_font_lookup_accepts_page_style_id_and_display_name(contract, monkeypatch, capsys):
    font = {"id": "font-a", "displayName": "Sans 黑体", "isDefault": True}
    other = {"id": "font-b", "displayName": "Serif 宋体", "isDefault": False}
    _mock_cli(monkeypatch, contract, lambda _: httpx.Response(200, json={"items": [font, other]}))
    for query, expected in [("font-a", [font]), ("sANS", [font]), ("font", []), ("体", [font, other])]:
        assert main(["--json", "fonts", "list", "--filter", query]) == 0
        assert json.loads(capsys.readouterr().out)["data"]["items"] == expected


def test_font_preview_writes_only_valid_candidates(contract, tmp_path, monkeypatch, capsys):
    import base64

    png = _png(50, 20, "green").content

    def handle(request):
        assert json.loads(request.content) == {"text": "风"}
        return httpx.Response(200, json={"items": [
            {"fontId": "a", "name": "one", "problem": "missing"},
            {"fontId": "b", "name": "../x", "png": base64.b64encode(png).decode()},
        ]})

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "字体"
    assert main(["--json", "fonts", "preview", "job", "--text", "风", "--output", str(out)]) == 0
    items = json.loads(capsys.readouterr().out)["data"]["items"]
    assert items[0]["problem"] == "missing" and "file" not in items[0]
    assert items[1] == {"fontId": "b", "name": "../x", "file": "2.png"}
    assert (out / "2.png").read_bytes() == png and not (tmp_path / "x").exists()


def test_brief_wait_keeps_artifact_and_counts(contract, monkeypatch, capsys):
    job = dict(jobId="j", kind="export", status="completed", counts={"completed": 3},
               progress={"executionMode": "parallel", "pools": [{"kind": "save"}]},
               artifacts=[{"assetId": "file"}], items=[{"pageId": "p"}], recentEvents=[{}])
    _mock_cli(monkeypatch, contract, lambda _: httpx.Response(200, json=job))
    for name in ("status", "wait"):
        assert main(["--json", "jobs", name, "j", "--brief"]) == 0
        captured = capsys.readouterr()
        result = json.loads(captured.out)["data"]
        assert not captured.err
        assert result["counts"] == job["counts"] and result["artifacts"] == job["artifacts"]
        assert result["progress"] == {"executionMode": "parallel"}
        assert "items" not in result and "recentEvents" not in result
    job["status"] = "failed"
    assert main(["--json", "jobs", "wait", "j", "--brief"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "job_failed"


def test_layer_cli_uses_one_contract_for_preview_and_commit(contract, tmp_path, capsys, monkeypatch):
    payload = {"baseRevision": 2, "edits": [{"op": "move", "layerId": 3, "dx": 6, "dy": -2}]}
    body = tmp_path / "changes.json"
    body.write_text(json.dumps(payload), encoding="utf-8")
    preview = tmp_path / "preview.png"

    def handle(request):
        assert request.url.path.startswith("/api/v2/pages/p/layers")
        if request.method == "GET":
            return httpx.Response(200, json={"layers": [{"id": 3}]})
        assert json.loads(request.content) == payload
        if request.method == "POST":
            assert request.url.path.endswith("/preview") and "Idempotency-Key" not in request.headers
            return httpx.Response(200, content=b"preview", headers={"Content-Type": "image/png"})
        assert request.method == "PATCH" and request.headers["Idempotency-Key"] == "save"
        return httpx.Response(200, json={"document": {"documentRevision": 3}})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "ops", "describe", "updatePageLayers", "--request-only"]) == 0
    result = json.loads(capsys.readouterr().out)["data"]
    assert "requestBody" in result and "responses" not in result
    assert main(["--json", "pages", "layers", "p"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["layers"][0]["id"] == 3
    assert main(["--json", "pages", "preview", "p", "--input", str(body), "--output", str(preview)]) == 0
    assert preview.read_bytes() == b"preview"
    capsys.readouterr()
    assert main(["--json", "pages", "edit-layers", "p", "--input", str(body), "--idempotency-key", "save"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["document"]["documentRevision"] == 3


def test_compare_preview_places_the_matching_source_crop_beside_the_draft(contract, monkeypatch, capsys, tmp_path):
    from io import BytesIO
    from PIL import Image

    payload = {"baseRevision": 5, "edits": [{"op": "move", "layerId": 3, "dx": 6, "dy": -2}]}
    source = BytesIO()
    with Image.new("RGB", (60, 80), "white") as image:
        image.paste("blue", (12, 23, 52, 73))
        image.save(source, "PNG")

    def handle(request):
        if request.url.path.endswith("/assets/a"):
            return httpx.Response(200, content=source.getvalue(), headers={"Content-Type": "image/png"})
        if request.url.path.endswith("/layers/preview"):
            assert request.method == "POST" and dict(request.url.params) == {"region": "12,23,40,50"}
            assert json.loads(request.content) == payload
            return _png(40, 50, "red")
        assert request.method == "GET"
        return httpx.Response(200, json=dict(documentRevision=5, sourceUrl="/assets/a",
                                            renderStatus="stale", renderedRevision=4))

    _mock_cli(monkeypatch, contract, handle)
    out = tmp_path / "proof.png"
    body = tmp_path / "edits.json"
    body.write_text(json.dumps(payload), encoding="utf-8")
    args = ["--json", "pages", "preview", "p", "--compare", "--output", str(out)]
    assert main(args) == 2
    args += ["--region", "12", "23", "40", "50"]
    assert main(args + ["--layer", "3"]) == 2
    assert main(args + ["--selection"]) == 2
    assert main(args + ["--revision", "4"]) == 1
    assert not out.exists()
    capsys.readouterr()
    assert main(args + ["--input", str(body)]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["views"] == ["source", "preview"] and data["documentRevision"] == 5
    with Image.open(out) as proof:
        assert proof.size == (80, 50)
        assert proof.getpixel((0, 0)) == proof.getpixel((39, 49)) == (0, 0, 255)
        assert proof.getpixel((40, 0)) == proof.getpixel((79, 49)) == (255, 0, 0)
    assert main(args + ["--input", str(body)]) == 2


@pytest.mark.parametrize("command", ["get", "layers"])
def test_page_inspection_summary_and_full_download(contract, monkeypatch, tmp_path, capsys, command):
    page = dict(pageId="p", documentRevision=12)
    if command == "layers":
        page["layers"] = [dict(id=4, kind="Type", bubbleId="b", bounds=[1, 2, 7, 8], effects=[{"kind": "stroke"}])]
    else:
        page.update(bubbles=[], pageStyleDefaults={"fontSize": 24})
    _mock_cli(monkeypatch, contract, lambda request: httpx.Response(200, json=page))
    args = ["--json", "pages", command, "p"]
    assert main(args + ["--brief"]) == 0
    brief = json.loads(capsys.readouterr().out)["data"]
    assert brief["documentRevision"] == 12
    if command == "layers":
        assert brief["layers"] == [dict(id=4, kind="Type", bubbleId="b", bounds=[1, 2, 7, 8])]
    else:
        assert brief["bubbles"] == [] and "pageStyleDefaults" not in brief
    output = tmp_path / "page.json"
    assert main(args + ["--output", str(output)]) == 0
    assert json.loads(output.read_bytes()) == page


def test_layer_cli_discovery_and_region_preview(contract, monkeypatch, capsys, tmp_path):
    def handle(request):
        if request.url.path.endswith("/layer-commands"):
            assert request.url.params == httpx.QueryParams(layerId=7)
            return httpx.Response(200, json={"commands": [
                {"command": "type.warpText", "params": "bend", "enabled": True},
                {"command": "select.rect", "params": "width", "enabled": True},
            ]})
        assert request.url.path.endswith("/layers/preview")
        assert dict(request.url.params) == {"region": "2,3,40,50", "layerId": "7"}
        assert json.loads(request.content) == {"baseRevision": 5, "edits": []}
        return httpx.Response(200, content=b"region", headers={"Content-Type": "image/png"})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "pages", "commands", "p", "--layer", "7", "--filter", "warp"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["commands"] == [
        {"command": "type.warpText", "params": "bend", "enabled": True}]
    path = tmp_path / "preview.png"
    assert main(["--json", "pages", "preview", "p", "--revision", "5", "--layer", "7",
                 "--region", "2", "3", "40", "50", "--output", str(path)]) == 0
    assert path.read_bytes() == b"region"


def test_layer_preview_and_apply_upload_the_same_artwork(contract, monkeypatch, tmp_path):
    artwork = tmp_path / "logo.png"
    artwork.write_bytes(b"logo bytes")
    edits = tmp_path / "graphic.json"
    edits.write_text('{"baseRevision":5,"edits":[{"op":"place"}]}', encoding="utf-8")
    args = ["p", "--input", str(edits), "--image", str(artwork)]

    def handle(request):
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b'name="image"; filename="logo.png"' in request.content
        assert b'logo bytes' in request.content and b'[{"op":"place"}]' in request.content
        if request.method == "POST":
            assert request.url.path.endswith("/layers/preview")
            return httpx.Response(200, content=b"preview", headers={"Content-Type": "image/png"})
        assert request.method == "PATCH" and request.headers["Idempotency-Key"]
        return httpx.Response(200, json={"document": {"documentRevision": 6}})

    _mock_cli(monkeypatch, contract, handle)
    assert main(["--json", "pages", "preview", *args, "--output", str(tmp_path / "draft.png")]) == 0
    assert main(["--json", "pages", "edit-layers", *args]) == 0


def test_page_checkpoint_round_trips_one_atomic_download(contract, monkeypatch, tmp_path, capsys):
    restored = []

    def handle(request):
        assert request.url.path.endswith("/editor-document")
        assert request.url.params["checkpoint"] == "1"
        if request.method == "PUT":
            restored.append(request.content)
            return httpx.Response(200, json={"document": {"documentRevision": 12}})
        return httpx.Response(200, content=b"page backup", headers={"X-Document-Revision": "8", "Content-Type": "application/zip"})

    _mock_cli(monkeypatch, contract, handle)
    checkpoint = tmp_path / "undo.zip"
    backup = ["--json", "pages", "checkpoint", "p", "--output", str(checkpoint)]
    apply = ["--json", "pages", "restore", "p", str(checkpoint), "--revision", "11"]
    assert main(backup) == 0
    assert json.loads(capsys.readouterr().out)["data"]["documentRevision"] == 8
    assert checkpoint.read_bytes() == b"page backup"
    assert main(apply) == 0
    assert len(restored) == 1 and b"page backup" in restored[0]
    assert b'name="snapshot"' not in restored[0]
    assert b'name="baseRevision"\r\n\r\n11' in restored[0]


def test_page_repair_can_wait_for_its_own_result(contract, monkeypatch, capsys, tmp_path):
    mask = tmp_path / "mask.png"
    mask.write_bytes(_png(8, 8, "white").content)
    requests = []

    def handle(request):
        requests.append(request.url.path)
        if request.url.path.endswith("/layers/preview"):
            assert request.url.params["selection"] == "1"
            return _png(8, 8, "white")
        if request.url.path.endswith("/repairs"):
            assert request.method == "POST" and mask.read_bytes() in request.content
            return httpx.Response(202, json={"operationId": "r", "status": "pending"})
        assert request.method == "GET" and request.url.path == "/api/v2/operations/r"
        return httpx.Response(200, json={"operationId": "r", "status": "completed", "result": {"documentRevision": 9}})

    _mock_cli(monkeypatch, contract, handle)
    args = ["--json", "pages", "repair", "p", "--revision", "8", "--method", "lama_manga"]
    assert main(args + ["--mask", str(mask), "--wait", "0"]) == 2
    assert not requests
    capsys.readouterr()
    assert main(args + ["--mask", str(mask)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["status"] == "pending"
    assert requests == ["/api/v2/pages/p/repairs"]
    requests.clear()
    assert main(args + ["--region", "0", "0", "8", "8", "--wait", "60"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["result"]["documentRevision"] == 9
    assert requests == ["/api/v2/pages/p/layers/preview", "/api/v2/pages/p/repairs", "/api/v2/operations/r"]


def test_repair_timeout_reports_the_original_operation_without_resubmitting(contract, monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace

    mask = tmp_path / "mask.png"
    mask.write_bytes(_png(2, 2, "white").content)
    calls = []

    def handle(request):
        calls.append(request.method)
        return httpx.Response(200, json={"operationId": "r", "status": "running"})

    _mock_cli(monkeypatch, contract, handle)
    monkeypatch.setattr("saber_cli.cli.time", SimpleNamespace(monotonic=iter([0, 2]).__next__))
    assert main(["--json", "pages", "repair", "p", "--revision", "2", "--method", "restore_source",
                 "--mask", str(mask), "--wait", "1"]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "wait_timeout" and error["details"]["operation_id"] == "r"
    assert calls == ["POST", "GET"]


@pytest.mark.parametrize("group,path,status", [
    ("jobs", "jobs", "completed_with_errors"), ("ops", "operations", "completed"), ("ops", "operations", "failed"),
])
def test_wait_polls_only_the_accepted_resource(contract, monkeypatch, capsys, group, path, status):
    states = iter(["running", status])

    def handle(request):
        assert request.method == "GET"
        assert request.url.path == f"/api/v2/{path}/accepted"
        return httpx.Response(200, json={"status": next(states)})

    _mock_cli(monkeypatch, contract, handle)
    monkeypatch.setattr("saber_cli.cli.time.sleep", lambda _: None)
    assert main(["--json", group, "wait", "accepted", "--timeout", "5"]) == (0 if status == "completed" else 1)
    result = json.loads(capsys.readouterr().out)
    if status == "completed":
        assert result["data"]["status"] == status
    else:
        assert result["error"]["details"]["status"] == status


@pytest.mark.parametrize("command,endpoint", [("retry-all", "retry"), ("retry-failed", "retry-failed")])
def test_job_retry_scope_is_explicit(contract, monkeypatch, capsys, command, endpoint):
    def handle(request):
        assert request.method == "POST" and request.url.path == f"/api/v2/jobs/origin/{endpoint}"
        assert request.headers["Idempotency-Key"] == "retry-request"
        assert json.loads(request.content) == {"strategy": "original"}
        return httpx.Response(202, json={"jobIds": ["new"]})

    _mock_cli(monkeypatch, contract, handle)
    monkeypatch.setattr("sys.stdin", StringIO('{"strategy":"original"}'))
    assert main(["--json", "jobs", command, "origin", "--input", "-", "--idempotency-key", "retry-request"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["jobIds"] == ["new"]
