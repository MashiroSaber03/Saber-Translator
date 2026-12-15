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
    entry = (skill / "SKILL.md").read_text("utf-8")
    guides = set((skill / "references").glob("*.md"))
    assert guides == {skill / ref for ref in re.findall(r"\]\((references/[^)]+\.md)\)", entry)}
    operations = {op["operationId"] for path in contract["paths"].values()
                  for op in path.values() if isinstance(op, dict) and "operationId" in op}
    for guide in guides:
        text = guide.read_text("utf-8")
        for link in re.findall(r"\]\(([^)]+\.md)\)", text):
            assert (guide.parent / link).is_file(), (guide, link)
        for name in re.findall(r"ops (?:call|describe) (\w+)", text):
            assert name in operations, (guide, name)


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


def test_json_argument_errors_are_machine_readable(capsys):
    assert main(["--json", "ops", "call"]) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
    assert output["error"]["code"] == "invalid_arguments"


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


def test_page_image_waits_for_the_reviewed_revision(contract, tmp_path, capsys, monkeypatch):
    page = dict(documentRevision=5, renderedRevision=4, renderStatus="rendering", translatedUrl="/api/v2/assets/old")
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
    assert downloads == [] and not file.exists()
    page.update(renderStatus="stale")
    monkeypatch.setattr("saber_cli.cli.time.sleep", lambda _: page.update(
        renderStatus="ready", renderedRevision=5, translatedUrl="/api/v2/assets/current"))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["data"]["assetId"] == "current"
    assert downloads == ["/api/v2/assets/current"] and file.read_bytes() == b"render"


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
