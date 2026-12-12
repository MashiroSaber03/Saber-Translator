import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
import yaml

from saber_cli.cli import main
from saber_cli.client import CommandError, SaberClient


@pytest.fixture(scope="module")
def contract():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "openapi" / "v2.yaml").read_text("utf-8"))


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


@pytest.mark.parametrize("operation", ["getSettings", "saveSettingsTransaction"])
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

    def handle(request):
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        return httpx.Response(200, json={"credentials": [
            {**metadata, "secret": {"api_key": "fixture-key", "headers": {"Cookie": "fixture-cookie"}}}
        ], "providerSettings": [*providers, ordinary]})

    with SaberClient("http://127.0.0.1:5000", transport=httpx.MockTransport(handle)) as client:
        assert client.call(operation) == expected
        destination = tmp_path / "settings.json"
        client.call(operation, output=destination)
        assert json.loads(destination.read_text("utf-8")) == expected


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
        if request.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=contract)
        return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream; charset=utf-8"})

    monkeypatch.setattr("saber_cli.cli.SaberClient", lambda origin, **kwargs: SaberClient(
        origin, transport=httpx.MockTransport(handle), load_session=False,
    ))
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
