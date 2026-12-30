"""Saber HTTP contract, streaming transfers and same-origin login sessions."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import quote
from uuid import uuid4

import httpx


SESSION_COOKIE = "saber_session"
HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


class CommandError(Exception):
    def __init__(self, code: str, message: str, *, details=None, exit_code=1):
        super().__init__(message)
        self.code = code
        self.details = details
        self.exit_code = exit_code

    def result(self) -> dict:
        error = {"code": self.code, "message": str(self)}
        if self.details is not None:
            error["details"] = self.details
        return {"ok": False, "error": error}


def usage(message: str):
    raise CommandError("invalid_arguments", message, exit_code=2)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _api_error(response: httpx.Response) -> CommandError:
    response.read()
    try:
        error = response.json()["error"]
        message = error["message"]
        code = error["code"]
        if isinstance(message, str) and isinstance(code, str):
            details = {key: value for key, value in error.items() if key not in {"code", "message"}}
            return CommandError(code, message, details={"status": response.status_code, **details})
    except (ValueError, KeyError, TypeError):
        pass
    return CommandError("http_error", f"Saber returned HTTP {response.status_code}.",
                        details={"status": response.status_code})


def _strip_settings_secrets(document: dict) -> None:
    # Keep credential handles, revisions and hasKey for the agent.
    for credential in document.get("credentials", []):
        credential.pop("secret", None)
    # Public upgrades retain the legacy second credential in modelName only
    # for browser key migration. It is not a model identifier.
    for row in document.get("providerSettings", []):
        payload = row.get("payload")
        if payload and not payload.get("onlineModelId") and row["provider"] in {"baidu_translate", "youdao_translate"}:
            payload.pop("modelName", None)


def _read_events(response: httpx.Response, output=None) -> dict:
    # POST answers terminate with done. GET subscriptions can end at any cursor.
    answer = response.request.method == "POST"
    count = 0
    event = ""
    data = []
    for line in response.iter_lines():
        if output is not None:
            output.write((line + "\n").encode("utf-8"))
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                event = value.strip()
            elif field == "data":
                data.append(value.removeprefix(" "))
            continue
        if answer and event == "error":
            try:
                error = json.loads("\n".join(data))
            except ValueError:
                error = None
            if isinstance(error, dict) and error.get("message"):
                raise CommandError(error.get("code") or "stream_error", error["message"])
            raise CommandError("stream_error", "Saber could not complete the answer.")
        if data:
            count += 1
            if output is None:
                print("\n".join(data), file=sys.stderr, flush=True)
        if answer and event == "done":
            return {"events": count}
        event = ""
        data.clear()
    if answer:
        raise CommandError("stream_incomplete", "The answer ended before Saber sent the done event.")
    return {"events": count}


@contextmanager
def staging_directory(parent: Path):
    # Windows agents need the inherited workspace ACL. tempfile may retry
    # a denied mkdir as a name collision instead of reporting the bad path.
    folder = parent / f".saber-{uuid4().hex}"
    folder.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


def check_output_path(destination: Path, *, overwrite: bool) -> None:
    if destination.exists() and (not overwrite or destination.is_dir()):
        usage(f"Output already exists: {destination}. Choose a new path.")


@contextmanager
def staged_output(destination: Path, *, overwrite: bool = False):
    """Publish a complete file or directory on the destination filesystem."""
    check_output_path(destination, overwrite=overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(destination.parent) as staging:
        temporary = staging / "output"
        yield temporary
        if overwrite:
            temporary.replace(destination)
        elif os.name == "nt" or temporary.is_dir():
            temporary.rename(destination)
        else:
            os.link(temporary, destination)


def _download(response: httpx.Response, destination: Path, temporary: Path) -> dict:
    with temporary.open("wb") as handle:
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            _read_events(response, handle)
        else:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                handle.write(chunk)
        size = handle.tell()
    result = {
        "path": str(destination),
        "bytes": size,
        "contentType": response.headers.get("content-type", ""),
    }
    if revision := response.headers.get("X-Document-Revision"):
        result["revision"] = int(revision)
    return result


@dataclass(frozen=True, slots=True)
class Operation:
    id: str
    method: str
    template: str
    contract: dict
    parameters: tuple[dict, ...]

    def summary(self) -> dict:
        return {"operationId": self.id, "method": self.method, "path": self.template,
                "tags": self.contract.get("tags", [])}

    @property
    def query_names(self) -> set[str]:
        return {item["name"] for item in self.parameters if item.get("in") == "query"}

    def target(self, arguments: dict) -> tuple[str, dict]:
        path = self.template
        names = re.findall(r"\{([^}]+)\}", path)
        for name in names:
            value = arguments.get(name)
            if not isinstance(value, (str, int)) or isinstance(value, bool) or str(value) in {"", ".", ".."}:
                usage(f"{self.id} requires the path parameter {name}.")
            path = path.replace("{" + name + "}", quote(str(value), safe=""))
        query = {key: value for key, value in arguments.items() if key not in names}
        if unexpected := sorted(query.keys() - self.query_names):
            usage(f"Unknown query parameters for {self.id}: {', '.join(unexpected)}.")
        return path, query

    @property
    def idempotent(self) -> bool:
        return any(item.get("in") == "header" and item.get("name", "").lower() == "idempotency-key"
                   for item in self.parameters)


class SaberClient:
    def __init__(self, server: str, *, transport=None, load_session=True):
        try:
            url = httpx.URL(server)
        except httpx.InvalidURL as error:
            raise CommandError("invalid_arguments", "Provide a valid Saber server URL.", exit_code=2) from error
        if (url.scheme not in {"http", "https"} or not url.host or url.userinfo
                or url.path != "/" or url.query or url.fragment):
            usage("--server must be an HTTP(S) origin such as http://127.0.0.1:5000.")
        self.origin = str(url).rstrip("/")
        config = Path(os.environ.get("SABER_CLI_CONFIG_DIR") or Path.home() / ".saber-cli")
        self.session_file = config / f"{sha256(self.origin.encode()).hexdigest()}.json"
        self.http = httpx.Client(base_url=self.origin, timeout=httpx.Timeout(60, connect=10),
                                 transport=transport)
        self._spec = None
        self._operations = None
        if load_session and url.scheme == "https" and self.session_file.is_file():
            try:
                state = json.loads(self.session_file.read_text("utf-8"))
                self.http.cookies.set(SESSION_COOKIE, state["session"])
                self.http.headers["X-CSRF-Token"] = state["csrfToken"]
            except (OSError, ValueError, KeyError, TypeError):
                self.http.close()
                raise CommandError("session_invalid", "The CLI login is invalid. Sign in again.")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.http.close()

    def _save_login(self, session: str, csrf: str) -> None:
        self.session_file.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with staged_output(self.session_file, overwrite=True) as temporary:
            temporary.touch(mode=0o600)
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump({"session": session, "csrfToken": csrf}, handle)

    def login(self, username: str, password: str) -> dict:
        if not self.origin.startswith("https://"):
            usage("For account login use the Saber deployment's HTTPS address.")
        self.http.cookies.clear()
        self.http.headers.pop("X-CSRF-Token", None)
        result = self.request("POST", "/auth/login", body={"username": username, "password": password})
        session = self.http.cookies.get(SESSION_COOKIE)
        csrf = result.pop("csrfToken", None)
        if not session or not csrf:
            raise CommandError("session_invalid", "Saber did not return a login session.")
        self._save_login(session, csrf)
        self.http.headers["X-CSRF-Token"] = csrf
        return result

    def logout(self) -> dict:
        result = self.request("POST", "/auth/logout")
        self.session_file.unlink(missing_ok=True)
        self.http.cookies.clear()
        self.http.headers.pop("X-CSRF-Token", None)
        return result

    def request(
        self, method: str, path: str, *, query=None, body=None, files=None, multipart=False,
        headers=None, key=None, output=None, overwrite=False,
    ):
        headers = dict(headers or {})
        if key:
            headers["Idempotency-Key"] = key
        attempts = 2 if method == "GET" or key else 1
        for attempt in range(attempts):
            response_started = False
            try:
                with ExitStack() as stack:
                    if output is not None:
                        # Reserve the local output before a request can change the project.
                        output = output.expanduser().absolute()
                        temporary = stack.enter_context(staged_output(output, overwrite=overwrite))
                        temporary.touch(mode=0o600)
                    uploads = {
                        name: (file_path.name, stack.enter_context(file_path.open("rb")))
                        for name, file_path in (files or {}).items()
                    }
                    if uploads or multipart:
                        data = {name: value if isinstance(value, str) else _json(value)
                                for name, value in (body or {}).items()}
                        # A bubble repair has only form fields, but shares the multipart mask endpoint.
                        arguments = ({"data": data, "files": uploads} if uploads else
                                     {"files": {name: (None, value) for name, value in data.items()}})
                    else:
                        arguments = {"json": body}
                    with self.http.stream(method, "/api/v2" + path, params=query,
                                          headers=headers, **arguments) as response:
                        response_started = True
                        if not response.is_success:
                            raise _api_error(response)
                        settings = path in {"/settings", "/settings/transactions", "/translation/bootstrap"}
                        if output is not None and not settings:
                            return _download(response, output, temporary)
                        if response.status_code == 204:
                            return None
                        content_type = response.headers.get("content-type", "")
                        if "json" in content_type:
                            response.read()
                            try:
                                document = response.json()
                            except ValueError as error:
                                raise CommandError("invalid_response", "Saber returned invalid JSON.") from error
                            if settings:
                                _strip_settings_secrets(document["settings"] if path == "/translation/bootstrap" else document)
                                if output is not None:
                                    return _download(httpx.Response(200, json=document), output, temporary)
                            return document
                        if content_type.startswith("text/event-stream"):
                            return _read_events(response)
                        raise CommandError("output_required", "This operation returns a file. Set --output.")
            except httpx.TransportError as error:
                if not response_started and attempt + 1 < attempts:
                    continue
                code = "request_unknown" if method != "GET" and not isinstance(error, httpx.ConnectError) else "network_error"
                raise CommandError(
                    code,
                    f"Communication with Saber failed ({type(error).__name__}).",
                    details={"idempotencyKey": key} if key else None,
                ) from error

    @property
    def spec(self) -> dict:
        if self._spec is None:
            self._spec = self.request("GET", "/openapi.json")
        return self._spec

    def reference(self, value: dict) -> dict:
        if "$ref" not in value:
            return value
        result = self.spec
        for component in value["$ref"].removeprefix("#/").split("/"):
            result = result[component]
        return result

    @property
    def operations(self) -> dict[str, Operation]:
        if self._operations is None:
            self._operations = {}
            for path, item in self.spec["paths"].items():
                # Extension pairing and authentication have their own client entry points.
                if path.startswith(("/browser-extension/", "/auth/")):
                    continue
                for method, contract in item.items():
                    if method not in HTTP_METHODS or "operationId" not in contract:
                        continue
                    parameters = (*item.get("parameters", ()), *contract.get("parameters", ()))
                    operation = Operation(contract["operationId"], method.upper(), path, contract,
                                          tuple(self.reference(value) for value in parameters))
                    self._operations[operation.id] = operation
        return self._operations

    def operation(self, operation_id: str) -> Operation:
        try:
            return self.operations[operation_id]
        except KeyError as error:
            raise CommandError("operation_unavailable", f"Saber does not expose {operation_id}. "
                               "Check the name or update and restart the Saber backend, not just the Skill.") from error

    def describe(self, operation_id: str, *, request_only=False) -> dict:
        operation = self.operation(operation_id)
        contract = {"parameters": operation.parameters}
        for name in ("summary", "description", "requestBody"):
            if name in operation.contract:
                contract[name] = operation.contract[name]
        if not request_only:
            contract["responses"] = operation.contract["responses"]

        def expand(node, ancestors=frozenset()):
            if isinstance(node, list) or isinstance(node, tuple):
                return [expand(item, ancestors) for item in node]
            if isinstance(node, dict):
                if (ref := node.get("$ref")) and ref not in ancestors:
                    return expand(self.reference(node), ancestors | {ref})
                return {key: expand(value, ancestors) for key, value in node.items()}
            return node

        return {**operation.summary(), **expand(contract)}

    def call(self, operation_id: str, *, arguments=None, body=None, files=None,
             headers=None, key=None, output=None, overwrite=False):
        operation = self.operation(operation_id)
        path, query = operation.target(arguments or {})
        allowed_headers = {
            parameter["name"].lower()
            for parameter in operation.parameters
            if parameter.get("in") == "header"
        } - {"idempotency-key"}
        request_headers = {}
        for name, value in (headers or {}).items():
            if name.lower() not in allowed_headers:
                usage(f"{operation_id} does not accept the header {name} through --headers.")
            if not isinstance(value, (int, str)) or isinstance(value, bool):
                usage(f"Header {name} requires an integer or string value.")
            request_headers[name] = str(value)
        if key and not operation.idempotent:
            usage(f"{operation_id} does not accept an idempotency key.")
        if operation.idempotent and key is None:
            key = uuid4().hex
        content = operation.contract.get("requestBody", {}).get("content", {})
        return self.request(operation.method, path, query=query, body=body, files=files,
                            multipart=content.keys() == {"multipart/form-data"},
                            headers=request_headers, key=key, output=output, overwrite=overwrite)
