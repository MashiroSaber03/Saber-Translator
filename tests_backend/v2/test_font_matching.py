"""Exercise native Score contracts, dual profiles and the real job boundary offline."""

from io import BytesIO, StringIO
from contextlib import contextmanager, nullcontext
import base64
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from flask import Flask
import httpx
from PIL import Image, ImageDraw
import pytest
from sqlalchemy import select

from src.backend_v2.auth.ownership import owner_scope
from src.backend_v2.font_matching.config import DOMAIN, GEMINI_DECISIONS
from src.backend_v2.font_matching.decisions import Decision, DecisionError, OnlineDecisions, Question, native_score
from src.backend_v2.font_matching.images import UnsupportedSample, png, reference_views, specimens, trim_reference
from src.backend_v2.font_matching.jobs import FontMatching, ONLINE_STEP, create_font_matching_blueprint
from src.backend_v2.font_matching.ranking import finalize, shortlist
from src.backend_v2.font_matching import valen_runtime
from src.backend_v2.jobs.repository import AttemptFenced
from src.backend_v2.jobs.retry import JobRetryService
from src.backend_v2.jobs.worker_loop import JobWorkerLoop
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.backend_v2.settings.diagnostics import DiagnosticRequestError, ProviderDiagnostics
from src.backend_v2.storage import font_files, platform_repositories
from src.backend_v2.storage.platform_repositories import SettingMutation
from src.backend_v2.storage.schema import job_asset_inputs
from tests_backend.v2.test_editor_render_reuse import small_font_bundle
from tests_backend.v2.test_stage3_jobs import job_platform


def reference_image() -> bytes:
    image = Image.new("RGB", (360, 110), "white")
    draw = ImageDraw.Draw(image)
    draw.line((46, 32, 314, 32), fill="black", width=4)
    draw.line((46, 72, 314, 72), fill="black", width=7)
    return png(image)


def answer(levels: int, *, openai: bool = False) -> dict:
    # Deliberately preserve a continuous native Score and a discrepant mean.
    values = [0.15, 0.40, 0.45] + [0] * (levels - 3)
    return {
        "type": "score", "score": 1.32, "probabilities": (
            [{"value": i, "probability": value} for i, value in enumerate(values)]
            if openai else {str(i): value for i, value in enumerate(values)}
        ),
    }


@pytest.mark.parametrize(("provider", "model", "route"), [
    ("openai", "gpt-6-luna", "/v1/decisions"), ("jev", "jev-1.14.0", "/v1/systemone"),
])
def test_native_score_wire(monkeypatch, provider, model, route):
    requests = []
    image = png(Image.new("RGB", (256, 256), "white"))
    questions = (Question("first", "Compare this specimen", ("none", "some", "high"), image),
                 Question("second", "Compare this other specimen", ("none", "some", "high"), image))
    is_openai = provider == "openai"
    native_answer = answer(3, openai=is_openai)

    def respond(request):
        requests.append(request)
        if request.method == "GET":
            payload = {"data": [{"id": model}, {"id": "other-model"}]} if is_openai else {"models": [{"name": model}]}
        else:
            payload = {"model": model, "usage": {"input_tokens": 180}, "answers": (
                [{"name": q.name, **native_answer} for q in questions]
                if is_openai else {q.name: native_answer for q in questions}
            )}
        return httpx.Response(200, json=payload)

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(respond)))
    adapter = OnlineDecisions(provider, model, "http://localhost/v1", "contract-test")
    assert adapter.models() == [model]
    result = adapter.score((image,), questions, "Reference", lambda: None)
    assert result.usage["input_tokens"] == 180
    record = native_score(result.answers["first"], questions[0], provider)
    assert record["score"] == 1.32 and record["probabilities"]["1"] == 0.40
    request = requests[-1]
    assert request.url.path == route and request.headers["Authorization"] == "Bearer contract-test"
    body = json.loads(request.content)
    if is_openai:
        assert all(q["instructions"][1]["type"] == "input_image" for q in body["questions"])
        assert body["input"][0]["content"][1]["type"] == "input_image"
    else:
        assert record["probabilityMean"] == pytest.approx(1.30)
        assert record["scoreDelta"] == pytest.approx(0.02)
        assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
        assert len(body["assets"]) == 3
        for asset in body["assets"].values():
            with Image.open(BytesIO(base64.b64decode(asset["data_base64"]))) as stored:
                assert stored.size == (280, 280)
                assert png(stored.crop((12, 12, 268, 268))) == image
        assert body["questions"]["first"]["instructions"][1] != body["questions"]["second"]["instructions"][1]


def test_gemini_card_probes_and_matches_through_the_same_native_endpoint(small_font_bundle, job_platform, monkeypatch):
    from tests_backend.v2.online_model_fixture import add_model_card

    engine, queue, _, _, worker_epoch_id = job_platform
    monkeypatch.setattr(platform_repositories, "bundled_font_files", font_files.bundled_font_files)
    service = FontMatching(engine, Path(engine.url.database).parent, resolve_runtime_profile("local"))
    diagnostics = ProviderDiagnostics(service.settings)
    model = "gemini-decision-1"
    key = "test-google-credential"
    provider = GEMINI_DECISIONS
    diagnostics_request = {"provider": provider, "operation": "decision", "model": model, "secret": {"api_key": key}}
    requests = []
    reject_probe = False

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
        assert request.headers["x-goog-api-key"] == key and "authorization" not in request.headers
        body = json.loads(request.content)
        assert set(body) == {"model", "input", "questions"} and body["model"] == model
        assert body["input"][0]["type"] == "text"
        questions = body["questions"]
        assert all(q["type"] == "score" and isinstance(q["instructions"], str) for q in questions.values())
        media = body["input"][1:]
        assert all(item["type"] == "image" and item["mime_type"] == "image/png" for item in media)
        requests.append((questions.keys(), tuple(base64.b64decode(item["data"]) for item in media)))
        if reject_probe:
            return httpx.Response(400, json={"error": {"message": key}})
        return httpx.Response(200, json={
            "answers": {name: answer(len(q["criteria"])) for name, q in questions.items()},
            "usage": {"total_input_tokens": 180, "total_output_tokens": 0,
                      "input_tokens_by_modality": [{"modality": "image", "tokens": 150}]},
        })

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client(transport=httpx.MockTransport(respond)))
    with pytest.raises(DiagnosticRequestError, match="请先填写 API Key"):
        diagnostics.connection_test("online_model", {**diagnostics_request, "secret": {"api_key": ""}})
    assert diagnostics.model_catalog({"provider": provider, "domain": DOMAIN, "secret": {"api_key": key}}) == {
        "models": [{"id": model, "name": model}],
    }
    assert not requests
    assert diagnostics.connection_test("online_model", diagnostics_request)["success"]
    assert requests[0][0] == {"connection"} and len(requests[0][1]) == 1

    card = add_model_card(service.settings, provider, model, "decision", api_key=key)
    service.settings.save_transaction(settings=(SettingMutation(DOMAIN, {"provider": card}, 0),))
    worker = JobWorkerLoop(queue, worker_epoch_id=worker_epoch_id, handlers={ONLINE_STEP: service.handle})
    reference = reference_image()
    with Image.open(BytesIO(reference)) as image:
        expected_views = reference_views(image)

    info = service.describe()["profiles"]
    build_id = service.build("update", info["revision"], "build")
    worker._run_attempt(queue.claim_next(worker_epoch_id=worker_epoch_id), Event())
    assert service.status(build_id)["status"] == "completed", queue.get_job(build_id)["items"]
    info = service.describe()["profiles"]
    assert info["unsupported"] and info["ready"] >= 2
    assert [len(names) for names, _ in requests[1:]] == [9,7,9,7] * info["ready"]
    for warm in (False, True):
        start = len(requests)
        job_id = service.submit(reference, "warm" if warm else "cold", revision=info["revision"])["jobIds"][0]
        worker._run_attempt(queue.claim_next(worker_epoch_id=worker_epoch_id), Event())
        job = queue.get_job(job_id)
        assert job["status"] == "completed", job["items"]
        checkpoint = job["items"][0]["steps"][0]["checkpoint"]
        count = checkpoint["validCandidateCount"]
        assert count == checkpoint["cachedProfiles"] == info["ready"]
        assert checkpoint["stages"]["overall"]["usage"]["input_tokens_by_modality"] == {"image": 150}
        assert key not in json.dumps(job)
        sent = requests[start:]
        assert len(sent) == 2 + 2 * count == checkpoint["requestCount"]
        assert checkpoint["questionCount"] == 16 + 2 * count
        assert sent[0][1] == expected_views and len(sent[0][0]) == 9
        assert len(sent[1][1]) == 1 and len(sent[1][0]) == 7
        comparisons = [media for names, media in sent if names == {"candidate_0"}]
        assert all(len(media) == 5 and media[:4] == expected_views for media in comparisons[:count])
        assert len({media[-1] for media in comparisons[:count]}) == count
        assert all(len(media) == 2 and Image.open(BytesIO(media[-1])).size == (448,448) for media in comparisons[count:])
        assert len({media[0] for media in comparisons[count:]}) == 1
        assert len({media[-1] for media in comparisons[count:]}) == count

    reject_probe = True
    failure = diagnostics.connection_test("online_model", diagnostics_request)
    assert not failure["success"] and "API Key" in failure["message"] and key not in failure["message"]


def test_gemini_keeps_candidate_images_in_separate_requests():
    adapter = OnlineDecisions(GEMINI_DECISIONS, "gemini-decision-1", "http://localhost", "test")
    assert adapter.base_url == "http://localhost/v1beta"
    questions = tuple(Question(name, "Compare this image", ("none", "high"), reference_image())
                      for name in ("first", "second"))
    with pytest.raises(DecisionError, match="一款候选字体"):
        adapter.score((reference_image(),), questions, "Reference", lambda: None)


@pytest.mark.parametrize("probabilities", ([0, 0, 0], [0.1, 0.2, 0.3], [1, 1, 1]))
def test_native_score_rejects_invalid_probability_mass(probabilities):
    question = Question("font", "Compare style", ("none", "some", "high"))
    response = {"type": "score", "score": 1.2, "probabilities": dict(zip(("0", "1", "2"), probabilities))}
    with pytest.raises(DecisionError, match="无效"):
        native_score(response, question, "jev")


def test_reference_trimming_keeps_faint_ink_and_rejects_uniform_background():
    image = Image.new("RGB", (72, 89), "white")
    with pytest.raises(ValueError, match="没有可比较"):
        trim_reference(image)
    ImageDraw.Draw(image).line((10, 15, 36, 70), fill="#ededed", width=3)
    cropped, background = trim_reference(image)
    assert background == (255, 255, 255)
    assert cropped.getextrema() == ((237, 255),) * 3
    assert cropped.width < image.width and cropped.height < image.height


@pytest.mark.parametrize(("model_name", "expected_protocol"), [
    ("Valen-0.8B", "valen-native-single-v1"),
    ("Valen-2B", "valen-native-single-v1"),
    ("Valen-Decision-1.5-4B-Q8", "valen-1.5-gguf-shared-v1"),
])
def test_valen_starts_with_the_saber_executable_and_existing_weights(tmp_path, monkeypatch, model_name, expected_protocol):
    import hashlib
    from src.shared.model_catalog import ModelFile

    filename = "weights.gguf" if "1.5" in model_name else "model.safetensors"
    target_dir = tmp_path / model_name
    target_dir.mkdir()
    weight_bytes = b"x" * 123
    (target_dir / filename).write_bytes(weight_bytes)
    model = SimpleNamespace(
        directory=model_name,
        revision="pinned",
        optional=True,
        files=(ModelFile(f"{model_name}/{filename}", len(weight_bytes), hashlib.sha256(weight_bytes).hexdigest()),),
    )
    monkeypatch.setitem(valen_runtime.MODELS_BY_ID, valen_runtime.VALEN_IDS[model_name], model)
    monkeypatch.setenv("SABER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(valen_runtime, "application_command", lambda: ["Saber-Translator.exe"])

    @contextmanager
    def child(command, *, env, **_streams):
        assert command == ["Saber-Translator.exe", "--role", "valen", "--valen-model-dir",
                           str((tmp_path / model.directory).resolve()), "--valen-weight-bytes", "123"]
        assert env["HF_HUB_OFFLINE"] == "1"
        ready = {"transformers": "5.17.0", "device": "cpu", "precision": "float32", "torch": "2.11.0+cpu"}
        yield SimpleNamespace(stdin=StringIO(), stdout=StringIO(json.dumps(ready) + "\n"), wait=lambda **_: 0)

    monkeypatch.setattr(valen_runtime, "owned_process", child)
    with valen_runtime.ValenDecisions(model_name, lambda: None, scratch=tmp_path).open() as adapter:
        assert adapter.cache_identity == ("pinned", expected_protocol, "5.17.0", "cpu", "float32", "2.11.0+cpu")

def test_reference_views_preserve_direction_and_fixed_sample_is_vertical(tmp_path, small_font_bundle):
    from src.backend_v2.storage.font_files import bundled_font_files

    original = Image.open(BytesIO(reference_image()))
    views = reference_views(original)
    assert [Image.open(BytesIO(view)).size for view in views] == [(448, 448), (256, 256), (256, 256), (256, 256)]
    rotated = Image.open(BytesIO(reference_views(original.transpose(Image.Transpose.ROTATE_90))[0]))
    assert png(rotated) == png(Image.open(BytesIO(views[0])).transpose(Image.Transpose.ROTATE_90))
    fonts = bundled_font_files()
    a, b, c, d = specimens(fonts[0].path)
    assert [img.size for img in (a,b,c,d)] == [(448,448),(212,736),(204,708),(240,828)]
    sample_image = a.convert("L").point(lambda v: 255 - v)
    for column in (174, 224):
        for row in range(8):
            assert sample_image.crop((column, 24 + row * 50, column + 50, 74 + row * 50)).getbbox()
    latin = next(font for font in fonts if font.path.name == "ALGER.TTF")
    with pytest.raises(UnsupportedSample):
        specimens(latin.path)


class ContractModel:
    provider, model, cache_identity, batch_size = "jev", "jev-1.14.0", ("contract",), 2

    def __init__(self, bad_stage=None):
        self.bad_stage = bad_stage
        self.seen = []

    def open(self):
        return nullcontext(self)

    def score(self, views, questions, context, check):
        check()
        stage = "style" if questions[0].image else "reference" if len(views) > 1 else "candidate"
        self.seen.append((stage, len(questions)))
        answers = {question.name: answer(len(question.levels)) for question in questions}
        if stage == self.bad_stage:
            answers[questions[-1].name] = {"type": "refusal"}
        return Decision(self.model, answers, {"input_tokens": 25})


def test_fusion_keeps_shortlist_ties_but_rejects_stroke_conflicts():
    keys = ["a","b","c"]
    same = dict.fromkeys(keys, 0.1)
    whole = {k:answer(3) for k in keys}
    matched = {k:answer(5) for k in keys}
    assert finalize((keys,same,same,1),whole,matched)==keys
    whole["a"] = {"score":2, "probabilities":{"2":1}}
    matched["a"] = {"score":4, "probabilities":{"3":0, "4":1}}
    stroke = {**same,"a":0.95}
    assert finalize((keys,same,stroke,0),whole,matched)==keys
    assert finalize((keys,same,stroke,1),whole,matched)==["b","c","a"]
    with pytest.raises(ValueError):
        finalize((keys,same,same,1),whole,{})
    with pytest.raises(ValueError,match="建立"):
        shortlist({}, {}, {}, {})


def prepare(service, queue, epoch, monkeypatch, name):
    from src.backend_v2.font_matching import jobs as matching_jobs
    model = ContractModel()
    model.model = service.configuration()["model"]
    monkeypatch.setattr(matching_jobs, "OnlineDecisions", lambda *_:model)
    build_id = service.build("update", service.catalog().revision, name)
    worker = JobWorkerLoop(queue, worker_epoch_id=epoch, handlers={ONLINE_STEP: service.handle})
    worker._run_attempt(queue.claim_next(worker_epoch_id=epoch), Event())
    assert service.status(build_id)["status"] == "completed", queue.get_job(build_id)["items"]
    return service.catalog().revision


def test_image_match_job_freezes_settings_and_owner_and_uses_worker(small_font_bundle,job_platform, monkeypatch):
    from src.backend_v2.font_matching import jobs as matching_jobs
    from tests_backend.v2.online_model_fixture import add_model_card

    engine, queue, _, _, worker_epoch_id = job_platform
    root = Path(engine.url.database).parent
    profile = resolve_runtime_profile("local")
    service = FontMatching(engine, root, profile)
    card = add_model_card(service.settings, "jev", "jev-1.14.0", "decision", api_key="test-only-credential")
    service.settings.save_transaction_idempotent(
        idempotency_key="settings", request_body={},
        settings=(SettingMutation(DOMAIN, {"provider": card}, 0),),
    )
    monkeypatch.setattr(platform_repositories, "bundled_font_files", font_files.bundled_font_files)
    revision = prepare(service,queue,worker_epoch_id,monkeypatch,"build")
    app = Flask(__name__)
    app.register_blueprint(create_font_matching_blueprint(engine=engine, data_root=root, profile=profile))
    user = app.test_client()
    assert user.get("/api/v2/font-matching/configuration").json["ready"]

    def submit(key):
        return user.post("/api/v2/font-matching/jobs", headers={"Idempotency-Key": key},
                         data={"reference": (BytesIO(reference_image()), "text.png"),"revision":revision})

    accepted = submit("match")
    assert accepted.status_code == 202, accepted.json
    job_id = accepted.json["jobIds"][0]
    assert submit("match").json["jobIds"] == [job_id]
    status_url = f"/api/v2/font-matching/jobs/{job_id}"
    with owner_scope("another-owner"):
        assert user.get(status_url).status_code == 404
    service.settings.save_transaction_idempotent(
        idempotency_key="changed-settings", request_body={},
        settings=(SettingMutation(DOMAIN, {"provider": "openai"}, 1),),
    )

    def adapter(provider, model, endpoint, credential):
        assert provider == "jev" and model == "jev-1.14.0" and credential == "test-only-credential"
        return ContractModel()

    monkeypatch.setattr(matching_jobs, "OnlineDecisions", adapter)
    worker = JobWorkerLoop(queue, worker_epoch_id=worker_epoch_id, handlers={ONLINE_STEP: service.handle})
    fence = queue.claim_next(worker_epoch_id=worker_epoch_id)
    worker._run_attempt(fence, Event())
    outcome = user.get(status_url).json
    assert outcome["status"] == "completed", outcome
    detail = queue.get_job(job_id)
    assert detail["items"][0]["pageId"] is None
    checkpoint = detail["items"][0]["steps"][0]["checkpoint"]
    assert len(checkpoint["order"]) == min(5,outcome["result"]["validCandidateCount"])
    assert checkpoint["stages"]["overall"]["usage"]["input_tokens"] == 25
    assert outcome["result"]["candidateIds"] == checkpoint["order"][:3]
    assert "test-only-credential" not in json.dumps(detail)
    service.settings.save_transaction_idempotent(
        idempotency_key="reset-settings", request_body={},
        settings=(SettingMutation(DOMAIN, {"provider": card}, 2),),
    )
    rows = user.post(status_url+"/previews",json={"text":"星空"}).json["items"]
    assert rows[0]["fontId"] == outcome["result"]["fontId"]
    assert all(base64.b64decode(row["png"]).startswith(b"\x89PNG")for row in rows)
    with owner_scope("another-owner"):
        assert user.post(status_url+"/previews",json={"text":"星空"}).status_code == 404
    cancel_id = submit("cancel-match").json["jobIds"][0]
    next_fence = queue.claim_next(worker_epoch_id=worker_epoch_id)
    queue.request_cancel(cancel_id)
    with pytest.raises(AttemptFenced):
        queue.assert_attempt_active(next_fence)


def test_font_match_retry_uses_current_settings_or_original_snapshot(small_font_bundle,job_platform, monkeypatch):
    from tests_backend.v2.online_model_fixture import add_model_card

    engine, queue, _, _, worker_epoch_id = job_platform
    monkeypatch.setattr(platform_repositories, "bundled_font_files", font_files.bundled_font_files)
    profile = resolve_runtime_profile("local")
    service = FontMatching(engine, Path(engine.url.database).parent, profile)

    def configure(provider, model, revision):
        supplier = "openai_decisions" if provider == "openai" else provider
        card = add_model_card(service.settings, supplier, model, "decision", api_key=f"test-{provider}")
        service.settings.save_transaction_idempotent(
            idempotency_key=f"settings-{provider}", request_body={},
            settings=(SettingMutation(DOMAIN, {"provider": card}, revision),),
        )

    configure("openai", "gpt-6-luna", 0)
    revision = prepare(service,queue,worker_epoch_id,monkeypatch,"openai-build")
    source_id = service.submit(reference_image(), "match",revision=revision)["jobIds"][0]

    def fail(fence, step):
        queue.fail_step(fence, step_id=step["stepId"], code="TEST_FAILURE", message="test failure")
        return {"__already_published__": True}

    worker = JobWorkerLoop(queue, worker_epoch_id=worker_epoch_id, handlers={ONLINE_STEP: fail})
    worker._run_attempt(queue.claim_next(worker_epoch_id=worker_epoch_id), Event())
    assert queue.get_job(source_id)["status"] == "completed_with_errors"

    configure("jev", "jev-1.14.0", 1)
    prepare(service,queue,worker_epoch_id,monkeypatch,"jev-build")
    retry = JobRetryService(engine, profile=profile)
    command = {"job_id": source_id, "failed_only": True}
    current = retry.retry(**command, strategy="current", idempotency_key="current")
    original = retry.retry(**command, strategy="original", idempotency_key="original")
    current_id, original_id = current["jobIds"][0], original["jobIds"][0]
    assert current["retryMode"] == "current"
    assert original["retryMode"] == "original"

    replacements = {current_id: "jev", original_id: "openai"}
    for _ in replacements:
        fence = queue.claim_next(worker_epoch_id=worker_epoch_id)
        configuration = queue.attempt_config(fence)["decision"]
        provider = replacements[fence.job_id]
        assert configuration["provider"] == provider
        assert service.settings.resolve_secret(configuration["credentialVersionId"])["api_key"] == f"test-{provider}"
        worker._run_attempt(fence, Event())

    with engine.connect() as connection:
        references = connection.execute(select(job_asset_inputs.c.asset_id).where(
            job_asset_inputs.c.job_id.in_([source_id, current_id, original_id]),
            job_asset_inputs.c.role == "reference",
        )).scalars().all()
    assert len(references) == 3 and len(set(references)) == 1

    service.settings.save_transaction_idempotent(
        idempotency_key="change-after-retry", request_body={},
        settings=(SettingMutation(DOMAIN, {"provider": "openai"}, 2),),
    )
    assert retry.retry(**command, strategy="current", idempotency_key="current") == current
