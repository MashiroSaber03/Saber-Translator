"""Font profile correctness and resource isolation, with no remote inference."""

import base64
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from flask import Flask
from PIL import Image, ImageDraw, ImageFont
import pytest

from src.backend_v2.auth.ownership import owner_scope
from src.backend_v2.font_matching import rubrics, strokes, valen_runtime
from src.backend_v2.font_matching.config import DOMAIN
from src.backend_v2.font_matching.decisions import DecisionError, OnlineDecisions
from src.backend_v2.font_matching.images import png, preview, reference_views, specimens
from src.backend_v2.font_matching.jobs import FontMatching, ONLINE_STEP, create_font_matching_blueprint
from src.backend_v2.font_matching.pipeline import Evaluation
from src.backend_v2.font_matching.profiles import Catalog, FontArchive
from src.backend_v2.font_matching.ranking import shortlist
from src.backend_v2.jobs.repository import AttemptFenced
from src.backend_v2.jobs.worker_loop import JobWorkerLoop
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.backend_v2.storage import font_files, platform_repositories
from src.backend_v2.storage.platform_repositories import SettingMutation
from src.backend_v2.worker.model_lifecycle import WorkerModelLifecycle
from tests_backend.v2.online_model_fixture import add_model_card
from tests_backend.v2.test_editor_render_reuse import small_font_bundle
from tests_backend.v2.test_font_matching import answer, ContractModel
from tests_backend.v2.test_stage3_jobs import job_platform


def _progress(*_, publish=None, **kwargs):
    if publish:
        publish()


def _face_names():
    return ["simhei.ttf", "simkai.ttf", "msyh.ttc", "STXIHEI.TTF", "STKAITI.TTF", "simfang.ttf"]


def _catalog(root, config, paths):
    return Catalog(
        FontArchive(root, config), [{"id": key, "displayName": path.stem} for key, path in paths.items()], paths
    )


def _test_library():
    fonts = {f.path.name.lower(): f.path for f in platform_repositories.bundled_font_files()}
    return {str(i): fonts[name.lower()] for i, name in enumerate(_face_names())}


def _sample(path, text="Another page", size=29):
    canvas = Image.new("RGB", (280, 72), "black")
    ImageDraw.Draw(canvas).text((12, 3), text, font=ImageFont.truetype(str(path), size), fill="white")
    return canvas


@pytest.mark.parametrize("provider", ["openai", "jev"])
def test_native_dual_profiles_and_top_five_review(tmp_path, monkeypatch, provider):
    paths = _test_library()
    model = "gpt-6-luna" if provider == "openai" else "jev-1.14.0"
    adapter = OnlineDecisions(provider, model, "", "stub-secret")
    config = {"provider": provider, "model": model, "baseUrl": adapter.base_url}
    sent = []

    def perform(path, body, check):
        check()
        assert all(face not in json.dumps(body) for face in ["stub-secret", "sample-file", *_face_names()])
        questions = body["questions"]
        sent.append(body)
        if provider == "openai":
            return {
                "model": "gpt-6-luna-2026-01-01",
                "answers": [dict(name=q["name"], **answer(len(q["levels"]), openai=True)) for q in questions],
            }
        return {"model": model, "answers": {name: answer(len(q["criteria"])) for name, q in questions.items()}}

    monkeypatch.setattr(adapter, "_perform", perform)
    initial = _catalog(tmp_path, config, paths)
    stats = {}
    Evaluation(adapter, initial, lambda: None, _progress, stats).build(initial.targets("update"), "first")
    assert stats["requestCount"] == 4 * len(paths)
    assert stats["questionCount"] == 32 * len(paths)
    assert [len(r["questions"]) for r in sent] == [9, 7, 9, 7] * len(paths)
    if provider == "openai":
        a, b, _, _ = specimens(paths["0"])

        def media(body):
            return [
                base64.b64decode(p["image_url"].split(",")[1])
                for p in body["input"][0]["content"]
                if p["type"] == "input_image"
            ]

        assert [media(r) for r in sent[:4]] == [
            [png(a)],
            [strokes.detail_card(a)],
            [reference_views(b)[0]],
            [strokes.detail_card(b)],
        ]
    library = _catalog(tmp_path, config, paths)
    assert not library.targets("update")
    for row in library.ready.values():
        assert [len(x) for x in row] == [9, 7, 9, 7]
        assert all(len(v["probabilities"]) == 5 and v["score"] == 1.32 for stage in row for v in stage.values())
    for size in (1, 3, 6):
        sent.clear()
        image = _sample(paths["0"])
        stats = {}
        subset = _catalog(tmp_path, config, dict(list(paths.items())[:size]))
        matched = Evaluation(adapter, subset, lambda: None, _progress, stats).match(image)
        n = min(5, size)
        assert stats["questionCount"] == 16 + 2 * n
        assert stats["requestCount"] == 4 and stats["cachedProfiles"] == size
        assert [len(r["questions"]) for r in sent] == [9, 7, n, n]
        assert set(matched["order"]) == set(matched["shortlist"]) and len(matched["order"]) == n
        assert matched["candidateIds"] == matched["order"][:3]
        if provider == "openai":
            assert media(sent[0]) == list(reference_views(image)) and media(sent[1]) == [strokes.detail_card(image)]
            ref = strokes.reference_data(image)
            assert media(sent[2]) == media(sent[0]) and media(sent[3]) == [strokes.sheet(image, ref["height"])]
            for ordinal, fid in enumerate(matched["shortlist"]):
                samples = specimens(paths[fid])
                optics = library.archive.specimens(
                    library.keys[fid], paths[fid], images=False, publish=lambda _: pytest.fail("cache not reused")
                )
                right = strokes.matched_sample(ref["height"], samples[-1], optics["optics"][-1]["native"])
                for body, levels, expected in [(sent[2], 3, png(samples[0])), (sent[3], 5, right)]:
                    q = body["questions"][ordinal]
                    assert len(q["levels"]) == levels and q["name"] == f"candidate_{ordinal}"
                    assert base64.b64decode(q["instructions"][1]["image_url"].split(",")[1]) == expected
        else:
            assert len(sent[2]["state"]) == 5 and len(sent[3]["state"]) == 2
            for body, nlevels in ((sent[2], 3), (sent[3], 5)):
                names = [q["instructions"][1] for q in body["questions"].values()]
                assert len(set(names)) == n and all(x in body["assets"] for x in names)
                assert all(len(q["criteria"]) == nlevels for q in body["questions"].values())


def test_shortlist_uses_ordered_probabilities_and_handles_no_measurable_pen():
    ref = {"anchor": b"test", "height": 24, "unsafe": True, "visual": {}, "pen": {}, "taper": None}
    base = {q.name: answer(5) for q in rubrics.ATTRIBUTE_QUESTIONS}
    detail = {q.name: answer(5) for q in rubrics.DETAIL_QUESTIONS}

    def far(stage):
        return {k: {**v, "probabilities": dict(zip("01234", [0, 0, 0, 0, 1]))} for k, v in stage.items()}

    def record(a, d):
        return dict(answers=[a, d, a, d], tapers={}, ladders=[{}, {}])

    library = {"same": record(base, detail), "global": record(base, far(detail)), "detail": record(far(base), detail)}
    ids, gap, cost, confidence = shortlist(ref, base, detail, library)
    assert ids == ["same", "detail", "global"]
    assert gap == pytest.approx({"same": 0, "detail": 0.34, "global": 0.66})
    assert set(cost.values()) == {0} and confidence == 0


def test_profile_cache_is_incremental_and_isolated_by_owner_model_and_file(tmp_path):
    paths = _test_library()
    adapter = ContractModel()
    config = {"provider": adapter.provider, "model": adapter.model, "baseUrl": "https://example.org"}
    selected = {"first": paths["0"], "second": paths["1"], "alias": paths["0"]}
    catalog = _catalog(tmp_path, config, selected)
    assert len(catalog.targets("update")) == 2
    Evaluation(adapter, catalog, lambda: None, _progress, {}).build(catalog.targets("update"), "gen")
    assert len(adapter.seen) == 8
    library = _catalog(tmp_path, config, selected)
    assert library.status()["ready"] == 3
    match = Evaluation(ContractModel(), library, lambda: None, _progress, {}).match(_sample(paths["0"]))
    assert match["validCandidateCount"] == 2 and set(match["shortlist"]) == {"first", "second"}
    with owner_scope("other-user"):
        assert not _catalog(tmp_path, config, selected).ready
    assert not _catalog(tmp_path, {**config, "baseUrl": "https://other.org"}, selected).ready
    other = _catalog(tmp_path, {**config, "model": "jev-1.13.0"}, selected)
    assert not other.ready
    different = ContractModel()
    different.model = "jev-1.13.0"
    Evaluation(different, other, lambda: None, _progress, {}).build(other.targets("update"), "other")
    other.archive.clear()
    assert not _catalog(tmp_path, other.archive.config, selected).ready
    replaced = _catalog(tmp_path, config, {"second": paths["2"], "alias": paths["0"], "new": paths["3"]})
    assert set(replaced.targets("update")) == {"second", "new"} and set(replaced.ready) == {"alias"}
    Evaluation(adapter, replaced, lambda: None, _progress, {}).build(replaced.targets("update"), "gen")
    assert len(adapter.seen) == 16
    record = catalog.archive.directory / f"{catalog.keys['first']}.json"
    record.write_bytes(b'{"truncated"')
    assert set(_catalog(tmp_path, config, selected).targets("update")) == {"first"}


def test_truncated_and_missing_files_do_not_abort_other_profiles(tmp_path):
    valid = _test_library()["0"]
    broken = tmp_path / "truncated.ttf"
    with valid.open("rb") as f:
        broken.write_bytes(f.read(1024))
    paths = {"missing": tmp_path / "absent.ttf", "broken": broken, "ok": valid}
    adapter = ContractModel()
    config = {"provider": adapter.provider, "model": adapter.model, "baseUrl": "https://example.org"}
    catalog = _catalog(tmp_path, config, paths)
    Evaluation(adapter, catalog, lambda: None, _progress, {}).build(catalog.targets("update"), "valid")
    catalog = _catalog(tmp_path, config, paths)
    assert len(adapter.seen) == 4
    assert list(catalog.ready) == ["ok"] and set(catalog.unsupported) == {"missing", "broken"}
    assert not catalog.targets("update")


def test_old_task_result_is_readable_but_not_reinterpreted_as_a_dual_profile(tmp_path, job_platform, monkeypatch):
    engine, *_ = job_platform
    service = FontMatching(engine, tmp_path, resolve_runtime_profile("local"))
    old = {"fontId": "old-face", "method": "m7", "validCandidateCount": 38, "elapsedSeconds": 4.2}
    job = {"kind": DOMAIN, "status": "completed", "items": [{"steps": [{"checkpoint": old}]}]}
    monkeypatch.setattr(service.jobs, "get_job", lambda jid: job)
    assert service.status("old-task")["result"] == old


def test_alias_profiles_require_renewal_when_the_provider_cannot_pin_a_version(tmp_path, monkeypatch):
    from src.backend_v2.font_matching import profiles

    config = {"provider": "openai", "model": "gpt-6-luna", "baseUrl": "https://example.org"}
    archive = FontArchive(tmp_path, config)
    archive.begin("original")
    archive.identify("gpt-6-luna", ("native",))
    first = archive.version["expiresAt"]
    assert FontArchive(tmp_path, config).version["generation"] == "original"
    # Only advance the font archive clock.
    monkeypatch.setattr(profiles, "time", SimpleNamespace(time=lambda: first + 1))
    assert FontArchive(tmp_path, config).version == {}


def test_invalid_answers_are_not_ranked_or_silently_replaced(tmp_path):
    path = _test_library()["0"]
    config = {"provider": "jev", "model": "jev-1.14.0", "baseUrl": "https://example.org"}
    catalog = lambda: _catalog(tmp_path, config, {"one": path})
    adapter = ContractModel("candidate")
    worker = Evaluation(adapter, catalog(), lambda: None, _progress, {})
    with pytest.raises(DecisionError, match="建档失败"):
        worker.build(catalog().targets("update"), "gen")
    assert not catalog().ready and list(catalog().failed) == ["one"]
    fresh = ContractModel()
    Evaluation(fresh, catalog(), lambda: None, _progress, {}).build(catalog().targets("retry"), "gen")
    assert len(fresh.seen) == 4
    for stage in ("style", "reference", "candidate"):
        failed = ContractModel(stage)
        with pytest.raises(DecisionError, match="原生拒绝"):
            Evaluation(failed, catalog(), lambda: None, _progress, {}).match(_sample(path))
    other_version = ContractModel()
    other_version.model = "jev-1.14.1"
    with pytest.raises(DecisionError, match="模型版本"):
        Evaluation(other_version, catalog(), lambda: None, _progress, {}).match(_sample(path))
    rendered, missing = preview(path, "正文\U0010ffff")
    assert not rendered and missing == "\U0010ffff"


def test_retry_only_completes_missing_groups_of_a_failed_face(tmp_path):
    paths = dict(list(_test_library().items())[:3])
    model = ContractModel()
    config = {"provider": model.provider, "model": model.model, "baseUrl": "https://example.org"}
    source = _catalog(tmp_path, config, paths)
    score = model.score

    def omit_one_answer(*args):
        result = score(*args)
        if len(model.seen) == 6:  # Second face, first detail group
            result.answers.popitem()
        return result

    model.score = omit_one_answer
    with pytest.raises(DecisionError, match="1 款字体建档失败"):
        Evaluation(model, source, lambda: None, _progress, {}).build(source.targets("update"), "gen")
    partial = _catalog(tmp_path, config, paths)
    assert set(partial.ready) == {"0", "2"} and list(partial.targets("retry")) == ["1"]
    assert partial.status()["retryRequests"] == 3
    assert len(model.seen) == 10
    Evaluation(model, partial, lambda: None, _progress, {}).build(partial.targets("retry"), "gen")
    assert len(model.seen) == 13
    assert _catalog(tmp_path, config, paths).status()["ready"] == 3


def test_pause_during_measurement_publishes_no_half_specimens(tmp_path, monkeypatch):
    model = ContractModel()
    path = _test_library()["0"]
    catalog = _catalog(tmp_path, {"provider": "valen", "model": "Valen-0.8B"}, {"0": path})
    paused = Event()
    original = strokes._taper

    def measure(*args):
        paused.set()
        return original(*args)

    def check():
        if paused.is_set():
            raise AttemptFenced

    monkeypatch.setattr(strokes, "_taper", measure)
    with pytest.raises(AttemptFenced):
        Evaluation(model, catalog, check, _progress, {}).build(catalog.targets("update"), "gen")
    assert not model.seen
    assert not list(catalog.archive.samples.glob("*.json"))
    assert not catalog.archive.entry(catalog.keys["0"])


def test_valen_large_weight_check_is_interruptible(tmp_path):
    path = tmp_path / "model.safetensors"
    with path.open("wb") as handle:
        handle.truncate(40 * 1024 * 1024)

    def stop():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        valen_runtime.sha256_file(path, check=stop)


def test_profile_job_keeps_valid_stages_across_pause_and_guards_rebuild(small_font_bundle, job_platform, monkeypatch):
    engine, queue, _, _, epoch = job_platform
    model = ContractModel()
    monkeypatch.setattr(platform_repositories, "bundled_font_files", font_files.bundled_font_files)
    root = Path(engine.url.database).parent
    profile = resolve_runtime_profile("local")
    service = FontMatching(engine, root, profile)
    card = add_model_card(service.settings, model.provider, model.model, "decision", api_key="isolated-key")
    service.settings.save_transaction(settings=(SettingMutation(DOMAIN, {"provider": card}, 0),))
    monkeypatch.setattr(service, "_adapter", lambda config, check: model)
    app = Flask(__name__)
    app.register_blueprint(create_font_matching_blueprint(engine=engine, data_root=root, profile=profile))
    user = app.test_client()
    url = "/api/v2/font-matching"
    state = lambda: user.get(url + "/configuration").json["profiles"]
    worker = JobWorkerLoop(queue, worker_epoch_id=epoch, handlers={ONLINE_STEP: service.handle})
    rev = state()["revision"]

    def build(key, action="update", revision=rev):
        return user.post(
            url + "/profiles", headers={"Idempotency-Key": key}, json={"action": action, "revision": revision}
        )

    assert build("stale", revision="outdated").status_code == 409
    job = build("first").json["jobId"]
    assert job == build("first").json["jobId"] == build("second").json["jobId"] == state()["active"]["jobId"]
    total = state()["total"]
    assert queue.get_job(job)["target"]["fontProfiles"] == {"completed": 0, "total": total}
    assert not model.seen
    assert user.post(url + "/profiles/clear", json={"revision": rev}).status_code == 409
    score = model.score

    def pause(*args):
        result = score(*args)
        if len(model.seen) == 2:
            queue.request_pause(job)
        return result

    model.score = pause
    worker._run_attempt(queue.claim_next(worker_epoch_id=epoch), Event())
    assert service.status(job)["status"] == "paused" and state()["ready"] == 0
    paused = service.catalog()
    assert sum(len(paused.archive.entry(key).get("answers", [])) for key in paused.keys.values()) == 1
    queue.resume(job)
    worker._run_attempt(queue.claim_next(worker_epoch_id=epoch), Event())
    info = state()
    assert info["ready"] >= 2 and info["unsupported"] >= 1 and info["pending"] == 0
    assert queue.get_job(job)["target"]["fontProfiles"] == {"completed": total, "total": total}
    assert len(model.seen) == 4 * info["ready"] + 1
    assert user.post(url + "/profiles/clear", json={"revision": rev}).status_code == 409
    second = build("rebuild", "rebuild", info["revision"]).json["jobId"]
    worker._run_attempt(queue.claim_next(worker_epoch_id=epoch), Event())
    assert service.status(second)["status"] == "completed"
    assert len(model.seen) == 8 * info["ready"] + 1
    assert user.post(url + "/profiles/clear", json={"revision": state()["revision"]}).status_code == 204
    assert state()["ready"] == 0 and not state()["active"]
    assert "isolated-key" not in json.dumps(queue.get_job(job))


@pytest.mark.parametrize("model_name", ["Valen-0.8B", "Valen-2B"])
def test_valen_runs_single_native_questions_for_both_sizes(tmp_path, model_name):
    paths = _test_library()
    config = {"provider": "valen", "model": model_name}
    model = ContractModel()
    model.model, model.provider, model.batch_size = model_name, "valen", 1
    catalog = _catalog(tmp_path, config, paths)
    assert catalog.status()["estimatedRequests"] == len(paths) * 32
    Evaluation(model, catalog, lambda: None, _progress, {}).build(catalog.targets("update"), "gen")
    assert len(model.seen) == len(paths) * 32
    model.seen.clear()
    stats = {}
    service = Evaluation(model, _catalog(tmp_path, config, paths), lambda: None, _progress, stats)
    service.match(_sample(paths["3"]))
    assert stats["questionCount"] == stats["requestCount"] == len(model.seen) == 26
    assert [s["questions"] for s in stats["stages"].values()] == [9, 7, 5, 5]
    assert all(size == 1 for _, size in model.seen)


def test_valen_15_batches_shared_state_attributes_and_isolates_candidate_reviews(tmp_path):
    paths = _test_library()
    config = {"provider": "valen", "model": "Valen-Decision-1.5-4B-Q8"}
    model = ContractModel()
    model.model, model.provider, model.batch_size, model.single_question = config["model"], "valen", 1, False
    catalog = _catalog(tmp_path, config, paths)
    assert catalog.status()["estimatedRequests"] == len(paths) * 4
    Evaluation(model, catalog, lambda: None, _progress, {}).build(catalog.targets("update"), "gen")
    assert [size for _, size in model.seen] == [9, 7, 9, 7] * len(paths)
    model.seen.clear()
    stats = {}
    service = Evaluation(model, _catalog(tmp_path, config, paths), lambda: None, _progress, stats)
    service.match(_sample(paths["3"]))
    assert stats["questionCount"] == 26
    assert stats["requestCount"] == len(model.seen) == 12
    assert [size for _, size in model.seen] == [9, 7] + [1] * 10


def test_valen_session_reuses_single_worker_only_until_cancel_switch_or_timeout(tmp_path, monkeypatch):
    session = valen_runtime.ValenSession()
    started = []
    closed = []

    @contextmanager
    def spawn(self):
        started.append(self.model)
        self.images = tmp_path
        self.process = SimpleNamespace(poll=lambda: None)
        try:
            yield self
        finally:
            closed.append(self.model)

    monkeypatch.setattr(valen_runtime.ValenDecisions, "spawn", spawn)

    def create(model="Valen-0.8B", owner="a"):
        return valen_runtime.ValenDecisions(model, lambda: None, scratch=tmp_path / owner, session=session)

    with create().open() as first:
        (tmp_path / "0.png").write_bytes(b"test")
    assert not (tmp_path / "0.png").exists()
    with create().open() as second:
        assert second is first
    with create("Valen-2B").open() as changed:
        assert changed is not first
    with create("Valen-2B", "b").open() as next_owner:
        assert next_owner is not changed
    assert len(closed) == 2
    lifecycle = WorkerModelLifecycle(
        SimpleNamespace(runtime_busy=lambda: False),
        worker_epoch_id="test",
        idle_timeout_seconds=0,
        release_callbacks=(session.release,),
    )
    assert lifecycle.release_if_idle()
    assert len(closed) == 3
    with pytest.raises(DecisionError), create().open():
        raise DecisionError("test")
    assert len(started) == len(closed) == 4
