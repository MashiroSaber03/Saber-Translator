"""The dev update must follow a successful, unauthenticated package check."""

import json
from urllib.error import HTTPError

import pytest

from scripts import publish_dev


BUILD = "a" * 24
COMMIT = "b" * 40
MISSING = HTTPError("https://example.invalid/runtime", 404, "missing", None, None)
PUSH = ("git", "push", "--no-follow-tags", "origin", f"{COMMIT}:refs/heads/dev")


@pytest.fixture
def steps(monkeypatch):
    git_values = {
        ("branch", "--show-current"): "dev",
        ("status", "--porcelain"): "",
        ("rev-parse", "refs/heads/dev"): COMMIT,
        ("show", f"{COMMIT}:editor-runtime.json"): json.dumps({"build": BUILD}),
    }
    monkeypatch.setattr(publish_dev, "git_output", lambda *args: git_values[args])
    monkeypatch.setattr(publish_dev, "source_fingerprint", lambda root: BUILD)
    steps = []
    monkeypatch.setattr(publish_dev, "publish_runtime", lambda *args: steps.append(("publish", *args)))
    monkeypatch.setattr(publish_dev, "run", lambda *args: steps.append(args))
    return steps


@pytest.mark.parametrize("push", [False, True])
def test_missing_runtime_is_published_and_rechecked_before_push(monkeypatch, steps, push):
    def verify(build, directory):
        steps.append(("verify", build))
        if len(steps) == 1:
            raise MISSING

    monkeypatch.setattr(publish_dev, "verify_public_runtime", verify)
    publish_dev.prepare_dev(push=push)
    assert steps[:3] == [("verify", BUILD), ("publish", COMMIT, BUILD), ("verify", BUILD)]
    assert steps[3:] == ([PUSH] if push else [])


def test_present_runtime_skips_the_build(monkeypatch, steps):
    monkeypatch.setattr(publish_dev, "verify_public_runtime", lambda build, directory: steps.append(("verify", build)))
    publish_dev.prepare_dev(push=True)
    assert steps == [("verify", BUILD), PUSH]


def test_checkout_must_match_the_pinned_commit(monkeypatch, steps):
    monkeypatch.setattr(publish_dev, "source_fingerprint", lambda root: "c" * 24)
    monkeypatch.setattr(publish_dev, "verify_public_runtime", lambda *args: pytest.fail("commit pin differs"))
    with pytest.raises(ValueError, match="源码指纹已变化"):
        publish_dev.prepare_dev(push=True)
    assert steps == []


@pytest.mark.parametrize("first_download_missing", [False, True])
def test_checksum_failure_does_not_push_or_replace_a_public_release(monkeypatch, steps, first_download_missing):
    def verify(build, directory):
        steps.append(("verify", build))
        if len(steps) == 1 and first_download_missing:
            raise MISSING
        raise ValueError("invalid checksum")

    monkeypatch.setattr(publish_dev, "verify_public_runtime", verify)
    with pytest.raises(ValueError, match="invalid checksum"):
        publish_dev.prepare_dev(push=True)
    expected = [("verify", BUILD)]
    if first_download_missing:
        expected += [("publish", COMMIT, BUILD), ("verify", BUILD)]
    assert steps == expected
