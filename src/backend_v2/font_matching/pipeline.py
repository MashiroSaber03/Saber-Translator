"""Build a font's four validated score groups once. Only shortlisted faces reach review."""

from __future__ import annotations

import base64
from contextlib import ExitStack
from itertools import batched
import time

from src.backend_v2.font_matching import rubrics as rubric
from src.backend_v2.font_matching.decisions import DecisionError, InvalidScore, Question, native_score
from src.backend_v2.font_matching.images import UnsupportedSample, cache_key, font_key, read_reference
from src.backend_v2.font_matching.profiles import STAGES, Catalog


class Evaluation:
    def __init__(self, adapter, catalog: Catalog, check, progress, evidence: dict):
        self.adapter = adapter
        self.catalog = catalog
        self.archive = catalog.archive
        self.check = check
        self.progress = progress
        self.evidence = evidence
        self.evidence.update(stages={}, questionCount=0, requestCount=0, cachedProfiles=len(catalog.ready))
        self.actual = self.archive.version.get("actual")

    def _open(self, stack, done=0, total=1):
        start = time.monotonic()
        if self.adapter.provider == "valen":
            self.progress("loading_model", done, total)
        self.adapter = stack.enter_context(self.adapter.open())
        self.evidence["loadSeconds"] = round(time.monotonic() - start, 3)
        if self.actual and self.archive.version["adapter"] != cache_key(self.adapter.cache_identity):
            raise DecisionError("推理环境与已建档版本不一致，请切回原环境或重新建立全部档案")

    def _ask(self, stage, views, questions, context):
        data = self.evidence["stages"].setdefault(stage, {"requests": 0, "questions": 0, "seconds": 0.0, "usage": {}})
        answers = {}
        # Legacy Valen takes a single question. Valen 1.5 and online APIs share
        # state images across attribute questions; candidate reviews use batch_size=1.
        single_question = getattr(self.adapter, "single_question", self.adapter.provider == "valen")
        groups = batched(questions, 1) if single_question else (questions,)
        for group in groups:
            self.check()
            self.evidence["requestCount"] += 1
            data["requests"] += 1
            start = time.monotonic()
            try:
                result = self.adapter.score(views, group, context, self.check)
            finally:
                data["seconds"] = round(data["seconds"] + time.monotonic() - start, 4)
            for name, value in result.usage.items():
                if type(value) is int:
                    data["usage"][name] = data["usage"].get(name, 0) + value
                elif isinstance(value, dict):
                    dest = data["usage"].setdefault(name, {})
                    for k, v in value.items():
                        dest[k] = dest.get(k, 0) + v
            if self.actual and self.actual != result.model:
                raise DecisionError("决策服务的模型版本已变化，请先重新建立全部档案")
            self.actual = self.evidence["model"] = result.model
            if result.answers.keys() - {q.name for q in group}:
                raise InvalidScore("模型返回了请求之外的 Score 回答")
            for q in group:
                answers[q.name] = native_score(result.answers.get(q.name), q, self.adapter.provider)
                data["questions"] += 1
                self.evidence["questionCount"] += 1
        return answers

    def build(self, targets: dict, generation: str):
        archive = self.archive
        if generation != archive.version.get("generation"):
            self.progress("profiles", 0, len(targets), publish=lambda: archive.begin(generation))
            self.actual = None
            self.evidence["cachedProfiles"] = 0
        counts = {"built": 0, "failed": 0, "unsupported": 0}
        self.loaded = False
        with ExitStack() as stack:
            for i, (fid, key) in enumerate(targets.items()):
                counts[self._profile(stack, fid, key, i, len(targets))] += 1
        self.evidence.update(**counts, generation=generation)
        if counts["failed"]:
            raise DecisionError(f"{counts['failed']} 款字体建档失败，已保存其余进度，请在字体匹配设置中重试失败项")
        return {"action": "profiles"}

    def _profile(self, stack, fid, key, i, total):
        archive = self.archive
        self.check()
        if self.catalog.keys.get(fid) != key:
            self.progress("profiles", i + 1, total)
            return "unsupported"
        entry = archive.entry(key)
        if entry.get("unsupported"):
            return "unsupported"
        answers = list(entry.get("answers", []))
        if len(answers) == len(STAGES):
            return "built"
        name = self.catalog.names[fid]

        def update(publish=None, *, done=False):
            self.progress("profiles", i + int(done), total, current=name, stage=len(answers), publish=publish)

        def persist(*, unsupported="", error=""):
            def save():
                if self.actual and not archive.version.get("actual"):
                    archive.identify(self.actual, self.adapter.cache_identity)
                archive.publish(key, answers, unsupported=unsupported, failed=error)

            update(save, done=bool(unsupported or error or len(answers) == len(STAGES)))

        update()
        path = self.catalog.paths[fid]
        try:
            views = archive.specimens(key, path, images=True, publish=update, check=self.check)["images"]
        except UnsupportedSample as exc:
            persist(unsupported=str(exc))
            return "unsupported"
        if not self.loaded:
            self._open(stack, i, total)
            self.loaded = True
            update()
        try:
            for n in range(len(answers), len(STAGES)):
                context = rubric.DETAIL_CONTEXT if n % 2 else rubric.ATTRIBUTE_CONTEXT
                stage = ("overallA", "detailA", "overallB", "detailB")[n]
                result = self._ask(stage, [base64.b64decode(views[n])], STAGES[n], context)
                if font_key(path) != key:
                    raise DecisionError("建档期间字体已更换，请更新档案")
                answers.append(result)
                persist()
            return "built"
        except InvalidScore as exc:
            persist(error=str(exc))
            return "failed"
        except DecisionError as exc:
            # Authentication, endpoint and resource failures affect the
            # entire batch. Don't keep spending requests on every font.
            persist(error=str(exc))
            raise

    def _review(self, stage, views, images, context, instruction, levels):
        result = {}
        self.progress(stage, 0, len(images))
        for group in batched(images, self.adapter.batch_size):
            questions = [Question(f"candidate_{i}", instruction, levels, images[fid]) for i, fid in enumerate(group)]
            answers = self._ask(stage, views, questions, context)
            result.update((fid, answers[q.name]) for fid, q in zip(group, questions))
            self.progress(stage, len(result), len(images))
        return result

    def match(self, image):
        from src.backend_v2.font_matching import ranking, strokes

        self.progress("reference", 0, 2)
        ref = strokes.reference_data(image)
        library = {}
        for i, (fid, key) in enumerate(self.catalog.distinct(self.catalog.ready).items()):
            if i % 16 == 0:
                self.check()
            measures = self.archive.specimens(
                key,
                self.catalog.paths[fid],
                images=False,
                check=self.check,
                publish=lambda save: self.progress("reference", 0, 2, publish=save),
            )
            library[fid] = {**measures, "answers": self.catalog.ready[fid]}
        if not library:
            raise DecisionError("当前没有可匹配的档案，请先建档")
        self.evidence["cachedProfiles"] = len(library)
        with ExitStack() as stack:
            self._open(stack)
            self.progress("reference", 0, 2)
            base = self._ask("overall", ref["views"], rubric.ATTRIBUTE_QUESTIONS, rubric.ATTRIBUTE_CONTEXT)
            self.progress("reference", 1, 2)
            detail = self._ask("detail", [ref["card"]], rubric.DETAIL_QUESTIONS, rubric.DETAIL_CONTEXT)
            selection = ranking.shortlist(ref, base, detail, library)
            ids = selection[0]
            self.progress("shortlist", len(ids), len(library))
            reference = strokes.sheet(image, ref["height"])
            samples, reduced = {}, {}
            for fid in ids:
                self.check()
                views = self.archive.specimens(
                    self.catalog.keys[fid],
                    self.catalog.paths[fid],
                    images=True,
                    check=self.check,
                    publish=lambda save: self.progress("shortlist", len(ids), len(library), publish=save),
                )["images"]
                samples[fid] = base64.b64decode(views[0])
                d = read_reference(base64.b64decode(views[-1]))
                reduced[fid] = strokes.matched_sample(ref["height"], d, library[fid]["optics"][3]["native"])
            whole = self._review(
                "whole",
                ref["views"],
                samples,
                rubric.COMPARE_CONTEXT,
                rubric.COMPARE_INSTRUCTION,
                rubric.COMPARE_LEVELS,
            )
            matched = self._review(
                "matched", [reference], reduced, rubric.MATCH_CONTEXT, rubric.MATCH_INSTRUCTION, rubric.MATCH_LEVELS
            )
        ordered = ranking.finalize(selection, whole, matched)
        return {
            "action": "match",
            "method": "dual",
            "fontId": ordered[0],
            "candidateIds": ordered[:3],
            "shortlist": ids,
            "order": ordered,
            "revision": self.catalog.revision,
            "validCandidateCount": len(library),
        }
