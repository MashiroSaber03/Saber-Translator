"""Queue a frozen font match and execute it under the existing Worker fence."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import time
import base64
from urllib.parse import urlsplit
import uuid

from flask import Blueprint, jsonify, request
from sqlalchemy import Connection, Engine, Row, select

from src.backend_v2.api.request_helpers import (
    error_response,
    json_body,
    required_string,
    require_idempotency_key,
    validate_multipart_fields,
)
from src.backend_v2.auth.credential_broker import BROKER_TOKEN_ENV, credential_reference
from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.font_matching.config import (
    CACHE_DIRECTORY,
    DEFAULT_OCR_ASSIST_ENGINE,
    DOMAIN,
    MAX_PREFERRED_FONT_IDS,
    OCR_ASSIST_ENGINES,
    OCR_ASSIST_MODEL_IDS,
    VALEN_IDS,
    endpoint,
    model_supported,
)
from src.backend_v2.font_matching.decisions import DecisionError, OnlineDecisions
from src.backend_v2.font_matching.images import (
    MAX_UPLOAD_BYTES,
    UnsupportedSample,
    png,
    preview,
    read_reference,
    trim_reference,
)
from src.backend_v2.font_matching.pipeline import Evaluation
from src.backend_v2.font_matching.profiles import Catalog, FontArchive
from src.backend_v2.font_matching.valen_runtime import ValenDecisions, ValenSession
from src.backend_v2.jobs.repository import (
    AttemptFence,
    AttemptFenced,
    JobConflict,
    JobItemSpec,
    JobNotFound,
    JobQueueRepository,
    JobSpec,
    decode_job_config,
)
from src.backend_v2.rendering.fonts import resolve_font_paths
from src.backend_v2.runtime_profile import RuntimeProfile
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.platform_repositories import FontRepository, SettingsRepository
from src.backend_v2.storage.database import immediate_transaction
from src.backend_v2.storage.schema import assets, job_asset_inputs, jobs, NONTERMINAL_JOB_STATUSES
from src.shared.model_catalog import model_available
from src.storage_migrator.control import reject_links
from src.storage_migrator.paths import filesystem_path


LOCAL_STEP = "font_matching_local"
ONLINE_STEP = "font_matching_online"


def _lease_fingerprint(key: str) -> str:
    return hmac.digest(os.environ[BROKER_TOKEN_ENV].encode(), key.encode(), "sha256").hex()


def _profile_target(model: str, total: int, done: int = 0):
    # One fenced job step processes the whole library. Project work in faces for the task drawer.
    return {"name": f"建立字体风格档案 · {model}", "fontProfiles": {"completed": done, "total": total}}


def _active(connection: Connection, archive: FontArchive, *, include_matches=False):
    rows = connection.execute(
        select(jobs.c.id, jobs.c.status, jobs.c.config_json).where(
            jobs.c.kind == DOMAIN,
            jobs.c.owner_user_id == effective_owner_id(),
            jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
        )
    ).mappings()
    for row in rows:
        config = decode_job_config(row)
        if config.get("archive") == archive.key and (include_matches or config["action"] == "profiles"):
            return {"jobId": row["id"], "status": row["status"]}
    return None


class FontMatching:
    def __init__(
        self, engine: Engine, data_root: Path, profile: RuntimeProfile, *, session: ValenSession | None = None
    ) -> None:
        self.engine = engine
        self.profile = profile
        self.storage = AssetStorageService(data_root, engine)
        self.settings = SettingsRepository(engine)
        self.fonts = FontRepository(engine)
        self.session = session
        self.jobs = JobQueueRepository(engine)

    def configuration(self) -> dict:
        document = self.settings.load(domains=(DOMAIN, "translation"), runtime=True)
        selected = next((row for row in document["settings"] if row["domain"] == DOMAIN), None)
        if not selected or not selected["payload"].get("provider"):
            raise ValueError("请先选择本地 Valen 或在线决策模型")
        provider = selected["payload"]["provider"]
        ocr_engine = selected["payload"].get("ocrEngine", DEFAULT_OCR_ASSIST_ENGINE)
        if not isinstance(ocr_engine, str) or ocr_engine not in OCR_ASSIST_ENGINES:
            raise ValueError("无效的字体匹配 OCR 引擎")
        if ocr_engine != "none" and not model_available(OCR_ASSIST_MODEL_IDS[ocr_engine]):
            raise ValueError("所选字体匹配 OCR 模型尚未安装，请前往设置 → 更多 → 模型管理安装，或改选其他 OCR 引擎")
        raw_preferred = selected["payload"].get("preferredFontIds", [])
        if not isinstance(raw_preferred, list):
            raise ValueError("无效的首选主力字族设置")
        preferred_font_ids: list[str] = []
        seen_preferred: set[str] = set()
        for item in raw_preferred:
            if not isinstance(item, str):
                raise ValueError("无效的首选主力字族设置")
            fid = item.strip()
            if fid and fid not in seen_preferred:
                seen_preferred.add(fid)
                preferred_font_ids.append(fid)
            if len(preferred_font_ids) >= MAX_PREFERRED_FONT_IDS:
                break
        translation_entry = next((row for row in document["settings"] if row["domain"] == "translation"), None)
        ocr_language = (
            ((translation_entry["payload"] if translation_entry else {}).get("paddleOcrVl") or {}).get("sourceLanguage")
            or "japanese"
        )
        selector = selected["payload"].get("onlineModelId", provider)
        config = next(
            (
                row
                for row in document["providerSettings"]
                if row["payload"].get("onlineModelId", row["provider"]) == selector
            ),
            None,
        )
        payload = config["payload"] if config else {}
        model = payload.get("modelName", "").strip()
        if not model_supported(provider, model):
            raise ValueError("请选择支持图片评分的决策模型")
        result = {
            "provider": provider,
            "model": model,
            "ocrEngine": ocr_engine,
            "ocrLanguage": ocr_language,
            "preferredFontIds": preferred_font_ids,
        }
        if provider == "valen":
            if not model_available(VALEN_IDS[model]):
                raise ValueError("所选 Valen 权重尚未安装，请前往设置 → 更多 → 模型管理")
        else:
            version = config["credentialVersionId"] if config else None
            if not version and self.profile.browser_credentials:
                version = credential_reference(DOMAIN, provider)
            if not version:
                raise ValueError("请先在字体匹配设置中保存 API Key")
            try:
                key = self.settings.resolve_secret(version).get("api_key")
            except LookupError:
                key = None
            if not key:
                raise ValueError("请先在字体匹配设置中保存 API Key")
            result.update(
                onlineModelId=payload.get("onlineModelId"),
                baseUrl=endpoint(provider, payload.get("customBaseUrl", "")),
                credentialVersionId=version,
            )
            if self.profile.browser_credentials:
                result["leaseFingerprint"] = _lease_fingerprint(key)
        return result

    def catalog(self, config=None, *, check=None) -> Catalog:
        archive = FontArchive(self.storage.data_root, config or self.configuration())
        fonts = self.fonts.list()
        with self.engine.connect() as connection:
            paths = resolve_font_paths(connection, self.storage)
        return Catalog(archive, fonts, {item["id"]: Path(item["path"]) for item in paths}, check=check)

    def describe(self):
        config = self.configuration()
        catalog = self.catalog(config)
        with self.engine.connect() as connection:
            active = _active(connection, catalog.archive)
        return {
            "ready": True,
            "provider": config["provider"],
            "model": config["model"],
            "ocrEngine": config["ocrEngine"],
            "onlineModelId": config.get("onlineModelId"),
            "serviceHost": urlsplit(config["baseUrl"]).hostname if "baseUrl" in config else None,
            "profiles": {**catalog.status(), "active": active},
        }

    @staticmethod
    def _spec(catalog: Catalog, action: str, *, reference=None, retry_of_job_id=None, **params) -> JobSpec:
        config = catalog.archive.config
        credential = config.get("credentialVersionId")
        uses_local_model = config["provider"] == "valen" or (
            action == "match" and config.get("ocrEngine", DEFAULT_OCR_ASSIST_ENGINE) != "none"
        )
        return JobSpec(
            kind=DOMAIN,
            config={
                "action": action,
                "decision": config,
                "archive": catalog.archive.key,
                "revision": catalog.revision,
                **params,
            },
            items=(
                JobItemSpec(
                    page_id=None,
                    step_kinds=(LOCAL_STEP if uses_local_model else ONLINE_STEP,),
                    asset_inputs={"reference": reference} if reference else None,
                ),
            ),
            credential_snapshots={DOMAIN: credential} if credential else None,
            retry_of_job_id=retry_of_job_id,
            retry_mode="current" if retry_of_job_id else None,
            target_display=(
                _profile_target(config["model"], len(params["targets"]))
                if action == "profiles"
                else {"retryOfJobId": retry_of_job_id, "retryItemCount": 1}
                if retry_of_job_id
                else None
            ),
        )

    def build(self, action: str, revision: str, idempotency_key: str) -> str:
        if action not in {"update", "retry", "rebuild"}:
            raise ValueError("未知的建档操作")
        scope = "POST:font-profiles"
        payload = {"action": action, "revision": revision}
        replay = self.jobs.idempotency_replay(scope=scope, key=idempotency_key, payload=payload)
        if replay is not None:
            return replay["jobIds"][0]
        catalog = self.catalog()
        archive = catalog.archive
        with self.engine.connect() as connection:
            active = _active(connection, archive)
        if active:
            return active["jobId"]
        if revision != catalog.revision:
            raise JobConflict("模型、字库或档案已更新，请刷新后确认建档范围")
        targets = catalog.targets(action)
        if not targets:
            raise JobConflict("当前没有需要建立的档案，请刷新字库")
        original = archive.version.get("generation")
        generation = str(uuid.uuid4()) if action == "rebuild" or not original else original
        spec = self._spec(catalog, "profiles", targets=targets, generation=generation, previousGeneration=original)

        def validate(connection, _):
            if _active(connection, archive, include_matches=action == "rebuild"):
                raise JobConflict("正在使用此模型的字体档案，请等待任务完成")

        # Serialise the active-job check and enqueue, including submissions from other tabs.
        try:
            result = self.jobs.create_batch(
                display_name="建立字体风格档案",
                specs=(spec,),
                transaction_initializer=validate,
                idempotency_scope=scope,
                idempotency_key=idempotency_key,
                idempotency_payload=payload,
            )
        except JobConflict:
            with self.engine.connect() as connection:
                active = _active(connection, archive)
            if active:
                return active["jobId"]
            raise
        return result["jobIds"][0]

    def clear(self, revision: str):
        catalog = self.catalog()
        with immediate_transaction(self.engine) as connection:
            if _active(connection, catalog.archive, include_matches=True):
                raise JobConflict("请先结束当前模型的匹配或建档任务")
            if revision != catalog.revision:
                raise JobConflict("模型、字库或档案已变化，请刷新后重试")
            catalog.archive.clear()

    def submit(self, raw: bytes, idempotency_key: str, *, revision: str, partial: bool = False) -> dict:
        scope = "POST:font-matching"
        input_hash = {"referenceChecksum": hashlib.sha256(raw).hexdigest(), "revision": revision, "partial": partial}
        replay = self.jobs.idempotency_replay(scope=scope, key=idempotency_key, payload=input_hash)
        if replay is not None:
            return replay
        return self.jobs.create_batch(
            display_name="以图匹配字体",
            specs=(self.job_spec(raw, revision=revision, partial=partial),),
            idempotency_scope=scope,
            idempotency_key=idempotency_key,
            idempotency_payload=input_hash,
        )

    def job_spec(self, reference: bytes | str, *, revision=None, partial=False, retry_of_job_id=None) -> JobSpec:
        """Freeze the current model and the exact set of confirmed profiles."""
        catalog = self.catalog()
        if revision is not None and revision != catalog.revision:
            raise JobConflict("模型、字库或档案已变化，请重新匹配")
        if not catalog.ready:
            raise ValueError("当前没有已建档的可用字体，请先建立字体风格档案")
        if not partial and catalog.remaining:
            raise JobConflict("请先补充档案，或选择仅匹配已建档字体")
        if isinstance(reference, bytes):
            image = read_reference(reference)
            trim_reference(image)
            reference = self.storage.publish_bytes(
                png(image),
                extension="png",
                mime_type="image/png",
                width=image.width,
                height=image.height,
            ).id
        return self._spec(catalog, "match", reference=reference, retry_of_job_id=retry_of_job_id)

    def reference_asset(self, connection: Connection, job_id: str, item_id: str) -> Row | None:
        return connection.execute(
            select(assets.c.id, assets.c.relative_path)
            .join(job_asset_inputs, assets.c.id == job_asset_inputs.c.asset_id)
            .where(
                job_asset_inputs.c.job_id == job_id,
                job_asset_inputs.c.job_item_id == item_id,
                job_asset_inputs.c.binding_phase == "create",
                job_asset_inputs.c.role == "reference",
                assets.c.owner_user_id == effective_owner_id(),
                assets.c.integrity_status == "ok",
            )
        ).one_or_none()

    def _adapter(self, selected, check):
        provider = selected["provider"]
        if provider == "valen":
            cache = filesystem_path(self.storage.data_root / CACHE_DIRECTORY / effective_owner_id())
            for folder in (cache.parent.parent, cache.parent, cache):
                reject_links(folder)
            cache.mkdir(parents=True, exist_ok=True)
            return ValenDecisions(selected["model"], check, scratch=cache, session=self.session)
        if self.session:
            self.session.release()
        secret = self.settings.resolve_secret(selected["credentialVersionId"])
        key = secret.get("api_key", "")
        if not key or (
            self.profile.browser_credentials
            and not hmac.compare_digest(selected["leaseFingerprint"], _lease_fingerprint(key))
        ):
            raise DecisionError("本次任务的 API Key 已变更，请重新开始")
        return OnlineDecisions(provider, selected["model"], selected["baseUrl"], key)

    def handle(self, fence: AttemptFence, step: dict) -> dict:
        started = time.monotonic()
        config = self.jobs.attempt_config(fence)
        selected = config["decision"]
        step_id = step["stepId"]
        evidence = {
            "provider": selected["provider"],
            "model": selected["model"],
            "action": config.get("action", "match"),
        }

        def check():
            self.jobs.assert_attempt_active(fence)

        def progress(phase, done, total, *, publish=None, **extra):
            self.jobs.checkpoint_step(
                fence,
                step_id=step_id,
                checkpoint={
                    "action": evidence["action"],
                    "progress": {"phase": phase, "done": done, "total": total, **extra},
                },
                publisher=(lambda _: publish()) if publish else None,
                target_display=_profile_target(selected["model"], total, done) if phase == "profiles" else None,
            )

        try:
            catalog = self.catalog(selected, check=check)
            if config.get("archive") != catalog.archive.key:
                raise DecisionError("字体匹配算法或模型版本已更新，请从设置中建立档案后重新匹配")
            evidence["candidateCount"] = len(catalog.names)
            evaluation = Evaluation(
                self._adapter(selected, check),
                catalog,
                check,
                progress,
                evidence,
                ocr_engine=selected.get("ocrEngine", DEFAULT_OCR_ASSIST_ENGINE),
                ocr_language=selected.get("ocrLanguage", "japanese"),
                preferred_font_ids=selected.get("preferredFontIds") or (),
            )
            if config["action"] == "profiles":
                if catalog.archive.version.get("generation") not in {
                    config["generation"],
                    config["previousGeneration"],
                }:
                    raise DecisionError("建档版本已变更，请刷新后重新确认建档范围")
                result = evaluation.build(config["targets"], config["generation"])
            else:
                if not catalog.ready or catalog.revision != config["revision"]:
                    raise DecisionError("字库或档案已变化，请重新匹配")
                with self.engine.connect() as connection:
                    asset = self.reference_asset(connection, fence.job_id, step["itemId"])
                if asset is None:
                    raise LookupError("reference asset unavailable")
                reference = self.storage.resolve_relative_path(asset.relative_path)
                from PIL import Image

                with Image.open(reference) as image:
                    result = evaluation.match(image.convert("RGB"))
                if self.catalog(selected, check=check).revision != catalog.revision:
                    raise DecisionError("字库或档案已变化，请重新匹配")
        except AttemptFenced:
            raise
        except LookupError:
            message = "匹配所需字体、图片或凭据已不可用，请重新开始"
        except (DecisionError, ValueError) as exc:
            message = str(exc)
        except OSError:
            message = "无法读取匹配所需的文件，请核对字体库和磁盘"
        else:
            return {**result, **evidence, "elapsedSeconds": round(time.monotonic() - started, 3)}
        self.jobs.fail_step(
            fence,
            step_id=step_id,
            code="FONT_MATCH_FAILED",
            message=message,
            checkpoint={**evidence, "elapsedSeconds": round(time.monotonic() - started, 3)},
        )
        return {"__already_published__": True, "failed": True}

    def status(self, job_id):
        job = self.jobs.get_job(job_id)
        if job["kind"] != DOMAIN:
            raise JobNotFound("font match not found")
        step = job["items"][0]["steps"][0]
        value = step["checkpoint"] or {}
        response = {"status": job["status"], "progress": value.get("progress")}
        if job["status"] == "completed" and value.get("fontId"):
            keys = (
                "fontId",
                "method",
                "validCandidateCount",
                "elapsedSeconds",
                "candidateIds",
                "revision",
                "questionCount",
                "requestCount",
            )
            response["result"] = {key: value[key] for key in keys if key in value}
        elif step["error"]:
            response["error"] = step["error"]["message"]
        return response

    def previews(self, job_id, text):
        if not isinstance(text, str) or len(text) > 32768:
            raise ValueError("预览文字过长，请缩小选择范围")
        result = self.status(job_id).get("result")
        if not result or not result.get("candidateIds"):
            raise JobConflict("尚无可预览的字体，请重新匹配")
        catalog = self.catalog()
        if result["revision"] != catalog.revision:
            raise JobConflict("模型、字库或档案已变化，请重新匹配")
        items = []
        for fid in result["candidateIds"]:
            item = {"fontId": fid, "name": catalog.names[fid]}
            try:
                rendered, missing = preview(catalog.paths[fid], text)
                if missing:
                    item["problem"] = "缺少字形：" + missing
                else:
                    item["png"] = base64.b64encode(rendered).decode("ascii")
            except (OSError, UnsupportedSample):
                item["problem"] = "无法读取或渲染此字款"
            items.append(item)
        return items


def create_font_matching_blueprint(*, engine: Engine, data_root: Path, profile: RuntimeProfile) -> Blueprint:
    blueprint = Blueprint("font_matching_v2", __name__, url_prefix="/api/v2/font-matching")
    service = FontMatching(engine, data_root, profile)

    @blueprint.errorhandler(ValueError)
    def invalid(error):
        return error_response("invalid_font_match", str(error), 422)

    @blueprint.errorhandler(JobConflict)
    def conflict(error):
        return error_response("job_conflict", str(error), 409)

    @blueprint.errorhandler(LookupError)
    def missing(error):
        return error_response("not_found", "匹配所需资源不存在", 404)

    @blueprint.get("/configuration")
    def configuration():
        try:
            return jsonify(service.describe())
        except ValueError as error:
            return jsonify({"ready": False, "message": str(error)})

    @blueprint.post("/profiles")
    def build():
        body = json_body(allowed_keys={"action", "revision"})
        job_id = service.build(
            required_string(body, "action"), required_string(body, "revision"), require_idempotency_key()
        )
        return jsonify({"jobId": job_id}), 202

    @blueprint.post("/profiles/clear")
    def clear():
        body = json_body(allowed_keys={"revision"})
        service.clear(required_string(body, "revision"))
        return "", 204

    @blueprint.post("/jobs")
    def submit():
        request.max_content_length = MAX_UPLOAD_BYTES + 64 * 1024
        validate_multipart_fields(allowed_file_keys={"reference"}, allowed_form_keys={"revision", "partial"})
        files = request.files.getlist("reference")
        if len(files) != 1:
            raise ValueError("请一次提交一张参考文字图片")
        return jsonify(
            service.submit(
                files[0].stream.read(MAX_UPLOAD_BYTES + 1),
                require_idempotency_key(),
                revision=required_string(request.form, "revision"),
                partial=request.form.get("partial") == "true",
            )
        ), 202

    @blueprint.get("/jobs/<job_id>")
    def status(job_id):
        return jsonify(service.status(job_id))

    @blueprint.post("/jobs/<job_id>/previews")
    def previews(job_id):
        body = json_body(allowed_keys={"text"})
        return jsonify({"items": service.previews(job_id, body.get("text", ""))})

    return blueprint
