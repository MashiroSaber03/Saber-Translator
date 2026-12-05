"""Build a shareable diagnosis from one job's durable records and runtime log."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

from src.backend_v2.jobs.repository import JobQueueRepository
from src.backend_v2.logging_config import read_job_log
from src.backend_v2.redaction import redact_sensitive_text, redact_sensitive_value
from src.shared.user_logging import job_label
from src.version import APP_VERSION, STORAGE_VERSION


def build_job_log(
    repository: JobQueueRepository,
    data_root: Path,
    job_id: str,
    *,
    browser_credentials: bool,
) -> BytesIO:
    job = repository.get_job(job_id)
    secrets = repository.job_secret_values(job_id)

    def summary(value: object) -> str:
        return json.dumps(
            redact_sensitive_value(value, secret_values=secrets),
            ensure_ascii=False,
        )

    def failure(error: object) -> str:
        if not browser_credentials:
            return summary(error)
        # Older public-mode errors may predate worker-side browser-key redaction.
        return summary({"code": error.get("code") if isinstance(error, dict) else None})

    lines = [
        f"Saber-Translator {APP_VERSION} · 任务日志（存储版本 {STORAGE_VERSION}）",
        f"任务 ID  {job_id}",
        f"类型  {job_label(job['kind'])} ({job['kind']})",
        f"状态  {job['status']}",
        f"创建时间  {job['createdAt']}",
        f"开始时间  {job['startedAt'] or '—'}",
        f"结束时间  {job['finishedAt'] or '—'}",
        f"处理项统计  {summary(job['counts'])}",
        f"配置摘要  {summary(job['configSummary'])}",
    ]
    if job["failedItems"]:
        lines.extend(("", "失败项"))
        for item in job["failedItems"]:
            lines.append(
                f"第 {item['ordinal']} 项 · {item['stepKind'] or '任务'}  {failure(item['error'])}"
            )

    lines.extend(("", "最近的任务事件（最多 50 条）"))
    for event in job["recentEvents"]:
        line = f"{event['createdAt']}  #{event['eventId']}  {event['type']}"
        if event["type"] == "job_failed":
            payload = event["payload"]
            error = payload.get("error") or {
                key: payload[key] for key in ("code", "message") if key in payload
            }
            line += f"  {failure(error)}"
        lines.append(line)

    lines.extend(("", "任务运行日志（本机时间，保留范围内）"))
    runtime_lines = read_job_log(data_root, job_id)
    if runtime_lines:
        lines.extend(redact_sensitive_text(line, secret_values=secrets) for line in runtime_lines)
    else:
        lines.append("暂无可关联的运行日志。可参阅上面的任务记录。")
    return BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
