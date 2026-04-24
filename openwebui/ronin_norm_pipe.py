"""
title: RONIN NORM
author: A.A.
version: 0.1
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import mimetypes

import httpx
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        RONIN_NORM_API_URL: str = Field(
            default="http://host.docker.internal:9010/v1/analyze",
            description="RONIN NORM analysis endpoint.",
        )
        TIMEOUT_SECONDS: int = Field(
            default=0,
            description="HTTP timeout in seconds. 0 means no timeout.",
        )
        OPENWEBUI_UPLOADS_DIR: str = Field(
            default="/app/backend/data/uploads",
            description="Local uploads directory inside the Open WebUI container.",
        )
        MAX_MESSAGE_TEXT_CHARS: int = Field(
            default=800000,
            description="Maximum raw message text passed to the service when no file is attached.",
        )
        PREFER_RAW_UPLOAD: bool = Field(
            default=True,
            description="If the original uploaded file is available, send it to the backend instead of extracted text.",
        )

    def __init__(self) -> None:
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "ronin-norm-cluster", "name": "RONIN NORM Cluster"}]

    async def pipe(
        self,
        body: dict,
        __user__: dict,
        __files__: Optional[list[dict]] = None,
        __metadata__: Optional[dict] = None,
        __event_emitter__=None,
    ) -> Any:
        await _emit_status(__event_emitter__, "reading", "Готовлю документ к анализу")

        files = __files__ if __files__ is not None else (__metadata__ or {}).get("files", [])
        filename = None
        text, upload_path = _extract_text_and_path(files, self.valves.OPENWEBUI_UPLOADS_DIR)
        if files:
            filename = _extract_filename(files[0])

        if not text:
            text = _latest_user_text(body.get("messages", []))
            if len(text) > self.valves.MAX_MESSAGE_TEXT_CHARS:
                text = text[: self.valves.MAX_MESSAGE_TEXT_CHARS]

        if not text.strip() and upload_path is None:
            if files:
                return {
                    "error": {
                        "detail": (
                            "Файл прикреплен, но Open WebUI не передал ни извлеченный текст, ни путь к upload. "
                            "Проверьте настройку OPENWEBUI_UPLOADS_DIR и доступность файла внутри контейнера Open WebUI."
                        )
                    }
                }
            return {
                "error": {
                    "detail": "Прикрепите PDF/DOCX/TXT с претензиями или вставьте сам документ в сообщение."
                }
            }

        await _emit_status(__event_emitter__, "analyzing", "Отправляю документ в RONIN NORM")
        timeout = None if self.valves.TIMEOUT_SECONDS <= 0 else httpx.Timeout(self.valves.TIMEOUT_SECONDS)
        use_upload = _should_send_raw_upload(
            upload_path=upload_path,
            text=text,
            prefer_raw_upload=self.valves.PREFER_RAW_UPLOAD,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                if use_upload:
                    content_type = mimetypes.guess_type(upload_path.name)[0] or "application/octet-stream"
                    response = await client.post(
                        self.valves.RONIN_NORM_API_URL.rstrip("/") + "-upload",
                        files={"file": (filename or upload_path.name, upload_path.read_bytes(), content_type)},
                    )
                else:
                    response = await client.post(
                        self.valves.RONIN_NORM_API_URL,
                        json={"text": text, "filename": filename},
                    )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as error:
            return {
                "error": {
                    "detail": f"RONIN NORM HTTP {error.response.status_code}: {error.response.text}"
                }
            }
        except Exception as error:
            return {
                "error": {
                    "detail": (
                        f"RONIN NORM request failed: {error}. "
                        "Проверьте RONIN_NORM_API_URL, доступность backend и настройки valves."
                    )
                }
            }

        await _emit_status(
            __event_emitter__,
            "done",
            f"Найдено {data.get('issue_count', '?')} претензий и {data.get('cluster_count', '?')} кластеров",
            done=True,
        )
        content = data.get("markdown") or _render_fallback(data)
        if body.get("stream"):
            return _stream_text(content)
        return content


def _extract_text_and_path(files: list[dict], uploads_dir: str) -> tuple[str, Path | None]:
    parts: list[str] = []
    upload_path: Path | None = None
    for item in files or []:
        file_info = item.get("file") or {}
        data = file_info.get("data") or {}
        content = data.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
            continue
        file_id = file_info.get("id")
        filename = file_info.get("filename")
        if not file_id or not filename:
            continue
        path = Path(uploads_dir) / f"{file_id}_{filename}"
        if path.exists():
            upload_path = path
    return "\n\n".join(parts).strip(), upload_path


def _extract_filename(file_item: dict) -> str | None:
    if not isinstance(file_item, dict):
        return None
    return (
        file_item.get("name")
        or ((file_item.get("file") or {}).get("filename"))
        or ((file_item.get("file") or {}).get("meta") or {}).get("name")
    )


def _should_send_raw_upload(upload_path: Path | None, text: str, prefer_raw_upload: bool) -> bool:
    if upload_path is None:
        return False
    if prefer_raw_upload:
        return True
    return not text.strip()


def _latest_user_text(messages: list[dict]) -> str:
    if not messages:
        return ""
    last = messages[-1]
    if last.get("role") != "user":
        return ""
    return _content_to_text(last.get("content")).strip()


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _render_fallback(data: dict) -> str:
    lines = [
        "# Кластеризация претензий",
        "",
        f"- Претензий: {data.get('issue_count', '?')}",
        f"- Кластеров: {data.get('cluster_count', '?')}",
        "",
    ]
    for cluster in data.get("clusters", [])[:15]:
        title = cluster.get("title", "Без названия")
        cluster_id = cluster.get("cluster_id", "cluster")
        count = len(cluster.get("issue_ids", []))
        lines.append(f"## {cluster_id} · {title} ({count})")
        description = cluster.get("description")
        if description:
            lines.append(description)
        lines.append("")
    return "\n".join(lines).strip()


async def _emit_status(__event_emitter__, level: str, description: str, done: bool = False) -> None:
    if __event_emitter__ is None:
        return
    await __event_emitter__(
        {
            "type": "status",
            "data": {
                "status": "complete" if done else "in_progress",
                "level": level,
                "description": description,
                "done": done,
            },
        }
    )


def _stream_text(text: str):
    async def _generator():
        yield text

    return _generator()
