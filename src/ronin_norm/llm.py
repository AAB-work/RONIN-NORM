from __future__ import annotations

import json
import re
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from ronin_norm.schemas import ClusterDecision, ClusterSummary, IssueCandidate, NormalizedIssue


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(?P<body>[\[{].*[\]}])\s*```", re.DOTALL)


class LLMSettings(BaseModel):
    base_url: str = Field(default="http://127.0.0.1:8000")
    model: str = Field(default="llm-model")
    api_key: str | None = None
    timeout_seconds: float = 180.0
    temperature: float = 0.0
    max_tokens: int = 1400


class NormLLM(Protocol):
    async def normalize_issues(self, issues: list[IssueCandidate]) -> list[NormalizedIssue]:
        ...

    async def choose_cluster(
        self,
        issue: NormalizedIssue,
        candidates: list[ClusterSummary],
    ) -> ClusterDecision:
        ...

    async def should_merge_clusters(
        self,
        left: ClusterSummary,
        right: ClusterSummary,
    ) -> bool:
        ...


class VLLMNormLLM:
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    async def normalize_issues(self, issues: list[IssueCandidate]) -> list[NormalizedIssue]:
        system_prompt = (
            "Ты нормализуешь претензии из регуляторного документа. "
            "Для каждого пункта верни строго один объект JSON. "
            "Сохраняй смысл, но убирай второстепенные детали, номера, даты и повторяющиеся формулировки. "
            "Выдели корневую причину так, чтобы похожие претензии можно было группировать вместе. "
            "Не выдумывай факты и не объединяй разные пункты."
        )
        payload = {
            "issues": [
                {
                    "issue_id": issue.issue_id,
                    "source_ref": issue.source_ref,
                    "raw_text": issue.raw_text[:1800],
                }
                for issue in issues
            ]
        }
        user_prompt = (
            "Верни JSON-объект вида "
            '{"issues":[{"issue_id":"...","short_name":"...","reason":"...","description":"...","keywords":["..."]}]}.\n'
            "Правила:\n"
            "1. short_name = 4-10 слов, без номеров и цитат.\n"
            "2. reason = короткая формулировка причины повторяемой проблемы.\n"
            "3. description = 1-2 предложения о сути нарушения.\n"
            "4. keywords = 3-8 ключевых слов или фраз.\n"
            "5. issue_id должен полностью совпасть с входным.\n\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        raw = await self._chat_json(system_prompt, user_prompt, max_tokens=max(self.settings.max_tokens, 1800))
        rows = raw.get("issues") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            return [self._fallback_issue(issue) for issue in issues]
        normalized_by_id: dict[str, NormalizedIssue] = {}
        for issue in issues:
            normalized_by_id[issue.issue_id] = self._fallback_issue(issue)
        for row in rows:
            if not isinstance(row, dict):
                continue
            issue_id = str(row.get("issue_id") or "").strip()
            if issue_id not in normalized_by_id:
                continue
            fallback = normalized_by_id[issue_id]
            normalized_by_id[issue_id] = NormalizedIssue(
                issue_id=issue_id,
                source_ref=fallback.source_ref,
                raw_text=fallback.raw_text,
                short_name=_clean_field(row.get("short_name")) or fallback.short_name,
                reason=_clean_field(row.get("reason")) or fallback.reason,
                description=_clean_field(row.get("description")) or fallback.description,
                keywords=_clean_keywords(row.get("keywords")) or fallback.keywords,
            )
        return [normalized_by_id[issue.issue_id] for issue in issues]

    async def choose_cluster(
        self,
        issue: NormalizedIssue,
        candidates: list[ClusterSummary],
    ) -> ClusterDecision:
        system_prompt = (
            "Ты распределяешь претензии по кластерам причин. "
            "Если новый пункт совпадает по корневой причине с существующим кластером, выбери его. "
            "Если причина новая, создай новый кластер. "
            "Нельзя выбирать кластер только по общим словам вроде 'контроль', 'документ', 'процедура'."
        )
        payload = {
            "issue": {
                "issue_id": issue.issue_id,
                "short_name": issue.short_name,
                "reason": issue.reason,
                "description": issue.description,
                "keywords": issue.keywords,
            },
            "candidates": [candidate.model_dump() for candidate in candidates],
        }
        user_prompt = (
            "Верни только JSON-объект вида "
            '{"action":"assign","cluster_id":"cluster-0001","rationale":"..."} '
            "или "
            '{"action":"create","title":"...","description":"...","keywords":["..."],"rationale":"..."}.\n'
            "assign используй только если причина действительно та же. "
            "Если сомневаешься, создавай новый кластер.\n\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        raw = await self._chat_json(system_prompt, user_prompt, max_tokens=700)
        if not isinstance(raw, dict):
            return ClusterDecision(action="create", title=issue.short_name, description=issue.reason, keywords=issue.keywords)
        action = str(raw.get("action") or "").strip().casefold()
        if action == "assign":
            cluster_id = _clean_field(raw.get("cluster_id"))
            if cluster_id:
                return ClusterDecision(
                    action="assign",
                    cluster_id=cluster_id,
                    rationale=_clean_field(raw.get("rationale")),
                )
        return ClusterDecision(
            action="create",
            title=_clean_field(raw.get("title")) or issue.short_name,
            description=_clean_field(raw.get("description")) or issue.reason,
            keywords=_clean_keywords(raw.get("keywords")) or issue.keywords,
            rationale=_clean_field(raw.get("rationale")),
        )

    async def should_merge_clusters(
        self,
        left: ClusterSummary,
        right: ClusterSummary,
    ) -> bool:
        system_prompt = (
            "Ты проверяешь, являются ли два кластера одной и той же корневой причиной. "
            "Смотри на смысл причины, а не на общую бюрократическую лексику."
        )
        payload = {"left": left.model_dump(), "right": right.model_dump()}
        user_prompt = (
            'Верни только JSON-объект {"merge": true} или {"merge": false}.\n\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        raw = await self._chat_json(system_prompt, user_prompt, max_tokens=200)
        return bool(isinstance(raw, dict) and raw.get("merge") is True)

    async def _chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> Any:
        url = f"{self.settings.base_url.rstrip('/')}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.settings.temperature,
            "max_tokens": max_tokens or self.settings.max_tokens,
        }
        async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        content = data["choices"][0]["message"]["content"]
        return parse_json_response(content)

    def _fallback_issue(self, issue: IssueCandidate) -> NormalizedIssue:
        compact = " ".join(issue.raw_text.split())
        short_name = compact[:120]
        if len(compact) > 120:
            short_name = short_name.rsplit(" ", 1)[0] + "..."
        return NormalizedIssue(
            issue_id=issue.issue_id,
            source_ref=issue.source_ref,
            raw_text=issue.raw_text,
            short_name=short_name,
            reason=compact[:280],
            description=compact[:500],
            keywords=_keywords_from_text(compact),
        )


def parse_json_response(content: str) -> Any:
    stripped = content.strip()
    fenced = JSON_BLOCK_RE.search(stripped)
    if fenced:
        stripped = fenced.group("body").strip()
    for candidate in (stripped, _extract_json_object(stripped)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Model did not return valid JSON: {content[:400]}")


def _extract_json_object(text: str) -> str | None:
    start_positions = [pos for pos in (text.find("{"), text.find("[")) if pos >= 0]
    if not start_positions:
        return None
    start = min(start_positions)
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _clean_field(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_keywords(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        keyword = _clean_field(item)
        if keyword and keyword not in result:
            result.append(keyword)
    return result[:8]


def _keywords_from_text(text: str) -> list[str]:
    words = re.findall(r"[A-Za-zА-Яа-я0-9][A-Za-zА-Яа-я0-9-]{2,}", text.casefold())
    result: list[str] = []
    for word in words:
        if word not in result:
            result.append(word)
        if len(result) >= 6:
            break
    return result
