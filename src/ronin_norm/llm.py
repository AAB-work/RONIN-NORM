from __future__ import annotations

import re
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from ronin_norm.schemas import ClusterDecision, ClusterSummary, IssueCandidate, NormalizedIssue


FENCED_BLOCK_RE = re.compile(r"^\s*```(?:\w+)?\s*(?P<body>.*?)\s*```\s*$", re.DOTALL)
ISSUE_HEADER_RE = re.compile(r"^\[(?P<issue_id>[^\]]+)\]\s*$")
TAG_LINE_RE = re.compile(r"^(?P<key>[A-Z_]+):\s*(?P<value>.*)$")


class LLMSettings(BaseModel):
    base_url: str = Field(default="http://127.0.0.1:8000")
    model: str = Field(default="llm-model")
    api_key: str | None = None
    timeout_seconds: float = 180.0
    temperature: float = 0.0
    max_tokens: int = 1400
    disable_thinking: bool = True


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
            "Для каждого пункта верни компактный текстовый блок без JSON. "
            "Сохраняй смысл, но убирай второстепенные детали, номера, даты и повторяющиеся формулировки. "
            "Выдели корневую причину так, чтобы похожие претензии можно было группировать вместе. "
            "Не выдумывай факты и не объединяй разные пункты."
        )
        user_prompt = (
            "Верни блок для каждого issue строго в таком формате:\n"
            "[issue-id]\n"
            "SHORT_NAME: ...\n"
            "FINAL: ...\n"
            "DESCRIPTION: ...\n"
            "KEYWORDS: слово 1; слово 2; слово 3\n"
            "EDITS:\n"
            "- DEL: ...\n"
            "- REPL: старое => новое\n\n"
            "Правила:\n"
            "1. SHORT_NAME = 4-10 слов, без номеров и цитат.\n"
            "2. FINAL = короткая формулировка повторяемой корневой причины.\n"
            "3. DESCRIPTION = 1-2 предложения о сути нарушения.\n"
            "4. KEYWORDS = 3-8 ключевых слов или фраз через ';'.\n"
            "5. EDITS должны содержать только точечные удаления/замены, без переписывания всего текста.\n"
            "6. Не используй JSON, markdown-таблицы и пояснения вне блоков.\n\n"
            "Входные пункты:\n"
            f"{_render_issue_batch(issues)}"
        )
        raw = await self._chat_text(system_prompt, user_prompt, max_tokens=max(self.settings.max_tokens, 1800))
        rows = parse_normalization_response(raw)
        normalized_by_id: dict[str, NormalizedIssue] = {}
        for issue in issues:
            normalized_by_id[issue.issue_id] = self._fallback_issue(issue)
        for issue_id, row in rows.items():
            if issue_id not in normalized_by_id:
                continue
            fallback = normalized_by_id[issue_id]
            normalized_by_id[issue_id] = NormalizedIssue(
                issue_id=issue_id,
                source_ref=fallback.source_ref,
                raw_text=fallback.raw_text,
                short_name=_clean_field(row.get("SHORT_NAME")) or fallback.short_name,
                reason=_clean_field(row.get("FINAL")) or fallback.reason,
                description=_clean_field(row.get("DESCRIPTION")) or fallback.description,
                keywords=_parse_keywords_line(row.get("KEYWORDS")) or fallback.keywords,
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
        user_prompt = (
            "Верни только один из двух вариантов ниже.\n\n"
            "Вариант 1:\n"
            "ASSIGN: cluster-0001\n"
            "RATIONALE: ...\n\n"
            "Вариант 2:\n"
            "CREATE\n"
            "TITLE: ...\n"
            "DESCRIPTION: ...\n"
            "KEYWORDS: слово 1; слово 2; слово 3\n"
            "RATIONALE: ...\n\n"
            "assign используй только если причина действительно та же. "
            "Если сомневаешься, создавай новый кластер. Не используй JSON.\n\n"
            "Новый пункт:\n"
            f"{_render_issue_for_choice(issue)}\n\n"
            "Кандидаты:\n"
            f"{_render_cluster_candidates(candidates)}"
        )
        raw = await self._chat_text(system_prompt, user_prompt, max_tokens=700)
        return parse_cluster_decision_response(raw, issue)

    async def should_merge_clusters(
        self,
        left: ClusterSummary,
        right: ClusterSummary,
    ) -> bool:
        system_prompt = (
            "Ты проверяешь, являются ли два кластера одной и той же корневой причиной. "
            "Смотри на смысл причины, а не на общую бюрократическую лексику."
        )
        user_prompt = (
            "Верни только одну строку:\n"
            "MERGE: yes\n"
            "или\n"
            "MERGE: no\n\n"
            "Левый кластер:\n"
            f"{_render_cluster_candidate(left)}\n\n"
            "Правый кластер:\n"
            f"{_render_cluster_candidate(right)}"
        )
        raw = await self._chat_text(system_prompt, user_prompt, max_tokens=200)
        return parse_merge_decision_response(raw)

    async def _chat_text(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> str:
        url = f"{self.settings.base_url.rstrip('/')}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        payload = self._build_chat_payload(system_prompt, user_prompt, max_tokens=max_tokens)
        async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
            message = await self._post_chat(client, url, headers, payload)
            content = _message_content_to_text(message.get("content"))
            reasoning = _message_content_to_text(
                message.get("reasoning") or message.get("reasoning_content")
            )
            if content:
                return content
            if reasoning:
                retry_payload = self._build_chat_payload(
                    system_prompt,
                    user_prompt,
                    max_tokens=max_tokens,
                    force_disable_thinking=True,
                )
                retry_message = await self._post_chat(client, url, headers, retry_payload)
                retry_content = _message_content_to_text(retry_message.get("content"))
                if retry_content:
                    return retry_content
                raise ValueError(
                    "Model returned reasoning without final content. "
                    "Disable thinking mode in vLLM with chat_template_kwargs "
                    "or server default chat template kwargs."
                )
        raise ValueError(
            "Model returned empty content instead of text protocol."
        )

    def _build_chat_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        force_disable_thinking: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.settings.temperature,
            "max_tokens": max_tokens or self.settings.max_tokens,
        }
        chat_template_kwargs = _chat_template_kwargs(
            disable_thinking=self.settings.disable_thinking or force_disable_thinking,
            force_disable_thinking=force_disable_thinking,
        )
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        return payload

    async def _post_chat(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]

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


def parse_normalization_response(content: Any) -> dict[str, dict[str, str]]:
    stripped = _normalize_response_text(content)
    rows: dict[str, dict[str, str]] = {}
    current_issue_id: str | None = None
    current_fields: dict[str, str] = {}

    def flush() -> None:
        nonlocal current_issue_id, current_fields
        if current_issue_id:
            rows[current_issue_id] = dict(current_fields)

    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = ISSUE_HEADER_RE.match(line)
        if header:
            flush()
            current_issue_id = header.group("issue_id").strip()
            current_fields = {}
            continue
        if current_issue_id is None:
            continue
        match = TAG_LINE_RE.match(line)
        if not match:
            continue
        key = match.group("key").strip().upper()
        value = match.group("value").strip()
        current_fields[key] = value
    flush()
    return rows


def parse_cluster_decision_response(content: Any, issue: NormalizedIssue) -> ClusterDecision:
    stripped = _normalize_response_text(content)
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    mode: str | None = None
    fields: dict[str, str] = {}

    for line in lines:
        upper = line.upper()
        if upper.startswith("ASSIGN"):
            mode = "assign"
            cluster_id = _extract_value_after_prefix(line, "ASSIGN")
            if cluster_id:
                fields["CLUSTER_ID"] = cluster_id
            continue
        if upper == "CREATE" or upper.startswith("CREATE:"):
            mode = "create"
            continue
        match = TAG_LINE_RE.match(line)
        if not match:
            continue
        fields[match.group("key").strip().upper()] = match.group("value").strip()

    if mode == "assign":
        cluster_id = _clean_field(fields.get("CLUSTER_ID"))
        if cluster_id:
            return ClusterDecision(
                action="assign",
                cluster_id=cluster_id,
                rationale=_clean_field(fields.get("RATIONALE")),
            )

    return ClusterDecision(
        action="create",
        title=_clean_field(fields.get("TITLE")) or issue.short_name,
        description=_clean_field(fields.get("DESCRIPTION")) or issue.reason,
        keywords=_parse_keywords_line(fields.get("KEYWORDS")) or issue.keywords,
        rationale=_clean_field(fields.get("RATIONALE")),
    )


def parse_merge_decision_response(content: Any) -> bool:
    stripped = _normalize_response_text(content)
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("MERGE"):
            value = _extract_value_after_prefix(line, "MERGE")
            return _parse_yes_no(value)
    raise ValueError(f"Model did not return MERGE decision: {stripped[:400]}")


def _clean_field(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    parts.append(text)
                continue
            if not isinstance(item, dict):
                continue
            text = _clean_field(item.get("text"))
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    return ""


def _parse_keywords_line(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        raw_items = value
    else:
        raw_items = re.split(r"[;,]", str(value))
    result: list[str] = []
    for item in raw_items:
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


def _normalize_response_text(content: Any) -> str:
    if content is None:
        raise ValueError("Model returned empty content instead of text protocol.")
    if not isinstance(content, str):
        raise ValueError(f"Model returned non-text payload: {type(content).__name__}")
    stripped = content.strip()
    if not stripped:
        raise ValueError("Model returned empty content instead of text protocol.")
    fenced = FENCED_BLOCK_RE.match(stripped)
    if fenced:
        stripped = fenced.group("body").strip()
    return stripped


def _extract_value_after_prefix(line: str, prefix: str) -> str | None:
    raw = line[len(prefix) :].strip()
    if raw.startswith(":"):
        raw = raw[1:].strip()
    return _clean_field(raw)


def _parse_yes_no(value: Any) -> bool:
    text = (_clean_field(value) or "").casefold()
    if text in {"yes", "y", "true", "1", "merge"}:
        return True
    if text in {"no", "n", "false", "0", "keep_separate"}:
        return False
    raise ValueError(f"Unsupported yes/no value: {value}")


def _chat_template_kwargs(*, disable_thinking: bool, force_disable_thinking: bool) -> dict[str, bool] | None:
    if not disable_thinking and not force_disable_thinking:
        return None
    return {
        "enable_thinking": False,
        "thinking": False,
    }


def _render_issue_batch(issues: list[IssueCandidate]) -> str:
    return "\n\n".join(_render_issue_prompt(issue) for issue in issues)


def _render_issue_prompt(issue: IssueCandidate) -> str:
    return (
        f"[{issue.issue_id}]\n"
        f"SOURCE_REF: {issue.source_ref or '-'}\n"
        "TEXT:\n"
        f"{issue.raw_text[:1800].strip()}\n"
        "<<<END_ISSUE>>>"
    )


def _render_issue_for_choice(issue: NormalizedIssue) -> str:
    keywords = "; ".join(issue.keywords) if issue.keywords else "-"
    return (
        f"ISSUE_ID: {issue.issue_id}\n"
        f"SHORT_NAME: {issue.short_name}\n"
        f"REASON: {issue.reason}\n"
        f"DESCRIPTION: {issue.description}\n"
        f"KEYWORDS: {keywords}"
    )


def _render_cluster_candidates(candidates: list[ClusterSummary]) -> str:
    return "\n\n".join(_render_cluster_candidate(candidate) for candidate in candidates)


def _render_cluster_candidate(candidate: ClusterSummary) -> str:
    keywords = "; ".join(candidate.keywords) if candidate.keywords else "-"
    examples = "; ".join(candidate.examples[:3]) if candidate.examples else "-"
    return (
        f"[{candidate.cluster_id}]\n"
        f"TITLE: {candidate.title}\n"
        f"DESCRIPTION: {candidate.description}\n"
        f"KEYWORDS: {keywords}\n"
        f"EXAMPLES: {examples}\n"
        f"COUNT: {len(candidate.issue_ids)}"
    )
