from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import re

from ronin_norm.llm import NormLLM
from ronin_norm.schemas import ClusterDecision, ClusterSummary, NormalizedIssue


STOPWORDS = {
    "без",
    "была",
    "были",
    "быть",
    "все",
    "всех",
    "где",
    "для",
    "его",
    "если",
    "есть",
    "или",
    "как",
    "когда",
    "между",
    "менее",
    "над",
    "нам",
    "наш",
    "него",
    "них",
    "нужно",
    "она",
    "они",
    "оно",
    "под",
    "при",
    "так",
    "также",
    "только",
    "уже",
    "эти",
    "это",
    "этот",
    "организация",
    "организации",
    "порядок",
    "процесс",
    "процедура",
    "процедуры",
    "требование",
    "требования",
    "документ",
    "документы",
    "контроль",
    "нарушение",
    "нарушения",
}
TOKEN_RE = re.compile(r"[a-zа-я0-9][a-zа-я0-9-]{2,}", re.IGNORECASE)


@dataclass(slots=True)
class ClusterState:
    summary: ClusterSummary
    token_weights: dict[str, float] = field(default_factory=dict)


class IncrementalClusterer:
    def __init__(self, llm: NormLLM) -> None:
        self.llm = llm
        self._clusters: dict[str, ClusterState] = {}
        self._next_index = 1

    async def add_issue(self, issue: NormalizedIssue) -> str:
        if not self._clusters:
            cluster = self._create_cluster(issue)
            issue.cluster_id = cluster.summary.cluster_id
            return cluster.summary.cluster_id

        ranked = self.rank_clusters(issue)
        if ranked:
            top_cluster, top_score = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else 0.0
            if top_score >= 0.88:
                self._attach_issue(top_cluster, issue)
                return top_cluster.summary.cluster_id
            if top_score >= 0.72 and top_score - second_score >= 0.12:
                self._attach_issue(top_cluster, issue)
                return top_cluster.summary.cluster_id
            if top_score < 0.22:
                cluster = self._create_cluster(issue)
                issue.cluster_id = cluster.summary.cluster_id
                return cluster.summary.cluster_id

        candidates = [cluster.summary for cluster, _score in ranked[:5]]
        if not candidates:
            cluster = self._create_cluster(issue)
            issue.cluster_id = cluster.summary.cluster_id
            return cluster.summary.cluster_id

        decision = await self.llm.choose_cluster(issue, candidates)
        if decision.action == "assign" and decision.cluster_id in self._clusters:
            state = self._clusters[decision.cluster_id]
            self._attach_issue(state, issue)
            return state.summary.cluster_id

        cluster = self._create_cluster(issue, decision=decision)
        issue.cluster_id = cluster.summary.cluster_id
        return cluster.summary.cluster_id

    def rank_clusters(self, issue: NormalizedIssue) -> list[tuple[ClusterState, float]]:
        issue_weights = _weighted_tokens(issue.short_name, issue.reason, issue.description, issue.keywords)
        ranked = [
            (cluster, _cosine_similarity(issue_weights, cluster.token_weights))
            for cluster in self._clusters.values()
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    async def merge_similar_clusters(self) -> None:
        cluster_ids = list(self._clusters)
        scored_pairs: list[tuple[float, str, str]] = []
        for left_id, right_id in combinations(cluster_ids, 2):
            left = self._clusters[left_id]
            right = self._clusters[right_id]
            score = _cosine_similarity(left.token_weights, right.token_weights)
            if score >= 0.45:
                scored_pairs.append((score, left_id, right_id))
        scored_pairs.sort(reverse=True)

        for score, left_id, right_id in scored_pairs:
            if left_id not in self._clusters or right_id not in self._clusters:
                continue
            left = self._clusters[left_id]
            right = self._clusters[right_id]
            should_merge = score >= 0.82
            if not should_merge and score >= 0.58:
                should_merge = await self.llm.should_merge_clusters(left.summary, right.summary)
            if should_merge:
                self._merge_pair(left, right)

    def clusters(self) -> list[ClusterSummary]:
        summaries = [cluster.summary for cluster in self._clusters.values()]
        summaries.sort(key=lambda item: (-len(item.issue_ids), item.cluster_id))
        return summaries

    def _create_cluster(
        self,
        issue: NormalizedIssue,
        decision: ClusterDecision | None = None,
    ) -> ClusterState:
        cluster_id = f"cluster-{self._next_index:04d}"
        self._next_index += 1
        title = _safe_text(decision.title if decision else None, fallback=issue.short_name, default=f"Кластер {cluster_id}")
        description = _safe_text(
            decision.description if decision else None,
            fallback=issue.reason or issue.description,
            default=title,
        )
        keywords = _normalize_keywords(decision.keywords if decision and decision.keywords else issue.keywords)
        summary = ClusterSummary(
            cluster_id=cluster_id,
            title=title,
            description=description,
            keywords=keywords[:10],
            issue_ids=[issue.issue_id],
            examples=[issue.short_name],
        )
        state = ClusterState(summary=summary)
        state.token_weights = _weighted_tokens(summary.title, summary.description, " ".join(summary.examples), summary.keywords)
        self._clusters[cluster_id] = state
        issue.cluster_id = cluster_id
        return state

    def _attach_issue(self, cluster: ClusterState, issue: NormalizedIssue) -> None:
        issue.cluster_id = cluster.summary.cluster_id
        cluster.summary.issue_ids.append(issue.issue_id)
        if issue.short_name not in cluster.summary.examples and len(cluster.summary.examples) < 5:
            cluster.summary.examples.append(issue.short_name)
        for keyword in issue.keywords:
            if keyword not in cluster.summary.keywords:
                cluster.summary.keywords.append(keyword)
        cluster.summary.keywords = cluster.summary.keywords[:12]
        cluster.token_weights = _weighted_tokens(
            cluster.summary.title,
            cluster.summary.description,
            " ".join(cluster.summary.examples),
            cluster.summary.keywords,
        )

    def _merge_pair(self, left: ClusterState, right: ClusterState) -> None:
        keep, drop = _pick_merge_order(left, right)
        for issue_id in drop.summary.issue_ids:
            if issue_id not in keep.summary.issue_ids:
                keep.summary.issue_ids.append(issue_id)
        for example in drop.summary.examples:
            if example not in keep.summary.examples and len(keep.summary.examples) < 6:
                keep.summary.examples.append(example)
        for keyword in drop.summary.keywords:
            if keyword not in keep.summary.keywords:
                keep.summary.keywords.append(keyword)
        keep.summary.keywords = keep.summary.keywords[:12]
        keep.token_weights = _weighted_tokens(
            keep.summary.title,
            keep.summary.description,
            " ".join(keep.summary.examples),
            keep.summary.keywords,
        )
        del self._clusters[drop.summary.cluster_id]


def _pick_merge_order(left: ClusterState, right: ClusterState) -> tuple[ClusterState, ClusterState]:
    if len(left.summary.issue_ids) > len(right.summary.issue_ids):
        return left, right
    if len(right.summary.issue_ids) > len(left.summary.issue_ids):
        return right, left
    if len(left.summary.title) <= len(right.summary.title):
        return left, right
    return right, left


def _weighted_tokens(*parts: object) -> dict[str, float]:
    weights: dict[str, float] = {}
    for index, part in enumerate(parts):
        if isinstance(part, list):
            text = " ".join(str(item) for item in part)
        else:
            text = str(part)
        multiplier = 1.7 if index == 0 else 1.3 if index == 1 else 1.0
        for token in _tokenize(text):
            weights[token] = weights.get(token, 0.0) + multiplier
    return weights


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text.casefold().replace("ё", "е")):
        token = _stem(raw)
        if len(token) < 3 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def _stem(token: str) -> str:
    suffixes = (
        "иями",
        "ями",
        "ами",
        "ого",
        "ему",
        "ому",
        "ыми",
        "ими",
        "ать",
        "ять",
        "ени",
        "ния",
        "ция",
        "ции",
        "ий",
        "ый",
        "ой",
        "ая",
        "ое",
        "ые",
        "ие",
        "ов",
        "ев",
        "ом",
        "ам",
        "ям",
        "ах",
        "ях",
        "ия",
        "ие",
        "ый",
        "ая",
        "ое",
        "ых",
        "их",
        "ть",
        "ти",
        "ет",
        "ют",
        "ем",
        "им",
        "ия",
        "ий",
        "ей",
        "ия",
        "а",
        "я",
        "ы",
        "и",
        "е",
        "о",
        "у",
    )
    for suffix in suffixes:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(weight * right.get(token, 0.0) for token, weight in left.items())
    left_norm = math.sqrt(sum(weight * weight for weight in left.values()))
    right_norm = math.sqrt(sum(weight * weight for weight in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _safe_text(value: object, fallback: object = "", default: str = "") -> str:
    for candidate in (value, fallback, default):
        if candidate is None:
            continue
        text = str(candidate).strip()
        if text:
            return text
    return ""


def _normalize_keywords(values: list[object] | None) -> list[str]:
    if not values:
        return []
    normalized: list[str] = []
    for value in values:
        text = _safe_text(value)
        if text and text not in normalized:
            normalized.append(text)
    return normalized
