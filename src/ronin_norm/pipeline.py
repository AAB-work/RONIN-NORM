from __future__ import annotations

from dataclasses import dataclass

from ronin_norm.clustering import IncrementalClusterer
from ronin_norm.document import split_issue_candidates_with_diagnostics
from ronin_norm.llm import NormLLM
from ronin_norm.schemas import AnalyzeResponse, ClusterSummary, NormalizedIssue, SourceDocument


@dataclass(slots=True)
class PipelineSettings:
    batch_size: int = 12
    max_issue_chars: int = 1800
    emit_markdown: bool = True


class NormAnalyzer:
    def __init__(self, llm: NormLLM, settings: PipelineSettings | None = None) -> None:
        self.llm = llm
        self.settings = settings or PipelineSettings()

    async def analyze(self, document: SourceDocument) -> AnalyzeResponse:
        warnings: list[str] = []
        split_result = split_issue_candidates_with_diagnostics(
            document.text,
            max_issue_chars=self.settings.max_issue_chars,
        )
        candidates = split_result.issues
        if not candidates:
            raise ValueError("Не удалось выделить претензии из документа.")
        if split_result.diagnostics.strategy == "paragraph" and split_result.diagnostics.potential_marker_count >= 4:
            warnings.append(
                "Нумерация документа выглядит неоднозначно, поэтому разбиение выполнено по абзацам. Проверьте ссылки, подпункты и OCR."
            )
        if (
            split_result.diagnostics.strategy == "numbered"
            and split_result.diagnostics.rejected_marker_count >= 1
        ):
            warnings.append(
                "В документе есть спорные маркеры нумерации. Часть строк с ссылками или подпунктами была оставлена внутри соседних пунктов."
            )
        if len(candidates) <= 3:
            warnings.append(
                "Документ плохо разметился на отдельные пункты. Проверь структуру исходного текста или OCR."
            )

        normalized_issues: list[NormalizedIssue] = []
        for start in range(0, len(candidates), self.settings.batch_size):
            batch = candidates[start : start + self.settings.batch_size]
            normalized_issues.extend(await self.llm.normalize_issues(batch))

        clusterer = IncrementalClusterer(self.llm)
        for issue in normalized_issues:
            await clusterer.add_issue(issue)
        await clusterer.merge_similar_clusters()

        clusters = clusterer.clusters()
        _backfill_issue_cluster_ids(normalized_issues, clusters)
        markdown = render_markdown(document.filename, clusters, normalized_issues) if self.settings.emit_markdown else None
        return AnalyzeResponse(
            filename=document.filename,
            issue_count=len(normalized_issues),
            cluster_count=len(clusters),
            clusters=clusters,
            issues=normalized_issues,
            warnings=warnings,
            markdown=markdown,
        )


def render_markdown(
    filename: str | None,
    clusters: list[ClusterSummary],
    issues: list[NormalizedIssue],
) -> str:
    title = filename or "Документ"
    lines = [
        f"# Кластеризация претензий: {title}",
        "",
        f"- Всего выделено претензий: **{len(issues)}**",
        f"- Всего кластеров причин: **{len(clusters)}**",
        "",
        "## Кластеры",
        "",
    ]
    for cluster in clusters:
        lines.append(
            f"### {cluster.cluster_id} · {cluster.title} ({len(cluster.issue_ids)} шт.)"
        )
        lines.append(cluster.description)
        if cluster.keywords:
            lines.append("")
            lines.append(f"Ключевые маркеры: {', '.join(cluster.keywords[:8])}")
        if cluster.examples:
            lines.append("")
            lines.append("Примеры:")
            for example in cluster.examples[:3]:
                lines.append(f"- {example}")
        lines.append("")

    lines.extend(
        [
            "## Привязка пунктов",
            "",
            "| Пункт | Кластер | Нормализованная причина |",
            "| --- | --- | --- |",
        ]
    )
    for issue in issues:
        source_ref = issue.source_ref or issue.issue_id
        lines.append(
            f"| {source_ref} | {issue.cluster_id or '-'} | {issue.reason.replace('|', '/')} |"
        )
    return "\n".join(lines).strip()


def _backfill_issue_cluster_ids(issues: list[NormalizedIssue], clusters: list[ClusterSummary]) -> None:
    issue_to_cluster: dict[str, str] = {}
    for cluster in clusters:
        for issue_id in cluster.issue_ids:
            issue_to_cluster[issue_id] = cluster.cluster_id
    for issue in issues:
        issue.cluster_id = issue_to_cluster.get(issue.issue_id, issue.cluster_id)
