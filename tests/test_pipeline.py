from __future__ import annotations

import pytest

from ronin_norm.llm import NormLLM
from ronin_norm.pipeline import NormAnalyzer, PipelineSettings
from ronin_norm.schemas import ClusterDecision, ClusterSummary, IssueCandidate, NormalizedIssue, SourceDocument


class FakeLLM(NormLLM):
    async def normalize_issues(self, issues: list[IssueCandidate]) -> list[NormalizedIssue]:
        normalized: list[NormalizedIssue] = []
        for issue in issues:
            text = issue.raw_text.casefold()
            if "доверен" in text:
                normalized.append(
                    NormalizedIssue(
                        issue_id=issue.issue_id,
                        source_ref=issue.source_ref,
                        raw_text=issue.raw_text,
                        short_name="Нет контроля сроков доверенностей",
                        reason="не организован контроль сроков обновления доверенностей",
                        description="Компания не отслеживает истечение доверенностей.",
                        keywords=["доверенности", "срок", "контроль"],
                    )
                )
            else:
                normalized.append(
                    NormalizedIssue(
                        issue_id=issue.issue_id,
                        source_ref=issue.source_ref,
                        raw_text=issue.raw_text,
                        short_name="Не актуализирован реестр конфликтов интересов",
                        reason="не ведется актуальный реестр конфликтов интересов",
                        description="Перечень конфликтов интересов не обновляется.",
                        keywords=["конфликт", "интересы", "реестр"],
                    )
                )
        return normalized

    async def choose_cluster(
        self,
        issue: NormalizedIssue,
        candidates: list[ClusterSummary],
    ) -> ClusterDecision:
        for candidate in candidates:
            if "доверен" in candidate.title.casefold() and "доверен" in issue.short_name.casefold():
                return ClusterDecision(action="assign", cluster_id=candidate.cluster_id)
        return ClusterDecision(
            action="create",
            title=issue.short_name,
            description=issue.reason,
            keywords=issue.keywords,
        )

    async def should_merge_clusters(self, left: ClusterSummary, right: ClusterSummary) -> bool:
        return False


@pytest.mark.asyncio
async def test_pipeline_groups_duplicate_reasons() -> None:
    document = SourceDocument(
        filename="claims.txt",
        text="""
        1. Не организован контроль сроков действия доверенностей.

        2. По филиалам также не организован контроль сроков действия доверенностей.

        3. Не актуализирован реестр конфликтов интересов.
        """,
    )
    analyzer = NormAnalyzer(FakeLLM(), PipelineSettings(batch_size=2))
    result = await analyzer.analyze(document)

    assert result.issue_count == 3
    assert result.cluster_count == 2
    assert len(result.clusters[0].issue_ids) == 2


@pytest.mark.asyncio
async def test_pipeline_warns_about_ambiguous_numbering() -> None:
    document = SourceDocument(
        filename="claims.txt",
        text="""
        1. Не организован контроль сроков действия доверенностей.
        3.2. Ссылка на положение Банка России идет отдельной строкой, но не является новой претензией.
        Продолжение описания первого нарушения.

        2. По филиалам также не организован контроль сроков действия доверенностей.

        3. Не актуализирован реестр конфликтов интересов.
        """,
    )
    analyzer = NormAnalyzer(FakeLLM(), PipelineSettings(batch_size=2))
    result = await analyzer.analyze(document)

    assert any("спорные маркеры нумерации" in warning for warning in result.warnings)
