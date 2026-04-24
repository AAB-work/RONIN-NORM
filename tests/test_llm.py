from ronin_norm.llm import (
    parse_cluster_decision_response,
    parse_merge_decision_response,
    parse_normalization_response,
)
from ronin_norm.schemas import NormalizedIssue


def _issue() -> NormalizedIssue:
    return NormalizedIssue(
        issue_id="issue-0001",
        source_ref="1.",
        raw_text="Не организован контроль сроков действия доверенностей.",
        short_name="Нет контроля сроков доверенностей",
        reason="не организован контроль сроков доверенностей",
        description="Компания не отслеживает истечение доверенностей.",
        keywords=["доверенности", "срок", "контроль"],
    )


def test_parse_normalization_response_parses_issue_blocks() -> None:
    content = """
    [issue-0001]
    SHORT_NAME: Нет контроля сроков доверенностей
    FINAL: Отсутствует контроль сроков доверенностей
    DESCRIPTION: Компания не отслеживает истечение и переоформление доверенностей.
    KEYWORDS: доверенности; срок; контроль
    EDITS:
    - DEL: в срок до 15.03.2024
    - REPL: не обеспечен контроль => отсутствует контроль

    [issue-0002]
    SHORT_NAME: Не актуализирован реестр конфликтов интересов
    FINAL: Не ведется актуальный реестр конфликтов интересов
    DESCRIPTION: Перечень конфликтов интересов не обновляется.
    KEYWORDS: конфликт интересов; реестр
    """
    parsed = parse_normalization_response(content)

    assert parsed["issue-0001"]["SHORT_NAME"] == "Нет контроля сроков доверенностей"
    assert parsed["issue-0001"]["FINAL"] == "Отсутствует контроль сроков доверенностей"
    assert parsed["issue-0002"]["KEYWORDS"] == "конфликт интересов; реестр"


def test_parse_cluster_decision_response_assign() -> None:
    decision = parse_cluster_decision_response(
        """
        ASSIGN: cluster-0003
        RATIONALE: Совпадает корневая причина нарушения.
        """,
        _issue(),
    )

    assert decision.action == "assign"
    assert decision.cluster_id == "cluster-0003"


def test_parse_cluster_decision_response_create() -> None:
    decision = parse_cluster_decision_response(
        """
        CREATE
        TITLE: Нет контроля сроков доверенностей
        DESCRIPTION: Компания не отслеживает истечение доверенностей.
        KEYWORDS: доверенности; срок; контроль
        RATIONALE: Ближайшие кластеры описывают другую причину.
        """,
        _issue(),
    )

    assert decision.action == "create"
    assert decision.title == "Нет контроля сроков доверенностей"
    assert decision.keywords == ["доверенности", "срок", "контроль"]


def test_parse_merge_decision_response_yes() -> None:
    assert parse_merge_decision_response("MERGE: yes") is True


def test_parse_merge_decision_response_no() -> None:
    assert parse_merge_decision_response("MERGE: no") is False
