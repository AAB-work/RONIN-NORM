from ronin_norm.document import split_issue_candidates


def test_split_issue_candidates_by_numbering() -> None:
    text = """
    1. Не организован контроль сроков действия доверенностей, часть доверенностей истекла.
    Требование по обновлению не выполняется своевременно.

    2. Не организован контроль сроков действия доверенностей по филиалам.
    Реестр ведется неполно.

    3. Не проведена актуализация перечня конфликтов интересов.
    """
    issues = split_issue_candidates(text)
    assert len(issues) == 3
    assert issues[0].source_ref == "1."
    assert "доверенностей" in issues[1].raw_text


def test_split_issue_candidates_ignores_isolated_subpoint_reference() -> None:
    text = """
    1. Не организован контроль сроков действия доверенностей.
    3.2. Указания Банка России приведены как ссылка внутри описания нарушения.
    Продолжение первого пункта без нового самостоятельного требования.

    2. Не актуализирован перечень конфликтов интересов.

    3. Не обновлен реестр связанных лиц.
    """
    issues = split_issue_candidates(text)
    assert len(issues) == 3
    assert issues[0].source_ref == "1."
    assert "3.2. Указания Банка России" in issues[0].raw_text


def test_split_issue_candidates_supports_subpoint_sequences() -> None:
    text = """
    3.1. Не организован контроль сроков действия доверенностей.

    3.2. Не актуализирован перечень конфликтов интересов.

    3.3. Не обновлен реестр связанных лиц.
    """
    issues = split_issue_candidates(text)
    assert len(issues) == 3
    assert issues[0].source_ref == "3.1."
