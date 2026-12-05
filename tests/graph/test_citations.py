"""Article ids cited in the final answer must exist among the articles the search tool returned."""

from langchain_core.messages import AIMessage, ToolMessage

from tenant_copilot.agents.researcher import search_hit_ids
from tenant_copilot.graph.citations import citation_warning, cited_ids, unverified_ids


def test_ids_in_square_brackets_are_extracted_in_order_without_duplicates() -> None:
    text = "Plazo [ccyc_locacion:1198] y depósito [dnu_70_2023:255]; otra vez [ccyc_locacion:1198]."

    assert cited_ids(text) == ["ccyc_locacion:1198", "dnu_70_2023:255"]


def test_other_bracketed_text_is_not_a_citation() -> None:
    text = "[...truncated...] [REDACTED] [1] [nota: algo largo] [a:b c]"

    assert cited_ids(text) == []


def test_ids_with_dots_and_dashes_are_supported() -> None:
    assert cited_ids("ver [ley_27551:art-14.bis]") == ["ley_27551:art-14.bis"]


def test_an_id_that_was_never_retrieved_is_unverified() -> None:
    assert unverified_ids(["a:1", "b:2", "c:3"], known={"a:1", "c:3"}) == ["b:2"]


def test_everything_is_unverified_when_nothing_was_retrieved() -> None:
    assert unverified_ids(["a:1"], known=set()) == ["a:1"]


def test_there_is_no_warning_when_every_citation_is_verified() -> None:
    assert citation_warning([]) == ""


def test_the_warning_names_every_unverified_id() -> None:
    warning = citation_warning(["b:2", "x:9"])

    assert "[b:2]" not in warning  # plain ids: the warning itself must not look like a citation
    assert "b:2" in warning and "x:9" in warning
    assert "no figuran" in warning


def test_hit_ids_are_read_from_the_search_tool_results_only() -> None:
    messages = [
        AIMessage(content="busco"),
        ToolMessage(
            name="search_legal_corpus",
            tool_call_id="1",
            content='{"hits": [{"id": "a:1", "law": "CCyC", "article": "1", "title": "t",'
            ' "status": "in_force", "status_detail": "vigente", "text": "x", "source_url": "u"}]}',
        ),
        ToolMessage(name="otra_herramienta", tool_call_id="2", content='{"hits": [{"id": "zzz:9"}]}'),
        AIMessage(content="listo"),
    ]

    assert search_hit_ids(messages) == ["a:1"]


def test_a_malformed_tool_result_yields_no_ids_instead_of_crashing() -> None:
    messages = [ToolMessage(name="search_legal_corpus", tool_call_id="1", content="not json")]

    assert search_hit_ids(messages) == []


def test_ids_grouped_in_one_bracket_are_extracted_one_by_one() -> None:
    text = "Plazo [ccyc_locacion:1197, ccyc_locacion:1198; ley_simple_alquileres:plazos] fin."

    assert cited_ids(text) == [
        "ccyc_locacion:1197",
        "ccyc_locacion:1198",
        "ley_simple_alquileres:plazos",
    ]


def test_a_group_mixing_ids_and_prose_only_yields_the_ids() -> None:
    assert cited_ids("[ccyc_locacion:1198, ver nota] y [decision 2]") == ["ccyc_locacion:1198"]
