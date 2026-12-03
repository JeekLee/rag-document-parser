from __future__ import annotations

import pytest

from rag_document_parser import EvidenceUnit, EvidenceUnitAgenticChunker, HtmlBackend, SourceEvidence
from rag_document_parser.chunk.materialization import ChunkPlanMaterializer
from rag_document_parser.chunk.tokens import count_tokens
from rag_document_parser.evidence_unit_extraction.formats.markdown.backend import MarkdownBackend


def _plan(units, *_):
    return [{"operations": [{"unit_id": unit.id, "action": "include"} for unit in units]}]


def _text(index, text, section=None, *, source=None):
    section = section or []
    if source is None:
        source = f"section: {' > '.join(section)}\n{text}" if section else text
    return EvidenceUnit(
        id=f"b{index}", type="text", format="plain", content=text,
        source=SourceEvidence(kind="text", text=source),
        metadata={"common": {"section_path": section}},
    )


def _materialize(units, plan=None):
    return ChunkPlanMaterializer(max_units_per_chunk=20).materialize(units, plan or _plan(units))


@pytest.mark.parametrize(
    ("backend", "suffix", "document"),
    [
        (HtmlBackend(), ".html", "<h1>제목 A</h1><p>첫째 문단</p><p>둘째 문단</p><p>셋째 문단</p>"),
        (MarkdownBackend(), ".md", "# 제목 A\n\n첫째 문단\n\n둘째 문단\n\n셋째 문단"),
    ],
)
def test_same_section_is_emitted_once_without_changing_evidence(backend, suffix, document):
    units = backend.parse(document.encode(), suffix).units
    before = [unit.to_dict() for unit in units]

    chunk = _materialize(units)[0]

    assert chunk.source.text == "section: 제목 A\n첫째 문단\n\n둘째 문단\n\n셋째 문단"
    assert [item.content for item in chunk.evidence.items] == [unit.content for unit in units]
    assert [item.metadata for item in chunk.evidence.items] == [unit.metadata for unit in units]
    assert chunk.metadata["source_unit_ids"] == [unit.id for unit in units]
    assert [unit.to_dict() for unit in units] == before


def test_section_changes_and_returns_keep_their_full_paths():
    paths = [["A", "공통"], ["A", "공통"], ["B", "공통"], ["B", "공통"], ["A", "공통"]]
    units = [_text(i, f"본문 {i}", path) for i, path in enumerate(paths, 1)]

    assert _materialize(units)[0].source.text == (
        "section: A > 공통\n본문 1\n\n본문 2\n\n"
        "section: B > 공통\n본문 3\n\n본문 4\n\nsection: A > 공통\n본문 5"
    )


def test_new_chunks_repeat_context_even_when_the_section_has_not_changed():
    units = [_text(i, f"본문 {i}", ["A"]) for i in range(1, 5)]
    plan = [*_plan(units[:2]), *_plan(units[2:])]

    assert [chunk.source.text for chunk in _materialize(units, plan)] == [
        "section: A\n본문 1\n\n본문 2", "section: A\n본문 3\n\n본문 4",
    ]


def test_literal_section_lines_in_body_are_not_removed():
    units = [
        _text(1, "도입", ["A"]),
        _text(2, "section: A\n본문\nsection: B", ["A"]),
        _text(3, "마무리", ["A"]),
    ]

    assert _materialize(units)[0].source.text == (
        "section: A\n도입\n\nsection: A\n본문\nsection: B\n\n마무리"
    )


@pytest.mark.parametrize("section", [[], ["A"]])
def test_unprefixed_literal_source_is_not_treated_as_generated_context(section):
    literal = "section: A\n실제 원문"
    units = [_text(i, literal, section, source=literal) for i in range(1, 3)]

    assert _materialize(units)[0].source.text == f"{literal}\n\n{literal}"


@pytest.mark.parametrize("middle_text", ["섹션 없는 본문", ""])
def test_unscoped_and_empty_units_do_not_misalign_context(middle_text):
    units = [
        _text(1, "첫째", ["A"]), _text(2, middle_text),
        _text(3, "둘째", ["A"]), _text(4, "셋째", ["A"]),
    ]
    middle = f"\n\n{middle_text}" if middle_text else ""

    assert _materialize(units)[0].source.text == (
        f"section: A\n첫째{middle}\n\nsection: A\n둘째\n\n셋째"
    )


@pytest.mark.parametrize("action", ["include", "include_rows"])
def test_table_between_paragraphs_preserves_section_and_selected_evidence(action):
    units = HtmlBackend().parse(
        b"<h1>A</h1><p>Before</p><table><tr><th>Key</th></tr>"
        b"<tr><td>Alpha</td></tr><tr><td>Beta</td></tr></table><p>After</p>", ".html",
    ).units
    plan = _plan(units)
    if action == "include_rows":
        plan[0]["operations"][1].update(action=action, row_ranges=[[1, 2]])

    chunk = _materialize(units, plan)[0]

    assert chunk.source.text.count("section: A") == 1
    assert "row 1: Key=Alpha" in chunk.source.text
    assert "row 2: Key=Beta" in chunk.source.text
    assert chunk.source.text.endswith("\n\nAfter")
    assert chunk.evidence.items[1].content == units[1].content


@pytest.mark.parametrize("mode", ["planned", "boundary_merge", "repartition", "fallback"])
def test_final_chunker_paths_keep_one_section_header_per_chunk(mode):
    texts = ["1. 적용 기준", "첫째 설명입니다.", "둘째 설명입니다.", "셋째 설명입니다."]
    units = [_text(i, text, ["A"]) for i, text in enumerate(texts, 1)]
    before = [unit.to_dict() for unit in units]
    options = {"plan_fn": _plan, "enrich_final_chunks": False}
    if mode == "boundary_merge":
        options.update(window_size=2, boundary_merge_fn=lambda *_: {"action": "merge"})
    elif mode == "repartition":
        options.update(max_units_per_chunk=2)
    elif mode == "fallback":
        options.update(plan_fn=lambda *_: None)

    chunks = EvidenceUnitAgenticChunker(**options).chunk(units)

    assert len(chunks) == (2 if mode == "repartition" else 1)
    assert all(chunk.source.text.startswith("section: A\n") for chunk in chunks)
    assert all(chunk.source.text.count("section: A\n") == 1 for chunk in chunks)
    assert [item.content for chunk in chunks for item in chunk.evidence.items] == texts
    assert [unit.to_dict() for unit in units] == before


def test_window_merge_compares_the_last_section_to_the_next_first_section():
    paths = [["A"], ["B"], ["B"], ["C"]]
    units = [_text(i, f"본문 {i}", path) for i, path in enumerate(paths, 1)]

    chunks = EvidenceUnitAgenticChunker(
        plan_fn=_plan, window_size=2, boundary_merge_fn=lambda *_: {"action": "merge"},
        enrich_final_chunks=False,
    ).chunk(units)

    assert len(chunks) == 1
    assert chunks[0].source.text == (
        "section: A\n본문 1\n\nsection: B\n본문 2\n\n본문 3\n\nsection: C\n본문 4"
    )


def test_section_paths_with_the_same_rendered_label_are_distinct():
    units = [_text(1, "첫째", ["A > B"]), _text(2, "둘째", ["A", "B"])]

    assert _materialize(units)[0].source.text == "section: A > B\n첫째\n\nsection: A > B\n둘째"


def test_table_splitting_keeps_pending_paragraph_context_without_repetition():
    rows = "".join(
        f"<tr><td>Value {index} {'description ' * 30}</td></tr>" for index in range(1, 21)
    )
    units = HtmlBackend().parse(
        f"<h1>A</h1><p>First introduction.</p><p>Second introduction.</p>"
        f"<table><tr><th>Key</th></tr>{rows}</table>".encode(), ".html",
    ).units
    before = [unit.to_dict() for unit in units]

    chunks = EvidenceUnitAgenticChunker(
        plan_fn=_plan, target_tokens_per_chunk=120, max_tokens_per_chunk=200,
        enrich_final_chunks=False,
    ).chunk(units)

    assert len(chunks) > 1
    assert chunks[0].source.text.startswith("section: A\nFirst introduction.\n\nSecond introduction.")
    assert chunks[0].source.text.count("section: A\n") == 1
    assert all(count_tokens(chunk.source.text) <= 200 for chunk in chunks)
    assert [
        row["index"] for chunk in chunks for item in chunk.evidence.items
        if item.type == "table" for row in item.content["rows"]
    ] == list(range(1, 21))
    assert [unit.to_dict() for unit in units] == before
