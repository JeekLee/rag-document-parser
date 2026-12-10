from __future__ import annotations

import pytest

from rag_document_parser import EvidenceUnit, EvidenceUnitAgenticChunker, SourceEvidence
from rag_document_parser.chunk.contracts import ChunkPlanResponse
from rag_document_parser.chunk.enrichment import RagChunkEnricher, _chunk_payload
from rag_document_parser.chunk.planning_budget import planning_request_text
from rag_document_parser.chunk.planning_prompt import build_plan_prompt
from rag_document_parser.chunk.tokens import count_tokens

INTRO = "아래 항목은 특별지원 대상에 해당하지 않습니다."


def _text(unit_id="intro", text=INTRO, section="Sheet A"):
    return EvidenceUnit(
        id=unit_id,
        type="text",
        format="plain",
        content=text,
        source=SourceEvidence(kind="text", text=f"section: {section}\n{text}"),
        metadata={"common": {"section_path": [section]}},
    )


def _table(unit_id="table", rows=96, section="Sheet A"):
    return EvidenceUnit(
        id=unit_id,
        type="table",
        format="structured_table",
        source=SourceEvidence(kind="table", text="항목 목록"),
        content={
            "caption": "항목 목록",
            "columns": [{"id": "key", "text": "번호"}, {"id": "body", "text": "항목"}],
            "rows": [
                {
                    "index": i,
                    "cells": [
                        {"column_id": "key", "text": str(i)},
                        {
                            "column_id": "body",
                            "text": f"entry-{i}: " + "descriptive row content " * 8,
                        },
                    ],
                }
                for i in range(1, rows + 1)
            ],
        },
        metadata={"common": {"section_path": [section]}},
    )


def _run(
    units,
    *,
    mode="include",
    merge=False,
    target=180,
    maximum=280,
    planning_maximum=9500,
    **options,
):
    windows = []

    def plan(window, *_):
        windows.append(window)
        if mode == "failure":
            raise RuntimeError("planner unavailable")
        operations = []
        for unit in window:
            if mode == "partial" and unit.type == "table":
                first = unit.content.rows[0].index
                operations.append(
                    {
                        "unit_id": unit.id,
                        "action": "include_rows",
                        "row_ranges": [[first, first]],
                    }
                )
            else:
                operations.append({"unit_id": unit.id, "action": "include"})
        return [{"operations": operations}]

    chunks = EvidenceUnitAgenticChunker(
        plan_fn=plan,
        boundary_merge_fn=lambda *_: {"action": "merge" if merge else "keep"},
        max_plan_input_tokens=planning_maximum,
        plan_token_counter=len,
        max_concurrency=1,
        target_tokens_per_chunk=target,
        max_tokens_per_chunk=maximum,
        enrich_final_chunks=False,
        **options,
    ).chunk(units)
    # Check outside the callback so the chunker's fallback cannot swallow a
    # failed budget assertion as an ordinary planner failure.
    for window in windows:
        prompt = build_plan_prompt(
            window,
            options.get("max_units_per_chunk", 10),
            target,
            maximum,
        )
        assert len(planning_request_text(prompt, ChunkPlanResponse)) <= planning_maximum
    return chunks, windows


def _table_chunks(chunks, unit_id="table"):
    return [
        chunk
        for chunk in chunks
        if any(unit_id in item.source_unit_ids for item in chunk.evidence.items)
    ]


def _assert_primary_coverage(chunks, units):
    for unit in units:
        items = [
            item
            for chunk in chunks
            for item in chunk.evidence.items
            if item.source_unit_ids == [unit.id]
        ]
        if unit.type == "text":
            assert len(items) == 1
            assert items[0].content == unit.content
        else:
            assert [row.to_dict() for item in items for row in item.content.rows] == [
                row.to_dict() for row in unit.content.rows
            ]


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("mode", ["include", "partial", "failure"])
def test_explanation_reaches_every_planning_window_and_final_table_chunk(mode, merge):
    units = [_text(), _table()]
    before = [unit.to_dict() for unit in units]
    chunks, windows = _run(units, mode=mode, merge=merge)
    row_windows = [
        unit
        for window in windows
        for unit in window
        if "plan_row_ranges" in unit.metadata
    ]
    assert len(row_windows) > 1
    tables = _table_chunks(chunks)
    assert len(tables) > len(row_windows)
    for chunk in tables:
        assert INTRO in chunk.source.text
        assert chunk.source.text.count(INTRO) == 1
        if "intro" not in chunk.metadata["source_unit_ids"]:
            assert chunk.metadata["context_unit_ids"] == ["intro"]
        else:
            assert chunk.metadata["context_unit_ids"] == []
        assert count_tokens(chunk.source.text) <= 280
    _assert_primary_coverage(chunks, units)
    assert [unit.to_dict() for unit in units] == before


def test_short_row_windows_keep_context_without_further_table_splitting():
    units = [_text(), _table()]
    chunks, _ = _run(units, target=10000, maximum=20000)
    tables = _table_chunks(chunks)
    assert len(tables) > 1
    assert all(INTRO in chunk.source.text for chunk in tables)
    assert all(INTRO in chunk.summary for chunk in tables)
    assert all(
        not any(
            w["type"] == "agentic_table_split_by_token_budget"
            for w in c.metadata.get("_warnings", [])
        )
        for c in tables
    )
    _assert_primary_coverage(chunks, units)


def test_final_enrichment_receives_explanation_and_context_provenance():
    payloads = []

    def enrich(chunk, _):
        payload = _chunk_payload(chunk)
        payloads.append(payload)
        return {
            "summary": payload["source_text"].splitlines()[1],
            "keywords": ["특별지원"],
            "questions": ["특별지원 제외 항목은?"],
        }

    enricher = RagChunkEnricher(enrich_fn=enrich, max_concurrency=1)
    chunks, _ = _run([_text(), _table()], final_enricher=enricher)
    tables = _table_chunks(chunks)
    assert len(tables) > 1
    table_ids = {chunk.id for chunk in tables}
    assert all(INTRO in p["source_text"] for p in payloads if p["id"] in table_ids)
    assert all("특별지원" in chunk.summary for chunk in tables)


@pytest.mark.parametrize("merge", [False, True])
def test_each_table_keeps_its_own_explanation_after_merges_and_resplitting(merge):
    other_intro = "다음 항목은 별도 심사 대상입니다."
    units = [
        _text(),
        _table(),
        _text("other-intro", other_intro),
        _table("other-table"),
    ]
    chunks, _ = _run(units, merge=merge)
    for table_id, context_id, explanation, unrelated in [
        ("table", "intro", INTRO, other_intro),
        ("other-table", "other-intro", other_intro, INTRO),
    ]:
        tables = _table_chunks(chunks, table_id)
        assert len(tables) > 1
        for chunk in tables:
            assert explanation in chunk.source.text
            if chunk.metadata["source_unit_ids"] == [table_id]:
                assert unrelated not in chunk.source.text
                assert chunk.metadata["context_unit_ids"] == [context_id]
    _assert_primary_coverage(chunks, units)


@pytest.mark.parametrize("boundary", ["table", "section", "image", "missing-section"])
def test_context_run_stops_at_another_table_non_text_unit_or_section(boundary):
    units = [_text()]
    table = _table()
    if boundary == "table":
        units.append(_table("previous-table", rows=2))
    elif boundary == "section":
        table.metadata["common"]["section_path"] = ["Sheet B"]
    elif boundary == "image":
        units.append(
            EvidenceUnit(
                id="image",
                type="image",
                format="asset_ref",
                content={"asset_id": "image"},
                source=SourceEvidence(kind="image", text="an unrelated image"),
                metadata={"common": {"section_path": ["Sheet A"]}},
            )
        )
    else:
        table.metadata.clear()
    units.append(table)
    chunks, _ = _run(units, merge=True)
    tables = _table_chunks(chunks)
    assert len(tables) > 1
    for chunk in tables:
        if "intro" not in chunk.metadata["source_unit_ids"]:
            assert INTRO not in chunk.source.text
            assert "intro" not in chunk.metadata["context_unit_ids"]
    _assert_primary_coverage(
        chunks, [unit for unit in units if unit.type in {"text", "table"}]
    )


def test_long_context_is_preserved_with_explicit_size_warnings():
    explanation = "Complete condition details " * 100 + INTRO
    units = [_text(text=explanation), _table(rows=32)]
    chunks, _ = _run(units)
    tables = _table_chunks(chunks)
    assert len(tables) > 1
    for chunk in tables:
        assert explanation in chunk.source.text
        assert count_tokens(chunk.source.text) > 280
        warning = next(
            w
            for w in chunk.metadata["_warnings"]
            if w["type"] == "agentic_chunk_exceeds_max_tokens"
        )
        assert warning["token_count"] == count_tokens(chunk.source.text)
    _assert_primary_coverage(chunks, units)


def test_row_cell_fragments_keep_context_within_the_token_budget():
    table = _table(rows=2)
    original_text = "complete oversized cell content. " * 180
    table.content.rows[0].cells[1].text = original_text
    chunks, _ = _run([_text(), table], planning_maximum=1)
    tables = _table_chunks(chunks)
    assert len(tables) > 2
    fragments = [
        item
        for chunk in tables
        for item in chunk.evidence.items
        if "table_fragment" in item.metadata
    ]
    assert fragments
    assert all(
        INTRO in chunk.source.text and count_tokens(chunk.source.text) <= 280
        for chunk in tables
    )
    assert (
        "".join(
            cell.text
            for item in fragments
            for row in item.content.rows
            for cell in row.cells
            if cell.column_id == "body"
            and cell.metadata["cell_fragment"]["role"] == "content"
        )
        == original_text
    )


def test_xls_explanation_and_700_rows_survive_both_split_stages():
    import io

    import xlwt

    from rag_document_parser import XlsBackend

    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("Sheet A")
    sheet.write_merge(0, 0, 0, 1, INTRO)
    sheet.write(2, 0, "번호")
    sheet.write(2, 1, "항목")
    for row in range(700):
        sheet.write(row + 3, 0, row + 1)
        sheet.write(row + 3, 1, f"entry-{row + 1}: " + "descriptive row content " * 8)
    output = io.BytesIO()
    workbook.save(output)
    units = XlsBackend().parse(output.getvalue(), ".xls").units
    assert [unit.type for unit in units] == ["text", "table"]
    chunks, windows = _run(units)
    tables = _table_chunks(chunks, units[1].id)
    assert len(windows) > 2
    assert len(tables) > 2
    assert all(INTRO in chunk.source.text for chunk in tables)
    assert all(chunk.metadata["context_unit_ids"] == [units[0].id] for chunk in tables)
    _assert_primary_coverage(chunks, units)


def test_context_references_do_not_count_as_duplicate_primary_units():
    units = [_text(), _table()]
    chunks, _ = _run(units, merge=True, max_units_per_chunk=1)
    tables = _table_chunks(chunks)
    assert all(len(chunk.metadata["source_unit_ids"]) == 1 for chunk in chunks)
    assert all(chunk.metadata["context_unit_ids"] == ["intro"] for chunk in tables)
    assert all(INTRO in chunk.source.text for chunk in tables)
    _assert_primary_coverage(chunks, units)
