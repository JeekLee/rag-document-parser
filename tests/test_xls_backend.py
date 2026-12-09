from __future__ import annotations

import builtins
import io
import struct
import subprocess
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

import olefile
import pytest
import xlrd
import xlwt
from xlwt.CompoundDoc import XlsDoc

from rag_document_parser import RagDocumentParser, XlsBackend, XlsxBackend
from rag_document_parser.evidence_unit_extraction.registry import default_backends

FIXTURES = Path(__file__).parent / "fixtures" / "xls"


def _save(book):
    output = io.BytesIO()
    book.save(output)
    return output.getvalue()


def _book(rows=None):
    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    for row, values in enumerate(rows or [["Name", "Value"], ["Item", 42]]):
        for col, value in enumerate(values):
            sheet.write(row, col, value)
    return book


def _stream(data):
    with olefile.OleFileIO(io.BytesIO(data)) as container:
        return container.openstream("Workbook").read()


def _ole(stream):
    output = io.BytesIO()
    XlsDoc().save(output, stream)
    return output.getvalue()


def _records(stream):
    offset = 0
    while offset + 4 <= len(stream):
        code, size = struct.unpack_from("<HH", stream, offset)
        yield offset, code, stream[offset + 4 : offset + 4 + size]
        offset += size + 4


def _rewrite(data, target, change, *, all_matches=False):
    stream = bytearray(_stream(data))
    for offset, code, payload in _records(stream):
        if code == target:
            changed = change(bytearray(payload))
            assert len(changed) == len(payload)
            stream[offset + 4 : offset + 4 + len(payload)] = changed
            if not all_matches:
                break
    else:
        if not all_matches:
            raise AssertionError(f"Missing record {target:x}")
    return _ole(stream)


def _replace_prefix(payload, prefix):
    payload[: len(prefix)] = prefix
    return payload


def _no_reader(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The XLS reader ran before preflight rejected the input")

    monkeypatch.setattr(xlrd, "open_workbook", forbidden)


def test_xls_public_export_registry_and_uppercase_suffix():
    assert XlsBackend.supported_suffixes == (".xls",)
    assert isinstance(default_backends()[".xls"], XlsBackend)
    parsed = RagDocumentParser().parse(
        _save(_book()), suffix=".XLS", source_name="book.XLS"
    )
    assert parsed.units[0].content.rows[0].cells[1].text == "42"
    assert not parsed.quality_warnings


def test_paired_xls_xlsx_fixtures_have_identical_evidence():
    xls = XlsBackend().parse((FIXTURES / "paired.xls").read_bytes(), ".xls")
    xlsx = XlsxBackend().parse((FIXTURES / "paired.xlsx").read_bytes(), ".xlsx")
    assert xls.to_dict() == xlsx.to_dict()
    assert len(xls.units) == 6
    assert {unit.metadata["spreadsheet"]["sheet_state"] for unit in xls.units} == {
        "visible",
        "hidden",
        "veryHidden",
    }
    assert any("12.5%" in unit.source.text for unit in xls.units)
    assert any("00042" in unit.source.text for unit in xls.units)
    assert any("2026-12-10" in unit.source.text for unit in xls.units)
    assert any("13:30:00" in unit.source.text for unit in xls.units)
    assert any("#DIV/0!" in unit.source.text for unit in xls.units)
    table = xls.units[1]
    assert table.content.header_rows[0].cells[0].rowspan == 2
    assert table.content.header_rows[0].cells[1].colspan == 2
    assert table.content.rows[0].cells[0].rowspan == 2
    assert table.metadata["spreadsheet"]["hidden_rows"] == [6]
    assert table.metadata["spreadsheet"]["hidden_columns"] == ["C"]


def test_hidden_sheets_can_be_skipped():
    parsed = XlsBackend(include_hidden_sheets=False).parse(
        (FIXTURES / "paired.xls").read_bytes(), ".xls"
    )
    assert all(
        unit.metadata["spreadsheet"]["sheet_state"] == "visible"
        for unit in parsed.units
    )
    assert [w.type for w in parsed.quality_warnings] == [
        "xls_hidden_sheet_skipped",
        "xls_hidden_sheet_skipped",
    ]


@pytest.mark.parametrize("dependency", ["xlrd", "olefile"])
def test_missing_extra_has_actionable_error(monkeypatch, dependency):
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == dependency:
            raise ModuleNotFoundError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(NotImplementedError, match="'xls' extra"):
        XlsBackend().parse(b"", ".xls")


def test_xls_import_and_parse_do_not_require_openpyxl():
    script = """
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'openpyxl', 'PIL', 'defusedxml'}:
        raise ModuleNotFoundError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from rag_document_parser import XlsBackend
assert 'xlrd' not in sys.modules
assert 'olefile' not in sys.modules
from pathlib import Path
parsed = XlsBackend().parse(Path(sys.argv[1]).read_bytes(), '.xls')
assert parsed.units
"""
    subprocess.run(
        [sys.executable, "-c", script, str(FIXTURES / "paired.xls")], check=True
    )


@pytest.mark.parametrize("datemode", [False, True])
def test_dates_times_and_durations_match_xlsx(datemode):
    from openpyxl import Workbook
    from openpyxl.utils.datetime import CALENDAR_MAC_1904

    old = xlwt.Workbook()
    old.dates_1904 = datemode
    old_sheet = old.add_sheet("Dates")
    new = Workbook()
    if datemode:
        new.epoch = CALENDAR_MAC_1904
    new_sheet = new.active
    new_sheet.title = "Dates"
    for index, (value, fmt) in enumerate(
        [
            (datetime(2026, 12, 10), "yyyy-mm-dd"),
            (time(13, 30), "hh:mm:ss"),
            (timedelta(hours=27, minutes=12), "[h]:mm:ss"),
        ]
    ):
        serial = (
            value.total_seconds() / 86400 if isinstance(value, timedelta) else value
        )
        old_sheet.write(index, 0, serial, xlwt.easyxf(num_format_str=fmt))
        new_sheet.cell(index + 1, 1, value).number_format = fmt
    assert (
        XlsBackend().parse(_save(old), ".xls").to_dict()
        == XlsxBackend().parse(_save(new), ".xlsx").to_dict()
    )


@pytest.mark.parametrize(
    "cache, expected",
    [
        (struct.pack("<d", 42), "42"),
        (struct.pack("<d", 0), "0"),
        (b"\x01\x00\x01\x00\x00\x00\xff\xff", "TRUE"),
        (b"\x02\x00\x07\x00\x00\x00\xff\xff", "#DIV/0!"),
    ],
)
def test_formula_uses_saved_result_without_evaluation(cache, expected):
    data = _save(_book([["Name", "Value"], ["Item", xlwt.Formula("123+456")]]))

    def patch(payload):
        payload[6:14] = cache
        return payload

    parsed = XlsBackend().parse(_rewrite(data, 0x0006, patch), ".xls")
    assert parsed.units[0].content.rows[0].cells[1].text == expected
    assert not parsed.quality_warnings
    assert "579" not in parsed.units[0].source.text


def test_empty_formula_cache_is_reported_without_inventing_a_value():
    parsed = XlsBackend().parse(_save(_book([[xlwt.Formula("1+2")]])), ".xls")
    assert not parsed.units
    warning = parsed.quality_warnings[0]
    assert warning.type == "xls_formula_cache_empty"
    assert warning["cells"] == ["A1"]


@pytest.mark.parametrize(
    "data",
    [
        b"<html><table></table></html>",
        b"<?xml version='1.0'?><Workbook/>",
        b"PK\x03\x04",
        b"garbage",
    ],
)
def test_disguised_files_are_explicitly_rejected(monkeypatch, data):
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="Expected an OLE2 XLS"):
        XlsBackend().parse(data, ".xls")


def test_hwp_ole_is_not_mistaken_for_xls(monkeypatch):
    data = bytearray(_save(_book()))
    offset = data.index("Workbook\0".encode("utf-16le"))
    data[offset : offset + 64] = "FileHeader\0".encode("utf-16le").ljust(64, b"\0")
    struct.pack_into("<H", data, offset + 64, 22)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="Workbook/Book stream"):
        XlsBackend().parse(bytes(data), ".xls")


def test_book_stream_name_is_supported():
    data = bytearray(_save(_book()))
    offset = data.index("Workbook\0".encode("utf-16le"))
    data[offset : offset + 64] = "Book\0".encode("utf-16le").ljust(64, b"\0")
    struct.pack_into("<H", data, offset + 64, 10)
    assert XlsBackend().parse(bytes(data), ".xls").units


@pytest.mark.parametrize(
    "config", [{"max_file_bytes": 10}, {"max_cells": 3}, {"max_worksheets": 0}]
)
def test_limits_run_before_workbook_reader(monkeypatch, config):
    data = _save(_book())
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="limit|too many worksheets"):
        XlsBackend(**config).parse(data, ".xls")


def test_cell_limit_is_global_and_includes_hidden_sheets(monkeypatch):
    book = _book()
    hidden = book.add_sheet("Hidden")
    hidden.visibility = 1
    hidden.write(0, 0, "private")
    data = _save(book)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="cell limit"):
        XlsBackend(max_cells=4, include_hidden_sheets=False).parse(data, ".xls")


@pytest.mark.parametrize("style_only", [False, True])
def test_sparse_rows_and_styled_blank_cells_are_bounded(monkeypatch, style_only):
    book = xlwt.Workbook()
    book.add_sheet("Sparse").write(0, 255, "" if style_only else "edge")
    data = _save(book)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="cell limit"):
        XlsBackend(max_cells=255).parse(data, ".xls")


def test_merge_expansion_is_bounded_before_loading(monkeypatch):
    book = xlwt.Workbook()
    book.add_sheet("Merge").write_merge(0, 1, 0, 1, "large")
    data = _rewrite(
        _save(book),
        0x00E5,
        lambda p: _replace_prefix(p, struct.pack("<HHHHH", 1, 0, 99, 0, 99)),
    )
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="cell limit"):
        XlsBackend(max_cells=5000).parse(data, ".xls")


def test_hyperlink_range_expansion_is_bounded_before_loading(monkeypatch):
    stream = bytearray(_stream(_save(_book())))
    # Replace a cell record with an HLINK range. Only preflight should run.
    offset, _, _payload = next(item for item in _records(stream) if item[1] == 0x00FD)
    struct.pack_into("<H", stream, offset, 0x01B8)
    struct.pack_into("<HHHH", stream, offset + 4, 0, 65535, 0, 255)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="cell limit"):
        XlsBackend().parse(_ole(stream), ".xls")


def test_invalid_cell_coordinates_rejected_before_loading(monkeypatch):
    data = _rewrite(
        _save(_book()), 0x00FD, lambda p: _replace_prefix(p, struct.pack("<HH", 0, 256))
    )
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="outside BIFF"):
        XlsBackend().parse(data, ".xls")


def test_reused_sheet_offsets_rejected_before_loading(monkeypatch):
    book = _book()
    book.add_sheet("Second").write(0, 0, "value")
    data = _save(book)
    first = next(
        payload[:4] for _, code, payload in _records(_stream(data)) if code == 0x0085
    )
    data = _rewrite(data, 0x0085, lambda p: _replace_prefix(p, first), all_matches=True)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="reused XLS sheet offset"):
        XlsBackend().parse(data, ".xls")


def test_encryption_is_reported_without_loading_ciphertext(monkeypatch):
    stream = bytearray(_stream(_save(_book())))
    # FILEPASS immediately after the globals BOF, as in encrypted BIFF files.
    records = iter(_records(stream))
    next(records)
    offset, _, _ = next(records)
    struct.pack_into("<H", stream, offset, 0x002F)
    _no_reader(monkeypatch)
    parsed = XlsBackend().parse(_ole(stream), ".xls")
    assert not parsed.units
    assert parsed.quality_warnings[0].type == "xls_encrypted_unsupported"
    assert parsed.quality_warnings[0].severity == "high"


@pytest.mark.parametrize(
    "kind, bof_type, warning",
    [(1, 0x0040, "xls_macros_unsupported"), (2, 0x0020, "xls_charts_unsupported")],
)
def test_unsupported_sheets_warn_but_keep_worksheet_evidence(kind, bof_type, warning):
    book = _book()
    book.add_sheet("Unsupported").write(0, 0, "ignored")
    stream = bytearray(_stream(_save(book)))
    descriptors = [item for item in _records(stream) if item[1] == 0x0085]
    offset, _, payload = descriptors[1]
    stream[offset + 9] = kind
    sheet_offset = struct.unpack_from("<I", payload)[0]
    struct.pack_into("<H", stream, sheet_offset + 6, bof_type)
    parsed = XlsBackend().parse(_ole(stream), ".xls")
    assert parsed.units[0].content.rows[0].cells[1].text == "42"
    assert warning in [w.type for w in parsed.quality_warnings]


def test_truncated_biff_record_is_rejected(monkeypatch):
    data = _ole(b"\x09\x08\xff\xff" + b"\0" * 4)
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="Truncated XLS"):
        XlsBackend().parse(data, ".xls")


def test_corrupt_workbook_reader_error_is_normalized(monkeypatch):
    def corrupt(*args, **kwargs):
        raise xlrd.XLRDError("bad SST")

    monkeypatch.setattr(xlrd, "open_workbook", corrupt)
    with pytest.raises(ValueError, match="Invalid or unsupported XLS workbook"):
        XlsBackend().parse(_save(_book()), ".xls")


def _insert_sheet_records(data, records, after_code=None):
    stream = _stream(data)
    sheet_offset = next(
        struct.unpack_from("<I", payload)[0]
        for _, code, payload in _records(stream)
        if code == 0x0085
    )
    for offset, code, payload in _records(stream[sheet_offset:]):
        if code == (after_code if after_code is not None else 0x000A):
            position = sheet_offset + offset
            if after_code is not None:
                position += 4 + len(payload)
            extra = b"".join(
                struct.pack("<HH", code, len(payload)) + payload
                for code, payload in records
            )
            return _ole(stream[:position] + extra + stream[position:])
    raise AssertionError("Sheet record not found")


def test_cached_formula_string_keeps_table_header_inference():
    data = _save(_book([["Name", "Value"], ["Item", xlwt.Formula('"saved"')]]))

    def patch(payload):
        payload[6:14] = b"\0\0\0\0\0\0\xff\xff"
        return payload

    data = _rewrite(data, 0x0006, patch)
    text = "캐시 값".encode("utf-16le")
    data = _insert_sheet_records(
        data,
        [(0x0207, struct.pack("<HB", len(text) // 2, 1) + text)],
        after_code=0x0006,
    )
    parsed = XlsBackend().parse(data, ".xls")
    assert parsed.units[0].type == "table"
    assert parsed.units[0].content.rows[0].cells[1].text == "캐시 값"
    assert not parsed.quality_warnings


def test_nested_substream_cannot_hide_cells_from_preflight(monkeypatch):
    chart_bof = struct.pack("<HH", 0x0600, 0x0020) + bytes(12)
    data = _insert_sheet_records(
        _save(_book()),
        [
            (0x0809, chart_bof),
            (0x0809, chart_bof),
            (0x000A, b""),
            (0x000A, b""),
        ],
    )
    _no_reader(monkeypatch)
    with pytest.raises(ValueError, match="nested XLS substream"):
        XlsBackend().parse(data, ".xls")


def test_embedded_chart_warns_without_losing_cells():
    chart_bof = struct.pack("<HH", 0x0600, 0x0020) + bytes(12)
    data = _insert_sheet_records(_save(_book()), [(0x0809, chart_bof), (0x000A, b"")])
    parsed = XlsBackend().parse(data, ".xls")
    assert parsed.units[0].content.rows[0].cells[1].text == "42"
    assert "xls_charts_unsupported" in [w.type for w in parsed.quality_warnings]


def test_embedded_bitmap_warns_without_losing_cells():
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(image, format="BMP")
    book = _book()
    book.get_sheet(0).insert_bitmap_data(image.getvalue(), 5, 0)
    parsed = XlsBackend().parse(_save(book), ".xls")
    assert parsed.units[0].content.rows[0].cells[1].text == "42"
    assert "xls_drawing_objects_unsupported" in [
        w.type for w in parsed.quality_warnings
    ]


def test_vba_storage_is_reported_without_execution():
    data = bytearray(_save(_book()))
    offset = data.index("Workbook\0".encode("utf-16le"))
    # Add a VBA storage in the writer's empty third directory slot and link it
    # as the Workbook entry's right sibling. No executable content is needed.
    struct.pack_into("<i", data, offset + 72, 2)
    storage = offset + 128
    data[storage : storage + 64] = "VBA\0".encode("utf-16le").ljust(64, b"\0")
    struct.pack_into("<HBBiii", data, storage + 64, 8, 1, 1, -1, -1, -1)
    parsed = XlsBackend().parse(bytes(data), ".xls")
    assert parsed.units[0].content.rows[0].cells[1].text == "42"
    assert "xls_macros_unsupported" in [w.type for w in parsed.quality_warnings]
