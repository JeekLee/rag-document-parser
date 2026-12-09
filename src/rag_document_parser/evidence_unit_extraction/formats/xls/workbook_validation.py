"""Bound OLE/BIFF input before the workbook reader allocates cell arrays."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import Any

_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_CELL_RECORDS = {0x0201, 0x0203, 0x0204, 0x0205, 0x0006, 0x0206, 0x0406, 0x00FD, 0x027E}


@dataclass
class XlsWorkbookInfo:
    stream: bytes
    encrypted: bool = False
    warnings: list[dict[str, Any]] = field(default_factory=list)
    formula_cells: list[set[tuple[int, int]]] = field(default_factory=list)
    empty_formula_cells: list[list[tuple[int, int]]] = field(default_factory=list)


@dataclass(frozen=True)
class XlsWorkbookValidator:
    max_file_bytes: int
    max_cells: int
    max_worksheets: int

    def validate(self, data: bytes, olefile: Any) -> XlsWorkbookInfo:
        if len(data) > self.max_file_bytes:
            raise ValueError("XLS file exceeds the file size limit")
        if not data.startswith(_OLE_SIGNATURE):
            raise ValueError(
                "Expected an OLE2 XLS workbook; HTML, SpreadsheetML XML, "
                "raw BIFF, and renamed XLSX files are not supported as .xls"
            )
        try:
            with olefile.OleFileIO(
                io.BytesIO(data), raise_defects=olefile.DEFECT_INCORRECT
            ) as container:
                paths = container.listdir(streams=True, storages=True)
                streams = [
                    path
                    for path in paths
                    if len(path) == 1
                    and path[0].casefold() in {"workbook", "book"}
                    and container.get_type(path) == olefile.STGTY_STREAM
                ]
                if len(streams) != 1 or container.exists("FileHeader"):
                    raise ValueError(
                        "Expected exactly one XLS Workbook/Book stream, not HWP"
                    )
                if container.get_size(streams[0]) > self.max_file_bytes:
                    raise ValueError("XLS workbook stream exceeds the file size limit")
                info = XlsWorkbookInfo(container.openstream(streams[0]).read())
                if any(
                    part.casefold()
                    in {"vba", "_vba_project", "_vba_project_cur", "macros"}
                    for path in paths
                    for part in path
                ):
                    _warn(info, "macros", "VBA macros are not extracted or executed.")
        except (MemoryError, RecursionError, ValueError):
            raise
        except Exception as exc:
            raise ValueError("Invalid or unsupported XLS OLE container") from exc
        self._validate_biff(info)
        return info

    def _validate_biff(self, info: XlsWorkbookInfo) -> None:
        code, payload, position = _record(info.stream, 0)
        if code != 0x0809 or len(payload) < 4:
            raise ValueError("Invalid XLS workbook BOF record")
        version, stream_type = struct.unpack_from("<HH", payload)
        if version not in {0x0500, 0x0600} or stream_type != 0x0005:
            raise ValueError("Only OLE2 BIFF5/BIFF8 XLS workbooks are supported")
        max_rows = 65_536 if version == 0x0600 else 16_384
        sheets: list[tuple[int, int]] = []
        while True:
            code, payload, position = _record(info.stream, position)
            if code == 0x002F:  # FILEPASS: subsequent records may be encrypted.
                info.encrypted = True
                _warn(
                    info,
                    "encrypted",
                    "Encrypted XLS workbooks cannot be extracted.",
                    "high",
                )
                return
            if code == 0x0085:  # BOUNDSHEET (including charts and macro sheets).
                if len(payload) < 7:
                    raise ValueError("Invalid XLS sheet descriptor")
                offset, visibility, kind = struct.unpack_from("<IBB", payload)
                if visibility > 2 or kind not in {0, 1, 2, 6}:
                    raise ValueError("Invalid XLS sheet descriptor")
                sheets.append((offset, kind))
                if len(sheets) > self.max_worksheets:
                    raise ValueError("XLS workbook contains too many worksheets")
            if code == 0x000A:
                break
        if not sheets:
            raise ValueError("XLS workbook contains no sheet descriptors")
        offsets = [offset for offset, _ in sheets]
        if len(set(offsets)) != len(offsets) or min(offsets) < position:
            raise ValueError("Invalid or reused XLS sheet offset")

        # Ragged xlrd rows still allocate every column through the last cell.
        # Bound that allocation as well as repeated cell records and expanded
        # merge/hyperlink ranges, across all sheets (including hidden sheets).
        stored_cells = allocated_cells = expanded_cells = 0
        boundaries = dict(
            zip(sorted(offsets), sorted(offsets)[1:] + [len(info.stream)])
        )
        for offset, kind in sheets:
            code, payload, position = _record(info.stream, offset)
            expected_type = {0: 0x0010, 1: 0x0040, 2: 0x0020, 6: 0x0006}[kind]
            if (
                code != 0x0809
                or len(payload) < 4
                or struct.unpack_from("<HH", payload) != (version, expected_type)
            ):
                raise ValueError("Invalid XLS sheet BOF record")
            if kind == 2:
                _warn(info, "charts", "Charts and chart sheets are not extracted.")
            elif kind in {1, 6}:
                _warn(info, "macros", "Macro sheets are not extracted or executed.")
            row_widths: dict[int, int] = {}
            empty_formulas: list[tuple[int, int]] = []
            formulas: set[tuple[int, int]] = set()
            depth = 1
            while depth:
                code, payload, position = _record(info.stream, position)
                if position > boundaries[offset]:
                    raise ValueError("Overlapping or unterminated XLS sheet streams")
                if code in {0x0809, 0x0409, 0x0209, 0x0009}:
                    # xlrd skips an embedded chart only through its first EOF.
                    # Reject deeper nesting so preflight and reader see the same cells.
                    if depth != 1 or code != 0x0809 or len(payload) < 4:
                        raise ValueError("Invalid nested XLS substream")
                    if struct.unpack_from("<HH", payload) != (version, 0x0020):
                        raise ValueError("Unsupported embedded XLS substream")
                    depth += 1
                    _warn(info, "charts", "Charts and chart sheets are not extracted.")
                elif code == 0x000A:
                    depth -= 1
                if depth != 1 or kind != 0:
                    continue
                if code in _CELL_RECORDS or code in {0x00BD, 0x00BE, 0x001C}:
                    if len(payload) < 6:
                        raise ValueError("Invalid XLS cell record")
                    row, first_col = struct.unpack_from("<HH", payload)
                    last_col = first_col
                    if code in {0x00BD, 0x00BE}:  # MULRK / MULBLANK
                        last_col = struct.unpack_from("<H", payload, len(payload) - 2)[
                            0
                        ]
                        item_size = 6 if code == 0x00BD else 2
                        if len(payload) != 6 + item_size * (last_col - first_col + 1):
                            raise ValueError("Invalid XLS multiple-cell record")
                    _check_range(row, row, first_col, last_col, max_rows)
                    stored_cells += last_col - first_col + 1
                    width = last_col + 1
                    allocated_cells += max(0, width - row_widths.get(row, 0))
                    row_widths[row] = max(width, row_widths.get(row, 0))
                    if code in {0x0006, 0x0206, 0x0406}:
                        if len(payload) < 22:
                            raise ValueError("Invalid XLS formula record")
                        formulas.add((row + 1, first_col + 1))
                        if payload[6] == 3 and payload[12:14] == b"\xff\xff":
                            empty_formulas.append((row + 1, first_col + 1))
                elif code == 0x00E5:  # MERGEDCELLS
                    if len(payload) < 2:
                        raise ValueError("Invalid XLS merged-cell record")
                    count = struct.unpack_from("<H", payload)[0]
                    if len(payload) != 2 + 8 * count:
                        raise ValueError("Invalid XLS merged-cell record")
                    for index in range(count):
                        bounds = struct.unpack_from("<HHHH", payload, 2 + 8 * index)
                        expanded_cells += _check_range(*bounds, max_rows)
                elif code == 0x01B8:  # HLINK: xlrd expands this into a cell map.
                    if len(payload) < 8:
                        raise ValueError("Invalid XLS hyperlink record")
                    expanded_cells += _check_range(
                        *struct.unpack_from("<HHHH", payload), max_rows
                    )
                elif code in {0x005D, 0x00EC, 0x007F}:  # OBJ / MSODRAWING / IMDATA
                    _warn(
                        info,
                        "drawing_objects",
                        "Drawing objects and images are not extracted.",
                    )
                if max(stored_cells, allocated_cells, expanded_cells) > self.max_cells:
                    raise ValueError("XLS workbook exceeds the cell limit")
            if kind == 0:
                info.formula_cells.append(formulas)
                info.empty_formula_cells.append(empty_formulas)


def _record(stream: bytes, position: int) -> tuple[int, bytes, int]:
    if position < 0 or position + 4 > len(stream):
        raise ValueError("Truncated XLS BIFF record")
    code, size = struct.unpack_from("<HH", stream, position)
    end = position + 4 + size
    if end > len(stream):
        raise ValueError("Truncated XLS BIFF record")
    return code, stream[position + 4 : end], end


def _check_range(
    first_row: int, last_row: int, first_col: int, last_col: int, max_rows: int
) -> int:
    if not (0 <= first_row <= last_row < max_rows and 0 <= first_col <= last_col < 256):
        raise ValueError("XLS cell range is outside BIFF worksheet bounds")
    return (last_row - first_row + 1) * (last_col - first_col + 1)


def _warn(
    info: XlsWorkbookInfo, feature: str, message: str, severity: str = "medium"
) -> None:
    warning_type = f"xls_{feature}_unsupported"
    if not any(warning["type"] == warning_type for warning in info.warnings):
        info.warnings.append(
            {"type": warning_type, "severity": severity, "message": message}
        )
