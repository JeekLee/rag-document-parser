"""A small worksheet read model for the shared Excel evidence builder.

Only this adapter knows xlrd's zero-based cells and formatting records. It
exposes the same read operations used for XLSX, without importing openpyxl.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Any


def cell_address(row: int, column: int) -> str:
    letters = ""
    while column:
        column, remainder = divmod(column - 1, 26)
        letters = chr(65 + remainder) + letters
    return f"{letters}{row}"


@dataclass(frozen=True)
class Cell:
    row: int
    column: int
    value: Any = None
    data_type: str = "n"
    number_format: str = "General"
    font: Any = None
    comment: Any = None
    hyperlink: Any = None
    is_formula: bool = False

    @property
    def coordinate(self) -> str:
        return cell_address(self.row, self.column)


@dataclass
class Dimension:
    hidden: bool = False
    min: int = 0
    max: int = 0


class XlsWorksheet:
    def __init__(
        self, book: Any, sheet: Any, xlrd: Any, formula_cells: set[tuple[int, int]]
    ) -> None:
        self.title = sheet.name
        self.sheet_state = ("visible", "hidden", "veryHidden")[sheet.visibility]
        self.tables: dict[str, Any] = {}
        self.auto_filter = SimpleNamespace(ref=None)
        self.row_dimensions = defaultdict(Dimension)
        for index, info in sheet.rowinfo_map.items():
            self.row_dimensions[index + 1] = Dimension(hidden=bool(info.hidden))
        self.column_dimensions = {
            cell_address(1, index + 1)[:-1]: Dimension(
                hidden=bool(info.hidden), min=index + 1, max=index + 1
            )
            for index, info in sheet.colinfo_map.items()
        }
        self.merged_cells = SimpleNamespace(
            ranges=[
                SimpleNamespace(
                    min_row=rlo + 1, max_row=rhi, min_col=clo + 1, max_col=chi
                )
                for rlo, rhi, clo, chi in sheet.merged_cells
            ]
        )
        self._cells: dict[tuple[int, int], Cell] = {}
        self._default_font = SimpleNamespace(bold=False)
        styles: dict[int, tuple[str, Any]] = {}
        for row_index in range(sheet.nrows):
            for column_index in range(sheet.row_len(row_index)):
                source = sheet.cell(row_index, column_index)
                if source.ctype == xlrd.XL_CELL_EMPTY:
                    continue
                if source.xf_index not in styles:
                    xf = book.xf_list[source.xf_index]
                    number_format = book.format_map[xf.format_key].format_str
                    font = SimpleNamespace(
                        bold=bool(book.font_list[xf.font_index].bold)
                    )
                    styles[source.xf_index] = (number_format, font)
                number_format, font = styles[source.xf_index]
                value = source.value
                data_type = "n"
                if source.ctype == xlrd.XL_CELL_DATE:
                    if re.search(r"\[(?:h+|m+|s+)\]", number_format, re.IGNORECASE):
                        value = timedelta(milliseconds=round(value * 86_400_000))
                    else:
                        value = xlrd.xldate_as_datetime(value, book.datemode)
                        if 0 <= source.value < 1:
                            value = value.time()
                    data_type = "d"
                elif source.ctype == xlrd.XL_CELL_BOOLEAN:
                    value, data_type = bool(value), "b"
                elif source.ctype == xlrd.XL_CELL_ERROR:
                    value, data_type = (
                        xlrd.error_text_from_code.get(value, f"#ERROR({value})"),
                        "e",
                    )
                elif source.ctype == xlrd.XL_CELL_TEXT:
                    data_type = "s"
                elif source.ctype == xlrd.XL_CELL_BLANK:
                    value = None
                self._cells[row_index + 1, column_index + 1] = Cell(
                    row_index + 1,
                    column_index + 1,
                    value,
                    data_type,
                    number_format,
                    font,
                    is_formula=(row_index + 1, column_index + 1) in formula_cells,
                )
        for (row, column), note in sheet.cell_note_map.items():
            self._cells[row + 1, column + 1] = replace(
                self.cell(row + 1, column + 1),
                comment=SimpleNamespace(text=note.text, author=note.author),
            )
        for (row, column), link in sheet.hyperlink_map.items():
            self._cells[row + 1, column + 1] = replace(
                self.cell(row + 1, column + 1),
                hyperlink=SimpleNamespace(
                    target=link.url_or_path, location=link.textmark
                ),
            )

    def cell(self, row: int, column: int) -> Cell:
        cell = self._cells.get((row, column))
        return cell if cell is not None else Cell(row, column, font=self._default_font)
