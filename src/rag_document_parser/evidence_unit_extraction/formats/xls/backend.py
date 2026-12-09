from __future__ import annotations

import io
from dataclasses import dataclass

from ....models import EvidenceUnit, ParsedDocument
from ..xlsx.worksheet_parser import XlsxParseState, XlsxWorksheetParser
from .workbook_validation import XlsWorkbookValidator
from .worksheet import XlsWorksheet, cell_address


@dataclass
class XlsBackend:
    """Extract OLE2 BIFF5/BIFF8 workbooks using saved formula results only."""

    supported_suffixes = (".xls",)

    include_hidden_sheets: bool = True
    max_file_bytes: int = 256 * 1024 * 1024
    max_cells: int = 1_000_000
    max_worksheets: int = 256

    def parse(self, data: bytes, suffix: str) -> ParsedDocument:
        try:
            import olefile
            import xlrd
        except ImportError as exc:
            raise NotImplementedError(
                "XLS extraction requires the optional 'xlrd' and 'olefile' dependencies. "
                "Install rag-document-parser with the 'xls' extra."
            ) from exc

        info = XlsWorkbookValidator(
            max_file_bytes=self.max_file_bytes,
            max_cells=self.max_cells,
            max_worksheets=self.max_worksheets,
        ).validate(data, olefile)
        state = XlsxParseState(quality_warnings=info.warnings)
        if info.encrypted:
            return ParsedDocument(units=[], quality_warnings=state.quality_warnings)
        reader_log = io.StringIO()
        book = None
        units: list[EvidenceUnit] = []
        parser = XlsxWorksheetParser(max_cells=self.max_cells, max_tables=0)
        try:
            book = xlrd.open_workbook(
                file_contents=info.stream,
                formatting_info=True,
                on_demand=True,
                ragged_rows=True,
                logfile=reader_log,
            )
            for index in range(book.nsheets):
                sheet = book.sheet_by_index(index)
                try:
                    if sheet.visibility and not self.include_hidden_sheets:
                        state.quality_warnings.append(
                            {
                                "type": "xls_hidden_sheet_skipped",
                                "severity": "low",
                                "message": "A hidden worksheet was skipped by configuration.",
                                "sheet_name": sheet.name,
                                "sheet_state": ("visible", "hidden", "veryHidden")[
                                    sheet.visibility
                                ],
                            }
                        )
                        continue
                    empty_formulas = info.empty_formula_cells[index]
                    if empty_formulas:
                        state.quality_warnings.append(
                            {
                                "type": "xls_formula_cache_empty",
                                "severity": "medium",
                                "message": (
                                    "Formula results are empty or were not cached. "
                                    "XLS formula expressions are unavailable; no values were calculated."
                                ),
                                "sheet_name": sheet.name,
                                "count": len(empty_formulas),
                                "cells": [
                                    cell_address(*cell) for cell in empty_formulas[:20]
                                ],
                            }
                        )
                    worksheet = XlsWorksheet(
                        book, sheet, xlrd, info.formula_cells[index]
                    )
                    parser.parse(worksheet, worksheet, units, state)
                finally:
                    book.unload_sheet(index)
        except (MemoryError, RecursionError, ValueError):
            raise
        except Exception as exc:
            raise ValueError("Invalid or unsupported XLS workbook") from exc
        finally:
            if book is not None:
                book.release_resources()
        if reader_log.getvalue().strip():
            state.quality_warnings.append(
                {
                    "type": "xls_reader_warning",
                    "severity": "low",
                    "message": "The XLS reader reported unsupported or inconsistent workbook data.",
                }
            )
        return ParsedDocument(units=units, quality_warnings=state.quality_warnings)
