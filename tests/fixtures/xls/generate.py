"""Regenerate synthetic Excel parity fixtures; requires the project's dev extra."""

from datetime import datetime, time
from pathlib import Path

import xlwt
from openpyxl import Workbook
from openpyxl.styles import Font


def generate():
    old, new = xlwt.Workbook(), Workbook()
    new.remove(new.active)
    for name, visibility in [("집계", 0), ("표시값", 0), ("숨김", 1), ("매우숨김", 2)]:
        a, b = old.add_sheet(name), new.create_sheet(name)
        a.visibility, b.sheet_state = (
            visibility,
            ("visible", "hidden", "veryHidden")[visibility],
        )

        def write(row, col, value, fmt="General", bold=False, *, a=a, b=b):
            style = xlwt.easyxf("font: bold on" if bold else "", num_format_str=fmt)
            a.write(row - 1, col - 1, value, style)
            cell = b.cell(row, col, value)
            cell.number_format, cell.font = fmt, Font(bold=bold)

        def merge(r1, r2, c1, c2, value, bold=False, *, a=a, b=b):
            a.write_merge(
                r1 - 1,
                r2 - 1,
                c1 - 1,
                c2 - 1,
                value,
                xlwt.easyxf("font: bold on" if bold else ""),
            )
            b.merge_cells(start_row=r1, end_row=r2, start_column=c1, end_column=c2)
            b.cell(r1, c1, value).font = Font(bold=bold)

        if name == "집계":
            merge(1, 1, 1, 3, "기관별 집계")
            merge(3, 4, 1, 1, "지역", True)
            merge(3, 3, 2, 3, "실적", True)
            write(4, 2, "1월", bold=True)
            write(4, 3, "2월", bold=True)
            merge(5, 6, 1, 1, "서울")
            for row, values in [(5, [10, 20]), (6, [11, 21])]:
                for col, value in enumerate(values, 2):
                    write(row, col, value)
            write(9, 1, "비고: 원문 보존\n두 번째 줄")
            a.row(5).hidden, b.row_dimensions[6].hidden = True, True
            a.col(2).hidden, b.column_dimensions["C"].hidden = True, True
        elif name == "표시값":
            for col, heading in enumerate(
                ["코드", "비율", "날짜", "시각", "승인", "오류"], 1
            ):
                write(1, col, heading, bold=True)
            for col, value, fmt in [
                (1, 42, "00000"),
                (2, 0.125, "0.0%"),
                (3, datetime(2026, 12, 10), "yyyy-mm-dd"),
                (4, time(13, 30), "hh:mm:ss"),
                (5, True, "General"),
            ]:
                write(2, col, value, fmt)
            a.row(1).set_cell_error(5, "#DIV/0!")
            b.cell(2, 6, "#DIV/0!")
        else:
            write(1, 1, "숨겨진 원문")
    root = Path(__file__).parent
    old.save(str(root / "paired.xls"))
    new.save(root / "paired.xlsx")


if __name__ == "__main__":
    generate()
