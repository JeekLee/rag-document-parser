from __future__ import annotations

from .backend import DocumentBackend
from .formats.hwp5 import Hwp5Backend
from .formats.html import HtmlBackend
from .formats.hwpx import HwpxBackend
from .formats.pdf import PdfBackend
from .formats.xlsx import XlsxBackend
from .formats.xls import XlsBackend


def default_backends() -> dict[str, DocumentBackend]:
    hwp5_backend = Hwp5Backend()
    html_backend = HtmlBackend()
    hwpx_backend = HwpxBackend()
    pdf_backend = PdfBackend()
    xlsx_backend = XlsxBackend()
    xls_backend = XlsBackend()
    return {
        ".hwp": hwp5_backend,
        ".html": html_backend,
        ".htm": html_backend,
        ".hwpx": hwpx_backend,
        ".pdf": pdf_backend,
        ".xlsx": xlsx_backend,
        ".xls": xls_backend,
    }
