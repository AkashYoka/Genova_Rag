"""Read column A from Excel workbooks and export mapping results."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

from app.meddra.config import get_settings
from app.meddra.mapping_runtime import MappingError

_HEADERS = {
    "term", "terms", "medical term", "medical terms", "adverse event", "adverse events",
    "ae", "a e", "verbatim", "verbatim term", "verbatim terms", "input", "text",
    "symptom", "symptoms", "narrative", "case narrative", "description", "reported term",
}


def read_workbook(filename: str, content: bytes) -> list[dict[str, Any]]:
    settings = get_settings()
    suffix = Path(filename or "").suffix.lower()
    if suffix not in {".xlsx", ".xls"}:
        raise MappingError("Unsupported file format. Upload an .xlsx or .xls workbook.", "invalid_file")
    if not content:
        raise MappingError("The uploaded file is empty.", "invalid_file")
    if len(content) > settings.MAPPING_EXCEL_MAX_BYTES:
        raise MappingError(
            f"The file exceeds the {settings.MAPPING_EXCEL_MAX_BYTES // (1024 * 1024)} MB upload limit.",
            "invalid_file",
        )

    rows: list[dict[str, Any]] = []

    def add(number: int, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = str(value)
        if not text.strip():
            return
        if not rows and number == 1 and text.strip().casefold().replace("_", " ") in _HEADERS:
            return
        if len(text) > 8000:
            raise MappingError(f"Row {number} exceeds 8,000 characters.", "invalid_file")
        if len(rows) >= settings.MAPPING_EXCEL_MAX_ROWS:
            raise MappingError(
                f"The workbook contains more than {settings.MAPPING_EXCEL_MAX_ROWS} input rows. Split it into smaller files.",
                "invalid_file",
            )
        rows.append({"id": len(rows), "row": number, "text": text})

    try:
        if suffix == ".xlsx":
            if not zipfile.is_zipfile(io.BytesIO(content)):
                raise MappingError("The file is not a valid .xlsx workbook.", "invalid_file")
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if sum(info.file_size for info in archive.infolist()) > 50 * 1024 * 1024:
                    raise MappingError("The workbook expands beyond the allowed size.", "invalid_file")
            from openpyxl import load_workbook

            workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=False)
            try:
                if not workbook.worksheets:
                    raise MappingError("The workbook does not contain a worksheet.", "invalid_file")
                sheet = workbook.worksheets[0]
                for number, cells in enumerate(sheet.iter_rows(min_col=1, max_col=1), start=1):
                    if number > 100000:
                        raise MappingError("The worksheet contains too many rows.", "invalid_file")
                    cell = cells[0]
                    if cell.data_type == "f":
                        raise MappingError(
                            f"Cell A{number} contains a formula. Replace formulas in column A with text values.",
                            "invalid_file",
                        )
                    if cell.data_type == "e":
                        raise MappingError(f"Cell A{number} contains an Excel error.", "invalid_file")
                    add(number, cell.value)
            finally:
                workbook.close()
        else:
            if not content.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
                raise MappingError("The file is not a valid .xls workbook.", "invalid_file")
            import xlrd

            workbook = xlrd.open_workbook(file_contents=content, on_demand=True)
            try:
                if workbook.nsheets == 0:
                    raise MappingError("The workbook does not contain a worksheet.", "invalid_file")
                sheet = workbook.sheet_by_index(0)
                for index in range(sheet.nrows):
                    if sheet.ncols == 0:
                        break
                    cell = sheet.cell(index, 0)
                    if cell.ctype == xlrd.XL_CELL_ERROR:
                        raise MappingError(f"Cell A{index + 1} contains an Excel error.", "invalid_file")
                    add(index + 1, cell.value)
            finally:
                workbook.release_resources()
    except MappingError:
        raise
    except Exception as exc:
        raise MappingError(
            f"Could not read the {suffix} workbook. Check that the file is valid and not password-protected.",
            "invalid_file",
        ) from exc

    if not rows:
        raise MappingError("No medical terms were found in column A of the first worksheet.", "invalid_file")
    return rows


def export_workbook(result: dict[str, Any]) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "MedDRA Mapping"
    headers = [
        "Input row", "Original input", "Extracted adverse event", "Status",
        "LLT", "LLT code", "PT", "PT code", "HLT", "HLGT", "SOC", "SOC code",
        "Secondary SOCs", "Match type", "Confidence", "Rationale", "Alternatives", "MedDRA version",
    ]
    sheet.append(headers)
    for index, item in enumerate(result.get("results", []), start=1):
        selected = item.get("selected") or {}
        primary = selected.get("primary_path") or {}
        secondary = list(dict.fromkeys(
            f"{p['soc_name']} ({p['soc_code']})"
            for p in selected.get("secondary_paths", [])
            if p.get("soc_code") != selected.get("soc_code")
        ))
        sheet.append([
            item.get("row") or index,
            item.get("original_input", ""),
            item.get("extracted_term", ""),
            item.get("status", ""),
            selected.get("llt_name", ""),
            selected.get("llt_code", ""),
            selected.get("pt_name", ""),
            selected.get("pt_code", ""),
            primary.get("hlt_name", ""),
            primary.get("hlgt_name", ""),
            selected.get("soc_name", ""),
            selected.get("soc_code", ""),
            "; ".join(secondary),
            item.get("match_type") or "",
            item.get("confidence") or "",
            item.get("rationale") or "",
            "; ".join(f"{c['term']} ({c['code']})" for c in item.get("alternatives", [])),
            result.get("release", {}).get("version", ""),
        ])

    if result.get("negated_events"):
        negated = workbook.create_sheet("Excluded negated events")
        negated.append(["Input row", "Original input", "Negated event", "Reason"])
        for item in result["negated_events"]:
            negated.append([item.get("row") or "", item["original_input"], item["original_text"], item["reason"]])

    for ws in workbook.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="0F6E6B")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                # Keep user-provided text from becoming an Excel formula.
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for index in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(index)].width = 18 if index in {1, 4, 6, 8, 12} else 32

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()
