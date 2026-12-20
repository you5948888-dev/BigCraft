"""Excel 导出器（模块 M08）。

依据 docs/04 §7.2：偏离表等表格类文档以 xlsx 输出，
列头固定为「序号 | 招标要求 | 偏离状态 | 投标响应 | 说明」，并冻结表头。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

#: 偏离表标准列头
DEVIATION_HEADERS: tuple[str, ...] = ("序号", "招标要求", "偏离状态", "投标响应", "说明")

#: 列宽（字符数）
DEVIATION_COLUMN_WIDTHS: tuple[int, ...] = (6, 45, 12, 50, 30)

#: 偏离状态取值
DEVIATION_STATUSES = ("正偏离", "无偏离", "负偏离")


class XlsxExporter:
    """生成 Excel 表格文档。"""

    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------ #
    def export_deviation(self, rows: list[dict[str, Any]], output_path: str | Path,
                         sheet_name: str = "偏离表", title: str = "") -> str:
        """导出偏离表。

        Args:
            rows: 每项形如 ``{"招标要求": ..., "偏离状态": ..., "投标响应": ..., "说明": ...}``
        """
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = sheet_name[:31] or "Sheet1"

        start_row = 1
        if title:
            sheet.cell(row=1, column=1, value=title).font = Font(bold=True, size=14)
            sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(DEVIATION_HEADERS))
            start_row = 2

        header_fill = PatternFill("solid", fgColor="D9E1F2")
        thin = Side(style="thin", color="B0B0B0")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        for col_idx, header in enumerate(DEVIATION_HEADERS, start=1):
            cell = sheet.cell(row=start_row, column=col_idx, value=header)
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for offset, row in enumerate(rows):
            values = [
                offset + 1,
                self._cell(row, "招标要求", "requirement"),
                self._cell(row, "偏离状态", "status"),
                self._cell(row, "投标响应", "response"),
                self._cell(row, "说明", "note"),
            ]
            for col_idx, value in enumerate(values, start=1):
                cell = sheet.cell(row=start_row + 1 + offset, column=col_idx, value=value)
                cell.border = border
                cell.alignment = Alignment(wrap_text=True, vertical="top")

        for idx, width in enumerate(DEVIATION_COLUMN_WIDTHS, start=1):
            sheet.column_dimensions[get_column_letter(idx)].width = width

        sheet.freeze_panes = sheet.cell(row=start_row + 1, column=1)

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(str(path))
        logger.info("Excel 偏离表导出完成: {}（{} 行）", path, len(rows))
        return str(path)

    # ------------------------------------------------------------------ #
    def export_sheet(self, headers: list[str], rows: list[list[Any]],
                     output_path: str | Path, sheet_name: str = "Sheet1") -> str:
        """导出通用二维表。"""
        from openpyxl import Workbook
        from openpyxl.styles import Font

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = sheet_name[:31] or "Sheet1"

        for idx, header in enumerate(headers, start=1):
            cell = sheet.cell(row=1, column=idx, value=header)
            cell.font = Font(bold=True)
        for r_idx, row in enumerate(rows, start=2):
            for c_idx, value in enumerate(row, start=1):
                sheet.cell(row=r_idx, column=c_idx, value=value)
        sheet.freeze_panes = "A2"

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(str(path))
        logger.info("Excel 导出完成: {}", path)
        return str(path)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _cell(row: dict[str, Any], *keys: str) -> str:
        """兼容中英文键名的取值。"""
        for key in keys:
            value = row.get(key)
            if value not in (None, ""):
                return str(value)
        return ""
