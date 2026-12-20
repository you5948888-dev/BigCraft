"""文档输出层测试（模块 M08）：Word / Excel 导出。"""

from __future__ import annotations

from pathlib import Path

from src.output import DocxExporter, XlsxExporter
from src.output.xlsx_exporter import DEVIATION_HEADERS
from src.models.proposal import BidSection


# --------------------------------------------------------------------------- #
# DocxExporter
# --------------------------------------------------------------------------- #
def test_docx_export_creates_file(config, tmp_path: Path, sample_sections) -> None:
    out = tmp_path / "sub" / "proposal.docx"      # 父目录应被自动创建
    path = DocxExporter(config).export(sample_sections, "智慧城市项目", out)
    assert Path(path).exists()
    assert Path(path).stat().st_size > 0


def test_docx_contains_cover_and_headings(config, tmp_path: Path, sample_sections) -> None:
    from docx import Document

    out = tmp_path / "proposal.docx"
    DocxExporter(config).export(sample_sections, "智慧城市项目", out, subtitle="投标技术文件")

    doc = Document(str(out))
    texts = [p.text for p in doc.paragraphs]
    joined = "\n".join(texts)

    assert "智慧城市项目" in joined           # 封面项目名
    assert "投标技术文件" in joined           # 封面副标题
    assert "总体设计方案" in joined           # 章节标题
    assert any("Redis" in t for t in texts)   # 正文内容


def test_docx_page_margins(config, tmp_path: Path, sample_sections) -> None:
    """页边距按 config 设置（docx 以 twip 存储，故按厘米近似比较）。"""
    from docx import Document

    out = tmp_path / "m.docx"
    DocxExporter(config).export(sample_sections, "P", out)
    section = Document(str(out)).sections[0]

    for actual, expected in ((section.top_margin.cm, 2.5),
                             (section.bottom_margin.cm, 2.5),
                             (section.left_margin.cm, 3.0),
                             (section.right_margin.cm, 2.5)):
        assert abs(actual - expected) < 0.02, f"页边距不符: {actual} vs {expected}"


def test_docx_without_cover_and_toc(config, tmp_path: Path, sample_sections) -> None:
    from docx import Document

    out = tmp_path / "plain.docx"
    DocxExporter(config).export(sample_sections, "P", out,
                                with_cover=False, with_toc=False)
    texts = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "目录" not in texts


def test_docx_line_spacing(config, tmp_path: Path, sample_sections) -> None:
    """依据 docs/12 Q-08：正文行距取 config.output.line_spacing（默认 1.5 倍）。"""
    from docx import Document

    out = tmp_path / "ls.docx"
    DocxExporter(config).export(sample_sections, "P", out, with_cover=False, with_toc=False)

    style = Document(str(out)).styles["Normal"]
    assert style.paragraph_format.line_spacing == config.output.line_spacing


def test_docx_bold_markup(config, tmp_path: Path) -> None:
    """**加粗** 标记应生成加粗 run。"""
    from docx import Document

    sections = [BidSection(section_id="S1", title="章节", level=1,
                           content="普通文本**加粗文本**收尾")]
    out = tmp_path / "bold.docx"
    DocxExporter(config).export(sections, "P", out, with_cover=False, with_toc=False)

    doc = Document(str(out))
    bold_runs = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert "加粗文本" in bold_runs


def test_docx_export_table(config, tmp_path: Path) -> None:
    from docx import Document

    out = tmp_path / "table.docx"
    DocxExporter(config).export_table(
        [["1", "要求A", "无偏离"], ["2", "要求B", "正偏离"]],
        out, title="技术偏离表", headers=["序号", "招标要求", "偏离状态"],
    )
    doc = Document(str(out))
    assert len(doc.tables) == 1
    assert doc.tables[0].rows[0].cells[0].text == "序号"
    assert doc.tables[0].rows[1].cells[1].text == "要求A"


def test_docx_empty_sections(config, tmp_path: Path) -> None:
    out = tmp_path / "empty.docx"
    path = DocxExporter(config).export([], "P", out)
    assert Path(path).exists()


# --------------------------------------------------------------------------- #
# XlsxExporter
# --------------------------------------------------------------------------- #
def test_deviation_headers_and_freeze(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    rows = [
        {"招标要求": "接口响应时间不超过3秒", "偏离状态": "正偏离",
         "投标响应": "实测150ms", "说明": "实测优于要求"},
        {"招标要求": "支持1000并发", "偏离状态": "无偏离",
         "投标响应": "满足", "说明": ""},
    ]
    out = tmp_path / "dev.xlsx"
    XlsxExporter().export_deviation(rows, out, sheet_name="技术偏离表", title="技术偏离表")

    sheet = load_workbook(str(out)).active
    assert sheet.title == "技术偏离表"

    header_row = 2                                 # 有 title 时表头在第 2 行
    headers = [sheet.cell(row=header_row, column=i + 1).value
               for i in range(len(DEVIATION_HEADERS))]
    assert headers == list(DEVIATION_HEADERS)

    assert sheet.cell(row=header_row + 1, column=1).value == 1     # 自动序号
    assert sheet.cell(row=header_row + 1, column=4).value == "实测150ms"
    assert sheet.freeze_panes == f"A{header_row + 1}"


def test_deviation_accepts_english_keys(tmp_path: Path) -> None:
    """兼容英文键名（requirement/status/response/note）。"""
    from openpyxl import load_workbook

    rows = [{"requirement": "要求X", "status": "负偏离", "response": "无法满足", "note": "n"}]
    out = tmp_path / "dev_en.xlsx"
    XlsxExporter().export_deviation(rows, out)

    sheet = load_workbook(str(out)).active
    assert sheet.cell(row=2, column=2).value == "要求X"       # 无 title，表头在第 1 行
    assert sheet.cell(row=2, column=3).value == "负偏离"


def test_deviation_empty_rows(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    out = tmp_path / "dev_empty.xlsx"
    path = XlsxExporter().export_deviation([], out)
    sheet = load_workbook(str(path)).active
    assert sheet.cell(row=1, column=1).value == DEVIATION_HEADERS[0]


def test_export_generic_sheet(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    out = tmp_path / "sheet.xlsx"
    XlsxExporter().export_sheet(["项目", "分值"], [["技术方案", 15], ["实施方案", 10]],
                                out, sheet_name="评分标准")
    sheet = load_workbook(str(out)).active
    assert sheet.title == "评分标准"
    assert sheet.cell(row=1, column=2).value == "分值"
    assert sheet.cell(row=3, column=2).value == 10
    assert sheet.freeze_panes == "A2"


def test_sheet_name_truncated(tmp_path: Path) -> None:
    """Excel sheet 名上限 31 字符。"""
    from openpyxl import load_workbook

    out = tmp_path / "long.xlsx"
    XlsxExporter().export_sheet(["a"], [[1]], out, sheet_name="x" * 50)
    assert len(load_workbook(str(out)).active.title) <= 31
