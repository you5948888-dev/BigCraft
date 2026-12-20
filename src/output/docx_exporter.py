"""Word 导出器（模块 M08）。

依据 docs/04 §7.1：页边距、封面、目录域、标题层级、字体设置，并支持表格导出。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from loguru import logger

from src.config import AppConfig
from src.models.proposal import BidSection


class DocxExporter:
    """生成符合投标格式要求的 Word 文档。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        output = config.output
        self.font_heading = output.default_font_heading
        self.font_body = output.default_font_body
        self.font_size = output.default_font_size_pt
        # 正文行距（倍数），依据 docs/12 Q-08 定稿：1.5
        self.line_spacing = float(getattr(output, "line_spacing", 1.5))
        margins = output.page_margin_cm or {}
        self.margins = {
            "top": float(margins.get("top", 2.5)),
            "bottom": float(margins.get("bottom", 2.5)),
            "left": float(margins.get("left", 3.0)),
            "right": float(margins.get("right", 2.5)),
        }

    # ------------------------------------------------------------------ #
    def export(self, sections: list[BidSection], project_name: str,
               output_path: str | Path, subtitle: str = "投标技术文件",
               with_cover: bool = True, with_toc: bool = True,
               anonymize: bool = False) -> str:
        """导出 Word 文档，返回输出路径。

        ``anonymize``：暗标导出（FR-057）——清空文档属性（作者/公司/备注等），
        与生成期的"不注入公司资料"配套，构成暗标的**导出侧**闭环。
        """
        from docx import Document
        from docx.shared import Cm

        doc = Document()
        self._setup_margins(doc, Cm)
        self._setup_default_style(doc)

        if with_cover:
            self._add_cover(doc, project_name, subtitle)
        if with_toc:
            self._add_toc(doc)

        for section in sections:
            self._add_section(doc, section)

        self._add_header_footer(doc, project_name)
        if anonymize:
            self.apply_anonymization(doc)

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(path))
        logger.info("Word 导出完成: {}（{} 章{}）", path, len(sections),
                    "，已清空文档属性" if anonymize else "")
        return str(path)

    def apply_anonymization(self, doc) -> list[str]:
        """清空文档属性（暗标导出用），返回被清空的字段名（便于如实回显改了什么）。

        只动 Word 的"文档属性"，不动正文——正文里的公司名由
        :class:`~src.checker.dark_bid_checker.DarkBidChecker` 检出后人工确认（D38：不猜不改）。
        """
        cleared: list[str] = []
        try:
            props = doc.core_properties
        except Exception:  # noqa: BLE001 - 属性对象异常不应阻断导出
            return cleared
        for field_name in ("author", "last_modified_by", "comments", "category",
                           "keywords", "subject", "title", "content_status",
                           "identifier", "language"):
            try:
                if getattr(props, field_name, ""):
                    setattr(props, field_name, "")
                    cleared.append(field_name)
            except Exception:  # noqa: BLE001
                continue
        if cleared:
            logger.info("暗标导出：已清空文档属性 {}", cleared)
        return cleared

    def export_table(self, rows: list[list[str]], output_path: str | Path,
                     title: str = "", headers: list[str] | None = None) -> str:
        """导出纯表格 Word 文档（偏离表备用格式）。"""
        from docx import Document

        doc = Document()
        if title:
            doc.add_heading(title, level=1)
        if headers:
            doc.add_paragraph(" | ".join(headers))

        table = doc.add_table(rows=1, cols=len(rows[0]) if rows else len(headers or []))
        table.style = "Table Grid"
        if headers:
            for idx, head in enumerate(headers):
                table.rows[0].cells[idx].text = str(head)
        for row in rows:
            cells = table.add_row().cells
            for idx, value in enumerate(row[:len(cells)]):
                cells[idx].text = str(value)

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(path))
        logger.info("Word 表格导出完成: {}", path)
        return str(path)

    # ------------------------------------------------------------------ #
    # 公开包装（供 BidAssembler 复用：分册合并必须与单文档导出**同一套样式**，
    # 否则同一份标书里会出现两种封面/页眉/字体——样式来源必须唯一）
    # ------------------------------------------------------------------ #
    def new_document(self):
        """新建并初始化一份文档（页边距 + 正文样式），返回 ``Document``。"""
        from docx import Document
        from docx.shared import Cm

        doc = Document()
        self._setup_margins(doc, Cm)
        self._setup_default_style(doc)
        return doc

    def add_cover(self, doc, project_name: str, subtitle: str) -> None:
        self._add_cover(doc, project_name, subtitle)

    def add_toc(self, doc) -> None:
        self._add_toc(doc)

    def add_section(self, doc, section: BidSection) -> None:
        self._add_section(doc, section)

    def add_page_break(self, doc) -> None:
        doc.add_page_break()

    def add_header_footer(self, doc, project_name: str) -> None:
        self._add_header_footer(doc, project_name)

    def save(self, doc, output_path: str | Path) -> str:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(path))
        return str(path)

    # ------------------------------------------------------------------ #
    # 内部：格式
    # ------------------------------------------------------------------ #
    def _setup_margins(self, doc, cm) -> None:
        for section in doc.sections:
            section.top_margin = cm(self.margins["top"])
            section.bottom_margin = cm(self.margins["bottom"])
            section.left_margin = cm(self.margins["left"])
            section.right_margin = cm(self.margins["right"])

    def _setup_default_style(self, doc) -> None:
        from docx.shared import Pt

        style = doc.styles["Normal"]
        style.font.name = self.font_body
        style.font.size = Pt(self.font_size)
        self._set_east_asian_font(style, self.font_body)
        # 依据 docs/12 Q-08：正文 1.5 倍行距（标题保持 Word 默认）
        if self.line_spacing and self.line_spacing > 0:
            style.paragraph_format.line_spacing = self.line_spacing

    @staticmethod
    def _set_east_asian_font(target, font_name: str) -> None:
        """设置东亚字体（Word 中文字体需单独设置 eastAsia 属性）。"""
        from docx.oxml.ns import qn

        element = getattr(target, "_element", None)
        if element is None:
            element = getattr(target, "element", None)
        if element is None:
            return
        rpr = element.get_or_add_rPr()
        rpr.get_or_add_rFonts().set(qn("w:eastAsia"), font_name)

    def _add_cover(self, doc, project_name: str, subtitle: str) -> None:
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Pt

        for _ in range(6):
            doc.add_paragraph()

        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title.add_run(project_name or "投标文件")
        run.bold = True
        run.font.size = Pt(26)
        run.font.name = self.font_heading
        self._set_east_asian_font(run, self.font_heading)

        sub = doc.add_paragraph()
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = sub.add_run(subtitle)
        run.font.size = Pt(22)
        run.font.name = self.font_heading
        self._set_east_asian_font(run, self.font_heading)

        doc.add_paragraph()
        date_para = doc.add_paragraph()
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        date_para.add_run(date.today().strftime("%Y年%m月%d日"))

        doc.add_page_break()

    def _add_toc(self, doc) -> None:
        """插入 Word 目录域（在 Word 中右键"更新域"即可生成）。"""
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc.add_heading("目录", level=1)
        paragraph = doc.add_paragraph()
        run = paragraph.add_run()

        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = r'TOC \o "1-3" \h \z \u'
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        placeholder = OxmlElement("w:t")
        placeholder.text = "（请在此处右键选择「更新域」以生成目录）"
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")

        for node in (begin, instr, separate, placeholder, end):
            run._r.append(node)

        doc.add_page_break()

    def _add_section(self, doc, section: BidSection) -> None:
        from docx.shared import Pt

        level = min(max(section.level or 1, 1), 4)
        if section.title:
            heading = doc.add_heading(section.title, level=level)
            for run in heading.runs:
                run.font.name = self.font_heading
                self._set_east_asian_font(run, self.font_heading)

        for paragraph_text in (section.content or "").split("\n"):
            text = paragraph_text.strip()
            if not text:
                continue
            para = doc.add_paragraph()
            self._add_rich_text(para, text, Pt)

    def _add_rich_text(self, paragraph, text: str, pt) -> None:
        """支持 ``**加粗**`` 简单标记。"""
        for idx, chunk in enumerate(text.split("**")):
            if not chunk:
                continue
            run = paragraph.add_run(chunk)
            run.bold = idx % 2 == 1
            run.font.name = self.font_body
            run.font.size = pt(self.font_size)
            self._set_east_asian_font(run, self.font_body)

    def _add_header_footer(self, doc, project_name: str) -> None:
        """页眉写项目名，页脚插入页码域。"""
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        for section in doc.sections:
            header = section.header
            header.paragraphs[0].text = project_name or ""

            footer_para = section.footer.paragraphs[0]
            run = footer_para.add_run()
            begin = OxmlElement("w:fldChar")
            begin.set(qn("w:fldCharType"), "begin")
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = "PAGE"
            end = OxmlElement("w:fldChar")
            end.set(qn("w:fldCharType"), "end")
            for node in (begin, instr, end):
                run._r.append(node)
