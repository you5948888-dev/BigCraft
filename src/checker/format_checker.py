"""格式检查器（模块 M04 扩展，FR-022）。

**读回**生成的 ``.docx``，与 ``config.output`` 的期望值逐项比对（D45：
期望值从"只用于生成"升级为"生成与校验共用"，消除两处口径）：

| 检查项 | 期望来源 |
|--------|---------|
| 页边距（上/下/左/右） | ``output.page_margin_cm`` |
| 正文字体（含中文字体 eastAsia） | ``output.default_font_body`` |
| 正文字号 | ``output.default_font_size_pt`` |
| 正文行距 | ``output.line_spacing`` |
| 目录（TOC 域） | 存在即可（Q-08：自动目录） |
| 页码（页脚 PAGE 域） | 存在即可 |
| 标题层级（Heading 样式） | 存在即可 |

**0 误报设计**：用 ``DocxExporter`` 生成的文档回读必须全项通过（测试锁定）——
因此本检查器读取的就是导出器写下的属性（样式/节属性/域代码），不做启发式猜测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.config import AppConfig


@dataclass
class FormatItem:
    """单项格式比对结果。"""

    item: str
    expected: str
    actual: str
    passed: bool

    def to_dict(self) -> dict:
        return {"item": self.item, "expected": self.expected,
                "actual": self.actual, "passed": self.passed}


@dataclass
class FormatReport:
    items: list[FormatItem] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.items)

    @property
    def failures(self) -> list[FormatItem]:
        return [item for item in self.items if not item.passed]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "items": [i.to_dict() for i in self.items]}


def _east_asia_font(target) -> str | None:
    """读取东亚字体（中文字体存放在 rPr/rFonts@w:eastAsia，不在 font.name）。"""
    try:
        from docx.oxml.ns import qn

        element = getattr(target, "_element", None) or getattr(target, "element", None)
        rpr = element.get_or_add_rPr() if element is not None else None
        if rpr is None:
            return None
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            return None
        return fonts.get(qn("w:eastAsia")) or fonts.get(qn("w:ascii"))
    except Exception:  # noqa: BLE001 - 读取失败按"未设置"处理
        return None


class FormatChecker:
    """格式检查器（纯规则，不调用 LLM）。"""

    #: 页边距允许的误差（cm）——Word 存储为 EMU，回读有浮点噪声
    TOLERANCE_CM = 0.05

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        output = config.output
        self.expected_font = output.default_font_body
        self.expected_size = float(output.default_font_size_pt)
        self.expected_spacing = float(getattr(output, "line_spacing", 1.5))
        margins = output.page_margin_cm or {}
        self.expected_margins = {
            "上": float(margins.get("top", 2.5)),
            "下": float(margins.get("bottom", 2.5)),
            "左": float(margins.get("left", 3.0)),
            "右": float(margins.get("right", 2.5)),
        }

    # ------------------------------------------------------------------ #
    def check(self, docx_path: str | Path) -> FormatReport:
        from docx import Document

        report = FormatReport()
        path = Path(docx_path)
        if not path.exists():
            report.items.append(FormatItem("文档存在", path.name, "文件不存在", False))
            return report

        doc = Document(str(path))
        self._check_margins(doc, report)
        self._check_style(doc, report)
        self._check_structure(doc, report)

        if report.failures:
            logger.warning("格式检查发现 {} 项不符", len(report.failures))
        return report

    # ------------------------------------------------------------------ #
    def _check_margins(self, doc, report: FormatReport) -> None:
        section = doc.sections[0]
        actual = {
            "上": section.top_margin, "下": section.bottom_margin,
            "左": section.left_margin, "右": section.right_margin,
        }
        for side, expected in self.expected_margins.items():
            margin = actual[side]
            actual_cm = round(margin.cm, 2) if margin is not None else None
            passed = actual_cm is not None and abs(actual_cm - expected) <= self.TOLERANCE_CM
            report.items.append(FormatItem(
                f"页边距-{side}", f"{expected}cm",
                f"{actual_cm}cm" if actual_cm is not None else "未设置", passed))

    def _check_style(self, doc, report: FormatReport) -> None:
        style = doc.styles["Normal"]
        font = _east_asia_font(style) or (style.font.name or "")
        report.items.append(FormatItem(
            "正文字体", self.expected_font, font or "未设置",
            self.expected_font in (font or "")))
        size = style.font.size
        actual_pt = round(size.pt, 1) if size is not None else None
        report.items.append(FormatItem(
            "正文字号", f"{self.expected_size:g}pt",
            f"{actual_pt:g}pt" if actual_pt is not None else "未设置",
            actual_pt is not None and abs(actual_pt - self.expected_size) < 0.6))
        spacing = style.paragraph_format.line_spacing
        actual_spacing = round(float(spacing), 2) if spacing else None
        report.items.append(FormatItem(
            "正文行距", f"{self.expected_spacing:g} 倍",
            f"{actual_spacing:g} 倍" if actual_spacing else "未设置",
            actual_spacing is not None and abs(actual_spacing - self.expected_spacing) < 0.1))

    def _check_structure(self, doc, report: FormatReport) -> None:
        """结构项（目录/页码/标题层级）只判"存在性"——它们由导出器保证。"""
        try:
            xml = doc.element.xml
        except Exception:  # noqa: BLE001
            xml = ""
        report.items.append(FormatItem(
            "自动目录（TOC）", "存在", "存在" if "TOC" in xml else "未找到", "TOC" in xml))

        has_page_number = False
        for section in doc.sections:
            for footer in (section.footer, section.first_page_footer,
                           section.even_page_footer):
                if footer is None:
                    continue
                try:
                    if "PAGE" in footer._element.xml:
                        has_page_number = True
                except Exception:  # noqa: BLE001
                    continue
        report.items.append(FormatItem(
            "页脚页码（PAGE 域）", "存在", "存在" if has_page_number else "未找到",
            has_page_number))

        has_heading = any(
            (p.style.name or "").lower().startswith("heading")
            or (p.style.name or "").startswith("标题")
            for p in doc.paragraphs)
        report.items.append(FormatItem(
            "标题层级（Heading 样式）", "存在", "存在" if has_heading else "未找到",
            has_heading))
