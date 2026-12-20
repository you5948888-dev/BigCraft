"""暗标（亮标）自查器（模块 M04 扩展，FR-040 / C25）。

借鉴智标"暗标审查"（docs/16 附录 C #29）：**四层探测，全部零 LLM**——

1. ``company_name``  正文公司名扫描：投标正文中出现投标人自己公司全称 → **亮标**；
2. ``metadata``      docx 元数据（core properties 的 author / last_modified_by /
   company）含公司名或非常规值 → 可能暴露身份；
3. ``images``        印章/签名**图片计数**——只计数并提示人工核对，
   **不做自动识别**（不承诺超出能力的结果）；
4. ``hidden_text``   隐藏文字：白色字体（含接近白色）或隐藏 run → critical。

输出「亮标风险报告」：每条发现含层级/严重度/证据/下一步建议（D41）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

#: 接近白色的灰度阈值（RGB 各通道 ≥ 该值视为白字）
_WHITE_THRESHOLD = 0xF0


@dataclass
class DarkBidFinding:
    """单条亮标风险发现。"""

    layer: str          # company_name / metadata / images / hidden_text
    severity: str       # critical / warning / info
    message: str
    evidence: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict:
        return {"layer": self.layer, "severity": self.severity,
                "message": self.message, "evidence": self.evidence,
                "suggestion": self.suggestion}


@dataclass
class DarkBidReport:
    findings: list[DarkBidFinding] = field(default_factory=list)
    #: 统计信息（图片数等，供人工核对）
    stats: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(f.severity == "critical" for f in self.findings)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "stats": dict(self.stats),
                "findings": [f.to_dict() for f in self.findings]}


class DarkBidChecker:
    """暗标（亮标）自查器（纯规则 + python-docx 元数据，零 LLM）。"""

    def check(self, docx_path: str | Path,
              company_names: list[str] | None = None) -> DarkBidReport:
        from docx import Document

        report = DarkBidReport()
        path = Path(docx_path)
        if not path.exists():
            report.findings.append(DarkBidFinding(
                layer="metadata", severity="warning",
                message=f"文件不存在：{path}",
                suggestion="确认输出路径后重试"))
            return report

        names = [n.strip() for n in (company_names or []) if n and n.strip()]
        doc = Document(str(path))

        self._check_company_names(doc, names, report)
        self._check_metadata(doc, names, report)
        self._check_images(doc, report)
        self._check_hidden_text(doc, report)

        if not report.passed:
            logger.warning("暗标自查发现 {} 条 critical 风险", len(
                [f for f in report.findings if f.severity == "critical"]))
        return report

    # ------------------------------------------------------------------ #
    def _check_company_names(self, doc, names: list[str],
                             report: DarkBidReport) -> None:
        """层 1：正文中出现投标人公司全称 → 亮标（critical）。"""
        if not names:
            return
        full_text = "\n".join(p.text for p in doc.paragraphs)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    full_text += "\n" + cell.text
        for name in names:
            if name and name in full_text:
                index = full_text.find(name)
                report.findings.append(DarkBidFinding(
                    layer="company_name", severity="critical",
                    message=f"正文中出现投标人公司名「{name}」——暗标文件会因此被认定亮标",
                    evidence=full_text[max(0, index - 30): index + len(name) + 30]
                    .replace("\n", " "),
                    suggestion="删除或改写该处公司名（改为“投标人/我方”等中性表述），"
                               "并全文检索确认无其他出现"))

    def _check_metadata(self, doc, names: list[str],
                        report: DarkBidReport) -> None:
        """层 2：文档元数据（作者/公司）暴露身份。"""
        try:
            props = doc.core_properties
            fields = {
                "author": props.author or "",
                "last_modified_by": props.last_modified_by or "",
                "company": getattr(props, "company", "") or "",
            }
        except Exception:  # noqa: BLE001 - 元数据读取失败不阻断
            return
        for field_name, value in fields.items():
            if not value:
                continue
            hit = next((n for n in names if n and n in value), None)
            if hit:
                report.findings.append(DarkBidFinding(
                    layer="metadata", severity="critical",
                    message=f"文档元数据 {field_name} 含投标人公司名「{hit}」",
                    evidence=f"{field_name}={value}",
                    suggestion="清除文档属性（文件→信息→检查问题→文档检查器）后重新导出"))
            elif field_name in ("author", "last_modified_by"):
                report.findings.append(DarkBidFinding(
                    layer="metadata", severity="info",
                    message=f"文档元数据 {field_name} 为“{value}”——请人工确认不含身份信息",
                    evidence=f"{field_name}={value}",
                    suggestion="如为个人姓名/公司名，导出前清除文档属性"))

    def _check_images(self, doc, report: DarkBidReport) -> None:
        """层 3：印章/签名图片**只计数**并提示人工核对（不做自动识别）。"""
        try:
            image_count = sum(1 for relation in doc.part.rels.values()
                              if "image" in (relation.reltype or ""))
        except Exception:  # noqa: BLE001
            image_count = 0
        report.stats["image_count"] = image_count
        if image_count:
            report.findings.append(DarkBidFinding(
                layer="images", severity="warning",
                message=f"文档包含 {image_count} 张图片——印章/签名/截图均需人工核对是否含身份信息",
                suggestion="逐张核对图片：印章位置是否合规、截图是否暴露内网/公司信息"))

    def _check_hidden_text(self, doc, report: DarkBidReport) -> None:
        """层 4：隐藏文字（白色/接近白色字体、隐藏 run）→ critical。"""
        from docx.shared import RGBColor

        for index, paragraph in enumerate(doc.paragraphs):
            for run in paragraph.runs:
                if not (run.text or "").strip():
                    continue
                hidden = bool(getattr(run.font, "hidden", False))
                white = False
                color = run.font.color
                rgb = getattr(color, "rgb", None) if color is not None else None
                if isinstance(rgb, RGBColor):
                    white = all(channel >= _WHITE_THRESHOLD for channel in rgb)
                if hidden or white:
                    report.findings.append(DarkBidFinding(
                        layer="hidden_text", severity="critical",
                        message=f"第 {index + 1} 段存在{'隐藏' if hidden else '白色'}文字"
                                f"「{run.text[:20]}」——暗标审查重点作弊特征",
                        evidence=run.text[:60],
                        suggestion="删除该隐藏/白色文字及其内容"))
