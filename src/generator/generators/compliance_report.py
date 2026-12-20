"""合规检查报告生成器（系统输出文档，不占用 DOC 编号）。

组合 :class:`ResponseChecker`（响应完整性，双重策略）与
:class:`ComplianceEngine`（规则库驱动的合规检查），输出可交付的内部报告。
"""

from __future__ import annotations

from src.checker.compliance_engine import ComplianceEngine
from src.checker.response_checker import ResponseChecker
from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument


class ComplianceReportGenerator(BaseGenerator):
    """合规检查报告。"""

    doc_type = "SYS-01"
    key = "compliance_report"
    name = "合规检查报告"
    prompt_template = "compliance_check"
    task_type = "compliance_check"
    llm_tier = "fast"
    knowledge_bases = ["rule"]
    output_format = "docx"

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        if not context.requirements:
            return GeneratedDocument(
                doc_type=self.doc_type, name=self.name,
                error_message="缺少需求点数据，无法执行合规检查",
            )

        checker = ResponseChecker(self.config, self.llm, self.prompts)
        report = checker.check(context.requirements, context.sections, use_llm=bool(self.llm))

        engine = ComplianceEngine(self.config)
        compliance = engine.check_all(context.sections)

        sections = [
            BidSection(section_id="S001", title="一、检查结论", level=1,
                       content=self._conclusion(report, compliance)),
            BidSection(section_id="S002", title="二、响应完整性明细", level=1,
                       content=self._response_detail(report)),
            BidSection(section_id="S003", title="三、关键缺口（Critical Gaps）", level=1,
                       content=self._gaps(report)),
            BidSection(section_id="S004", title="四、合规规则检查", level=1,
                       content=self._compliance_detail(compliance)),
        ]

        path = self.export_docx(context, sections, title="合规检查报告")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            word_count=sum(len(s.content) for s in sections), sections_count=len(sections),
            sections=sections,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _conclusion(report, compliance) -> str:
        return (
            f"需求总数：{report.total_requirements}\n"
            f"完全响应：{report.fully_responded}；部分响应：{report.partially_responded}；"
            f"未响应：{report.not_responded}\n"
            f"整体响应率：{report.response_rate}%\n"
            f"关键缺口数量：{len(report.critical_gaps)}\n"
            f"合规规则问题：{len(compliance.findings)} 项"
            f"（critical {len(compliance.by_severity('critical'))}）\n\n"
            f"{report.overall_assessment}\n\n"
            "> 说明：关键缺口口径为「MUST 级需求未达完全响应」，采用从严口径，"
            "宁可多报不可漏报。"
        )

    @staticmethod
    def _response_detail(report) -> str:
        if not report.check_results:
            return "（无明细数据）"
        lines = ["| 需求ID | 等级 | 响应状态 | 判定来源 | 说明 |", "|---|---|---|---|---|"]
        for item in report.check_results:
            lines.append(
                f"| {item.get('req_id')} | {item.get('mandatory_level')} | "
                f"{item.get('response_status')} | {item.get('source')} | "
                f"{item.get('issue') or item.get('suggestion') or '—'} |"
            )
        return "\n".join(lines)

    @staticmethod
    def _gaps(report) -> str:
        if not report.critical_gaps:
            return "未发现 MUST 级响应缺口。"
        lines = ["以下 MUST 级需求未达完全响应，**必须补齐后方可输出**：", ""]
        lines.extend(f"- {rid}" for rid in report.critical_gaps)
        return "\n".join(lines)

    @staticmethod
    def _compliance_detail(compliance) -> str:
        if not compliance.findings:
            return "未发现合规问题。"
        lines = ["| 类别 | 严重程度 | 说明 |", "|---|---|---|"]
        for finding in compliance.findings:
            lines.append(f"| {finding.category} | {finding.severity} | {finding.message} |")
        return "\n".join(lines)
