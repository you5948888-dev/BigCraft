"""DOC-15 模拟评标报告生成器（LLM 模拟评分）。

复用 :class:`QualityAssessor` 的评分结果，输出逐项得分、扣分原因与提升建议。
质量目标区间 75-80 分（依据 D05）。
"""

from __future__ import annotations

from loguru import logger

from src.checker.quality_assessor import TARGET_SCORE_RANGE, QualityAssessor
from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument


class SimulatedEvaluationGenerator(BaseGenerator):
    """模拟评标报告。"""

    doc_type = "DOC-15"
    key = "mock_evaluation"
    name = "模拟评标报告"
    prompt_template = "simulated_evaluation"
    task_type = "quality_assessment"
    llm_tier = "quality"
    knowledge_bases = ["rule"]
    output_format = "docx"

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        if not context.sections:
            return GeneratedDocument(
                doc_type=self.doc_type, name=self.name,
                error_message="缺少待评估的技术方案章节（请先生成技术投标方案）",
            )

        assessor = QualityAssessor(self.config, self.llm, self.prompts)
        report = assessor.assess(context.sections, context.scoring_items)

        sections = [
            BidSection(section_id="S001", title="模拟评标结果汇总", level=1,
                       content=self._summary(report)),
            BidSection(section_id="S002", title="逐项评分明细", level=1,
                       content=self._detail(report)),
            BidSection(section_id="S003", title="可提升分数清单", level=1,
                       content=self._suggestions(report)),
        ]

        path = self.export_docx(context, sections, title="模拟评标报告")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            word_count=sum(len(s.content) for s in sections), sections_count=len(sections),
            sections=sections,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _summary(report) -> str:
        if not report.raw:
            return "（评分失败：LLM 未返回有效结果，请检查配置后重试）"
        low, high = TARGET_SCORE_RANGE
        verdict = "达到目标区间" if report.meets_target else "未达到目标区间"
        return (
            f"总分：{report.total_score:g} / {report.max_total:g}（{report.percentage:g}%）\n"
            f"质量目标区间：{low:g}-{high:g} 分 —— {verdict}\n"
            f"（注：本报告由 LLM 模拟评标专家生成，仅供内部参考，不构成评标结论。）"
        )

    @staticmethod
    def _detail(report) -> str:
        if not report.scores:
            return "（无逐项评分数据）"
        lines = ["| 评分项 | 得分 | 满分 | 依据与说明 |", "|---|---|---|---|"]
        for item in report.scores:
            lines.append(
                f"| {item.get('section', '—')} | {item.get('score', '—')} | "
                f"{item.get('max', '—')} | {item.get('comment') or item.get('evidence') or '—'} |"
            )
        return "\n".join(lines)

    @staticmethod
    def _suggestions(report) -> str:
        if not report.improvement_suggestions:
            logger.info("模拟评标未给出提升建议")
            return "（无额外建议）"
        return "\n".join(
            f"{idx}. {text}" for idx, text in enumerate(report.improvement_suggestions, start=1)
        )
