"""DOC-04 类似项目业绩表生成器（语义检索 + LLM 写相关性）。"""

from __future__ import annotations

from loguru import logger

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument


class ProjectCasesGenerator(BaseGenerator):
    """类似项目业绩表：先从案例库检索候选，再让 LLM 说明相关性。"""

    doc_type = "DOC-04"
    key = "project_cases"
    name = "类似项目业绩表"
    prompt_template = "project_cases"
    task_type = "document_generation"
    llm_tier = "fast"
    knowledge_bases = ["company", "project"]
    output_format = "docx"

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        query = f"{context.project_name} {context.project_type} 项目案例 业绩"
        candidates = self.retrieve(query, kb_ids=["company", "project"], context=self.name)

        system_prompt, user_prompt = self.prompts.build(
            "project_cases",
            project_name=context.project_name,
            project_type=context.project_type,
            company_info=candidates,
        )

        cases: list[dict] = []
        if self.llm is not None:
            try:
                raw = self.llm.call_json(self.task_type, system_prompt, user_prompt,
                                         tier=self.llm_tier)
                cases = [c for c in (raw or []) if isinstance(c, dict)]
            except Exception as exc:  # noqa: BLE001
                logger.warning("[{}] 业绩表生成失败: {}", self.key, exc)

        sections = self._to_sections(cases)
        if not sections:
            sections = [BidSection(section_id="S001", title="类似项目业绩表", level=1,
                                   content="（暂无可用案例，请先导入历史项目案例库）")]

        path = self.export_docx(context, sections, title="类似项目业绩表")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            sections_count=len(sections), sections=sections,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_sections(cases: list[dict]) -> list[BidSection]:
        sections: list[BidSection] = []
        for idx, case in enumerate(cases, start=1):
            title = str(case.get("project_name") or f"案例{idx}")
            content = (
                f"所属行业：{case.get('industry') or '—'}\n"
                f"完成年份：{case.get('year') or '—'}\n"
                f"投标结果：{case.get('result') or '—'}\n"
                f"项目简介：{case.get('summary') or '—'}\n"
                f"与本项目相关性：{case.get('relevance') or '—'}"
            )
            sections.append(BidSection(section_id=f"S{idx:03d}", title=title, level=2,
                                       content=content))
        return sections
