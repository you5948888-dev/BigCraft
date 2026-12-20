"""DOC-02 企业简介生成器（知识库提取 + LLM 润色）。"""

from __future__ import annotations

from src.generator.generators.base import GenerationContext, SimpleDocumentGenerator


class CompanyIntroGenerator(SimpleDocumentGenerator):
    """企业简介：所有事实必须来自公司知识库，LLM 仅负责组织语言。"""

    doc_type = "DOC-02"
    key = "company_intro"
    name = "企业简介"
    prompt_template = "company_intro"
    task_type = "plan_generation"
    llm_tier = "fast"
    knowledge_bases = ["company"]
    output_format = "docx"

    def generate(self, context: GenerationContext):
        # 企业简介的资料完全来源于公司知识库（FR-057：暗标项目下改注入约束声明，
        # 不注入真实公司资料——企业简介天然带身份，默认已在 blinding.exclude_docs 中排除）
        context.company_info = self.resolve_company_info(
            context, kb_ids=["company"], hint=self.name)
        return super().generate(context)
