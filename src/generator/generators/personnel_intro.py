"""DOC-12 拟派人员介绍生成器（人员库匹配 + LLM）。"""

from __future__ import annotations

from src.generator.generators.base import GenerationContext, SimpleDocumentGenerator


class PersonnelIntroGenerator(SimpleDocumentGenerator):
    """拟派人员介绍：人员资料必须来自企业知识库，未匹配项须标注「待补充」。"""

    doc_type = "DOC-12"
    key = "personnel_intro"
    name = "拟派人员介绍"
    prompt_template = "personnel_intro"
    task_type = "document_generation"
    llm_tier = "fast"
    knowledge_bases = ["company"]
    output_format = "docx"

    def generate(self, context: GenerationContext):
        # FR-057：暗标项目下不注入人员资料（统一走 resolve_company_info）；
        # 人员介绍天然带姓名，默认已在 blinding.exclude_docs 中排除
        context.company_info = self.resolve_company_info(
            context, kb_ids=["company"], hint=f"{self.name} 人员资质 简历 职称 项目经理")
        return super().generate(context)
