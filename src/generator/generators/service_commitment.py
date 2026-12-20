"""DOC-05 服务承诺函生成器（模板填充）。

说明：服务承诺函为标准化文书，采用模板填充生成，保证条款表述严谨、不引入
LLM 幻觉风险。如需按项目定制润色，应新增专用 Prompt 模板后再启用 LLM
（当前 15 组模板中无该模板，故不走 LLM 分支）。
"""

from __future__ import annotations

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument

#: 承诺条款（模板）
COMMITMENT_ITEMS: tuple[str, ...] = (
    "我方承诺严格按照招标文件、投标文件及合同约定提供服务，不降低任何服务标准。",
    "我方承诺在合同约定的服务期内提供 7×24 小时故障受理，并按承诺的服务级别响应。",
    "我方承诺配备固定的项目服务团队，人员变更须经招标人书面同意。",
    "我方承诺所提供的产品或服务不存在权利瑕疵，不侵犯任何第三方知识产权。",
    "我方承诺对招标人的业务数据、技术资料严格保密，不向第三方泄露。",
    "我方承诺接受招标人的监督与考核，对考核发现的问题限期整改。",
)


class ServiceCommitmentGenerator(BaseGenerator):
    """服务承诺函。"""

    doc_type = "DOC-05"
    key = "service_commitment"
    name = "服务承诺函"
    prompt_template = ""
    llm_tier = None
    knowledge_bases = ["template"]
    output_format = "docx"

    def generate(self, context: GenerationContext) -> GeneratedDocument:
        # 服务期与质保期：若招标文件有数值型要求，则原样引用
        service_terms = [
            req for req in context.requirements
            if req.has_numeric and any(k in req.source_text for k in ("质保", "服务期", "维保"))
        ]

        body_lines = ["我方（投标人）就本项目的服务作出如下承诺：", ""]
        for idx, item in enumerate(COMMITMENT_ITEMS, start=1):
            body_lines.append(f"{idx}. {item}")
        if service_terms:
            body_lines.append("")
            body_lines.append("针对招标文件明确的服务期限要求，我方承诺：")
            for req in service_terms:
                body_lines.append(f"· {req.source_text} —— 我方承诺完全满足并优先响应。")

        sections = [
            BidSection(section_id="S001", title="服务承诺函", level=1,
                       content="\n".join(body_lines)),
        ]

        path = self.export_docx(context, sections, title="服务承诺函")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            word_count=sum(len(s.content) for s in sections), sections_count=1,
            sections=sections,
        )
