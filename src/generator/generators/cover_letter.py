"""DOC-01 投标函生成器（纯模板填充，不调用 LLM）。"""

from __future__ import annotations

from datetime import date

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument


class CoverLetterGenerator(BaseGenerator):
    """投标函：依据项目元数据与公司信息做模板填充。"""

    doc_type = "DOC-01"
    key = "cover_letter"
    name = "投标函"
    prompt_template = ""          # 不调用 LLM
    llm_tier = None
    knowledge_bases: list[str] = []
    output_format = "docx"

    def generate(self, context: GenerationContext) -> GeneratedDocument:
        company_name = self._company_name(context)
        today = date.today()

        sections = [
            BidSection(
                section_id="S001", title="投标函", level=1,
                content=(
                    f"致：{context.buyer_name or '招标人'}\n\n"
                    f"我方（{company_name}）已认真研究贵方发布的"
                    f"《{context.project_name or '本项目'}》招标文件的全部内容，"
                    "完全理解并接受招标文件中的各项条款与要求，"
                    "现正式提交投标文件，并作出如下承诺：\n\n"
                    "一、我方具备承担本项目所需的资质、能力与经验；\n"
                    "二、我方提交的全部投标资料真实、完整、有效；\n"
                    "三、我方承诺严格按照招标文件及合同约定履行全部义务；\n"
                    "四、本投标文件有效期为自投标截止之日起 90 日历天。\n\n"
                    "特此函告。"
                ),
            ),
            BidSection(
                section_id="S002", title="投标人信息", level=1,
                content=(
                    f"投标人名称：{company_name}\n"
                    f"项目名称：{context.project_name}\n"
                    f"招标人：{context.buyer_name}\n"
                    f"日期：{today.strftime('%Y年%m月%d日')}"
                ),
            ),
            BidSection(
                section_id="S003", title="法定代表人授权", level=1,
                content="（授权委托书及法定代表人身份证明见资质证明附件）",
            ),
        ]

        path = self.export_docx(context, sections, title="投标函")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            word_count=sum(len(s.content) for s in sections), sections_count=len(sections),
            sections=sections,
        )

    def _company_name(self, context: GenerationContext) -> str:
        """从公司知识库或项目元数据中取投标人名称。"""
        # FR-057：若投标人把投标函也纳入暗标约束（默认不受约束），
        # 则不写公司名——宁可留待填占位，也不能在暗标文件里亮标
        if self.blind_applies(context):
            return "（暗标：此处不出现投标人名称）"
        if context.company_info and "（无可用参考内容）" not in context.company_info:
            first_line = context.company_info.strip().splitlines()[0]
            if "：" in first_line:
                return first_line.split("：", 1)[1].strip()
        return context.extra.get("bidder_name") or "（待填写投标人名称）"
