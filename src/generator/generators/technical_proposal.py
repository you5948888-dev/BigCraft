"""DOC-06 技术投标方案生成器（LLM 逐章生成 + RAG）。

流程：大纲生成 → 逐章节编写（注入知识库参考与公司信息）→ 汇总导出 Word。
核心响应区（「详细设计方案」）承载全部招标要求，保证逐条响应。
"""

from __future__ import annotations

from loguru import logger

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.generator.outline_generator import OutlineGenerator, OutlineNode, items_to_nodes
from src.generator.section_writer import SectionWriter
from src.models.proposal import (
    SECTION_FAILED,
    SECTION_OK,
    SECTION_REGENERATED,
    BidSection,
    GeneratedDocument,
)


class TechnicalProposalGenerator(BaseGenerator):
    """技术投标方案。"""

    doc_type = "DOC-06"
    key = "tech_proposal"
    name = "技术投标方案"
    prompt_template = "section_write"
    task_type = "section_writing"
    llm_tier = "quality"
    knowledge_bases = ["project", "material", "industry"]
    output_format = "docx"
    #: 逐章生成 → 支持单章重生成（D58）
    supports_section_regen = True

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        outline_generator = OutlineGenerator(self.config, self.llm, self.prompts)
        writer = SectionWriter(self.config, self.llm, self.prompts)

        # FR-050（3-1 批次）：优先使用**项目自定义大纲**（用户在前端编辑过）；
        # 未自定义时才回退模板大纲——"技术标结构 = 评分结构"，结构必须让人能改。
        custom_outline = (context.extra or {}).get("outline") or []
        if custom_outline:
            roots = items_to_nodes(custom_outline)
            logger.info("使用项目自定义大纲：{} 个条目", len(custom_outline))
        else:
            roots = outline_generator.generate(context.requirements, doc_type=self.key)
        if not roots:
            return GeneratedDocument(doc_type=self.doc_type, name=self.name,
                                     error_message="大纲生成失败")

        # FR-057：暗标模式下不注入公司资料（统一走 resolve_company_info）
        company_info = self.resolve_company_info(context)
        blind = self.blind_applies(context)

        sections: list[BidSection] = []
        index = 0
        for root in roots:
            for node in root.walk():
                # 只写叶子节点，避免与父节点标题重复
                if node.children:
                    continue
                context.ensure_not_cancelled()      # FR-054：章节间取消检查点
                index += 1
                knowledge = self.retrieve(
                    f"{node.title} {context.project_type}",
                    context=f"{context.project_name} {node.title}",
                )
                section = writer.write_section(
                    node, context.requirements,
                    knowledge_context=knowledge,
                    company_info=company_info,
                    heading_path=self._heading_path(node, roots),
                    blind=blind,
                )
                section.section_id = f"S{index:03d}"
                sections.append(section)

        if not sections:
            return GeneratedDocument(doc_type=self.doc_type, name=self.name,
                                     error_message="未生成任何章节")

        path = self.export_docx(context, sections, title=self.name)
        responding = sorted({rid for s in sections for rid in s.responding_req_ids})
        logger.info(
            "技术方案生成完成: {} 章，响应 {} 条需求", len(sections), len(responding)
        )
        return GeneratedDocument(
            doc_type=self.doc_type,
            name=self.name,
            output_path=path,
            word_count=sum(len(s.content) for s in sections),
            sections_count=len(sections),
            responding_req_ids=responding,
            sections=sections,
        )

    # ------------------------------------------------------------------ #
    def regenerate_section(self, context: GenerationContext, section: BidSection,
                           note: str = "") -> BidSection:
        """**单章重新生成**（D58）：复用同一套 RAG + Prompt，只重写这一章。

        与首次生成保持一致的做法：
        - 传**全量需求**（而非仅历史 ``responding_req_ids``）→ 新补录的需求点也会被本章响应；
        - 重新检索知识库（``kb_ids`` 沿用本生成器声明的库）→ 引用保持新鲜；
        - ``note`` 作为补充要求注入 Prompt（如"补上 99.99% 可用性承诺"）。
        """
        writer = SectionWriter(self.config, self.llm, self.prompts)
        node = OutlineNode(
            node_id=section.section_id or section.title,
            title=section.title or "未命名章节",
            level=max(1, int(section.level or 1)),
        )

        company_info = self.resolve_company_info(context)
        knowledge = self.retrieve(
            f"{node.title} {context.project_type}",
            context=f"{context.project_name} {node.title}",
        )
        rewritten = writer.write_section(
            node, context.requirements,
            knowledge_context=knowledge, company_info=company_info,
            heading_path=node.title, note=note,
            blind=self.blind_applies(context),
        )
        rewritten.section_id = section.section_id
        # 重生成成功 → 标 regenerated（区别于首次生成与人工修改）
        rewritten.gen_status = (SECTION_REGENERATED if rewritten.gen_status == SECTION_OK
                                else SECTION_FAILED)
        logger.info("章节「{}」重新生成完成：{} 字（状态 {}）",
                    node.title, len(rewritten.content or ""), rewritten.gen_status)
        return rewritten

    # ------------------------------------------------------------------ #
    @staticmethod
    def _heading_path(node: OutlineNode, roots: list[OutlineNode]) -> str:
        """拼出节点所在的完整章节路径。"""
        for root in roots:
            path = TechnicalProposalGenerator._find_path(root, node, [])
            if path:
                return " > ".join(path)
        return node.title

    @staticmethod
    def _find_path(current: OutlineNode, target: OutlineNode, trail: list[str]) -> list[str]:
        trail = trail + [current.title]
        if current is target:
            return trail
        for child in current.children:
            found = TechnicalProposalGenerator._find_path(child, target, trail)
            if found:
                return found
        return []
