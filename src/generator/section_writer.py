"""章节编写器（模块 M03）。

依据 docs/04 §3.4：逐章节生成内容，并把本章节响应的需求点 ID 记录在
``BidSection.responding_req_ids`` 中，供响应完整性检查反查。
"""

from __future__ import annotations

from loguru import logger

from src.config import AppConfig
from src.generator.outline_generator import OutlineNode
from src.generator.prompt_builder import PromptBuilder
from src.models.proposal import SECTION_FAILED, SECTION_OK, BidSection
from src.models.requirement import RequirementPoint

#: 核心响应区——承载全部需求
CORE_CATEGORIES: tuple[str, ...] = ()

#: 总体设计章节承载的类别
ARCHITECTURE_CATEGORIES = ("功能需求", "性能需求", "安全需求")

#: 章节与需求类别的映射规则（标题关键词 → 参与响应的类别）
SECTION_CATEGORY_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("项目理解", ("功能需求", "性能需求", "安全需求", "商务条款", "合同条款", "资质要求", "格式要求")),
    ("总体设计", ARCHITECTURE_CATEGORIES),
    ("技术路线", ARCHITECTURE_CATEGORIES),
)


class SectionWriter:
    """章节内容编写器。"""

    def __init__(self, config: AppConfig, llm_router=None,
                 prompt_builder: PromptBuilder | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()

    # ------------------------------------------------------------------ #
    def write_section(self, node: OutlineNode, requirements: list[RequirementPoint],
                      knowledge_context: str = "", company_info: str = "",
                      heading_path: str = "", note: str = "",
                      blind: bool = False) -> BidSection:
        """生成单个章节。

        ``note``：人工补充要求（用于**单章重生成**，如"补上 99.99% 可用性承诺"）。
        ``blind``：暗标模式（FR-057）——正文不得出现投标人身份信息。
        ``gen_status``：成功为 ``ok``；LLM 异常或未配置 LLM 为 ``failed``——
        此前"生成失败"只是写在正文里的一句话，页面无法识别（D58 改为状态落库）。
        """
        targets = self.map_requirements(node, requirements)
        # FR-052（3-1 批次）：把"目标字数"注入 Prompt——篇幅与评分深度直接相关，
        # 但**不能因此编内容**：模板里同时要求"内容真实、无依据不展开"。
        extra_instruction = self._word_guidance(note, blind=blind)

        system_prompt, user_prompt = self.prompts.build(
            "section_write",
            section_title=node.title,
            section_level=node.level,
            heading_path=heading_path or node.title,
            requirements=[
                {
                    "req_id": r.req_id,
                    "mandatory_level": r.mandatory_level,
                    "description": r.description,
                    "source_text": r.source_text,
                    "has_numeric": r.has_numeric,
                    "numeric_detail": r.numeric_detail,
                    "response_strategy": r.response_strategy,
                }
                for r in targets
            ],
            knowledge_context=knowledge_context,
            company_info=company_info,
            extra_instruction=extra_instruction,
        )

        content = ""
        status = SECTION_OK
        if self.llm is not None:
            try:
                content = self.llm.write_section(system_prompt, user_prompt)
            except Exception as exc:  # noqa: BLE001 - 单章节失败不中断整册生成
                logger.error("章节「{}」生成失败: {}", node.title, exc)
                content = f"（本章节生成失败，需人工补写：{exc}）"
                status = SECTION_FAILED
        else:
            content = "（未配置 LLM，章节内容待补充）"
            status = SECTION_FAILED

        return BidSection(
            section_id=node.node_id,
            title=node.title,
            level=node.level,
            content=content,
            responding_req_ids=[r.req_id for r in targets],
            gen_status=status,
        )

    # ------------------------------------------------------------------ #
    #: 暗标约束（FR-057）：这段文字会随 ``extra_instruction`` 进入 Prompt
    BLIND_INSTRUCTION = (
        "本文档按**暗标**评审：正文严禁出现投标人名称/简称、LOGO 或印章文字、"
        "人名与联系方式；一律使用“我方”“本项目组”等中性表述；"
        "引用资质、案例、合同时改写为中性能力描述，不得照抄带公司名的原文"
    )

    def _word_guidance(self, note: str = "", blind: bool = False) -> str:
        """拼装给模型的"补充要求"：字数目标 + 人工备注 + 暗标约束。

        这段文本通过模板变量 ``extra_instruction`` 进入 Prompt——
        **实证 #26**：该变量曾"传了但模板没引用"，导致字数目标与单章补充要求
        被静默丢弃（Jinja2 的 StrictUndefined 只校验缺失变量，不校验多余变量）。
        """
        generation = getattr(self.config, "generation", None)
        target = int(getattr(generation, "section_target_words", 0) or 0)
        minimum = int(getattr(generation, "section_min_words", 0) or 0)
        parts: list[str] = []
        if target:
            floor = minimum or max(target // 2, 1)
            parts.append(f"本章目标篇幅约 {target} 字（不少于 {floor} 字），"
                         "以覆盖要点为先，不得为凑字数堆砌空话")
        if blind:
            parts.append(self.BLIND_INSTRUCTION)
        if note:
            parts.append(note)
        return "；".join(parts)

    @staticmethod
    def map_requirements(node: OutlineNode, requirements: list[RequirementPoint]) -> list[RequirementPoint]:
        """把需求点映射到章节——核心响应区承接全部需求。"""
        if node.is_core:
            return list(requirements)

        for keyword, categories in SECTION_CATEGORY_MAP:
            if keyword in node.title:
                return [r for r in requirements if r.category in categories]
        return []
