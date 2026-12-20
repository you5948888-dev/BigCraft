"""Generator 基类与生成上下文（模块 M03）。

所有 Generator 继承 :class:`BaseGenerator`，实现 ``generate(context) -> GeneratedDocument``。
通用流程（Prompt 渲染 → RAG → LLM → 导出）封装在 :class:`SimpleDocumentGenerator` 中，
绝大多数文档类型只需声明类属性即可。
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.analyzer.risk_detector import RiskItem
from src.analyzer.scoring_analyzer import ScoringItem
from src.config import PROJECT_ROOT, AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.models.proposal import BidSection, GeneratedDocument
from src.models.requirement import RequirementPoint

#: 默认输出目录
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

#: Markdown 标题行
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")

#: 暗标模式下替代公司信息的**约束声明**（FR-057）。
#: 不注入真实公司资料，同时把"不得出现身份信息"作为硬要求写进 Prompt——
#: 只删资料而不加约束，模型仍可能凭常识编出公司名（D38：不猜，但要明确禁止）。
BLIND_COMPANY_NOTICE = (
    "（本项目按**暗标**评审：按招标要求不提供投标人身份信息，"
    "正文中不得出现公司名称/简称、LOGO 或印章文字、人名、联系方式；"
    "涉及资质与案例时只做中性能力描述，不引用带公司名的证书或合同名称原文）"
)


class GenerationCancelled(RuntimeError):
    """生成被用户取消（FR-054，批次 3-3）。

    协作式取消：只在**章节之间/文档之间**检查，当前正在写的那一章会写完，
    已落库的成果全部保留——取消是"止损"，不是"回滚"。
    """


@dataclass
class GenerationContext:
    """一次生成任务的全部输入。"""

    project_id: str
    project_name: str = ""
    buyer_name: str = ""
    project_type: str = "software"
    requirements: list[RequirementPoint] = field(default_factory=list)
    scoring_items: list[ScoringItem] = field(default_factory=list)
    risks: list[RiskItem] = field(default_factory=list)
    sections: list[BidSection] = field(default_factory=list)   # 已生成章节（如技术方案）
    output_dir: Path = DEFAULT_OUTPUT_DIR
    version: int = 1
    company_info: str = ""
    #: 暗标模式（FR-057，4-1 批次）：True 时**不注入公司资料**、正文不得出现投标人身份信息
    blind_mode: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    # -- 便捷属性 -------------------------------------------------------- #
    @property
    def must_requirements(self) -> list[RequirementPoint]:
        return [r for r in self.requirements if r.mandatory_level == "MUST"]

    @property
    def must_count(self) -> int:
        return len(self.must_requirements)

    #: 取消检查点（FR-054，3-3 批次）：由调用方注入 ``Callable[[], bool]``
    @property
    def cancel_check(self):
        return (self.extra or {}).get("cancel_check")

    def ensure_not_cancelled(self) -> None:
        """在**可安全中断的边界**（章节之间/文档之间）检查取消，命中即抛出。

        协作式取消：不强行打断正在进行的 HTTP 调用（那会留下半截状态），
        而是在每个可提交点检查——用户点"中止"后，当前章节写完即停，已完成的成果保留。
        """
        checker = self.cancel_check
        if callable(checker):
            try:
                cancelled = bool(checker())
            except Exception:  # noqa: BLE001 - 取消检查异常不应影响生成
                cancelled = False
            if cancelled:
                raise GenerationCancelled("任务已被用户取消")

    def requirements_payload(self, items: list[RequirementPoint] | None = None) -> list[dict]:
        """转换为 Prompt 可用的轻量结构。"""
        source = items if items is not None else self.requirements
        return [
            {
                "req_id": r.req_id,
                "mandatory_level": r.mandatory_level,
                "description": r.description,
                "source_text": r.source_text,
                "has_numeric": r.has_numeric,
                "numeric_detail": r.numeric_detail,
                "response_strategy": r.response_strategy,
            }
            for r in source
        ]


class BaseGenerator(ABC):
    """所有文档生成器的基类。"""

    #: 文档编号（如 DOC-06）
    doc_type: str = ""
    #: 注册键（如 tech_proposal）
    key: str = ""
    #: 中文名称
    name: str = ""
    #: Prompt 模板目录名（为空表示不调用 LLM）
    prompt_template: str = ""
    #: LLM 调用任务类型（用于路由档位）
    task_type: str = "plan_generation"
    #: 显式指定档位；为 None 时按路由表
    llm_tier: str | None = None
    #: 使用的知识库
    knowledge_bases: list[str] = []
    #: 输出格式
    output_format: str = "docx"
    #: 是否支持**单章重新生成**（D58）：逐章生成的文档为 True，单 Prompt 整篇生成的为 False
    supports_section_regen: bool = False

    def __init__(
        self,
        config: AppConfig,
        llm_router: Any = None,
        prompt_builder: PromptBuilder | None = None,
        knowledge_manager: Any = None,
        rag_retriever: Any = None,
        db_manager: Any = None,
        docx_exporter: Any = None,
        xlsx_exporter: Any = None,
        extra_params: dict | None = None,
    ) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()
        self.km = knowledge_manager
        self.rag = rag_retriever
        self.db = db_manager
        self.docx = docx_exporter
        self.xlsx = xlsx_exporter
        self.params = extra_params or {}
        #: 本次生成中检索到的知识库引用（FR-026）：
        #: retrieve() 是全部生成器唯一的检索入口，此处集中采集，无需各生成器配合
        self._citations: list[dict] = []
        #: 检索降级标记（FR-044，实证 #21）：检索异常且重试仍失败 → True
        self._rag_degraded: bool = False
        #: 本次生成**被排除的示例数据条数**（C24/FR-031）：知识库无真实资料时，
        #: 宁可引用为空也不写示例资质——但必须能被如实报告，而不是悄悄变少
        self._example_excluded: int = 0

    # ------------------------------------------------------------------ #
    @abstractmethod
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        """生成文档，返回产物描述。"""

    # ------------------------------------------------------------------ #
    def regenerate_section(self, context: GenerationContext, section: "BidSection",
                           note: str = "") -> "BidSection":
        """重写单个章节（D58 生成增强）。

        默认实现为"不支持"：整篇单 Prompt 生成的文档没有独立的章节语义
        （其章节是 Markdown 切分产物），此时应重跑整篇文档而不是伪造单章重写。
        逐章生成的文档（如技术方案）在子类中覆写本方法。
        """
        raise NotImplementedError(
            f"{self.name} 不支持单章重新生成，请使用「重新生成该文档」")

    # ------------------------------------------------------------------ #
    # 通用能力
    # ------------------------------------------------------------------ #
    def build_retriever(self) -> Any:
        """惰性获取 RAG 检索器。"""
        if self.rag is None:
            from src.knowledge.rag_retriever import RAGRetriever

            self.rag = RAGRetriever(self.config, self.km)
        return self.rag

    def retrieve(self, query: str, kb_ids: list[str] | None = None,
                 context: str = "") -> str:
        """检索参考内容；未配置知识库时返回占位说明。

        FR-026：检索到的知识库条目同步采集到 ``self._citations``——
        本方法是**全部生成器唯一的检索入口**，因此引用溯源无需各生成器配合。

        FR-044（实证 #21）：Embedding 端点瞬时 502 曾让检索**静默失败**——
        生成继续但引用溯源为空，且无法区分"真没命中"和"服务挂了"。现改为：
        ① 异常时**重试一次**（瞬时网关抖动可救回）；
        ② 仍失败 → 置 ``self._rag_degraded``，工厂写入文档并进操作日志，
        页 2 据此把"引用为空"的原因如实告诉用户。
        """
        try:
            return self._retrieve_once(query, kb_ids, context)
        except Exception as exc:  # noqa: BLE001 - 检索失败不阻塞生成
            logger.warning("[{}] RAG 检索失败（将重试 1 次）: {}", self.key, exc)
        time.sleep(2)
        try:
            return self._retrieve_once(query, kb_ids, context)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[{}] RAG 检索重试仍失败，本次生成将无知识库引用: {}",
                           self.key, exc)
            self._rag_degraded = True
            return "（无可用参考内容）"

    def _retrieve_once(self, query: str, kb_ids: list[str] | None,
                       context: str) -> str:
        retriever = self.build_retriever()
        text, citations = retriever.retrieve_with_citations(
            query, kb_ids=kb_ids or self.knowledge_bases or None, context=context
        )
        # C24/FR-031：累计"被排除的示例数据条数"（检索器每次调用后提供）
        self._example_excluded += int(getattr(retriever, "last_excluded_example", 0) or 0)
        for citation in citations:
            if citation not in self._citations:
                self._citations.append(citation)
        return text

    # ------------------------------------------------------------------ #
    # 暗标（FR-057，4-1 批次）
    # ------------------------------------------------------------------ #
    def blind_applies(self, context: GenerationContext) -> bool:
        """本生成器是否受暗标约束（项目开启暗标 **且** 该文档不在"必须署名"白名单里）。"""
        if not context.blind_mode:
            return False
        blinding = getattr(self.config, "blinding", None)
        excludes = list(getattr(blinding, "exclude_docs", None) or [])
        return self.doc_type not in excludes

    def resolve_company_info(self, context: GenerationContext,
                             kb_ids: list[str] | None = None,
                             hint: str = "") -> str:
        """公司信息注入的**统一入口**：暗标模式下不注入真实资料，改注入约束声明。

        所有生成器都必须走这里（而不是各自读 ``context.company_info``），
        否则暗标项目会在某个文档上"漏出"公司资料。
        """
        if self.blind_applies(context):
            return BLIND_COMPANY_NOTICE
        if context.company_info:
            return context.company_info
        return self.retrieve("公司资质 案例 技术栈",
                             kb_ids=kb_ids or ["company"], context=hint or self.name)

    def output_path(self, context: GenerationContext, suffix: str | None = None) -> Path:
        """生成输出文件路径（含版本号）。"""
        ext = suffix or ("xlsx" if self.output_format == "xlsx" else "docx")
        safe_name = f"{self.doc_type}_{self.key}_v{context.version}.{ext}"
        directory = context.output_dir / context.project_id
        return directory / safe_name

    def render_prompt(self, context: GenerationContext, **extra: Any) -> tuple[str, str]:
        """渲染本生成器的 Prompt。"""
        return self.prompts.build(
            self.prompt_template,
            project_name=context.project_name,
            buyer_name=context.buyer_name,
            project_type=context.project_type,
            requirements=context.requirements_payload(),
            must_count=context.must_count,
            scoring_items=[
                {"section_name": s.section_name, "max_score": s.max_score,
                 "scoring_factors": s.scoring_factors}
                for s in context.scoring_items
            ],
            risks=[
                {"severity": r.severity, "description": r.description, "suggestion": r.suggestion}
                for r in context.risks
            ],
            **extra,
        )

    # ------------------------------------------------------------------ #
    # Markdown → 章节
    # ------------------------------------------------------------------ #
    @staticmethod
    def markdown_to_sections(markdown: str, default_title: str = "") -> list[BidSection]:
        """按 Markdown 标题切分为章节列表。"""
        if not markdown.strip():
            return []

        sections: list[BidSection] = []
        title = default_title
        level = 1
        buffer: list[str] = []
        counter = 0

        def flush() -> None:
            nonlocal counter
            body = "\n".join(buffer).strip()
            buffer.clear()
            if not body and not title:
                return
            counter += 1
            sections.append(BidSection(
                section_id=f"S{counter:03d}", title=title, level=level, content=body,
            ))

        for raw_line in markdown.splitlines():
            match = _MD_HEADING_RE.match(raw_line.strip())
            if match:
                flush()
                level = min(len(match.group(1)), 4)
                title = match.group(2).strip()
            else:
                buffer.append(raw_line)
        flush()
        return sections

    def export_docx(self, context: GenerationContext, sections: list[BidSection],
                    title: str | None = None) -> str:
        """导出 Word；未注入导出器时惰性创建。"""
        if self.docx is None:
            from src.output.docx_exporter import DocxExporter

            self.docx = DocxExporter(self.config)
        return self.docx.export(
            sections=sections,
            project_name=context.project_name or title or self.name,
            output_path=self.output_path(context),
            subtitle=title or self.name,
        )


class SimpleDocumentGenerator(BaseGenerator):
    """通用单一 Prompt 生成器：渲染 Prompt → LLM → Markdown → Word。"""

    def generate(self, context: GenerationContext) -> GeneratedDocument:
        context.ensure_not_cancelled()          # FR-054：文档级取消检查点
        query = context.project_name or self.name
        knowledge_context = self.retrieve(query, context=f"{self.name} {context.project_type}")
        # FR-057：暗标模式下不注入公司资料（统一走 resolve_company_info）
        company_info = self.resolve_company_info(context)

        system_prompt, user_prompt = self.render_prompt(
            context,
            knowledge_context=knowledge_context,
            company_info=company_info,
        )

        try:
            markdown = self.llm.call(self.task_type, system_prompt, user_prompt,
                                     tier=self.llm_tier) if self.llm else ""
        except Exception as exc:  # noqa: BLE001 - 生成失败需被工厂隔离
            logger.error("[{}] 生成失败: {}", self.key, exc)
            return GeneratedDocument(doc_type=self.doc_type, name=self.name,
                                     error_message=str(exc))

        sections = self.markdown_to_sections(markdown, default_title=self.name)
        if not sections:
            return GeneratedDocument(doc_type=self.doc_type, name=self.name,
                                     error_message="LLM 未返回有效内容")

        path = self.export_docx(context, sections)
        return GeneratedDocument(
            doc_type=self.doc_type,
            name=self.name,
            output_path=path,
            word_count=sum(len(s.content) for s in sections),
            sections_count=len(sections),
            sections=sections,
        )
