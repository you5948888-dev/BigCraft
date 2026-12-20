"""评分标准分析器（模块 M02）。

依据 docs/04 §2.4：定位含"评分/得分/评标"的内容块，复用 ``scoring_analysis``
模板调用 LLM 做结构化提取，结果写入 ``scoring_criteria`` 表（由调用方持久化）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from loguru import logger

from src.config import AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_router import LLMRouter
from src.models.document import BLOCK_TABLE, BLOCK_TEXT, BLOCK_TITLE, DocumentBlock, ParsedDocument

#: 定位评分章节的关键词
SCORING_HINTS = ("评分", "得分", "评标", "分值", "计分")

#: 每次送入 LLM 的最大块数
BATCH_SIZE = 6


@dataclass
class ScoringItem:
    """单条评分标准。"""

    section_name: str
    max_score: float
    scoring_factors: list[str] = field(default_factory=list)
    source_text: str = ""


@dataclass
class ScoringStatusReport:
    """评分分析三态报告（FR-020，实证 #18：只显示"0 项"无法区分真没评分还是没找到）。

    三态：
    - ``no_hit``   未定位到评分相关章节（附全文关键词命中统计，证明"确实没有"）；
    - ``no_items`` 定位到了候选块但 LLM 未解析出结构化评分项（建议人工确认）；
    - ``ok``       提取到 N 项。
    """

    status: str                       # no_hit / no_items / ok
    scanned_blocks: int = 0
    hint_hits: dict[str, int] = field(default_factory=dict)
    candidate_blocks: int = 0
    items: list[ScoringItem] = field(default_factory=list)

    @property
    def status_label(self) -> str:
        return {
            "no_hit": "未定位到评分相关章节",
            "no_items": "命中评分关键词但未解析出结构化评分项",
            "ok": "已提取评分标准",
        }.get(self.status, self.status)

    def to_dict(self) -> dict:
        return {
            "status": self.status, "status_label": self.status_label,
            "scanned_blocks": self.scanned_blocks,
            "hint_hits": dict(self.hint_hits),
            "candidate_blocks": self.candidate_blocks,
            "items_count": len(self.items),
        }


class ScoringAnalyzer:
    """评分标准分析器。"""

    def __init__(self, config: AppConfig, llm_router: LLMRouter,
                 prompt_builder: PromptBuilder | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()

    # ------------------------------------------------------------------ #
    def analyze(self, document: ParsedDocument,
                blocks: list[DocumentBlock] | None = None) -> list[ScoringItem]:
        """从文档中提取评分标准（兼容旧接口；三态见 :meth:`analyze_with_status`）。"""
        return self.analyze_with_status(document, blocks).items

    def analyze_with_status(self, document: ParsedDocument,
                            blocks: list[DocumentBlock] | None = None) -> ScoringStatusReport:
        """带三态状态的评分分析（FR-020）。"""
        source_blocks = blocks if blocks is not None else document.blocks
        hint_hits = {
            hint: sum(1 for b in source_blocks if hint in (b.markdown or b.content or ""))
            for hint in SCORING_HINTS
        }
        candidates = self._locate_scoring_blocks(source_blocks)

        if not candidates:
            logger.info("未定位到评分标准章节: {}（关键词命中: {}）",
                        document.source_file, hint_hits)
            return ScoringStatusReport(status="no_hit",
                                       scanned_blocks=len(source_blocks),
                                       hint_hits=hint_hits)

        items: list[ScoringItem] = []
        for batch in self._batched(candidates, BATCH_SIZE):
            content = "\n".join(b.markdown or b.content for b in batch)
            system_prompt, user_prompt = self.prompts.build(
                "scoring_analysis",
                extraction_target="评分标准",
                heading_path=batch[0].heading_path_str,
                source_content=content,
            )
            try:
                raw = self.llm.analyze_scoring(system_prompt, user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("评分标准提取失败: {}", exc)
                continue
            items.extend(self._parse_items(raw))

        status = "ok" if items else "no_items"
        logger.info("评分标准分析完成: {} 项（{}）", len(items), status)
        return ScoringStatusReport(status=status,
                                   scanned_blocks=len(source_blocks),
                                   hint_hits=hint_hits,
                                   candidate_blocks=len(candidates),
                                   items=items)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _locate_scoring_blocks(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
        """定位评分标准相关的内容块（含关键词，或位于评分标题之下）。"""
        located: list[DocumentBlock] = []
        in_scoring_section = False
        for block in blocks:
            text = block.markdown or block.content or ""
            if block.block_type == BLOCK_TITLE:
                in_scoring_section = any(hint in text for hint in SCORING_HINTS)
                continue
            if in_scoring_section and block.block_type in (BLOCK_TEXT, BLOCK_TABLE):
                located.append(block)
            elif any(hint in text for hint in SCORING_HINTS):
                located.append(block)
        return located

    @staticmethod
    def _batched(items: list[DocumentBlock], size: int) -> list[list[DocumentBlock]]:
        return [items[i:i + size] for i in range(0, len(items), size)]

    @staticmethod
    def _parse_items(raw: list) -> list[ScoringItem]:
        items: list[ScoringItem] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("section_name") or "").strip()
            if not name:
                continue
            try:
                max_score = float(entry.get("max_score") or 0)
            except (TypeError, ValueError):
                max_score = 0.0
            factors = entry.get("scoring_factors") or []
            if isinstance(factors, str):
                try:
                    factors = json.loads(factors)
                except json.JSONDecodeError:
                    factors = [factors]
            items.append(
                ScoringItem(
                    section_name=name,
                    max_score=max_score,
                    scoring_factors=[str(f) for f in factors],
                    source_text=str(entry.get("source_text") or ""),
                )
            )
        return items
