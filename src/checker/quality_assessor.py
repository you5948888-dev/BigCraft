"""质量评估 / 模拟评标（模块 M04）。

依据 docs/04 §4.3：调用 ``simulated_evaluation`` 模板，由 LLM 以评标专家身份
逐项打分，输出得分、扣分原因与可提升分数清单。质量目标 75-80 分（依据 D05）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

from src.config import AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_router import LLMRouter
from src.models.proposal import BidSection

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型标注，避免模块级循环导入
    from src.analyzer.scoring_analyzer import ScoringItem

#: 质量目标区间（依据 D05）
TARGET_SCORE_RANGE = (75.0, 80.0)


@dataclass
class QualityReport:
    """质量评估结果。"""

    scores: list[dict] = field(default_factory=list)
    total_score: float = 0.0
    max_total: float = 0.0
    improvement_suggestions: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def percentage(self) -> float:
        if not self.max_total:
            return 0.0
        return round(self.total_score / self.max_total * 100, 2)

    @property
    def meets_target(self) -> bool:
        low, high = TARGET_SCORE_RANGE
        return low <= self.percentage <= high

    def to_dict(self) -> dict:
        return {
            "total_score": self.total_score,
            "max_total": self.max_total,
            "percentage": self.percentage,
            "meets_target": self.meets_target,
            "target_range": TARGET_SCORE_RANGE,
            "scores": self.scores,
            "improvement_suggestions": self.improvement_suggestions,
        }


class QualityAssessor:
    """质量评估器。"""

    def __init__(self, config: AppConfig, llm_router: LLMRouter,
                 prompt_builder: PromptBuilder | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()

    # ------------------------------------------------------------------ #
    def assess(self, sections: list[BidSection],
               scoring_items: list[ScoringItem] | None = None) -> QualityReport:
        """模拟评标打分。"""
        if not sections:
            return QualityReport()

        proposal = "\n\n".join(
            f"## {s.title}\n{s.content}" for s in sections if s.content
        )
        payload = [
            {"section_name": item.section_name, "max_score": item.max_score,
             "scoring_factors": item.scoring_factors}
            for item in (scoring_items or [])
        ]
        if not payload:
            logger.warning("未提供评分标准，模拟评标将仅做整体质量评价")

        system_prompt, user_prompt = self.prompts.build(
            "simulated_evaluation",
            scoring_items=payload,
            proposal_content=proposal[:60000],
        )

        try:
            raw = self.llm.assess_quality(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("质量评估失败: {}", exc)
            return QualityReport()

        return self._to_report(raw)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_report(raw: dict) -> QualityReport:
        scores = [s for s in (raw.get("scores") or []) if isinstance(s, dict)]
        total = raw.get("total_score")
        max_total = raw.get("max_total")

        try:
            total_score = float(total) if total is not None else sum(
                float(s.get("score") or 0) for s in scores
            )
        except (TypeError, ValueError):
            total_score = 0.0

        try:
            max_total_value = float(max_total) if max_total is not None else sum(
                float(s.get("max") or 0) for s in scores
            )
        except (TypeError, ValueError):
            max_total_value = 0.0

        return QualityReport(
            scores=scores,
            total_score=total_score,
            max_total=max_total_value,
            improvement_suggestions=[str(s) for s in (raw.get("improvement_suggestions") or [])],
            raw=raw,
        )
