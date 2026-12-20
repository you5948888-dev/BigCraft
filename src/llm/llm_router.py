"""LLM 任务路由器（模块 M07）。

依据 ``config.yaml`` 的 ``llm.routing`` 将任务类型路由到对应模型档位，
并为常用任务提供语义化的便捷方法，避免业务模块直接拼接 task_type 字符串。
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from src.config import LLMConfig
from src.llm.llm_client import LLMClient

#: 任务类型常量（与 config.yaml llm.routing 的键保持一致）
TASK_REQUIREMENT_EXTRACTION = "requirement_extraction"
TASK_SCORING_ANALYSIS = "scoring_analysis"
TASK_RISK_DETECTION = "risk_detection"
TASK_OUTLINE_GENERATION = "outline_generation"
TASK_SECTION_WRITING = "section_writing"
TASK_DEVIATION_GENERATION = "deviation_generation"
TASK_PLAN_GENERATION = "plan_generation"
TASK_COMPLIANCE_CHECK = "compliance_check"
TASK_QUALITY_ASSESSMENT = "quality_assessment"


class LLMRouter:
    """按任务类型路由 LLM 调用。

    返回类型归一化（2026-09-14 事故修复）：模型常把数组包在对象里返回
    （``{"items": [...]}``、``{"requirements": [...]}``），旧实现遇到类型不符直接
    返回空 → **评分标准静默 0 项**。现改为"解包 + 告警"：
    数组任务取第一个 list 值，对象任务取第一个 dict 元素，避免静默归零。
    """

    def __init__(self, llm_config: LLMConfig, client: LLMClient | None = None) -> None:
        self.config = llm_config
        self.client = client or LLMClient(llm_config)

    # -- 通用 ------------------------------------------------------------ #
    def call(self, task_type: str, system_prompt: str, user_prompt: str,
             tier: str | None = None) -> str:
        return self.client.call(task_type, system_prompt, user_prompt, tier=tier)

    def call_json(self, task_type: str, system_prompt: str, user_prompt: str,
                  tier: str | None = None) -> Any:
        return self.client.call_json(task_type, system_prompt, user_prompt, tier=tier)

    def tier_of(self, task_type: str) -> str:
        return self.config.tier_of(task_type)

    def was_truncated(self) -> bool:
        """最近一次调用是否被 ``max_tokens`` 截断（供上层决定是否缩小输入）。"""
        checker = getattr(self.client, "was_truncated", None)
        if checker is None:                       # 替身客户端（测试）无此方法
            return False
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001 - 健康检查失败不应影响主流程
            return False

    # -- 返回类型归一化 -------------------------------------------------- #
    @staticmethod
    def _as_list(result: Any, task_type: str = "") -> list:
        """归一化为列表：list 直接用；dict 解包第一个 list 值（拒绝静默归零）。"""
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            for value in result.values():
                if isinstance(value, list):
                    logger.warning(
                        "LLM 返回对象包裹的数组，已自动解包: task={} 键={}",
                        task_type, list(result)[:3],
                    )
                    return value
        if result not in (None, {}, ""):
            logger.warning("LLM 返回类型既非 list 也未包裹 list，已按空处理: task={} type={}",
                           task_type, type(result).__name__)
        return []

    @staticmethod
    def _as_dict(result: Any, task_type: str = "") -> dict:
        """归一化为字典：dict 直接用；list 取首个 dict 元素（模型偶返回单元素数组）。"""
        if isinstance(result, dict):
            return result
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    logger.warning("LLM 返回数组包裹的对象，已自动解包: task={}", task_type)
                    return item
        if result not in (None, [], ""):
            logger.warning("LLM 返回类型既非 dict 也未包裹 dict，已按空处理: task={} type={}",
                           task_type, type(result).__name__)
        return {}

    # -- 语义化便捷方法 -------------------------------------------------- #
    def extract_requirements(self, system_prompt: str, user_prompt: str) -> list:
        """需求提取（fast 档，期望返回 JSON 数组）。"""
        result = self.call_json(TASK_REQUIREMENT_EXTRACTION, system_prompt, user_prompt)
        return self._as_list(result, TASK_REQUIREMENT_EXTRACTION)

    def analyze_scoring(self, system_prompt: str, user_prompt: str) -> list:
        """评分标准分析（fast 档）。"""
        result = self.call_json(TASK_SCORING_ANALYSIS, system_prompt, user_prompt)
        return self._as_list(result, TASK_SCORING_ANALYSIS)

    def detect_risks(self, system_prompt: str, user_prompt: str) -> list:
        """风险点识别（fast 档）。"""
        result = self.call_json(TASK_RISK_DETECTION, system_prompt, user_prompt)
        return self._as_list(result, TASK_RISK_DETECTION)

    def generate_outline(self, system_prompt: str, user_prompt: str) -> dict:
        """大纲生成（fast 档）。"""
        result = self.call_json(TASK_OUTLINE_GENERATION, system_prompt, user_prompt)
        return self._as_dict(result, TASK_OUTLINE_GENERATION)

    def write_section(self, system_prompt: str, user_prompt: str) -> str:
        """章节编写（quality 档）。"""
        return self.call(TASK_SECTION_WRITING, system_prompt, user_prompt)

    def generate_deviation(self, system_prompt: str, user_prompt: str) -> dict:
        """偏离判定（fast 档）。"""
        result = self.call_json(TASK_DEVIATION_GENERATION, system_prompt, user_prompt)
        return self._as_dict(result, TASK_DEVIATION_GENERATION)

    def generate_plan(self, system_prompt: str, user_prompt: str) -> str:
        """方案类生成（quality 档）。"""
        return self.call(TASK_PLAN_GENERATION, system_prompt, user_prompt)

    def check_compliance(self, system_prompt: str, user_prompt: str) -> dict:
        """响应完整性检查（fast 档）。"""
        result = self.call_json(TASK_COMPLIANCE_CHECK, system_prompt, user_prompt)
        return self._as_dict(result, TASK_COMPLIANCE_CHECK)

    def assess_quality(self, system_prompt: str, user_prompt: str) -> dict:
        """质量评估 / 模拟评标（fast 档）。"""
        result = self.call_json(TASK_QUALITY_ASSESSMENT, system_prompt, user_prompt)
        return self._as_dict(result, TASK_QUALITY_ASSESSMENT)
