"""DOC-16 投标策略建议书生成器（LLM 综合分析）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class BidStrategyGenerator(SimpleDocumentGenerator):
    """投标策略建议书（内部参考件）。"""

    doc_type = "DOC-16"
    key = "bid_strategy"
    name = "投标策略建议书"
    prompt_template = "bid_strategy"
    task_type = "plan_generation"
    llm_tier = "quality"
    knowledge_bases = ["rule", "project"]
    output_format = "docx"
