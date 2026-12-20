"""DOC-14 创新亮点方案生成器（LLM 分析评分 + 生成）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class InnovationPlanGenerator(SimpleDocumentGenerator):
    """创新亮点方案：基于评分标准定位可加分的创新点。"""

    doc_type = "DOC-14"
    key = "innovation_plan"
    name = "创新亮点方案"
    prompt_template = "innovation_plan"
    task_type = "plan_generation"
    llm_tier = "quality"
    knowledge_bases = ["industry", "material", "project"]
    output_format = "docx"
