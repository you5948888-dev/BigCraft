"""DOC-07 项目实施方案生成器（模板 + LLM）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class ImplementationPlanGenerator(SimpleDocumentGenerator):
    """项目实施方案。"""

    doc_type = "DOC-07"
    key = "implementation_plan"
    name = "项目实施方案"
    prompt_template = "implementation_plan"
    task_type = "plan_generation"
    llm_tier = "quality"
    knowledge_bases = ["project", "template"]
    output_format = "docx"
