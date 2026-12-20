"""DOC-13 产品演示方案生成器（LLM 生成）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class DemoPlanGenerator(SimpleDocumentGenerator):
    """产品演示方案。"""

    doc_type = "DOC-13"
    key = "demo_plan"
    name = "产品演示方案"
    prompt_template = "demo_plan"
    task_type = "plan_generation"
    llm_tier = "quality"
    knowledge_bases = ["project", "material"]
    output_format = "docx"
