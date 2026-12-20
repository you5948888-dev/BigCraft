"""DOC-08 培训方案生成器（模板 + LLM）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class TrainingPlanGenerator(SimpleDocumentGenerator):
    """培训方案。"""

    doc_type = "DOC-08"
    key = "training_plan"
    name = "培训方案"
    prompt_template = "training_plan"
    task_type = "document_generation"
    llm_tier = "fast"
    knowledge_bases = ["template", "project"]
    output_format = "docx"
