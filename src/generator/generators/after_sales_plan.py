"""DOC-09 售后服务方案生成器（模板 + LLM）。"""

from __future__ import annotations

from src.generator.generators.base import SimpleDocumentGenerator


class AfterSalesPlanGenerator(SimpleDocumentGenerator):
    """售后服务方案。"""

    doc_type = "DOC-09"
    key = "after_sales_plan"
    name = "售后服务方案"
    prompt_template = "after_sales"
    task_type = "document_generation"
    llm_tier = "fast"
    knowledge_bases = ["template", "project"]
    output_format = "docx"
