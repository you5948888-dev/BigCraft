"""DOC-03 / DOC-10 偏离表生成器（LLM 逐条比对）。

同一类通过 ``deviation_type`` 参数区分：
- ``business``  → 商务偏离表（DOC-03），比对「商务条款 / 合同条款」
- ``technical`` → 技术偏离表（DOC-10），比对「功能/性能/安全/格式」类
"""

from __future__ import annotations

from loguru import logger

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import GeneratedDocument
from src.models.requirement import RequirementPoint

#: 偏离类型 → 参与比对的 category
DEVIATION_CATEGORY_MAP: dict[str, list[str]] = {
    "business": ["商务条款", "合同条款"],
    "technical": ["功能需求", "性能需求", "安全需求", "格式要求"],
}

#: 偏离状态取值
VALID_STATUSES = ("正偏离", "无偏离", "负偏离")


class DeviationTableGenerator(BaseGenerator):
    """偏离表生成器。"""

    doc_type = "DOC-03"
    key = "business_deviation"
    name = "商务偏离表"
    prompt_template = "deviation_table"
    task_type = "deviation_generation"
    llm_tier = "fast"
    knowledge_bases = ["company"]
    output_format = "xlsx"

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        deviation_type = str(self.params.get("deviation_type") or "business")
        categories = DEVIATION_CATEGORY_MAP.get(deviation_type, DEVIATION_CATEGORY_MAP["business"])
        suffix = "商务" if deviation_type == "business" else "技术"
        self._deviation_label = suffix

        targets = [
            req for req in context.requirements
            if req.category in categories or (deviation_type == "technical" and req.is_must)
        ]
        if not targets:
            targets = list(context.requirements)

        capability = self.retrieve(
            "公司能力 资质 技术实力", kb_ids=["company"], context=f"{suffix}偏离表"
        )

        rows: list[dict] = [self._build_row(req, capability) for req in targets]

        if self.xlsx is None:
            from src.output.xlsx_exporter import XlsxExporter

            self.xlsx = XlsxExporter()

        path = self.xlsx.export_deviation(
            rows, self.output_path(context), sheet_name=f"{suffix}偏离表",
            title=f"{context.project_name} {suffix}偏离表",
        )
        return GeneratedDocument(
            doc_type=self.doc_type,
            name=f"{suffix}偏离表",
            output_path=path,
            sections_count=len(rows),
            responding_req_ids=[r.req_id for r in targets],
        )

    # ------------------------------------------------------------------ #
    def _build_row(self, req: RequirementPoint, capability: str) -> dict:
        """逐条调用 LLM 判定偏离状态（失败时降级为「无偏离（待人工复核）」）。"""
        system_prompt, user_prompt = self.prompts.build(
            "deviation_table",
            deviation_type=getattr(self, "_deviation_label", "商务"),
            requirement_text=req.source_text,
            requirement_desc=req.description,
            has_numeric=req.has_numeric,
            numeric_detail=req.numeric_detail,
            company_capability=capability,
            deviation_criteria=self.config.deviation_criteria,
        )

        status, response, note = "无偏离", "（待补充响应内容）", "LLM 判定失败，需人工复核"
        if self.llm is not None:
            try:
                result = self.llm.generate_deviation(system_prompt, user_prompt)
                status = str(result.get("偏离状态") or result.get("status") or status).strip()
                if status not in VALID_STATUSES:
                    status = "无偏离"
                response = str(result.get("投标响应") or result.get("response") or response)
                note = str(result.get("说明") or result.get("note") or "")
            except Exception as exc:  # noqa: BLE001
                logger.warning("偏离判定失败（{}）: {}", req.req_id, exc)

        return {
            "招标要求": f"[{req.req_id}] {req.description or req.source_text}",
            "偏离状态": status,
            "投标响应": response,
            "说明": note,
            "requirement": req.source_text,
            "status": status,
            "response": response,
            "note": note,
        }
