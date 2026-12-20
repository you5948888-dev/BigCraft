"""DOC-11 资质证明附件生成器（知识库匹配 + 组装）。"""

from __future__ import annotations

from loguru import logger

from src.generator.generators.base import BaseGenerator, GenerationContext
from src.models.proposal import BidSection, GeneratedDocument


class QualificationGenerator(BaseGenerator):
    """资质证明附件：从企业知识库匹配资质，未匹配项必须显式警告。"""

    doc_type = "DOC-11"
    key = "qualification"
    name = "资质证明附件"
    prompt_template = ""
    llm_tier = "fast"
    knowledge_bases = ["company"]
    output_format = "docx"

    # ------------------------------------------------------------------ #
    def generate(self, context: GenerationContext) -> GeneratedDocument:
        qualification_text = self.retrieve(
            "资质证书 认证 专利 软件著作权", kb_ids=["company"], context=self.name
        )

        matched_lines = self._split_entries(qualification_text)
        required = [r for r in context.requirements if r.category == "资质要求"]
        gaps = self._find_gaps(required, qualification_text)

        contents = [
            "一、企业资质证书\n" + ("\n".join(f"· {line}" for line in matched_lines)
                                    or "（企业知识库中暂无资质数据，请先导入）"),
            "二、资格条件符合性说明",
            self._build_compliance_text(required, gaps),
        ]
        if gaps:
            contents.append(
                "三、待补充说明（重要）\n"
                + "\n".join(f"· {gap}" for gap in gaps)
                + "\n\n以上条目未在知识库中找到对应证明，须由商务人员补充材料后方可提交。"
            )
            logger.warning("[{}] 存在 {} 项资质缺口", self.key, len(gaps))

        sections = [
            BidSection(section_id=f"S{idx:03d}", title=title, level=1, content=body)
            for idx, (title, body) in enumerate(
                [("资质证明附件", "\n\n".join(contents))], start=1
            )
        ]

        path = self.export_docx(context, sections, title="资质证明附件")
        return GeneratedDocument(
            doc_type=self.doc_type, name=self.name, output_path=path,
            sections_count=len(sections),
            responding_req_ids=[r.req_id for r in required],
            sections=sections,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _split_entries(text: str) -> list[str]:
        """把检索到的知识片段拆为条目行。"""
        lines: list[str] = []
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("[") or line in ("---", "（无可用参考内容）"):
                continue
            if line.startswith("·"):
                line = line.lstrip("·").strip()
            lines.append(line)
        # 去重且限制条数
        deduped: list[str] = []
        for line in lines:
            if line not in deduped:
                deduped.append(line)
        return deduped[:30]

    @staticmethod
    def _find_gaps(required: list, qualification_text: str) -> list[str]:
        """在资质要求中找出知识库未覆盖的项。"""
        gaps: list[str] = []
        for req in required:
            probe = (req.description or req.source_text)[:12]
            if probe and probe not in qualification_text:
                gaps.append(f"[{req.req_id}] {req.description or req.source_text}")
        return gaps

    @staticmethod
    def _build_compliance_text(required: list, gaps: list[str]) -> str:
        if not required:
            return "招标文件未识别出明确的资质要求（或资格条件章节缺失），建议人工复核。"
        met = len(required) - len(gaps)
        return (
            f"招标文件共识别资质类要求 {len(required)} 项，"
            f"其中 {met} 项已在企业知识库中找到对应材料，{len(gaps)} 项待补充。"
        )
