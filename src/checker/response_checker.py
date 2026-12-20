"""响应完整性检查器（模块 M04）——双重检查策略。

依据 D18 与 docs/04 §4.1：

1. **关键词快速扫描**（零成本）：需求原文关键词在方案全文中的匹配率
   ≥0.6 → likely_responded；≥0.3 → partially_matched；<0.3 → likely_missed；
2. **LLM 深度语义检查**：优先 MUST 级，每 10 条一批，输出
   fully_responded / partially_responded / not_responded；
3. **合并**：LLM 结果优先，关键词结果补充 LLM 未覆盖的需求。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from loguru import logger

from src.config import AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_router import LLMRouter
from src.models.proposal import (
    RESPONSE_FULLY,
    RESPONSE_NOT,
    RESPONSE_PARTIALLY,
    BidSection,
    ComplianceReport,
)
from src.models.requirement import LEVEL_MUST, LEVEL_SHOULD, RequirementPoint

# 关键词快速扫描的判定阈值
THRESHOLD_RESPONDED = 0.6
THRESHOLD_PARTIAL = 0.3

#: 关键词扫描的停用词（不作为判别依据）
STOPWORDS = {
    "系统", "功能", "要求", "支持", "具备", "提供", "应当", "必须",
    "投标", "招标", "文件", "方案", "项目", "进行", "相关", "以及",
    "包括", "不得", "需要", "可以", "对于", "如果", "因为", "所以",
}

#: 中文片段与英文单词
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fa5]+")
_EN_WORD_RE = re.compile(r"[A-Za-z]{3,}")

#: LLM 每批处理的需求数
LLM_BATCH_SIZE = 10

#: 关键词结论 → 响应状态
_KEYWORD_TO_STATUS = {
    "likely_responded": RESPONSE_FULLY,
    "partially_matched": RESPONSE_PARTIALLY,
    "likely_missed": RESPONSE_NOT,
}


@dataclass
class KeywordVerdict:
    """关键词扫描结果。"""

    ratio: float
    verdict: str
    keywords: list[str]
    matched: list[str]


class ResponseChecker:
    """响应完整性检查器。"""

    def __init__(self, config: AppConfig, llm_router: LLMRouter,
                 prompt_builder: PromptBuilder | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()

    # ------------------------------------------------------------------ #
    def check(self, requirements: list[RequirementPoint],
              sections: list[BidSection],
              use_llm: bool = True) -> ComplianceReport:
        """执行双重检查并返回合规报告。"""
        full_text = "\n".join(section.content or "" for section in sections)

        # 第一层：关键词快速扫描
        keyword_results = {
            req.req_id: self.keyword_scan(req.source_text, full_text)
            for req in requirements
        }

        # 第二层：LLM 深度语义检查
        llm_results: dict[str, dict] = {}
        if use_llm and requirements:
            llm_results = self._llm_check(requirements, full_text)

        # 第三层：合并
        check_results: list[dict] = []
        for req in requirements:
            llm_entry = llm_results.get(req.req_id) or {}
            keyword: KeywordVerdict = keyword_results[req.req_id]

            status = llm_entry.get("response_status")
            if status not in (RESPONSE_FULLY, RESPONSE_PARTIALLY, RESPONSE_NOT):
                status = _KEYWORD_TO_STATUS[keyword.verdict]

            check_results.append({
                "req_id": req.req_id,
                "mandatory_level": req.mandatory_level,
                "description": req.description,
                "response_status": status,
                "response_quality": llm_entry.get("response_quality", ""),
                "evidence": llm_entry.get("evidence", ""),
                "issue": llm_entry.get("issue", ""),
                "suggestion": llm_entry.get("suggestion", ""),
                "keyword_verdict": keyword.verdict,
                "keyword_ratio": round(keyword.ratio, 3),
                "source": "llm" if llm_entry else "keyword",
            })

        report = ComplianceReport(check_results=check_results)
        report.critical_gaps = [
            item["req_id"] for item in check_results
            if item["mandatory_level"] == LEVEL_MUST
            and item["response_status"] != RESPONSE_FULLY
        ]
        report.recompute()
        report.overall_assessment = self._build_assessment(report)

        logger.info(
            "响应完整性检查完成: 总{} 完全{} 部分{} 未响应{} 缺口{}",
            report.total_requirements, report.fully_responded,
            report.partially_responded, report.not_responded, len(report.critical_gaps),
        )
        return report

    # ------------------------------------------------------------------ #
    # 第一层：关键词扫描
    # ------------------------------------------------------------------ #
    @classmethod
    def keyword_scan(cls, requirement_text: str, proposal_text: str) -> KeywordVerdict:
        """关键词匹配率判定。"""
        keywords = cls.extract_keywords(requirement_text)
        if not keywords:
            return KeywordVerdict(ratio=0.0, verdict="likely_missed", keywords=[], matched=[])

        matched = [kw for kw in keywords if kw in proposal_text]
        ratio = len(matched) / len(keywords)

        if ratio >= THRESHOLD_RESPONDED:
            verdict = "likely_responded"
        elif ratio >= THRESHOLD_PARTIAL:
            verdict = "partially_matched"
        else:
            verdict = "likely_missed"
        return KeywordVerdict(ratio=ratio, verdict=verdict, keywords=keywords, matched=matched)

    @staticmethod
    def extract_keywords(text: str) -> list[str]:
        """提取用于匹配的关键词（中文 2-gram + 英文单词，去停用词）。"""
        keywords: set[str] = set()

        for run in _CJK_RUN_RE.findall(text or ""):
            if len(run) == 1:
                continue
            for i in range(len(run) - 1):
                gram = run[i:i + 2]
                if gram not in STOPWORDS:
                    keywords.add(gram)

        for word in _EN_WORD_RE.findall(text or ""):
            keywords.add(word.lower())

        return sorted(keywords)

    # ------------------------------------------------------------------ #
    # 第二层：LLM 语义检查
    # ------------------------------------------------------------------ #
    def _llm_check(self, requirements: list[RequirementPoint],
                   proposal_text: str) -> dict[str, dict]:
        ordered = [r for r in requirements if r.mandatory_level == LEVEL_MUST]
        ordered += [r for r in requirements if r.mandatory_level == LEVEL_SHOULD]
        ordered += [r for r in requirements if r.mandatory_level not in (LEVEL_MUST, LEVEL_SHOULD)]

        results: dict[str, dict] = {}
        for start in range(0, len(ordered), LLM_BATCH_SIZE):
            batch = ordered[start:start + LLM_BATCH_SIZE]
            payload = self._build_batch_payload(batch, proposal_text)
            try:
                response = self.llm.check_compliance(payload["system"], payload["user"])
            except Exception as exc:  # noqa: BLE001 - LLM 失败时退回关键词结果
                logger.warning("LLM 完整性检查失败（本批 {} 条）: {}", len(batch), exc)
                continue

            for item in (response.get("check_results") or []):
                if isinstance(item, dict) and item.get("req_id"):
                    results[str(item["req_id"])] = item
        return results

    def _build_batch_payload(self, batch: list[RequirementPoint],
                             proposal_text: str) -> dict[str, str]:
        """组装 compliance_check 的 system / user 提示词（注入 config 判定标准）。"""
        requirements_payload = [
            {
                "req_id": req.req_id,
                "mandatory_level": req.mandatory_level,
                "description": req.description,
                "source_text": req.source_text,
                "has_numeric": req.has_numeric,
                "numeric_detail": req.numeric_detail,
            }
            for req in batch
        ]
        system_prompt, user_prompt = self.prompts.build(
            "compliance_check",
            requirements=requirements_payload,
            proposal_content=proposal_text[:60000],
            response_criteria=self.config.response_criteria,
        )
        return {"system": system_prompt, "user": user_prompt}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_assessment(report: ComplianceReport) -> str:
        total = report.total_requirements or 1
        rate = report.fully_responded / total * 100
        if report.critical_gaps:
            return (
                f"整体响应率 {rate:.1f}%，存在 {len(report.critical_gaps)} 项"
                f" MUST 级缺口，必须补齐后方可输出。"
            )
        if report.partially_responded:
            return (
                f"整体响应率 {rate:.1f}%，无 MUST 级缺口，"
                f"但有 {report.partially_responded} 项部分响应，建议补充具体内容。"
            )
        return f"整体响应率 {rate:.1f}%，未发现明显缺口。"
