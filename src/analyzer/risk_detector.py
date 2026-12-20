"""风险点识别器（模块 M02）。

依据 docs/04 §2.5：定位含"废标/无效/否决/风险"的内容块，
复用 ``scoring_analysis`` 模板（``extraction_target="风险点"``）做结构化提取，
并结合规则库（``knowledge_base/rule/compliance_rules.json``）做本地规则命中补充。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_router import LLMRouter
from src.models.document import DocumentBlock, ParsedDocument

#: 定位风险条款的关键词
RISK_HINTS = ("废标", "无效投标", "否决", "取消投标资格", "风险", "违约责任")

#: 严重程度取值
SEVERITIES = ("critical", "major", "minor")

BATCH_SIZE = 6


@dataclass
class RiskItem:
    """单条风险点。"""

    risk_type: str
    description: str
    severity: str = "major"
    source_text: str = ""
    suggestion: str = ""
    matched_rules: list[str] = field(default_factory=list)


class RiskDetector:
    """风险点识别器。"""

    def __init__(self, config: AppConfig, llm_router: LLMRouter,
                 prompt_builder: PromptBuilder | None = None,
                 rules_path: str | Path | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()
        self.rules_path = Path(rules_path) if rules_path else (
            PROJECT_ROOT / config.compliance.rules_file
        )
        self._rules: list[dict] = self._load_rules()

    # ------------------------------------------------------------------ #
    def detect(self, document: ParsedDocument,
               blocks: list[DocumentBlock] | None = None) -> list[RiskItem]:
        """识别招标文件中的风险点。"""
        source_blocks = blocks if blocks is not None else document.blocks
        candidates = self._locate_risk_blocks(source_blocks)

        items: list[RiskItem] = []
        for batch in self._batched(candidates, BATCH_SIZE):
            content = "\n".join(b.markdown or b.content for b in batch)
            system_prompt, user_prompt = self.prompts.build(
                "scoring_analysis",
                extraction_target="风险点",
                heading_path=batch[0].heading_path_str,
                source_content=content,
            )
            try:
                raw = self.llm.detect_risks(system_prompt, user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("风险识别失败: {}", exc)
                continue
            items.extend(self._parse_items(raw))

        # 规则库本地命中补充（不依赖 LLM）
        items.extend(self._match_rules(source_blocks))

        logger.info("风险点识别完成: {} 项", len(items))
        return items

    # ------------------------------------------------------------------ #
    @staticmethod
    def _locate_risk_blocks(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
        return [
            b for b in blocks
            if any(hint in (b.markdown or b.content or "") for hint in RISK_HINTS)
        ]

    @staticmethod
    def _batched(items: list[DocumentBlock], size: int) -> list[list[DocumentBlock]]:
        return [items[i:i + size] for i in range(0, len(items), size)]

    # ------------------------------------------------------------------ #
    def _load_rules(self) -> list[dict]:
        if not self.rules_path.exists():
            logger.warning("合规规则文件不存在: {}", self.rules_path)
            return []
        try:
            with self.rules_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("合规规则加载失败: {}", exc)
            return []
        return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []

    def _match_rules(self, blocks: list[DocumentBlock]) -> list[RiskItem]:
        """规则库关键词命中（本地规则，不消耗 LLM）。"""
        hits: list[RiskItem] = []
        for rule in self._rules:
            keywords = rule.get("keywords") or []
            for block in blocks:
                text = block.markdown or block.content or ""
                if any(kw and kw in text for kw in keywords):
                    severity = str(rule.get("severity") or "major")
                    hits.append(
                        RiskItem(
                            risk_type="规则命中",
                            description=str(rule.get("name") or rule.get("description") or ""),
                            severity=severity if severity in SEVERITIES else "major",
                            source_text=text[:200],
                            suggestion=str(rule.get("description") or ""),
                            matched_rules=[str(rule.get("rule_id") or "")],
                        )
                    )
                    break
        return hits

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_items(raw: list) -> list[RiskItem]:
        items: list[RiskItem] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            description = str(entry.get("description") or "").strip()
            if not description:
                continue
            severity = str(entry.get("severity") or "major").strip().lower()
            items.append(
                RiskItem(
                    risk_type=str(entry.get("risk_type") or "其他"),
                    description=description,
                    severity=severity if severity in SEVERITIES else "major",
                    source_text=str(entry.get("source_text") or ""),
                    suggestion=str(entry.get("suggestion") or ""),
                )
            )
        return items
