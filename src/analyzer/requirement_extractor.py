"""需求点提取器（模块 M02）。

依据 docs/04 §2.2：
逐 chunk 调用 LLM（fast 档）提取候选需求点 → 字段映射 → 合并去重 →
分配 ``req_id = {project_id}-REQ-001`` → 交由 :class:`RequirementClassifier` 判定等级。

字段映射：LLM 输出 ``has_numeric_indicator`` → Python/DB ``has_numeric``。

D25（docs/12 专家终审结论）：评分驱动要求**没有任何等级关键词**，靠关键词通道捞不到，
因此增设独立识别通道——把 :class:`ScoringAnalyzer` 定位的评分标准项直接转为需求点
（``needs_review=False``，评分项本身已确定，无需复核）。
"""

from __future__ import annotations

import re
from typing import Any, Callable

from loguru import logger

from src.analyzer.requirement_classifier import RequirementClassifier
from src.analyzer.scoring_analyzer import ScoringItem
from src.config import AppConfig
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_client import LLMTruncatedError
from src.llm.llm_router import LLMRouter
from src.models.document import Chunk, ParsedDocument
from src.models.requirement import (
    CATEGORY_OTHER,
    LEVEL_SHOULD,
    REVIEW_EXTRACT_FAILED,
    REVIEW_EXTRACT_FALLBACK,
    STRATEGY_ARCHITECTURE,
    STRATEGY_DIRECT,
    STRATEGIES,
    RequirementAnalysis,
    RequirementPoint,
)

#: 去重时用于比对的前缀长度
DEDUP_PREFIX_LEN = 50

#: LLM 输出字段 → 内部字段 的映射
_LLM_FIELD_MAP = {
    "has_numeric_indicator": "has_numeric",
}

_VALID_CATEGORIES_FALLBACK = CATEGORY_OTHER

#: D25：评分驱动需求的固定分类 / 章节路径标记
SCORING_DRIVEN_CATEGORY = "功能需求"
SCORING_DRIVEN_HEADING = "评分标准"

#: 占位项的章节路径标记
FAILED_CHUNK_HEADING = "提取失败待补录"

# ---------------- 单块降级参数（2026-09-14 事故修复） ---------------- #
#: 输出被截断时允许的二分深度（2 → 1 块最多切成 4 片，输入变小以适配 max_tokens）
MAX_SPLIT_DEPTH = 2
#: 非截断类失败（网络/服务异常）只二分 1 层，避免把服务故障放大成成倍调用
MAX_SPLIT_DEPTH_PLAIN = 1
#: 单次分析允许的切分总次数（熔断：服务全挂时不至于无限重试）
MAX_SPLIT_BUDGET = 20
#: 文本短于该长度不值得再切
MIN_SPLIT_LEN = 200
#: 规则兜底时的最短句长
MIN_SENTENCE_LEN = 8
#: 单块规则兜底最多产出的条目数
MAX_FALLBACK_ITEMS = 40

#: 句子切分：换行，或句末标点之后
_SENTENCE_SPLIT_RE = re.compile(r"\n+|(?<=[。；！？!?;])")


class RequirementExtractor:
    """需求点提取器。"""

    def __init__(self, config: AppConfig, llm_router: LLMRouter,
                 prompt_builder: PromptBuilder | None = None,
                 classifier: RequirementClassifier | None = None) -> None:
        self.config = config
        self.llm = llm_router
        self.prompts = prompt_builder or PromptBuilder()
        self.classifier = classifier or RequirementClassifier(config)

    # ------------------------------------------------------------------ #
    def extract(self, document: ParsedDocument, chunks: list[Chunk],
                scoring_items: list[ScoringItem] | None = None,
                progress: Callable[[int, int], None] | None = None) -> RequirementAnalysis:
        """从分块列表中提取需求点。

        Args:
            scoring_items: 评分标准分析结果（D25 评分驱动识别通道的输入，可为空）。
            progress: 可选进度回调 ``progress(done, total)``，供前端展示进度
                （长文档逐块调用 LLM，耗时可达数十秒，无反馈会被误判为卡死）。
        """
        project_id = str(document.project_info.get("project_id") or "")
        raw_items: list[dict] = []
        fallback_points: list[RequirementPoint] = []
        failed_chunk_ids: list[str] = []
        fallback_chunks = 0
        total = len(chunks)
        #: 切分熔断预算（整个文档共享，服务异常时不无限重试）
        budget: dict[str, int] = {"splits": MAX_SPLIT_BUDGET}

        for idx, chunk in enumerate(chunks, start=1):
            items, failed, fallback, points = self._extract_one_chunk(
                chunk.chunk_id, chunk.heading_path_str, chunk.text, budget=budget)
            raw_items.extend(items)
            failed_chunk_ids.extend(failed)
            fallback_chunks += fallback
            fallback_points.extend(points)
            if progress is not None:
                try:
                    progress(idx, total)
                except Exception:  # noqa: BLE001 - 回调异常不影响主流程
                    pass

        if fallback_chunks:
            logger.warning("需求提取有 {} 个分片降级为规则兜底抽取（结果粗糙，已全部标记待复核）",
                           fallback_chunks)
        if failed_chunk_ids:
            logger.error("需求提取有 {} 个分片彻底失败（{}）——已生成占位项强制人工补录，"
                         "生成流程将被复核门禁阻断",
                         len(failed_chunk_ids), ", ".join(failed_chunk_ids[:5]))

        requirements = self._to_requirement_points(raw_items, chunks) + fallback_points
        merged = self._merge_and_deduplicate(requirements)
        self._assign_req_ids(merged, project_id)

        fallback_ids = {id(point) for point in fallback_points}
        self.classifier.classify(merged)
        self._force_review(merged, fallback_ids)   # 兜底项必须保持待复核（宁多勿漏）

        # D25：评分驱动需求独立识别通道（在规则分类之后追加，不参与分类/复核）
        scoring_points = self._scoring_driven_points(scoring_items or [], merged, project_id)
        if scoring_points:
            merged.extend(scoring_points)

        # 彻底失败的分片 → 占位项（可见、拦生成、不进正文）
        placeholders = self._failed_placeholders(failed_chunk_ids, project_id, len(merged) + 1)
        if placeholders:
            merged.extend(placeholders)

        analysis = RequirementAnalysis(
            doc_id=document.doc_id,
            project_id=project_id,
            requirements=merged,
            failed_chunks=len(failed_chunk_ids),
            fallback_chunks=fallback_chunks,
        )
        logger.info("需求提取完成: {} 条，规则兜底 {} 片，失败分片 {} 个（{}）",
                    analysis.total, fallback_chunks, analysis.failed_chunks, analysis.summary())
        return analysis

    # ------------------------------------------------------------------ #
    # 单块提取：三级降级（2026-09-14 事故修复）
    #   ① 整块调用 LLM
    #   ② 失败/截断 → 二分重试（输入变小，避免输出超 max_tokens）
    #   ③ 仍失败 → 规则兜底抽取（命中等级关键词的句子，全部标记待复核）
    #   ④ 彻底失败 → 占位项（强制人工补录，阻断生成）
    # ------------------------------------------------------------------ #
    def _extract_one_chunk(self, chunk_id: str, heading_path: str, text: str,
                           depth: int = 0, budget: dict[str, int] | None = None,
                           ) -> tuple[list[dict], list[str], int, list[RequirementPoint]]:
        """提取单个分片。

        Returns:
            ``(原始条目, 彻底失败的分片ID, 规则兜底分片数, 兜底需求点)``
        """
        budget = budget if budget is not None else {"splits": MAX_SPLIT_BUDGET}
        try:
            system_prompt, user_prompt = self._prompt_for(heading_path, text)
            items = self.llm.extract_requirements(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001 - 单块失败不中断整体
            truncated = isinstance(exc, LLMTruncatedError)
            logger.warning("分片 {} 提取失败（第 {} 层，{}）: {}",
                           chunk_id, depth + 1,
                           "输出被截断" if truncated else "调用/解析异常", exc)
            limit = MAX_SPLIT_DEPTH if truncated else MAX_SPLIT_DEPTH_PLAIN
            return self._degrade(chunk_id, heading_path, text, depth, limit, budget)

        valid = [item for item in items if isinstance(item, dict)]

        if self._was_truncated() and valid:
            # 截断虽已抢救出部分条目，但尾部条目必然缺失 → 切分补全（去重会吃掉重复项）
            logger.warning("分片 {} 输出被截断（已抢救 {} 条），继续切分补全",
                           chunk_id, len(valid))
            return self._degrade(chunk_id, heading_path, text, depth,
                                 MAX_SPLIT_DEPTH, budget, seed=valid)
        return valid, [], 0, []

    def _degrade(self, chunk_id: str, heading_path: str, text: str, depth: int,
                 limit: int, budget: dict[str, int],
                 seed: list[dict] | None = None,
                 ) -> tuple[list[dict], list[str], int, list[RequirementPoint]]:
        """失败降级：先二分重试，再规则兜底，最后占位。"""
        items: list[dict] = list(seed or [])
        failed_ids: list[str] = []
        fallback = 0
        points: list[RequirementPoint] = []

        if depth < limit and budget["splits"] > 0:
            parts = self._split_text(text)
            if len(parts) > 1:
                budget["splits"] -= 1
                logger.info("分片 {} 二分重试：{} 片（剩余切分预算 {}）",
                            chunk_id, len(parts), budget["splits"])
                for index, part in enumerate(parts, start=1):
                    sub_items, sub_failed, sub_fallback, sub_points = self._extract_one_chunk(
                        f"{chunk_id}.{index}", heading_path, part, depth + 1, budget)
                    items.extend(sub_items)
                    failed_ids.extend(sub_failed)
                    fallback += sub_fallback
                    points.extend(sub_points)
                return items, failed_ids, fallback, points

        rule_points = self._rule_based_points(text)
        if rule_points:
            logger.warning("分片 {} 降级为规则兜底抽取：{} 条（全部待人工复核）",
                           chunk_id, len(rule_points))
            return items, failed_ids, fallback + 1, points + rule_points

        logger.error("分片 {} 提取彻底失败：已生成占位项，需人工补录", chunk_id)
        return items, failed_ids + [chunk_id], fallback, points

    @staticmethod
    def _split_text(text: str) -> list[str]:
        """把分片文本二分为尽量等长的两片（优先在换行/句末标点处切，避免切断句子）。"""
        text = (text or "").strip()
        if len(text) < MIN_SPLIT_LEN * 2:
            return [text] if text else []

        mid = len(text) // 2
        for marker in ("\n", "。", "；", " "):
            cut = text.find(marker, mid)
            if 0 < cut < len(text) - 1:
                cut += len(marker)
                return [part for part in (text[:cut].strip(), text[cut:].strip()) if part]
        return [text[:mid].strip(), text[mid:].strip()]

    def _prompt_for(self, heading_path: str, content: str) -> tuple[str, str]:
        return self.prompts.build("requirement_extract",
                                  heading_path=heading_path, chunk_content=content)

    def _was_truncated(self) -> bool:
        """最近一次调用是否被 max_tokens 截断（替身路由无此能力时按未截断处理）。"""
        checker: Any = getattr(self.llm, "was_truncated", None)
        if checker is None:
            return False
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001 - 健康检查失败不影响主流程
            return False

    def _rule_based_points(self, text: str) -> list[RequirementPoint]:
        """规则兜底抽取：命中等级关键词的句子直接落为需求点。

        与 LLM 通道的区别是**不做语义判断**，故产出全部标记待人工复核——
        宁可让专家多审几条，也不能因模型故障静默漏掉废标级要求。
        """
        keywords = [kw for level in self.config.requirement_classification.levels.values()
                    for kw in level]
        if not keywords:
            return []

        points: list[RequirementPoint] = []
        seen: set[str] = set()
        for sentence in self._split_sentences(text):
            if not any(keyword in sentence for keyword in keywords):
                continue
            key = sentence[:DEDUP_PREFIX_LEN]
            if key in seen:
                continue
            seen.add(key)
            points.append(
                RequirementPoint(
                    req_id="",
                    source_text=sentence[:500],
                    description=f"[规则兜底] {sentence[:80]}",
                    category=_VALID_CATEGORIES_FALLBACK,
                    # 必须显式置空：dataclass 默认 SHOULD 会被分类器当成
                    # "LLM 候选等级"，从而误判 level_conflict 并覆盖兜底标记
                    mandatory_level="",
                    response_strategy=STRATEGY_DIRECT,
                    needs_review=True,                    # 未经语义判断 → 必须复核
                    review_reason=REVIEW_EXTRACT_FALLBACK,
                )
            )
            if len(points) >= MAX_FALLBACK_ITEMS:
                break
        return points

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sentences: list[str] = []
        for raw in _SENTENCE_SPLIT_RE.split(text or ""):
            sentence = " ".join(raw.split()).strip()
            if len(sentence) >= MIN_SENTENCE_LEN:
                sentences.append(sentence)
        return sentences

    @staticmethod
    def _force_review(points: list[RequirementPoint],
                      fallback_ids: set[int] | None = None) -> None:
        """兜底项的复核标记必须**原样保留**。

        规则引擎只会置位、不会清除复核标记，但它可能改写 ``review_reason``
        （如 no_keyword_hit / level_conflict），因此对规则兜底项要按对象身份
        **回写原因**，否则前端再也看不出"这条是模型故障时兜出来的"。
        """
        fallback_ids = fallback_ids or set()
        for point in points:
            if id(point) in fallback_ids:
                point.needs_review = True
                point.review_reason = REVIEW_EXTRACT_FALLBACK
            elif point.review_reason in (REVIEW_EXTRACT_FALLBACK, REVIEW_EXTRACT_FAILED):
                point.needs_review = True

    @staticmethod
    def _failed_placeholders(failed_ids: list[str], project_id: str,
                             start_index: int) -> list[RequirementPoint]:
        """彻底失败的分片 → 占位需求点。

        设计意图（2026-09-14 事故）：失败分块**不允许静默跳过**。
        占位项会进入待复核队列并触发 ReviewGate 硬门禁，强制人工核对原文补录；
        其 ``is_placeholder=True``，不参与正文生成与合规检查。
        """
        if not failed_ids:
            return []
        prefix = f"{project_id}-" if project_id else ""
        return [
            RequirementPoint(
                req_id=f"{prefix}REQ-{start_index + offset:03d}",
                source_text=f"[分块提取失败] {chunk_id}：该块内容未能提取需求，"
                            f"请人工核对该分块原文并补录响应点。",
                description=f"{chunk_id} 提取失败（可能因输出截断或模型异常），"
                            f"务必人工核对原文，防止漏响应导致废标",
                category=_VALID_CATEGORIES_FALLBACK,
                response_strategy=STRATEGY_DIRECT,
                needs_review=True,
                review_reason=REVIEW_EXTRACT_FAILED,
                is_placeholder=True,
                source_heading_path=[FAILED_CHUNK_HEADING],
            )
            for offset, chunk_id in enumerate(failed_ids)
        ]

    # ------------------------------------------------------------------ #
    # 解析与映射
    # ------------------------------------------------------------------ #
    def _to_requirement_points(self, raw_items: list[dict],
                               chunks: list[Chunk]) -> list[RequirementPoint]:
        valid_categories = set(self.config.categories)
        points: list[RequirementPoint] = []

        for item in raw_items:
            source_text = str(item.get("source_text") or "").strip()
            if not source_text:
                continue

            category = str(item.get("category") or "").strip()
            if category not in valid_categories:
                category = _VALID_CATEGORIES_FALLBACK

            strategy = str(item.get("response_strategy") or STRATEGY_DIRECT)
            if strategy not in STRATEGIES:
                strategy = STRATEGY_DIRECT

            candidate_level = str(item.get("mandatory_level") or "").strip().upper()

            points.append(
                RequirementPoint(
                    req_id="",                                   # 去重后统一分配
                    source_text=source_text,
                    description=str(item.get("description") or "").strip(),
                    category=category,
                    mandatory_level=candidate_level or "",        # 作为 LLM 候选传入
                    llm_suggested_level="",                       # 由 classifier 幂等写入
                    mandatory_keywords=list(item.get("mandatory_keywords") or []),
                    has_numeric=bool(
                        item.get(_LLM_FIELD_MAP["has_numeric_indicator"], False)
                    ),
                    numeric_detail=str(item.get("numeric_detail") or ""),
                    response_strategy=strategy,
                    source_page=self._guess_page(source_text, chunks),
                )
            )
        return points

    @staticmethod
    def _guess_page(source_text: str, chunks: list[Chunk]) -> int:
        """反查需求原文所在页码（命中 chunk 的起始页）。"""
        probe = source_text[:30]
        for chunk in chunks:
            if probe and probe in chunk.text:
                return chunk.page_range[0]
        return 0

    # ------------------------------------------------------------------ #
    # 去重与编号
    # ------------------------------------------------------------------ #
    @staticmethod
    def _merge_and_deduplicate(points: list[RequirementPoint]) -> list[RequirementPoint]:
        """按原文前 N 字去重；保留描述更完整的一条。"""
        merged: dict[str, RequirementPoint] = {}
        for point in points:
            key = point.source_text[:DEDUP_PREFIX_LEN]
            existing = merged.get(key)
            if existing is None or len(point.description) > len(existing.description):
                merged[key] = point
        return list(merged.values())

    @staticmethod
    def _assign_req_ids(points: list[RequirementPoint], project_id: str) -> None:
        """按原文页码排序后分配 ``{project_id}-REQ-001`` 格式编号。"""
        prefix = f"{project_id}-" if project_id else ""
        points.sort(key=lambda p: (p.source_page, p.source_text[:20]))
        for idx, point in enumerate(points, start=1):
            point.req_id = f"{prefix}REQ-{idx:03d}"

    # ------------------------------------------------------------------ #
    # D25：评分驱动需求独立识别通道
    # ------------------------------------------------------------------ #
    def _scoring_driven_points(self, scoring_items: list[ScoringItem],
                               existing: list[RequirementPoint],
                               project_id: str) -> list[RequirementPoint]:
        """把评分标准项转为需求点。

        - 评分项本身已确定，``needs_review=False``，且**不经过规则引擎分类**
          （其原文通常无等级关键词，走分类会被误标记 no_keyword_hit）；
        - 与既有需求按 ``source_text`` 前缀去重，避免重复响应；
        - ``req_id`` 接续既有编号，保持全局连续。
        """
        if not scoring_items:
            return []

        declared = set(self.config.categories)
        category = (SCORING_DRIVEN_CATEGORY if SCORING_DRIVEN_CATEGORY in declared
                    else self.config.categories[0])

        seen = {p.source_text[:DEDUP_PREFIX_LEN] for p in existing}
        prefix = f"{project_id}-" if project_id else ""
        next_idx = len(existing) + 1
        points: list[RequirementPoint] = []

        for item in scoring_items:
            name = str(item.section_name or "").strip()
            text = str(getattr(item, "source_text", "") or "").strip() or name
            if not text or text[:DEDUP_PREFIX_LEN] in seen:
                continue
            seen.add(text[:DEDUP_PREFIX_LEN])
            points.append(
                RequirementPoint(
                    req_id=f"{prefix}REQ-{next_idx:03d}",
                    source_text=text[:200],
                    description=f"评分项：{name}（{item.max_score:g}分）",
                    category=category,
                    mandatory_level=LEVEL_SHOULD,
                    response_strategy=STRATEGY_ARCHITECTURE,
                    scoring_section=name,
                    scoring_weight=float(item.max_score),
                    source_heading_path=[SCORING_DRIVEN_HEADING],
                )
            )
            next_idx += 1

        if points:
            logger.info("评分驱动需求识别: 新增 {} 条（D25）", len(points))
        return points
