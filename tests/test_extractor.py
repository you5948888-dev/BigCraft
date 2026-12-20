"""需求提取测试（FR-003）：字段映射、去重、编号、规则回填。"""

from __future__ import annotations

import pytest

from src.analyzer.chunker import SemanticChunker
from src.analyzer.requirement_extractor import DEDUP_PREFIX_LEN, RequirementExtractor
from src.generator.prompt_builder import PromptBuilder
from src.llm.llm_client import LLMTruncatedError
from src.models.requirement import (
    REVIEW_EXTRACT_FAILED,
    REVIEW_EXTRACT_FALLBACK,
    RequirementAnalysis,
)


class _FailingRouter:
    """模拟 LLM 全部失败。"""

    def extract_requirements(self, system_prompt, user_prompt):
        raise RuntimeError("LLM 不可用")


SAMPLE_ITEMS = [
    {
        "source_text": "系统必须支持不少于1000个并发用户访问。",
        "description": "支持1000并发",
        "category": "性能需求",
        "mandatory_level": "MUST",
        "mandatory_keywords": ["必须", "不少于"],
        "has_numeric_indicator": True,
        "numeric_detail": "1000",
        "response_strategy": "exceed",
    },
    {
        "source_text": "系统应支持多租户管理。",
        "description": "多租户",
        "category": "功能需求",
        "mandatory_level": "SHOULD",
        "has_numeric_indicator": False,
        "numeric_detail": "",
    },
    {
        # 与第 1 条前 50 字相同 → 应被去重（描述更短，去重时保留第 1 条）
        "source_text": "系统必须支持不少于1000个并发用户访问。",
        "description": "重复项",
        "category": "性能需求",
        "mandatory_level": "MUST",
    },
    {
        # 非法分类 → 归一化为「其他」
        "source_text": "投标人须提供近三年财务报表。",
        "description": "财务报表",
        "category": "不存在的分类",
        "mandatory_level": "MUST",
    },
]


@pytest.fixture()
def document(sample_document):
    sample_document.project_info["project_id"] = "P0001"
    return sample_document


@pytest.fixture()
def chunks(document, config):
    return SemanticChunker(config.chunking).chunk(document)


def _extractor(config, router) -> RequirementExtractor:
    return RequirementExtractor(config, router, PromptBuilder())


@pytest.fixture()
def extractor(config, fake_router) -> RequirementExtractor:
    fake_router.json_result = SAMPLE_ITEMS
    return _extractor(config, fake_router)


# --------------------------------------------------------------------------- #
def test_extract_basic(extractor: RequirementExtractor, document, chunks) -> None:
    analysis = extractor.extract(document, chunks)

    assert isinstance(analysis, RequirementAnalysis)
    assert analysis.project_id == "P0001"
    assert analysis.total > 0


def test_deduplicate_by_prefix(extractor: RequirementExtractor, document, chunks) -> None:
    """前 50 字相同的需求合并为一条。"""
    analysis = extractor.extract(document, chunks)

    keys = [r.source_text[:DEDUP_PREFIX_LEN] for r in analysis.requirements]
    assert len(keys) == len(set(keys)), "存在未去重的重复需求"


def test_req_id_has_project_prefix(extractor: RequirementExtractor, document, chunks) -> None:
    analysis = extractor.extract(document, chunks)

    assert analysis.requirements
    for req in analysis.requirements:
        assert req.req_id.startswith("P0001-REQ-")


def test_req_ids_are_continuous(extractor: RequirementExtractor, document, chunks) -> None:
    """编号从 001 开始连续。"""
    analysis = extractor.extract(document, chunks)
    ids = sorted(r.req_id for r in analysis.requirements)
    expected = sorted(f"P0001-REQ-{i:03d}" for i in range(1, len(ids) + 1))
    assert ids == expected


def test_field_mapping_has_numeric(extractor: RequirementExtractor, document, chunks) -> None:
    """LLM 的 has_numeric_indicator → 内部的 has_numeric。"""
    analysis = extractor.extract(document, chunks)
    hit = next((r for r in analysis.requirements if r.description == "支持1000并发"), None)

    assert hit is not None
    assert hit.has_numeric is True
    assert hit.numeric_detail == "1000"


def test_invalid_category_normalized(extractor: RequirementExtractor, document, chunks) -> None:
    analysis = extractor.extract(document, chunks)
    declared = set(extractor.config.categories)
    assert all(r.category in declared for r in analysis.requirements)


def test_classifier_applied(extractor: RequirementExtractor, document, chunks) -> None:
    """提取后必须经规则引擎回填等级（规则为权威）。"""
    analysis = extractor.extract(document, chunks)
    for req in analysis.requirements:
        assert req.mandatory_level in ("MUST", "SHOULD", "MAY")
        assert req.response_priority in (1, 3, 5)
        assert req.response_strategy in ("direct", "exceed", "case_study", "architecture")


def test_llm_suggested_level_recorded(extractor: RequirementExtractor, document, chunks) -> None:
    """LLM 候选等级被记录，供冲突检测使用。"""
    analysis = extractor.extract(document, chunks)
    assert all(r.llm_suggested_level for r in analysis.requirements)


def test_llm_failure_is_isolated(config, document, chunks) -> None:
    """LLM 全部失败时不抛异常，流程不中断（但结果必须降级而非静默为空）。"""
    analysis = _extractor(config, _FailingRouter()).extract(document, chunks)

    assert analysis.total > 0                       # 规则兜底产出（不再静默丢需求）
    assert analysis.failed_chunks == 0              # 兜底成功 → 无"彻底失败"分片
    assert analysis.fallback_chunks >= 1
    assert all(req.needs_review for req in analysis.requirements)


def test_empty_items_return_empty_analysis(config, fake_router, document, chunks) -> None:
    fake_router.json_result = []
    analysis = _extractor(config, fake_router).extract(document, chunks)
    assert analysis.total == 0


def test_items_without_source_text_skipped(config, fake_router, document, chunks) -> None:
    """缺少 source_text 的条目被丢弃。"""
    fake_router.json_result = [
        {"description": "无原文", "category": "功能需求"},
        {"source_text": "系统应支持日志审计。", "category": "功能需求"},
    ]
    analysis = _extractor(config, fake_router).extract(document, chunks)

    assert analysis.total == 1
    assert analysis.requirements[0].source_text == "系统应支持日志审计。"


# ═══════════════════════════════════════════════════════════════════════════ #
# 进度回调与失败分块计数（2026-09-14：前端"转圈无输出"事故）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_extract_reports_progress(extractor: RequirementExtractor, document, chunks) -> None:
    """逐块回调进度，供前端展示；最后一条应为 (total, total)。"""
    calls: list[tuple[int, int]] = []

    extractor.extract(document, chunks, progress=lambda d, t: calls.append((d, t)))

    assert calls, "未触发进度回调"
    assert calls[-1] == (len(chunks), len(chunks))
    assert calls == sorted(calls)                     # 单调递增


def test_extract_counts_fallback_chunks(config, document, chunks) -> None:
    """分块提取失败必须计数并可追溯（前端要提示、专家要复核）。"""
    analysis = _extractor(config, _FailingRouter()).extract(document, chunks)

    assert analysis.fallback_chunks >= 1
    assert all(req.review_reason == REVIEW_EXTRACT_FALLBACK
               for req in analysis.requirements)


def test_extract_failed_chunks_zero_on_success(extractor: RequirementExtractor,
                                               document, chunks) -> None:
    analysis = extractor.extract(document, chunks)
    assert analysis.failed_chunks == 0
    assert analysis.fallback_chunks == 0


# ═══════════════════════════════════════════════════════════════════════════ #
# 单块三级降级链（2026-09-14 事故：长文档分块提取失败曾静默丢需求）
#   ① 整块 → ② 截断则二分重试 → ③ 规则兜底 → ④ 占位强制人工补录
# ═══════════════════════════════════════════════════════════════════════════ #
class _TruncateThenOkRouter:
    """首次调用报"输出截断"，其后的子片调用正常返回（模拟切分后成功）。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def extract_requirements(self, system_prompt, user_prompt):
        self.calls.append(user_prompt)
        if len(self.calls) == 1:
            raise LLMTruncatedError("LLM 输出被 max_tokens 截断，JSON 不完整")
        return [{"source_text": "系统必须支持不少于1000个并发用户访问。",
                 "category": "性能需求"}]

    def was_truncated(self) -> bool:
        return False


class _SilentBoomRouter:
    """始终抛非截断异常（模拟服务不可用）。"""

    def extract_requirements(self, system_prompt, user_prompt):
        raise RuntimeError("连接被拒绝")

    def was_truncated(self) -> bool:
        return False


#: 可二分的长文本（> MIN_SPLIT_LEN*2），命中等级关键词
LONG_KEYWORD_TEXT = "系统必须支持不少于1000个并发用户访问。" * 40
#: 可二分的长文本，但不含任何等级关键词（用于验证"兜底也抽不出 → 占位"）
LONG_PLAIN_TEXT = "该项目建设内容涵盖数据治理与平台开发等相关工作。" * 40


def test_truncated_chunk_is_split_and_recovered(config) -> None:
    """截断 → 自动二分重试，输入变小后恢复需求，且不计为失败。"""
    router = _TruncateThenOkRouter()
    extractor = _extractor(config, router)

    items, failed, fallback, points = extractor._extract_one_chunk(
        "CHUNK-0000", "技术要求", LONG_KEYWORD_TEXT)

    assert len(router.calls) == 3            # 1 次整块 + 2 次子片
    assert len(items) == 2                   # 两片各返回 1 条
    assert failed == [] and fallback == 0 and points == []


def test_long_text_is_split_into_balanced_parts(config) -> None:
    extractor = _extractor(config, _FailingRouter())
    parts = extractor._split_text(LONG_KEYWORD_TEXT)

    assert len(parts) == 2
    assert parts[0] and parts[1]
    assert abs(len(parts[0]) - len(parts[1])) < len(LONG_KEYWORD_TEXT) // 3


def test_short_text_is_not_split(config) -> None:
    """过短文本不值得切分（避免无意义调用）。"""
    extractor = _extractor(config, _FailingRouter())
    assert len(extractor._split_text("系统必须支持并发。")) == 1


def test_rule_fallback_marks_everything_for_review(config) -> None:
    """非截断失败不做深度切分（防服务故障被放大），直接规则兜底待复核。"""
    router = _SilentBoomRouter()
    extractor = _extractor(config, router)

    items, failed, fallback, points = extractor._extract_one_chunk(
        "CHUNK-0000", "技术要求", LONG_KEYWORD_TEXT)

    assert items == [] and failed == []
    assert fallback >= 1
    assert points
    assert all(p.needs_review and p.review_reason == REVIEW_EXTRACT_FALLBACK for p in points)


def test_placeholder_created_when_nothing_extractable(config) -> None:
    """兜底也抽不出内容 → 生成占位项（强制人工补录），不再静默跳过。"""
    extractor = _extractor(config, _SilentBoomRouter())

    items, failed, fallback, points = extractor._extract_one_chunk(
        "CHUNK-0000", "技术要求", LONG_PLAIN_TEXT)

    assert items == [] and points == [] and fallback == 0
    assert failed, "应记录彻底失败的分片"

    placeholders = RequirementExtractor._failed_placeholders(failed, "P0001", 1)
    assert placeholders
    for point in placeholders:
        assert point.is_placeholder is True
        assert point.needs_review is True                  # 由 ReviewGate 拦截生成
        assert point.review_reason == REVIEW_EXTRACT_FAILED
        assert point.req_id.startswith("P0001-REQ-")
        assert "人工" in point.source_text


def test_split_budget_prevents_unbounded_calls(config) -> None:
    """切分预算耗尽后不再二分（服务全挂时熔断，避免成倍调用）。"""
    router = _SilentBoomRouter()
    extractor = _extractor(config, router)
    budget = {"splits": 0}

    _, failed, fallback, _ = extractor._extract_one_chunk(
        "CHUNK-0000", "技术要求", LONG_KEYWORD_TEXT, budget=budget)

    assert fallback == 1                     # 直接规则兜底，未切分
    assert failed == []


def test_extract_excludes_placeholder_from_normal_items(config, fake_router,
                                                        document, chunks) -> None:
    """占位项通过 extract() 正常落库（带 needs_review），供门禁拦截。"""
    router = _SilentBoomRouter()
    extractor = _extractor(config, router)
    analysis = extractor.extract(document, chunks)

    assert analysis.total > 0
    assert all(req.needs_review for req in analysis.requirements)
    assert all(req.is_placeholder or req.review_reason == REVIEW_EXTRACT_FALLBACK
               for req in analysis.requirements)


def test_progress_callback_exception_is_isolated(extractor: RequirementExtractor,
                                                 document, chunks) -> None:
    """回调自身抛异常不得影响提取主流程。"""
    def _boom(_done: int, _total: int) -> None:
        raise RuntimeError("前端回调异常")

    analysis = extractor.extract(document, chunks, progress=_boom)
    assert analysis.total >= 0          # 未抛异常即通过


def test_summary_shape(extractor: RequirementExtractor, document, chunks) -> None:
    summary = extractor.extract(document, chunks).summary()
    assert set(summary) == {"total", "MUST", "SHOULD", "MAY", "needs_review", "categories"}
    assert summary["total"] == summary["MUST"] + summary["SHOULD"] + summary["MAY"]


# ═══════════════════════════════════════════════════════════════════════════ #
# D25：评分驱动需求独立识别通道（docs/12 专家终审结论）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_scoring_driven_requirements(extractor: RequirementExtractor,
                                     fake_router, document, chunks) -> None:
    """评分标准项应生成需求点，且不需要人工复核。"""
    from src.analyzer.scoring_analyzer import ScoringItem

    scoring_items = [
        ScoringItem(section_name="技术方案完整性", max_score=15.0,
                    scoring_factors=["方案结构完整", "内容详实"],
                    source_text="技术方案完整性 0-15 分：根据方案的完整性与针对性评分"),
        ScoringItem(section_name="项目实施方案可行性", max_score=10.0,
                    scoring_factors=["进度安排合理"],
                    source_text="项目实施方案可行性 0-10 分"),
    ]
    fake_router.json_result = []
    analysis = extractor.extract(document, chunks, scoring_items=scoring_items)

    assert analysis.total == 2
    by_section = {r.scoring_section: r for r in analysis.requirements}
    assert set(by_section) == {"技术方案完整性", "项目实施方案可行性"}

    hit = by_section["技术方案完整性"]
    assert hit.category == "功能需求"
    assert hit.mandatory_level == "SHOULD"
    assert hit.response_strategy == "architecture"
    assert hit.scoring_weight == 15.0
    assert hit.needs_review is False          # 评分项本身确定，无需复核
    assert hit.source_heading_path == ["评分标准"]
    assert "15" in hit.description

    # req_id 接续编号、全局连续
    ids = sorted(r.req_id for r in analysis.requirements)
    assert ids == ["P0001-REQ-001", "P0001-REQ-002"]


def test_scoring_driven_dedup(extractor: RequirementExtractor,
                              fake_router, document, chunks) -> None:
    """评分项原文与已提取需求重复时不重复生成。"""
    from src.analyzer.scoring_analyzer import ScoringItem

    fake_router.json_result = [
        {"source_text": "技术方案完整性 0-15 分：根据方案的完整性与针对性评分",
         "description": "已有需求", "category": "功能需求"},
    ]
    scoring_items = [
        ScoringItem(section_name="技术方案完整性", max_score=15.0,
                    scoring_factors=[],
                    source_text="技术方案完整性 0-15 分：根据方案的完整性与针对性评分"),
    ]
    analysis = extractor.extract(document, chunks, scoring_items=scoring_items)

    assert analysis.total == 1
    assert analysis.requirements[0].scoring_section is None    # 保留的是 LLM 提取的那条


def test_scoring_driven_empty_items(extractor: RequirementExtractor,
                                    fake_router, document, chunks) -> None:
    """未提供评分标准时行为与原先完全一致。"""
    fake_router.json_result = [
        {"source_text": "系统应支持日志审计。", "category": "功能需求"},
    ]
    analysis = extractor.extract(document, chunks, scoring_items=None)
    assert analysis.total == 1
    assert all(r.scoring_section is None for r in analysis.requirements)
