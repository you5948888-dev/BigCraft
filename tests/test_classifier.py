"""需求等级分级回归测试。

**通过标准：100% 通过。** 不允许以「≥95%」之类的比例稀释——
每条用例都对应一条明确规则，规则错就是错（依据赵工评审意见）。

运行::

    pytest tests/test_classifier.py -v
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from src.analyzer.requirement_classifier import RequirementClassifier
from src.models.requirement import LEVELS, RequirementPoint

#: 用例组的最低数量要求（保障分布覆盖）
MIN_GROUP_COUNTS = {
    "must": 30,
    "should": 25,
    "may": 15,
    "interceptor": 12,
    "negation": 10,
    "no_hit": 6,
    "conflict": 2,
}


@pytest.fixture(scope="module")
def classifier(config) -> RequirementClassifier:
    return RequirementClassifier(config)


def _run_case(classifier: RequirementClassifier, text: str) -> RequirementPoint:
    """用真实 classify 流程判定单条文本（覆盖复核标记逻辑）。"""
    req = RequirementPoint(req_id="T-001", source_text=text, mandatory_level="")
    classifier.classify([req])
    return req


# --------------------------------------------------------------------------- #
# 1. 测试集自身的有效性（测试数据也要被测试）
# --------------------------------------------------------------------------- #
def test_fixture_schema(classification_cases: list[dict], classification_schema: dict) -> None:
    """回归集必须满足 schema：字段齐全、expected 取值合法。"""
    required = classification_schema.get("required") or ["text", "expected", "derived_from"]
    allowed = set(classification_schema.get("expected_enum") or LEVELS)

    problems: list[str] = []
    for idx, case in enumerate(classification_cases):
        for field in required:
            if not case.get(field):
                problems.append(f"case[{idx}] 缺少字段 {field}")
        expected = case.get("expected")
        if expected not in allowed:
            problems.append(f"case[{idx}] expected 非法: {expected!r}（应属 {sorted(allowed)}）")

    assert not problems, "回归集 schema 校验失败:\n" + "\n".join(problems)


def test_fixture_size_and_distribution(classification_cases: list[dict]) -> None:
    """规模 ≥100 且各组分布达标。"""
    assert len(classification_cases) >= 100, f"用例数不足：{len(classification_cases)} < 100"

    counts = Counter(case.get("group") for case in classification_cases)
    shortfalls = [
        f"{group}: {counts.get(group, 0)} < {minimum}"
        for group, minimum in MIN_GROUP_COUNTS.items()
        if counts.get(group, 0) < minimum
    ]
    assert not shortfalls, "用例分布不足:\n" + "\n".join(shortfalls)


# --------------------------------------------------------------------------- #
# 2. 核心回归（必须 100% 通过）
# --------------------------------------------------------------------------- #
def test_all_classification_cases(classifier: RequirementClassifier,
                                  classification_cases: list[dict]) -> None:
    """逐条比对期望等级与复核标记；任何一条不符即失败。"""
    failures: list[str] = []

    for case in classification_cases:
        text = case["text"]
        expected = case["expected"]
        expect_review = bool(case.get("needs_review", False))

        req = _run_case(classifier, text)

        if req.mandatory_level != expected:
            failures.append(
                f"[{case.get('group')}] {text!r}\n"
                f"    期望={expected} 实际={req.mandatory_level}\n"
                f"    依据={case.get('derived_from')}\n"
                f"    复核={req.needs_review} 原因={req.review_reason}"
            )
        if req.needs_review != expect_review:
            failures.append(
                f"[{case.get('group')}] {text!r} 复核标记不符\n"
                f"    期望 needs_review={expect_review} 实际={req.needs_review}"
                f"（原因={req.review_reason}）"
            )

    assert not failures, (
        f"分级回归失败 {len(failures)} 项 / 共 {len(classification_cases)} 条:\n\n"
        + "\n\n".join(failures)
    )


# --------------------------------------------------------------------------- #
# 3. 分档位细粒度断言（定位问题用）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("level", list(LEVELS))
def test_level_group_accuracy(classifier: RequirementClassifier,
                              classification_cases: list[dict], level: str) -> None:
    """各等级分组的判定必须全部正确。"""
    group_by_level = {"MUST": "must", "SHOULD": "should", "MAY": "may"}
    group = group_by_level.get(level)
    subset = [c for c in classification_cases if c.get("group") == group]
    assert subset, f"缺少 {level} 分组用例"

    wrong: list[tuple[str, str]] = []
    for case in subset:
        actual = _run_case(classifier, case["text"]).mandatory_level
        if actual != level:
            wrong.append((case["text"], actual))
    assert not wrong, f"{level} 组判定错误: {wrong}"


# --------------------------------------------------------------------------- #
# 4. 规则引擎的边界行为
# --------------------------------------------------------------------------- #
def test_llm_rule_conflict_marks_review(classifier: RequirementClassifier) -> None:
    """LLM 候选与规则判定不一致 → 打标 level_conflict 并取较高等级。"""
    req = RequirementPoint(
        req_id="T-100",
        source_text="可以采用云原生部署方式",     # 规则判定 = MAY
        mandatory_level="MUST",                  # LLM 候选 = MUST
    )
    classifier.classify([req])

    assert req.level_conflict is True
    assert req.needs_review is True
    assert req.review_reason and req.review_reason.startswith("level_conflict")
    assert req.mandatory_level == "MUST"          # highest 策略


def test_classify_is_idempotent(classifier: RequirementClassifier) -> None:
    """重复 classify 不得制造假冲突。"""
    req = RequirementPoint(req_id="T-101", source_text="系统应支持多租户管理", mandatory_level="SHOULD")
    classifier.classify([req])
    first_level, first_reason = req.mandatory_level, req.review_reason

    classifier.classify([req])
    assert req.mandatory_level == first_level
    assert req.review_reason == first_reason
    assert req.level_conflict is False


def test_strategy_mapping_from_config(classifier: RequirementClassifier) -> None:
    """响应策略由 config.yaml 顶层 strategy_rules 驱动。"""
    cases = [
        ("系统可用性不低于99.9%", "exceed"),                   # has_numeric
        ("投标人须具备ISO27001认证", "case_study"),             # category=资质要求
        ("系统应采用微服务架构设计", "architecture"),           # source_text 含 架构/设计
        ("需要提供培训服务", "direct"),                         # 默认
    ]
    for text, expected in cases:
        req = RequirementPoint(req_id="T-200", source_text=text, mandatory_level="",
                               category="资质要求" if expected == "case_study" else "其他")
        classifier.classify([req])
        assert req.response_strategy == expected, f"{text!r} 期望 {expected}，实际 {req.response_strategy}"


def test_empty_and_whitespace_text(classifier: RequirementClassifier) -> None:
    """空文本 → 无命中 → 默认等级 + 复核。"""
    req = RequirementPoint(req_id="T-201", source_text="   ", mandatory_level="")
    classifier.classify([req])
    assert req.mandatory_level == classifier.default_level
    assert req.needs_review is True


def test_review_when_all_no_hit_are_marked(classifier: RequirementClassifier,
                                           classification_cases: list[dict]) -> None:
    """所有「无命中」用例都必须被标记复核（硬门禁的数据基础）。"""
    no_hit = [c for c in classification_cases if c.get("group") == "no_hit"]
    assert no_hit
    for case in no_hit:
        req = _run_case(classifier, case["text"])
        assert req.needs_review is True, f"未标记复核: {case['text']!r}"
        assert req.review_reason


def test_normalization(classifier: RequirementClassifier) -> None:
    """全角/繁体归一化后仍能正确判定。"""
    assert _run_case(classifier, "系統應支持多租戶管理").mandatory_level == "SHOULD"
    assert _run_case(classifier, "投标人必须提供方案").mandatory_level == "MUST"
    assert _run_case(classifier, "投标人必須提供方案").mandatory_level == "MUST"

# --------------------------------------------------------------------------- #
# 命中关键词回填（FR-041，关键词透明度；对标智标/易标/OpenCheck 的关键词能力）
#   专家复核最常问"这条为什么被判 MUST、命中了哪个词"——只回等级不回命中词，
#   复核只能凭感觉。规则引擎必须把实际命中的词写回需求点。
# --------------------------------------------------------------------------- #
def test_matched_keywords_filled_on_hit(classifier: RequirementClassifier) -> None:
    """命中即回填：裁决词排第一。"""
    req = _run_case(classifier, "系统必须支持不少于1000个并发用户访问。")

    assert req.mandatory_keywords, "命中关键词必须落库（前端要展示'为什么判 MUST'）"
    assert req.mandatory_keywords[0] in ("必须", "不少于")   # 长词优先裁决
    assert req.mandatory_level == "MUST"


def test_matched_keywords_include_all_levels(classifier: RequirementClassifier) -> None:
    """多等级命中都要收集（多等级命中本身就是复核需要看到的信息）。"""
    req = _run_case(classifier, "系统必须稳定运行，建议保留操作日志。")

    assert "必须" in req.mandatory_keywords
    assert "建议" in req.mandatory_keywords


def test_matched_keywords_merge_llm_candidates(classifier: RequirementClassifier) -> None:
    """LLM 提取阶段给出的关键词不丢（合并去重，规则命中排前）。"""
    req = RequirementPoint(req_id="T-001", source_text="系统必须支持多租户管理。",
                           mandatory_keywords=["LLM给出的词"])
    classifier.classify([req])

    assert "LLM给出的词" in req.mandatory_keywords
    assert "必须" == req.mandatory_keywords[0]
    assert req.mandatory_keywords.count("必须") == 1


def test_no_hit_keeps_keywords_empty(classifier: RequirementClassifier) -> None:
    """无命中不造假数据。"""
    req = _run_case(classifier, "该项目建设内容涵盖数据治理等相关工作。")

    assert req.mandatory_keywords == []
    assert req.needs_review is True                     # no_keyword_hit 强制复核


def test_intercepted_words_not_counted(classifier: RequirementClassifier) -> None:
    """拦截词内部的"须/应/可"不是有效命中，不得计入关键词。"""
    req = _run_case(classifier, "投标须知：本项目支持联合体投标。")

    for word in ("须", "可"):
        assert word not in req.mandatory_keywords, f"{word} 落在拦截词内部，不应计入"


def test_find_all_matches_groups_by_level(classifier: RequirementClassifier) -> None:
    """find_all_matches 按等级分组、长度降序。"""
    matches = classifier.find_all_matches("投标人必须具备资质，并应当提供业绩证明。")

    assert "必须" in matches.get("MUST", [])
    assert "应当" in matches.get("MUST", [])
    assert all(isinstance(v, list) for v in matches.values())
