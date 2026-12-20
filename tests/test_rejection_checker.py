"""废标 8 维度检查测试（FR-023）。

**规则用例集先行（D43）**：`fixtures/rejection_rules_cases.yaml`（50 条）先于
RejectionChecker 实现编写——本测试让用例集 100% 通过，规则改动必须同步用例集。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.checker.rejection_checker import (
    DIMENSION_LABELS,
    DIMENSION_PATTERNS,
    RejectionChecker,
)
from src.models.proposal import BidSection
from src.models.requirement import LEVEL_MUST, RequirementPoint

CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "rejection_rules_cases.yaml"
CASES: list[dict] = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))["cases"]

TEXT_RULE_CASES = [c for c in CASES if c.get("kind", "text_rule") == "text_rule"]
RESPONSE_CASES = [c for c in CASES if c.get("kind") == "requirement_response"]


# --------------------------------------------------------------------------- #
# 用例集自身的完整性（D43 门禁的前提）
# --------------------------------------------------------------------------- #
def test_case_set_meets_minimum_and_is_unique() -> None:
    """≥40 条（D43）、ID 唯一、维度都在 8 维度内。"""
    assert len(CASES) >= 40, f"规则用例集不足 40 条（当前 {len(CASES)}）"

    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "用例 ID 重复"

    for case in CASES:
        dimension = case["dimension"]
        # clause_missing 是 MUST 驱动维度（无文本规则），仅用于 requirement_response 用例
        allowed = set(DIMENSION_PATTERNS) | {"clause_missing", ""}
        assert dimension in allowed, f"{case['id']}: 未知维度 {dimension}"
        if dimension == "clause_missing":
            assert case.get("kind") == "requirement_response"


def test_case_set_covers_all_dimensions() -> None:
    """8 维度（不含 clause_missing 的文本形态）都有正例。"""
    covered = {c["dimension"] for c in TEXT_RULE_CASES if c["dimension"]}
    assert set(DIMENSION_PATTERNS) <= covered


def test_case_set_has_false_positive_guards() -> None:
    """防误报用例（不命中任何维度）必须存在。"""
    misses = [c for c in TEXT_RULE_CASES if not c["expected_dimension"]]
    assert len(misses) >= 4, "缺少防误报用例"


# --------------------------------------------------------------------------- #
# 文本规则用例（参数化：用例集每条 = 一个测试）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", TEXT_RULE_CASES, ids=lambda c: c["id"])
def test_text_rule_case(case: dict) -> None:
    checker = RejectionChecker()
    hits = checker.classify_dimensions(case["text"])
    expected = case["expected_dimension"]

    if expected:
        assert expected in hits, \
            f"{case['id']} 期望命中「{DIMENSION_LABELS.get(expected)}」，实际命中 {hits}"
    else:
        assert not hits, \
            f"{case['id']} 防误报失败：不应命中任何维度，实际命中 {hits}"


# --------------------------------------------------------------------------- #
# MUST 驱动核验（条款缺失）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", RESPONSE_CASES, ids=lambda c: c["id"])
def test_requirement_response_case(case: dict) -> None:
    checker = RejectionChecker()
    req = RequirementPoint(req_id="P-REQ-001", source_text=case["req_text"],
                           mandatory_level=LEVEL_MUST)
    sections: list[BidSection] = []
    if case["response_text"]:
        sections = [BidSection(
            section_id="S001", title="响应章节", level=1,
            content=case["response_text"],
            responding_req_ids=["P-REQ-001"],
        )]

    report = checker.check([req], sections)
    missing = [f for f in report.findings if f.dimension == "clause_missing"]

    assert bool(missing) == case["expect_finding"], \
        f"{case['id']}: expect_finding={case['expect_finding']}，实际 findings={report.to_dict()}"


def test_missing_must_finding_has_location_and_suggestion(config) -> None:
    """条款缺失发现必须带定位（D38）与下一步建议（D41）。"""
    from src.analyzer.requirement_classifier import RequirementClassifier

    req = RequirementPoint(req_id="P-REQ-001",
                           source_text="系统必须支持不少于1000个并发用户访问。",
                           mandatory_level="MUST")
    RequirementClassifier(config).classify([req])          # 回填命中词/优先级

    report = RejectionChecker().check([req], [])
    assert len(report.critical_findings) == 1
    finding = report.critical_findings[0]
    assert finding.req_id == "P-REQ-001"
    assert finding.suggestion, "必须给出下一步建议（D41）"


def test_placeholder_and_non_must_are_skipped() -> None:
    """占位项与非 MUST 需求不参与废标核验（占位项由 ReviewGate 负责）。"""
    checker = RejectionChecker()
    reqs = [
        RequirementPoint(req_id="P-REQ-001", source_text="系统必须支持双机热备。",
                         mandatory_level="MUST", is_placeholder=True),
        RequirementPoint(req_id="P-REQ-002", source_text="系统应支持日志导出。",
                         mandatory_level="SHOULD"),
    ]

    report = checker.check(reqs, [])

    assert report.passed, "占位项与 SHOULD 需求不应产生条款缺失发现"


def test_dimension_matrix_counts_requirements() -> None:
    """维度归类按需求点计数（供前端展示"强制要求分布"）。"""
    checker = RejectionChecker()
    reqs = [
        RequirementPoint(req_id="P-REQ-001",
                         source_text="投标人须具备CMMI3级及以上认证。",
                         mandatory_level="MUST"),
        RequirementPoint(req_id="P-REQ-002",
                         source_text="投标函须加盖公章并签字。",
                         mandatory_level="MUST"),
    ]

    report = checker.check(reqs, [])

    assert report.dimension_matrix.get("qualification") == 1
    assert report.dimension_matrix.get("signature") == 1


def test_report_to_dict_shape() -> None:
    report = RejectionChecker().check(
        [RequirementPoint(req_id="P-REQ-001", source_text="系统必须支持双机热备。",
                          mandatory_level="MUST")],
        [])
    data = report.to_dict()

    assert data["passed"] is False
    assert data["critical"] == 1
    assert data["findings"][0]["dimension"] == "clause_missing"
