"""ReviewGate 硬门禁与"提取失败占位项"贯通测试。

背景（2026-09-14 真实事故）：
长文档某一分块的需求提取失败后，系统只打了 ERROR 日志便继续——
``failed_chunks`` 被算出后丢弃，门禁只数 ``needs_review=1``，
结果 **需求静默缺失仍可生成方案**。修复后：彻底失败的分块会生成
``is_placeholder=True`` 的占位需求点，既进入待复核队列触发硬门禁，
又不参与正文生成与合规检查。
"""

from __future__ import annotations

import pytest

from src.models.requirement import (
    REVIEW_EXTRACT_FAILED,
    REVIEW_EXTRACT_FALLBACK,
    RequirementPoint,
)


@pytest.fixture()
def pipeline(config, tmp_db):
    """注入临时库的 Pipeline（不初始化知识库，避免外部依赖）。"""
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


@pytest.fixture()
def project(pipeline) -> str:
    return pipeline.db.create_project("门禁测试项目", "gate.pdf")


def _placeholder(req_id: str = "") -> RequirementPoint:
    return RequirementPoint(
        req_id=req_id,
        source_text="[分块提取失败] CHUNK-0002：该块内容未能提取需求，请人工核对该分块原文并补录响应点。",
        description="CHUNK-0002 提取失败，务必人工核对原文",
        needs_review=True,
        review_reason=REVIEW_EXTRACT_FAILED,
        is_placeholder=True,
    )


def _normal(req_id: str) -> RequirementPoint:
    return RequirementPoint(req_id=req_id, source_text="系统应支持多租户管理。",
                            mandatory_level="SHOULD")


# --------------------------------------------------------------------------- #
def test_placeholder_blocks_generation(pipeline, project: str) -> None:
    """占位项（未复核）必须阻断生成——这是防静默漏检的最后一道闸。"""
    from src.pipeline import ReviewGateError

    pipeline.db.insert_requirements(project, [_placeholder(f"{project}-REQ-001")])

    with pytest.raises(ReviewGateError, match="待人工复核"):
        pipeline._check_review_gate(project)


def test_review_clears_gate(pipeline, project: str) -> None:
    """人工确认后门禁放行（占位项仍需人工处理过）。"""
    req_id = f"{project}-REQ-001"
    pipeline.db.insert_requirements(project, [_placeholder(req_id)])
    pipeline.review_requirement(req_id, "SHOULD")

    pipeline._check_review_gate(project)              # 不抛异常即通过


def test_gate_disabled_by_config_allows_generation(config, tmp_db, project) -> None:
    """显式关闭门禁时跳过检查（保留应急通道，但属于明知风险的操作）。"""
    from dataclasses import replace

    from src.pipeline import BidWritingPipeline

    review_gate = replace(config.requirement_classification.review_gate, enabled=False)
    rc = replace(config.requirement_classification, review_gate=review_gate)
    pipeline = BidWritingPipeline(config=replace(config, requirement_classification=rc),
                                  db_manager=tmp_db, ensure_knowledge_base=False)
    pipeline.db.insert_requirements(project, [_placeholder(f"{project}-REQ-001")])

    pipeline._check_review_gate(project)              # 关闭后放行


# --------------------------------------------------------------------------- #
# 占位项不进入正文生成与合规检查
# --------------------------------------------------------------------------- #
def test_placeholders_excluded_from_generation_input(pipeline, project: str) -> None:
    pipeline.db.insert_requirements(project, [
        _normal(f"{project}-REQ-001"),
        _placeholder(f"{project}-REQ-002"),
    ])

    all_reqs = pipeline.load_requirements(project)
    usable = pipeline.load_requirements(project, include_placeholders=False)

    assert len(all_reqs) == 2                         # 审核页能看到缺口
    assert [r.req_id for r in usable] == [f"{project}-REQ-001"]


def test_fallback_requirements_stay_visible(pipeline, project: str) -> None:
    """规则兜底项不是占位项：仍需参与生成（但必须先人工复核）。"""
    fallback = RequirementPoint(
        req_id=f"{project}-REQ-001",
        source_text="系统必须支持不少于1000个并发用户访问。",
        description="[规则兜底] 支持1000并发",
        needs_review=True,
        review_reason=REVIEW_EXTRACT_FALLBACK,
    )
    pipeline.db.insert_requirements(project, [fallback])

    assert len(pipeline.load_requirements(project, include_placeholders=False)) == 1
    assert pipeline.pending_reviews(project)          # 依然要求人工复核


def test_placeholder_flag_persisted(pipeline, project: str) -> None:
    """占位标记必须落库（否则重启后门禁语义丢失）。"""
    pipeline.db.insert_requirements(project, [_placeholder(f"{project}-REQ-001")])
    loaded = pipeline.load_requirements(project)[0]

    assert loaded.is_placeholder is True
    assert loaded.review_reason == REVIEW_EXTRACT_FAILED
    assert loaded.needs_review is True
