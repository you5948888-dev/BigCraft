"""格式检查（FR-022）与暗标自查（FR-040）测试。

**0 误报锚点**：用 ``DocxExporter`` 生成的文档回读，FormatChecker 必须全项通过——
这正是 D45"生成与校验共用同一期望"的机器证明。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.checker.dark_bid_checker import DarkBidChecker
from src.checker.format_checker import FormatChecker
from src.models.proposal import BidSection
from src.output.docx_exporter import DocxExporter


@pytest.fixture()
def sections() -> list[BidSection]:
    return [
        BidSection(section_id="S001", title="总体技术方案", level=1,
                   content="本项目采用分层架构设计，支持横向扩展与灰度发布。"),
        BidSection(section_id="S002", title="性能保障措施", level=2,
                   content="系统支持不少于 1000 并发用户，核心接口响应时间不超过 3 秒。"),
    ]


@pytest.fixture()
def exported_docx(config, sections, tmp_path: Path) -> Path:
    path = tmp_path / "format_check.docx"
    DocxExporter(config).export(
        sections=sections, project_name="格式检查项目",
        output_path=path, subtitle="投标技术文件")
    return path


# --------------------------------------------------------------------------- #
# FR-022 格式检查：生成的文档回读必须全项通过（D45）
# --------------------------------------------------------------------------- #
def test_exported_docx_passes_all_format_items(config, exported_docx: Path) -> None:
    report = FormatChecker(config).check(exported_docx)

    failures = [f"{i.item}: 期望 {i.expected} 实际 {i.actual}"
                for i in report.failures]
    assert report.passed, f"格式不符项：{failures}"
    items = {i.item for i in report.items}
    assert {"页边距-上", "页边距-左", "正文字体", "正文字号", "正文行距",
            "自动目录（TOC）", "页脚页码（PAGE 域）", "标题层级（Heading 样式）"} <= items


def test_format_checker_reports_missing_file(config, tmp_path: Path) -> None:
    report = FormatChecker(config).check(tmp_path / "not_exist.docx")

    assert not report.passed
    assert report.items[0].actual == "文件不存在"


def test_format_checker_detects_wrong_margins(config, sections, tmp_path: Path) -> None:
    """人为改坏页边距 → 必须被发现（检查器不是摆设）。"""
    from docx import Document
    from docx.shared import Cm

    path = tmp_path / "bad_margin.docx"
    DocxExporter(config).export(sections=sections, project_name="P",
                                output_path=path, subtitle="投标技术文件")
    doc = Document(str(path))
    doc.sections[0].left_margin = Cm(1.0)              # 期望 3.0cm
    doc.save(str(path))

    report = FormatChecker(config).check(path)

    assert not report.passed
    assert any(i.item == "页边距-左" and not i.passed for i in report.items)


# --------------------------------------------------------------------------- #
# FR-040 暗标自查：四层探测
# --------------------------------------------------------------------------- #
COMPANY = "某某科技股份有限公司"


def _make_docx(tmp_path: Path, name: str, *, body: str = "本项目采用分层架构设计。",
               author: str = "", hidden_run: str | None = None,
               with_image: bool = False) -> Path:
    import io

    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    doc.add_paragraph(body)
    if hidden_run:
        paragraph = doc.add_paragraph()
        run = paragraph.add_run(hidden_run)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)     # 白字
        run.font.size = Pt(9)
    if author:
        doc.core_properties.author = author
    if with_image:
        # 1x1 像素 PNG（最小图片，只为让文档带一张图）
        from docx.shared import Cm as _Cm

        png = io.BytesIO(bytes.fromhex(
            "89504e470d0a1a0a0000000d494844520000000100000001080600000"
            "01f15c4890000000d4944415478da63fcffff3f030005fe02fea72d1"
            "e480000000049454e44ae426082"))
        doc.add_picture(png, width=_Cm(1))
    path = tmp_path / name
    doc.save(str(path))
    return path


def test_dark_bid_clean_document_passes(tmp_path: Path) -> None:
    path = _make_docx(tmp_path, "clean.docx", author="")

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    assert report.passed, [f.message for f in report.findings]


def test_dark_bid_detects_company_name_in_body(tmp_path: Path) -> None:
    path = _make_docx(tmp_path, "name.docx",
                      body=f"本方案由{COMPANY}精心编制。")

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    finding = next(f for f in report.findings if f.layer == "company_name")
    assert finding.severity == "critical"
    assert COMPANY in finding.evidence
    assert finding.suggestion


def test_dark_bid_detects_author_metadata(tmp_path: Path) -> None:
    path = _make_docx(tmp_path, "meta.docx", author=COMPANY)

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    assert any(f.layer == "metadata" and f.severity == "critical"
               for f in report.findings)


def test_dark_bid_flags_author_without_match_as_info(tmp_path: Path) -> None:
    """作者名不含公司名 → 只提示人工确认（info，不吓人）。"""
    path = _make_docx(tmp_path, "meta2.docx", author="张三")

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    meta = [f for f in report.findings if f.layer == "metadata"]
    assert meta and all(f.severity == "info" for f in meta)


def test_dark_bid_detects_white_hidden_text(tmp_path: Path) -> None:
    path = _make_docx(tmp_path, "hidden.docx", hidden_run="内部底价 90 万元")

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    finding = next(f for f in report.findings if f.layer == "hidden_text")
    assert finding.severity == "critical"
    assert "白色" in finding.message


def test_dark_bid_counts_images_and_requires_manual_review(tmp_path: Path) -> None:
    path = _make_docx(tmp_path, "image.docx", with_image=True)

    report = DarkBidChecker().check(path, company_names=[COMPANY])

    assert report.stats.get("image_count", 0) >= 1
    images = [f for f in report.findings if f.layer == "images"]
    assert images and images[0].severity == "warning"
    assert "人工核对" in images[0].message


def test_dark_bid_missing_file_reports_warning(tmp_path: Path) -> None:
    report = DarkBidChecker().check(tmp_path / "nope.docx", company_names=[COMPANY])

    assert report.findings and report.findings[0].layer == "metadata"
