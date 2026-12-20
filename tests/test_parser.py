"""文档解析层测试（FR-001）。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.config import ParserConfig, get_config
from src.parser.document_standardizer import DocumentStandardizer
from src.parser.mineru_parser import MinerUAPIParser


# --------------------------------------------------------------------------- #
# DocumentStandardizer
# --------------------------------------------------------------------------- #
def test_standardize_builds_blocks(sample_document) -> None:
    """content_list → DocumentBlock 序列。"""
    assert sample_document.total_blocks == 11
    assert sample_document.total_pages == 5
    assert all(block.block_id.startswith("B-") for block in sample_document.blocks)


def test_standardize_block_types(sample_document) -> None:
    """保持 type 标签与表格 HTML。"""
    types = {block.block_type for block in sample_document.blocks}
    assert {"title", "text", "table"} <= types

    table = sample_document.table_blocks()[0]
    assert table.table_html and "<table>" in table.table_html


def test_standardize_heading_path(sample_document) -> None:
    """章节路径随标题层级更新。"""
    by_text = {b.content: b for b in sample_document.blocks}

    assert by_text["投标文件必须在2026年10月1日9:00前递交。"].heading_path == ["第一章 投标须知"]
    assert by_text["系统应支持多租户管理。"].heading_path == ["第二章 技术要求"]
    assert by_text["系统架构采用分层设计。"].heading_path == ["第二章 技术要求", "2.1 性能要求"]


def test_standardize_heading_tree(sample_document) -> None:
    """章节树按层级嵌套。"""
    tree = sample_document.heading_tree
    titles = [child["title"] for child in tree["children"]]
    assert "第一章 投标须知" in titles
    assert "第二章 技术要求" in titles

    chapter2 = next(c for c in tree["children"] if c["title"] == "第二章 技术要求")
    assert [c["title"] for c in chapter2["children"]] == ["2.1 性能要求"]


def test_standardize_project_info(sample_document) -> None:
    """自动提取项目名称 / 招标编号。"""
    info = sample_document.project_info
    assert info.get("project_name") == "智慧城市数据中台建设项目"
    assert info.get("project_code") == "SZ-2026-001"


# --------------------------------------------------------------------------- #
# 标题推断与混块切分（FR-018，实证 #18：真实文档 97 块中标题块 = 0）
# --------------------------------------------------------------------------- #
def _standardize(content_list: list[dict]):
    return DocumentStandardizer().standardize({"content_list": content_list}, "t.pdf")


def test_infer_title_splits_mixed_block() -> None:
    """首行是标题、其余是正文 → 切成标题块 + 正文块，正文一字不丢。"""
    doc = _standardize([{
        "type": "text", "page_idx": 3,
        "text": "3.2.2 范围与内容的数据分析头及应用\n本项目需要统一设计采集、治理与分析。",
    }])

    titles = doc.title_blocks()
    assert [t.content for t in titles] == ["3.2.2 范围与内容的数据分析头及应用"]
    body = [b for b in doc.blocks if b.block_type == "text"]
    assert body[0].content == "本项目需要统一设计采集、治理与分析。"
    assert body[0].heading_path == ["3.2.2 范围与内容的数据分析头及应用"]
    assert body[0].page_number == 3                      # 页码与顺序保留


def test_infer_title_keeps_multiline_body() -> None:
    """多行正文的换行结构必须保留（曾被逐字拆行，见修复记录）。"""
    doc = _standardize([{
        "type": "text", "page_idx": 5,
        "text": "5.1 服务要求\n第一行要求\n第二行要求",
    }])
    body = [b for b in doc.blocks if b.block_type == "text"][0]
    assert body.content == "第一行要求\n第二行要求"


@pytest.mark.parametrize("text", [
    "5.7.1 投标人必须提供以下材料：\n（1）营业执照副本；",   # 带编号的"要求句"，不是标题
    "系统必须支持不少于1000个并发用户访问。",                 # 以句末标点结尾 → 正文
    "2026年10月1日9:00前递交投标文件。",                      # 年份数字不是编号
])
def test_infer_title_rejects_requirement_sentences(text: str) -> None:
    """标题误判比漏判危害更大（污染章节路径）——这些都不应被当成标题。"""
    doc = _standardize([{"type": "text", "page_idx": 1, "text": text}])
    assert doc.title_blocks() == []


def test_infer_title_recognises_known_section_name() -> None:
    """无编号的常见章节名也要识别（如"技术要求"）。"""
    doc = _standardize([{"type": "text", "page_idx": 2, "text": "技术要求"}])
    assert [t.content for t in doc.title_blocks()] == ["技术要求"]


def test_infer_title_builds_nested_heading_tree() -> None:
    """层级重建：章 → 节 → 需求，路径逐级携带。"""
    doc = _standardize([
        {"type": "text", "page_idx": 0, "text": "第二章 技术要求\n正文A"},
        {"type": "text", "page_idx": 1, "text": "2.1 性能要求\n正文B"},
        {"type": "text", "page_idx": 2, "text": "（一）并发指标\n正文C"},
    ])
    by_text = {b.content: b for b in doc.blocks}
    assert by_text["正文A"].heading_path == ["第二章 技术要求"]
    assert by_text["正文B"].heading_path == ["第二章 技术要求", "2.1 性能要求"]
    assert by_text["正文C"].heading_path == ["第二章 技术要求", "2.1 性能要求", "（一）并发指标"]


def test_infer_title_does_not_touch_tables() -> None:
    """表格块不参与标题切分（防止把表内数字当编号）。"""
    doc = _standardize([{
        "type": "table", "page_idx": 1,
        "table_body": "<table><tr><td>1 评分项</td></tr></table>",
    }])
    assert doc.title_blocks() == []
    assert doc.table_blocks()


def test_infer_title_markdown_heading() -> None:
    """MinerU 以 Markdown 标题给出时（``## xxx``）同样识别为标题。"""
    doc = _standardize([{"type": "text", "page_idx": 1, "text": "## 投标人须知\n正文内容"}])
    titles = doc.title_blocks()
    assert [t.content for t in titles] == ["投标人须知"]
    assert "正文内容" in [b.content for b in doc.blocks]


def test_renumbered_block_ids_are_unique() -> None:
    """切分后块 ID 必须唯一（落库是主键）。"""
    doc = _standardize([
        {"type": "text", "page_idx": 0, "text": "1.1 甲\n正文甲"},
        {"type": "text", "page_idx": 1, "text": "1.2 乙\n正文乙"},
    ])
    ids = [b.block_id for b in doc.blocks]
    assert len(ids) == len(set(ids))
    assert ids == [f"B-{i:04d}" for i in range(len(ids))]


def test_standardize_empty_content_list() -> None:
    """空输入不报错。"""
    doc = DocumentStandardizer().standardize({"content_list": []}, "empty.pdf")
    assert doc.total_blocks == 0
    assert doc.heading_tree.get("children") == []


# --------------------------------------------------------------------------- #
# MinerUAPIParser（仅校验本地文件校验逻辑，不发起网络请求）
# --------------------------------------------------------------------------- #
def test_parser_raises_on_missing_file() -> None:
    parser = MinerUAPIParser(get_config().parser, api_key="k", base_url="http://x")
    with pytest.raises(FileNotFoundError):
        parser.parse(Path("不存在的文件.pdf"))


def test_parser_rejects_unsupported_suffix(tmp_path: Path) -> None:
    bad = tmp_path / "a.wps"
    bad.write_text("x", encoding="utf-8")
    parser = MinerUAPIParser(get_config().parser, api_key="k", base_url="http://x")
    with pytest.raises(ValueError, match="不支持的文件格式"):
        parser.parse(bad)


def test_parser_rejects_oversize_file(tmp_path: Path, config) -> None:
    """超过大小限制的文件应在本地即被拒绝（不发起网络请求）。"""
    big = tmp_path / "big.pdf"
    big.write_bytes(b"0" * 1024)

    strict = ParserConfig(**{**config.parser.__dict__, "max_file_size_mb": 0})
    parser = MinerUAPIParser(strict, api_key="k", base_url="http://x")
    with pytest.raises(ValueError, match="文件过大"):
        parser.parse(big)


def test_parser_requires_api_key(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    parser = MinerUAPIParser(get_config().parser, api_key="", base_url="")
    with pytest.raises(Exception, match="MINERU_API_KEY"):
        parser.parse(pdf)


# --------------------------------------------------------------------------- #
# MinerUAPIParser · 官方 v4 批量协议（httpx.MockTransport，离线）
# --------------------------------------------------------------------------- #
import io          # noqa: E402
import json        # noqa: E402
import zipfile     # noqa: E402

import httpx       # noqa: E402

BASE = "https://mineru.test"
UPLOAD_URL = "https://presigned.test/upload"
ZIP_URL = "https://result.test/x.zip"

BATCH_ID = "batch-001"


def _build_result_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "# 第一章 投标须知\n必须响应全部条款")
        zf.writestr("content_list.json", json.dumps(
            [{"type": "title", "text": "第一章 投标须知", "page_idx": 0},
             {"type": "text", "text": "必须响应全部条款", "page_idx": 0}],
            ensure_ascii=False))
        zf.writestr("images/p0.jpg", b"\xff\xd8fake")
        zf.writestr("layout.json", "{}")
    return buf.getvalue()


def _make_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "招标文件.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    return pdf


def _handler_factory(states: list[str]):
    """按轮询次序返回状态的假服务端。"""
    calls = {"poll": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v4/file-urls/batch":
            body = json.loads(request.content)
            assert body["model_version"] in ("vlm", "pipeline")
            assert body["files"][0]["name"].endswith(".pdf")
            assert request.headers["Authorization"] == "Bearer test-key"
            return httpx.Response(200, json={
                "code": 0, "data": {"batch_id": BATCH_ID, "file_urls": [UPLOAD_URL]}})

        if request.method == "PUT" and request.url.host == "presigned.test":
            # 预签名 URL：官方要求不得携带 Authorization 头
            assert "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200)

        if request.method == "GET" and "/extract-results/batch/" in request.url.path:
            state = states[min(calls["poll"], len(states) - 1)]
            calls["poll"] += 1
            item = {"file_name": "招标文件.pdf", "state": state}
            if state == "done":
                item["full_zip_url"] = ZIP_URL
            if state == "failed":
                item["err_msg"] = "文件损坏"
            return httpx.Response(200, json={
                "code": 0, "data": {"extract_result": [item]}})

        if request.method == "GET" and request.url.host == "result.test":
            return httpx.Response(200, content=_build_result_zip())

        return httpx.Response(404, json={"detail": "unexpected " + request.url.path})

    return handler


def _parser(states: list[str], **overrides) -> MinerUAPIParser:
    kwargs = {"timeout": 10, "poll_interval_sec": 0}
    kwargs.update(overrides)
    cfg = replace(get_config().parser, **kwargs)
    transport = httpx.MockTransport(_handler_factory(states))
    return MinerUAPIParser(cfg, api_key="test-key", base_url=BASE, transport=transport)


def test_parser_official_protocol_happy_path(tmp_path: Path) -> None:
    """申请链接 → PUT 上传 → 轮询 → 下载 zip → 结构化结果。"""
    result = _parser(["running", "done"]).parse(_make_pdf(tmp_path))

    assert result["task_id"] == BATCH_ID
    assert result["markdown"].startswith("# 第一章")
    assert result["content_list"][0]["type"] == "title"
    assert result["images"]["p0.jpg"] == b"\xff\xd8fake"
    assert result["metadata"]["file_name"] == "招标文件.pdf"
    assert result["metadata"]["model_version"] in ("vlm", "pipeline")


def test_parser_polls_until_done(tmp_path: Path) -> None:
    """running/pending 等中间态持续轮询，不提前返回。"""
    result = _parser(["pending", "running", "running", "done"]).parse(_make_pdf(tmp_path))
    assert result["task_id"] == BATCH_ID


def test_parser_failed_state_raises_with_err_msg(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="文件损坏"):
        _parser(["failed"]).parse(_make_pdf(tmp_path))


def test_parser_business_code_error(tmp_path: Path) -> None:
    """业务码非 0（如 Token 错误 A0202）时明确报错。"""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "A0202", "msg": "token错误"})

    cfg = replace(get_config().parser, timeout=5, poll_interval_sec=0)
    parser = MinerUAPIParser(cfg, api_key="bad", base_url=BASE,
                             transport=httpx.MockTransport(handler))
    with pytest.raises(Exception, match="A0202"):
        parser.parse(_make_pdf(tmp_path))


def test_parser_upload_failure(tmp_path: Path) -> None:
    """预签名上传失败（HTTP 500）时报错。"""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={
                "code": 0, "data": {"batch_id": BATCH_ID, "file_urls": [UPLOAD_URL]}})
        return httpx.Response(500, text="boom")

    cfg = replace(get_config().parser, timeout=5, poll_interval_sec=0)
    parser = MinerUAPIParser(cfg, api_key="k", base_url=BASE,
                             transport=httpx.MockTransport(handler))
    with pytest.raises(Exception, match="上传文件失败"):
        parser.parse(_make_pdf(tmp_path))


def test_parser_timeout_when_never_done(tmp_path: Path) -> None:
    """一直 pending 且超时归零 → TimeoutError。"""
    with pytest.raises(TimeoutError):
        _parser(["pending"], timeout=0).parse(_make_pdf(tmp_path))


def test_parser_result_zip_missing_content(tmp_path: Path) -> None:
    """压缩包缺 full.md / content_list.json 时报错。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("layout.json", "{}")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={
                "code": 0, "data": {"batch_id": BATCH_ID, "file_urls": [UPLOAD_URL]}})
        if request.method == "PUT":
            return httpx.Response(200)
        if "extract-results" in request.url.path:
            return httpx.Response(200, json={"code": 0, "data": {
                "extract_result": [{"state": "done", "full_zip_url": ZIP_URL}]}})
        return httpx.Response(200, content=buf.getvalue())

    cfg = replace(get_config().parser, timeout=5, poll_interval_sec=0)
    parser = MinerUAPIParser(cfg, api_key="k", base_url=BASE,
                             transport=httpx.MockTransport(handler))
    with pytest.raises(Exception, match="未找到"):
        parser.parse(_make_pdf(tmp_path))
