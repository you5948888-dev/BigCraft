"""知识管理模块测试（模块 M05）。

说明：本文件刻意**不实例化 Chroma Collection**（避免测试期下载 embedding 模型、
保证离线可运行）。Chroma 相关集成验证放在部署后的冒烟环节。
此处覆盖：知识库常量、智能选库路由、RAG 检索与拼接、导入器文本化、KB 文档模型。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.knowledge import KB_IDS, KB_NAMES, KnowledgeManager, RAGRetriever, RetrievedChunk
from src.knowledge.ingestion import DIR_TO_KB, KnowledgeIngestor
from src.knowledge.knowledge_manager import SMART_ROUTING


# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
def test_six_knowledge_bases() -> None:
    assert len(KB_IDS) == 6
    assert set(KB_IDS) == {"company", "project", "industry", "template", "material", "rule"}
    assert set(KB_NAMES) == set(KB_IDS)


def test_dir_to_kb_mapping_matches_kb_ids() -> None:
    assert set(DIR_TO_KB.values()) <= set(KB_IDS)


def test_knowledge_dir_layout_exists() -> None:
    from src.config import PROJECT_ROOT

    base = PROJECT_ROOT / "knowledge_base"
    assert base.exists()
    for sub in ("company", "rule", "template"):
        assert (base / sub).is_dir()


# --------------------------------------------------------------------------- #
# 智能选库路由（纯函数，不触网）
# --------------------------------------------------------------------------- #
def test_smart_routing_table_shape() -> None:
    for keywords, kb_ids in SMART_ROUTING:
        assert keywords and kb_ids
        assert set(kb_ids) <= set(KB_IDS)


@pytest.mark.parametrize("query,expected", [
    ("技术架构设计", {"project", "material"}),
    ("等保三级 加密", {"industry"}),
    ("项目实施进度管理", {"project", "template"}),
    ("公司资质与项目案例", {"company"}),
])
def test_route_by_keyword(query: str, expected: set) -> None:
    plan = KnowledgeManager.route(query)
    assert set(plan) == expected


def test_route_default_all_kbs() -> None:
    plan = KnowledgeManager.route("随便问点什么内容")
    assert set(plan) == set(KB_IDS)


def test_route_context_participates() -> None:
    """上下文关键词也参与选库。"""
    plan = KnowledgeManager.route("请提供参考", context="安全 等保")
    assert "industry" in plan


# --------------------------------------------------------------------------- #
# RetrievedChunk
# --------------------------------------------------------------------------- #
def test_retrieved_chunk_score() -> None:
    assert RetrievedChunk("company", "x", distance=0.2).score == 0.8
    assert RetrievedChunk("company", "x", distance=None).score is None


# --------------------------------------------------------------------------- #
# RAGRetriever（用替身 KM，不触网）
# --------------------------------------------------------------------------- #
class _StubKnowledgeManager:
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls: list[tuple] = []

    def search_across(self, kb_ids, query, top_k=5):
        self.calls.append(("across", tuple(kb_ids), query))
        return list(self._chunks)

    def smart_search(self, query, context="", top_k=5):
        self.calls.append(("smart", query, context))
        return list(self._chunks)


def test_rag_retrieve_concatenates(config) -> None:
    chunks = [
        RetrievedChunk("company", "公司具备ISO27001认证", {"source_file": "q.json"}, 0.1),
        RetrievedChunk("material", "采用Redis Cluster缓存", {"source_file": "m.txt"}, 0.2),
    ]
    retriever = RAGRetriever(config, _StubKnowledgeManager(chunks))
    text = retriever.retrieve("技术架构")

    assert "ISO27001" in text
    assert "Redis Cluster" in text
    assert "---" in text


def test_rag_retrieve_applies_threshold(config) -> None:
    """低于相似度阈值的结果被过滤（阈值 0.65 → distance > 0.35 被剔除）。"""
    chunks = [
        RetrievedChunk("company", "高相关", {}, 0.05),
        RetrievedChunk("company", "低相关", {}, 0.95),
    ]
    retriever = RAGRetriever(config, _StubKnowledgeManager(chunks))
    kept = retriever.retrieve_chunks("查询")

    assert [c.content for c in kept] == ["高相关"]


def test_rag_retrieve_empty_placeholder(config) -> None:
    retriever = RAGRetriever(config, _StubKnowledgeManager([]))
    assert "无可用参考内容" in retriever.retrieve("任意查询")


def test_rag_uses_explicit_kb_ids(config) -> None:
    stub = _StubKnowledgeManager([RetrievedChunk("company", "内容", {}, 0.1)])
    RAGRetriever(config, stub).retrieve_chunks("q", kb_ids=["company"])
    assert stub.calls[0][0] == "across"


def test_rag_uses_smart_search_by_default(config) -> None:
    stub = _StubKnowledgeManager([RetrievedChunk("company", "内容", {}, 0.1)])
    RAGRetriever(config, stub).retrieve_chunks("q")
    assert stub.calls[0][0] == "smart"


def test_rag_truncates_long_content(config) -> None:
    from src.knowledge.rag_retriever import MAX_ITEM_CHARS

    long_text = "长" * (MAX_ITEM_CHARS + 500)
    stub = _StubKnowledgeManager([RetrievedChunk("material", long_text, {}, 0.1)])
    text = RAGRetriever(config, stub).retrieve("q")

    assert len(text) < len(long_text)


# --------------------------------------------------------------------------- #
# KnowledgeIngestor（仅测不触网的纯函数与非向量分支）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("record,expected_parts", [
    ({"name": "ISO27001", "subtype": "qualification"}, ["name：ISO27001", "subtype：qualification"]),
    ({"tags": ["a", "b"]}, ["tags：a、b"]),
    ({"meta": {"k": "v"}}, ["meta：k:v"]),
    ({"_example": True, "name": "x"}, ["name：x"]),          # 下划线开头字段被忽略
])
def test_record_to_text(record: dict, expected_parts: list) -> None:
    text = KnowledgeIngestor._record_to_text(record)
    for part in expected_parts:
        assert part in text


def test_record_to_text_skips_empty_values() -> None:
    assert KnowledgeIngestor._record_to_text({"a": "", "b": None, "c": []}) == ""


def test_ingest_file_rejects_missing_path(config, tmp_path: Path) -> None:
    ingestor = KnowledgeIngestor(config, _StubKnowledgeManager([]))
    with pytest.raises(FileNotFoundError):
        ingestor.ingest_file("company", tmp_path / "nope.json")


def test_ingest_unsupported_suffix_skipped(config, tmp_path: Path) -> None:
    bad = tmp_path / "a.bin"
    bad.write_bytes(b"x")
    ingestor = KnowledgeIngestor(config, _StubKnowledgeManager([]))
    assert ingestor.ingest_file("company", bad) == 0


# --------------------------------------------------------------------------- #
# 真实导入（用替身 KM 承接，验证解析与分片逻辑）
# --------------------------------------------------------------------------- #
class _RecordingKM:
    """记录 ingest 调用，不写向量库。"""

    def __init__(self):
        self.docs: dict[str, list[dict]] = {}

    def ingest(self, kb_id: str, documents: list[dict], batch_size: int = 100) -> int:
        self.docs.setdefault(kb_id, []).extend(documents)
        return len(documents)


def test_ingest_json_builds_documents(config, tmp_path: Path) -> None:
    payload = [
        {"id": "Q-001", "name": "ISO27001", "subtype": "qualification"},
        {"id": "Q-002", "name": "CMMI3", "subtype": "qualification"},
    ]
    path = tmp_path / "qualifications.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    km = _RecordingKM()
    count = KnowledgeIngestor(config, km).ingest_json_to_kb("company", path, doc_type="qualifications")

    assert count == 2
    docs = km.docs["company"]
    assert docs[0]["id"] == "company-qualifications-0000"
    assert "ISO27001" in docs[0]["text"]
    assert docs[0]["metadata"]["source_file"] == "qualifications.json"


def test_ingest_json_single_object(config, tmp_path: Path) -> None:
    path = tmp_path / "one.json"
    path.write_text(json.dumps({"name": "X"}, ensure_ascii=False), encoding="utf-8")

    km = _RecordingKM()
    assert KnowledgeIngestor(config, km).ingest_json_to_kb("company", path) == 1


def test_ingest_text_file_splits_by_size(config, tmp_path: Path) -> None:
    path = tmp_path / "long.txt"
    path.write_text("\n\n".join(["段落内容" * 50 for _ in range(10)]), encoding="utf-8")

    km = _RecordingKM()
    count = KnowledgeIngestor(config, km).ingest_text_file("material", path)

    assert count >= 2
    assert all(doc["metadata"]["chunk_index"] >= 0 for doc in km.docs["material"])


def test_ingest_real_rule_files(config) -> None:
    """导入仓库内真实的规则 JSON。"""
    km = _RecordingKM()
    count = KnowledgeIngestor(config, km).ingest_rules()

    assert count >= 3                     # 3 个规则文件各至少 1 条
    assert "rule" in km.docs


def test_ingest_real_company_files(config) -> None:
    km = _RecordingKM()
    count = KnowledgeIngestor(config, km).ingest_company_data()

    assert count >= 4                     # 4 个企业 JSON
    assert "company" in km.docs


def test_ingest_directory_skips_unsupported(config, tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps([{"name": "A"}]), encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"x")

    km = _RecordingKM()
    count = KnowledgeIngestor(config, km).ingest_directory("company", tmp_path)

    assert count == 1


# --------------------------------------------------------------------------- #
# 分块预览（上传 → 预览 → 确认入库；预览阶段严禁写库）
# --------------------------------------------------------------------------- #
def test_preview_file_does_not_write(config, tmp_path: Path) -> None:
    """预览只计算分块，绝不写入向量库与索引表。"""
    path = tmp_path / "案例.md"
    path.write_text("段落一" * 60 + "\n\n" + "段落二" * 60, encoding="utf-8")

    km = _RecordingKM()
    ingestor = KnowledgeIngestor(config, km)

    preview = ingestor.preview_file("project", path, doc_type="cases")

    assert preview["chunk_count"] >= 1
    assert preview["total_chars"] > 0
    assert preview["source_file"] == "案例.md"
    assert km.docs == {}                                  # 未写入向量库
    assert preview["chunks"][0]["序号"] == 1
    assert "内容预览" in preview["chunks"][0]


def test_preview_then_ingest_same_chunk_count(config, tmp_path: Path) -> None:
    """预览的分块数与确认入库后的条数一致（所见即所得）。"""
    path = tmp_path / "规则.txt"
    path.write_text("\n\n".join(["规则内容" * 40 for _ in range(4)]), encoding="utf-8")

    km = _RecordingKM()
    ingestor = KnowledgeIngestor(config, km)

    preview = ingestor.preview_file("rule", path)
    stored = ingestor.ingest_file("rule", path)

    assert stored == preview["chunk_count"] == len(km.docs["rule"])


def test_preview_json_chunks(config, tmp_path: Path) -> None:
    payload = [{"id": "Q-1", "name": "ISO27001"}, {"id": "Q-2", "name": "CMMI3"}]
    path = tmp_path / "q.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    preview = KnowledgeIngestor(config, _RecordingKM()).preview_file("company", path)
    assert preview["chunk_count"] == 2
    assert "ISO27001" in preview["chunks"][0]["内容预览"]


def test_preview_unsupported_suffix(config, tmp_path: Path) -> None:
    bad = tmp_path / "a.bin"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="不支持的文件格式"):
        KnowledgeIngestor(config, _RecordingKM()).preview_file("company", bad)


def test_build_documents_returns_none_for_unknown(config, tmp_path: Path) -> None:
    bad = tmp_path / "a.bin"
    bad.write_bytes(b"x")
    assert KnowledgeIngestor(config, _RecordingKM()).build_documents("company", bad) is None


def test_delete_by_source(config) -> None:
    """按来源删除：先查出 ids 再删除，返回删除条数。"""
    from src.knowledge.knowledge_manager import KnowledgeManager as KM

    deleted: dict = {}

    class _FakeCollection:
        def get(self, where=None):
            return {"ids": ["a-0000", "a-0001"]}

        def delete(self, ids=None):
            deleted["ids"] = ids

    km = KM(config)
    km._collections["company"] = _FakeCollection()

    assert km.count_by_source("company", "a.json") == 2
    assert km.delete_by_source("company", "a.json") == 2
    assert deleted["ids"] == ["a-0000", "a-0001"]


def test_ingest_all_defaults(config) -> None:
    """预置数据全量导入（幂等，返回各库条数）。"""
    km = _RecordingKM()
    result = KnowledgeIngestor(config, km).ingest_all_defaults()

    assert set(result) <= set(KB_IDS)
    assert result.get("company", 0) >= 4
    assert result.get("rule", 0) >= 3
    assert result.get("template", 0) >= 1


def test_embedding_openai_api_provider(config) -> None:
    """Q-10 修订：公司内网 bgem3（OpenAI 兼容 /v1）提供方。"""
    from dataclasses import replace

    embedding = replace(config.embedding, provider="openai_api",
                        api_base="http://host:50180/v1", api_key="k-test")
    km = KnowledgeManager(replace(config, embedding=embedding))
    fn = km._embedding_function()
    assert callable(fn)


def test_embedding_openai_api_missing_api_base(config) -> None:
    """未配置 EMBEDDING_API_BASE_URL 时跳过（不崩溃）。"""
    from dataclasses import replace

    embedding = replace(config.embedding, provider="openai_api", api_base="")
    km = KnowledgeManager(replace(config, embedding=embedding))
    assert km._embedding_function() is None


def test_embedding_skipped_when_model_not_local(config) -> None:
    """本地 provider 且 local_files_only=true、本地无模型时，直接跳过而不触发下载。"""
    from dataclasses import replace

    embedding = replace(config.embedding, provider="bge_m3",
                        model_name="__no_such_model__", local_files_only=True)
    km = KnowledgeManager(replace(config, embedding=embedding))
    assert km._embedding_function() is None


def test_embedding_disabled_provider(config) -> None:
    """未启用本地 embedding 提供方时返回 None（交由 Chroma 默认或上层处理）。"""
    from dataclasses import replace

    embedding = replace(config.embedding, provider="none")
    km = KnowledgeManager(replace(config, embedding=embedding))
    assert km._embedding_function() is None


def test_model_available_locally_for_existing_path(config, tmp_path: Path) -> None:
    assert KnowledgeManager._model_available_locally(str(tmp_path)) is True
    assert KnowledgeManager._model_available_locally("__definitely_missing__") is False


def test_collection_does_not_deadlock(config) -> None:
    """收集 Collection 时不得自锁挂起（回归：2026-09-13 事故）。

    ``collection()`` 持 ``_init_lock`` 期间会调用 ``self.client``（同样加锁），
    若锁不可重入则同线程死锁 → RAG 检索永久挂起。
    本用例用替身客户端在**独立线程内**调用，超时即判定为死锁。
    """
    import threading

    km = KnowledgeManager(config)

    class _FakeCollection:
        pass

    class _FakeClient:
        def get_or_create_collection(self, **_kwargs):
            return _FakeCollection()

    # 替换 chromadb 客户端构建（避免真实建库），保留锁逻辑用于复现嵌套加锁
    km._client = _FakeClient()
    km._embedding_function = lambda: None     # type: ignore[method-assign]

    done = threading.Event()
    holder: dict = {}

    def _call() -> None:
        holder["collection"] = km.collection("company")
        done.set()

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()

    assert done.wait(timeout=5), "collection() 挂起——_init_lock 不可重入（死锁）"
    assert isinstance(holder["collection"], _FakeCollection)


def test_init_lock_is_reentrant(config) -> None:
    """锁必须可重入（collection → client 存在嵌套加锁）。"""
    import threading

    km = KnowledgeManager(config)
    assert isinstance(km._init_lock, type(threading.RLock()))


def test_ingest_hashable_metadata_only(config, tmp_path: Path) -> None:
    """Chroma 只接受标量元数据，嵌套结构应被字符串化。"""
    from src.knowledge.knowledge_manager import KnowledgeManager as KM

    cleaned = KM._clean_metadata({"a": 1, "b": None, "c": ["x"], "d": {"k": "v"}})
    assert cleaned["a"] == 1
    assert "b" not in cleaned
    assert isinstance(cleaned["c"], str)
    assert isinstance(cleaned["d"], str)
