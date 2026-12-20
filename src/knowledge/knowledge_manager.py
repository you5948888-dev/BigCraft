"""知识库统一管理器（模块 M05）。

依据 docs/04 §5.1 与 D13：
- 6 个独立 Collection（企业/项目/行业/模板/素材/规则），**不合并为 1 个大库**；
- 提供导入、单库检索、跨库检索、智能选库检索与管理能力；
- 禁用 Chroma 内置默认 embedding（英文语料模型），优先使用 bge-m3 本地模型。
  TODO(待确认:Q-10)：Embedding 模型选型待项目负责人确认。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig

#: 6 个知识库 ID
KB_IDS: tuple[str, ...] = ("company", "project", "industry", "template", "material", "rule")

#: 知识库中文名
KB_NAMES: dict[str, str] = {
    "company": "企业知识库",
    "project": "项目案例库",
    "industry": "行业知识库",
    "template": "模板库",
    "material": "素材库",
    "rule": "规则库",
}

#: 智能选库规则：命中任一关键词 → 检索对应知识库
SMART_ROUTING: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("技术", "架构", "系统", "开发", "设计"), ("project", "material")),
    (("安全", "等保", "加密", "密码"), ("industry",)),
    (("实施", "进度", "管理", "培训"), ("project", "template")),
    (("资质", "案例", "业绩", "证书"), ("company",)),
)

#: 默认检索深度（未指定 top_k 时）
DEFAULT_TOP_K = 5


@dataclass
class RetrievedChunk:
    """检索命中的知识片段。"""

    kb_id: str
    content: str
    metadata: dict = field(default_factory=dict)
    distance: float | None = None

    @property
    def score(self) -> float | None:
        """相似度（1 - cosine 距离），越大越相关。"""
        return None if self.distance is None else round(1 - self.distance, 4)


def _apply_offline_env(local_files_only: bool) -> None:
    """把 ``local_files_only`` 落到 HuggingFace 的环境变量上（**幂等、只设不覆盖**）。

    2026-09-17 实测踩坑：配置写了 ``local_files_only: true``，但底层
    ``SentenceTransformer`` 仍会向 HuggingFace Hub 做一次 etag/HEAD 检查——
    在无外网或网络被拦的环境里会**长时间卡住**（``run.py kb-rebuild`` 挂住不动、CPU 不涨）。
    设置 ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE`` 后彻底离线，只读本地缓存/目录。
    """
    if not local_files_only:
        return
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def local_model_available(model_name: str) -> bool:
    """判断嵌入模型是否**已在本地**（本地路径 / HF 缓存），不联网。

    两种放法都支持（`embedding.model_name` 写对应值即可）：

    1. **本地目录**（推荐放仓库内 `models/<模型名>/`，便于离线打包迁移）——
       目录内应有 ``config.json`` / ``model.safetensors``（或 ``pytorch_model.bin``）/ ``tokenizer.json``；
    2. **HuggingFace 规范名**（如 ``BAAI/bge-base-zh-v1.5``）——已在 HF 缓存中即视为可用。

    用途：``embedding.local_files_only=true`` 时代码据此判断能否离线加载，
    避免在离线环境触发下载而长时间挂起（2026-09-13 事故教训）。
    """
    if Path(model_name).exists():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        return try_to_load_from_cache(model_name, "config.json") is not None
    except Exception:  # noqa: BLE001 - 无 huggingface_hub 时退化为目录猜测
        folder = "models--" + model_name.replace("/", "--")
        return (Path.home() / ".cache" / "huggingface" / "hub" / folder).exists()


class KnowledgeManager:
    """6 个知识库的统一入口。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        persist_dir = Path(config.knowledge.chroma_persist_dir)
        if not persist_dir.is_absolute():
            persist_dir = PROJECT_ROOT / persist_dir
        self.persist_dir = persist_dir
        self._client: Any | None = None
        self._collections: dict[str, Any] = {}
        # 并发生成时多线程同时检索：客户端/集合的惰性创建需互斥。
        # 注意必须是 RLock：collection() 持锁期间会调用 self.client（同样加锁），
        # 普通 Lock 会在同线程自锁 → 检索永久挂起（2026-09-13 事故，见 docs/15 实证 #10）。
        self._init_lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # 客户端与集合
    # ------------------------------------------------------------------ #
    @property
    def client(self) -> Any:
        if self._client is None:
            with self._init_lock:
                if self._client is None:          # 双检
                    import chromadb

                    self.persist_dir.mkdir(parents=True, exist_ok=True)
                    self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _embedding_function(self) -> Any | None:
        """构建 Embedding 函数。

        支持两种 provider：
        - ``openai_api``：OpenAI 兼容 /v1/embeddings 端点（当前为公司内网 bgem3，
          实测 dim=1024），数据不出内网；
        - ``bge_m3`` / ``sentence_transformers``：本地 sentence-transformers 加载。
          ``local_files_only=true``（默认）时若本地无模型则**直接跳过**，不触发联网下载。
        """
        provider = self.config.embedding.provider

        if provider == "openai_api":
            emb = self.config.embedding
            if not emb.api_base:
                logger.warning(
                    "embedding.provider=openai_api 但未配置 EMBEDDING_API_BASE_URL，"
                    "本次跳过语义向量检索。请在 .env 中配置后重试。"
                )
                return None
            try:
                from chromadb.utils import embedding_functions

                return embedding_functions.OpenAIEmbeddingFunction(
                    api_key=emb.api_key or "empty",
                    model_name=emb.model_name,
                    api_base=emb.api_base,
                )
            except Exception as exc:  # noqa: BLE001 - 初始化失败时降级
                logger.warning(
                    "OpenAI 兼容 embedding 初始化失败（{}），本次跳过语义向量检索。", exc
                )
                return None

        if provider not in ("bge_m3", "sentence_transformers"):
            return None

        model_name = self.config.embedding.model_name
        if self.config.embedding.local_files_only and not self._model_available_locally(model_name):
            logger.warning(
                "本地未找到 embedding 模型 {}，本次跳过语义向量检索（不触发下载）。"
                "请先下载模型，或将 config.yaml 的 embedding.local_files_only 置为 false。"
                "TODO(待确认:Q-10)",
                model_name,
            )
            return None

        try:
            from chromadb.utils import embedding_functions

            offline = bool(self.config.embedding.local_files_only)
            _apply_offline_env(offline)          # 见下方说明：不设会被 Hub 联网检查卡死
            try:
                return embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=model_name,
                    device=self.config.embedding.device,
                    local_files_only=offline,
                )
            except TypeError:                    # 老版本不接受该参数 → 仍靠环境变量离线
                return embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=model_name,
                    device=self.config.embedding.device,
                )
        except Exception as exc:  # noqa: BLE001 - 模型不可用时降级
            logger.warning(
                "embedding 模型 {} 加载失败（{}）。注意：降级后将使用英文语料的默认模型，"
                "中文检索效果会明显下降。TODO(待确认:Q-10)",
                model_name, exc,
            )
            return None

    @staticmethod
    def _model_available_locally(model_name: str) -> bool:
        """判断模型是否已存在于本地（本地路径或 HuggingFace 缓存）。"""
        return local_model_available(model_name)

    def collection(self, kb_id: str) -> Any:
        """获取（必要时创建）指定知识库的 Collection（并发安全）。"""
        if kb_id not in KB_IDS:
            raise ValueError(f"未知知识库: {kb_id}（合法值: {KB_IDS}）")
        if kb_id not in self._collections:
            with self._init_lock:                    # 双检：并发时只创建一次
                if kb_id not in self._collections:
                    self._collections[kb_id] = self.client.get_or_create_collection(
                        name=f"kb_{kb_id}",
                        embedding_function=self._embedding_function(),
                        metadata={"kb_id": kb_id, "name": KB_NAMES.get(kb_id, kb_id)},
                    )
        return self._collections[kb_id]

    # ------------------------------------------------------------------ #
    # 按来源删除 / 统计（知识库管理页使用）
    # ------------------------------------------------------------------ #
    def count_by_source(self, kb_id: str, source_file: str) -> int:
        """统计某来源文件在该库中的向量条目数。"""
        try:
            result = self.collection(kb_id).get(where={"source_file": source_file})
            return len(result.get("ids") or [])
        except Exception as exc:  # noqa: BLE001 - 查询失败按 0 处理
            logger.warning("统计来源条目失败 {}@{}: {}", source_file, kb_id, exc)
            return 0

    def delete_by_source(self, kb_id: str, source_file: str) -> int:
        """按来源文件名删除该库中的全部向量条目，返回删除条数。"""
        collection = self.collection(kb_id)
        try:
            found = collection.get(where={"source_file": source_file})
            ids = list(found.get("ids") or [])
            if ids:
                collection.delete(ids=ids)
            logger.info("按来源删除完成: {}@{} -> {} 条", source_file, kb_id, len(ids))
            return len(ids)
        except Exception as exc:  # noqa: BLE001
            logger.warning("按来源删除失败 {}@{}: {}", source_file, kb_id, exc)
            return 0

    # ------------------------------------------------------------------ #
    # 导入
    # ------------------------------------------------------------------ #
    def ingest(self, kb_id: str, documents: list[dict], batch_size: int = 100) -> int:
        """批量入库。

        Args:
            kb_id: 知识库 ID。
            documents: ``[{"id": str|None, "text": str, "metadata": dict}]``
        """
        if not documents:
            return 0
        collection = self.collection(kb_id)
        total = 0

        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            ids = [str(doc.get("id") or f"{kb_id}-{start + i:06d}") for i, doc in enumerate(batch)]
            texts = [str(doc.get("text") or "") for doc in batch]
            metadatas = [self._clean_metadata(doc.get("metadata") or {}) for doc in batch]

            collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
            total += len(batch)

        logger.info("知识库 {} 入库 {} 条", kb_id, total)
        return total

    @staticmethod
    def _clean_metadata(metadata: dict) -> dict:
        """Chroma 仅接受 str/int/float/bool 元数据值。"""
        cleaned: dict[str, Any] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)
        return cleaned

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def search(self, kb_id: str, query: str, top_k: int = DEFAULT_TOP_K,
               where: dict | None = None) -> list[RetrievedChunk]:
        """单库语义检索。"""
        collection = self.collection(kb_id)
        if collection.count() == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(top_k, max(collection.count(), 1)),
        }
        if where:
            kwargs["where"] = where

        try:
            result = collection.query(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("知识库 {} 检索失败: {}", kb_id, exc)
            return []

        return self._to_chunks(kb_id, result)

    def search_across(self, kb_ids: list[str], query: str,
                      top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """跨库检索，按距离升序合并。"""
        merged: list[RetrievedChunk] = []
        for kb_id in kb_ids:
            merged.extend(self.search(kb_id, query, top_k=top_k))
        merged.sort(key=lambda c: c.distance if c.distance is not None else 1.0)
        return merged[:top_k]

    def smart_search(self, query: str, context: str = "",
                     top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """智能选库检索：依据查询与上下文关键词自动选择知识库。"""
        plan = self.route(query, context)
        merged: list[RetrievedChunk] = []
        for kb_id, depth in plan.items():
            merged.extend(self.search(kb_id, query, top_k=depth))
        merged.sort(key=lambda c: c.distance if c.distance is not None else 1.0)
        return merged[:top_k]

    @staticmethod
    def route(query: str, context: str = "") -> dict[str, int]:
        """智能检索策略：返回 ``{kb_id: top_k}``。"""
        combined = f"{query} {context}"
        plan: dict[str, int] = {}

        for keywords, kb_ids in SMART_ROUTING:
            if any(kw in combined for kw in keywords):
                for kb_id in kb_ids:
                    plan[kb_id] = max(plan.get(kb_id, 0), 3)

        if not plan:                       # 默认全库
            return {kb_id: 2 for kb_id in KB_IDS}
        return plan

    @staticmethod
    def _to_chunks(kb_id: str, result: dict) -> list[RetrievedChunk]:
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for idx, text in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) else {}
            distance = distances[idx] if idx < len(distances) else None
            chunks.append(
                RetrievedChunk(kb_id=kb_id, content=str(text), metadata=dict(meta or {}),
                               distance=distance)
            )
        return chunks

    # ------------------------------------------------------------------ #
    # 管理
    # ------------------------------------------------------------------ #
    def list_knowledge_bases(self) -> list[dict]:
        """列出 6 个知识库的概况。"""
        return [
            {
                "kb_id": kb_id,
                "name": KB_NAMES.get(kb_id, kb_id),
                "count": self.get_kb_stats(kb_id)["count"],
            }
            for kb_id in KB_IDS
        ]

    def get_kb_stats(self, kb_id: str) -> dict:
        """单个知识库统计信息。"""
        try:
            return {"kb_id": kb_id, "name": KB_NAMES.get(kb_id, kb_id),
                    "count": self.collection(kb_id).count()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("获取知识库 {} 统计失败: {}", kb_id, exc)
            return {"kb_id": kb_id, "name": KB_NAMES.get(kb_id, kb_id), "count": 0}

    def delete(self, kb_id: str, ids: list[str]) -> int:
        """按 ID 删除条目。"""
        if not ids:
            return 0
        self.collection(kb_id).delete(ids=ids)
        logger.info("知识库 {} 删除 {} 条", kb_id, len(ids))
        return len(ids)

    def update(self, kb_id: str, documents: list[dict]) -> int:
        """更新条目（与 upsert 语义一致）。"""
        return self.ingest(kb_id, documents)

    def reset(self, kb_id: str) -> None:
        """清空并重建指定知识库。"""
        try:
            self.client.delete_collection(f"kb_{kb_id}")
        except Exception:  # noqa: BLE001 - 集合不存在时忽略
            pass
        self._collections.pop(kb_id, None)
        self.collection(kb_id)
        logger.info("知识库 {} 已重置", kb_id)
