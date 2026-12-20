"""模型端点自检（实证 #17）。

**为什么需要它**：本项目全部能力都挂在三个内网模型端点上（文本 LLM / 向量 Embedding /
多模态 VLM）。端点换地址、服务重启、模型换 id 都会直接打穿主流程——
实证 #3 的教训是"模型名必须与服务端实际加载的 id 一致"（当时 `Qwen3-32B-FP8` 404），
而 2026-09-15 又实测到 **Embedding 端点整体 502**（服务未起）。

因此提供统一的端点自检：换配置后跑一次，确认
1. 端点连通（HTTP 可达）；
2. ``/v1/models`` 返回的 id 与配置的 ``model_name`` **完全一致**（防 404）；
3. Embedding 能真正产向量（并回报维度）。

只做只读探测，不写库、不改配置；异常一律转成结果对象，不抛出。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import requests

from src.config import AppConfig

#: 单次探测超时（秒）
DEFAULT_TIMEOUT = 10


@dataclass
class ProbeResult:
    """单个端点的探测结果。"""

    name: str
    base_url: str
    model_name: str
    ok: bool
    detail: str
    model_ids: list[str] = field(default_factory=list)
    dimension: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _list_models(base_url: str, api_key: str, *, http_get: Callable,
                 timeout: int) -> tuple[list[str], str]:
    """GET {base_url}/models → (模型 id 列表, 说明)。"""
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = http_get(url, headers=headers, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - 网络异常转为结果
        return [], f"请求异常 {type(exc).__name__}: {exc}"
    if resp.status_code != 200:
        return [], f"HTTP {resp.status_code} {str(resp.text)[:120]}"
    try:
        payload = resp.json()
        ids = [str(item.get("id")) for item in payload.get("data", []) if item.get("id")]
    except Exception as exc:  # noqa: BLE001
        return [], f"响应解析失败: {exc}"
    return ids, "OK"


def probe_llm(config: AppConfig, *, http_get: Callable = requests.get,
              timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """文本模型：端点可达 + 模型 id 与配置一致。"""
    llm = config.llm
    ids, detail = _list_models(llm.base_url, llm.api_key, http_get=http_get, timeout=timeout)
    expected = llm.models["fast"].model_name
    if not ids:
        return ProbeResult("文本 LLM", llm.base_url, expected, False, detail)
    ok = expected in ids
    return ProbeResult(
        "文本 LLM", llm.base_url, expected, ok,
        "模型 id 与配置一致" if ok else f"配置的 model_name 不在服务端列表中（实证 #3 同类风险）",
        model_ids=ids,
    )


def probe_vlm(config: AppConfig, *, http_get: Callable = requests.get,
              timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """多模态模型：端点可达 + 模型 id 一致；未启用时明确标注。"""
    vlm = config.vlm
    if not vlm.api_base:
        return ProbeResult("多模态 VLM", "", vlm.model_name, False, "未配置 VLM_API_BASE_URL")
    ids, detail = _list_models(vlm.api_base, vlm.api_key, http_get=http_get, timeout=timeout)
    if not ids:
        return ProbeResult("多模态 VLM", vlm.api_base, vlm.model_name, False, detail)
    ok = vlm.model_name in ids
    note = "模型 id 与配置一致" if ok else "配置的 model_name 不在服务端列表中"
    if not vlm.enabled:
        note += "（vlm.enabled=false：尚未接入任何流程）"
    return ProbeResult("多模态 VLM", vlm.api_base, vlm.model_name, ok, note, model_ids=ids)


def probe_embedding(config: AppConfig, *, http_post: Callable = requests.post,
                    timeout: int = DEFAULT_TIMEOUT) -> ProbeResult:
    """向量模型自检。

    - ``provider=openai_api``：发一次最小 embedding 请求，确认可用与维度；
    - ``provider=bge_m3 / sentence_transformers``：**本地模型**——确认"本地是否已有该模型"
      并实际加载产一次向量回报维度（``local_files_only=true`` 时绝不下载）。
    """
    emb = config.embedding
    if emb.provider in ("bge_m3", "sentence_transformers"):
        return probe_local_embedding(config)
    if emb.provider != "openai_api" or not emb.api_base:
        return ProbeResult("向量 Embedding", emb.api_base, emb.model_name, False,
                           f"provider={emb.provider}（未使用内网 API 或缺少 api_base）")
    url = emb.api_base.rstrip("/") + "/embeddings"
    headers = {"Content-Type": "application/json"}
    if emb.api_key:
        headers["Authorization"] = f"Bearer {emb.api_key}"
    try:
        resp = http_post(url, headers=headers,
                         json={"model": emb.model_name, "input": "端点自检"}, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return ProbeResult("向量 Embedding", emb.api_base, emb.model_name, False,
                           f"请求异常 {type(exc).__name__}: {exc}")
    if resp.status_code != 200:
        return ProbeResult("向量 Embedding", emb.api_base, emb.model_name, False,
                           f"HTTP {resp.status_code} {str(resp.text)[:120]}")
    try:
        vector = resp.json()["data"][0]["embedding"]
    except Exception as exc:  # noqa: BLE001
        return ProbeResult("向量 Embedding", emb.api_base, emb.model_name, False,
                           f"响应缺少 embedding 字段: {exc}")
    return ProbeResult("向量 Embedding", emb.api_base, emb.model_name, True,
                       "可用", dimension=len(vector))


def probe_local_embedding(config: AppConfig) -> ProbeResult:
    """本地嵌入模型自检：不下载、不写库，加载一次并回报向量维度。

    为什么单独做：本地 768 维模型（bge-base）常被用来替代内网 API（当前 502）。
    若不检查，页面的"🔍 自检"会误报"向量端点不可用"，让人以为配置错了。
    """
    import os

    emb = config.embedding
    model_ref = str(emb.model_name)
    from src.knowledge.knowledge_manager import local_model_available

    if not local_model_available(model_ref):
        return ProbeResult(
            "向量 Embedding（本地）", model_ref, model_ref, False,
            "本地未找到该模型——请把模型目录放到 models/ 下并把 "
            "embedding.model_name 指向该路径（或写入 HuggingFace 规范名并预先缓存）；"
            "local_files_only=true 时系统不会自动下载")
    # 与配置语义一致：local_files_only=true 时强制离线，避免"检查一下"就联网拉模型
    if emb.local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(model_ref, device=emb.device or "cpu",
                                        local_files_only=bool(emb.local_files_only))
        except TypeError:                       # 老版本无 local_files_only 参数
            model = SentenceTransformer(model_ref, device=emb.device or "cpu")
        dimension = int(model.get_sentence_embedding_dimension())
    except Exception as exc:  # noqa: BLE001 - 加载失败转为结果对象
        return ProbeResult("向量 Embedding（本地）", model_ref, model_ref, False,
                           f"加载失败 {type(exc).__name__}: {exc}")
    return ProbeResult(
        "向量 Embedding（本地）", model_ref, model_ref, True,
        "本地加载可用" + ("（离线模式）" if emb.local_files_only else ""),
        dimension=dimension,
    )


def probe_all(config: AppConfig, *, http_get: Callable = requests.get,
              http_post: Callable = requests.post,
              timeout: int = DEFAULT_TIMEOUT) -> list[ProbeResult]:
    """依次探测全部内网模型端点。"""
    return [
        probe_llm(config, http_get=http_get, timeout=timeout),
        probe_vlm(config, http_get=http_get, timeout=timeout),
        probe_embedding(config, http_post=http_post, timeout=timeout),
    ]
