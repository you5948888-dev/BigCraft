"""模型端点自检测试（实证 #17）。

自检器必须在**不依赖真实网络**的前提下可测，因此全部通过注入假的 http_get/http_post 完成。
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.config import AppConfig
from src.validation.model_probe import probe_all, probe_embedding, probe_llm, probe_vlm


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload=None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload or {}, ensure_ascii=False)

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _models_get(ids: list[str], status_code: int = 200):
    def _get(url, headers=None, timeout=None):
        if status_code != 200:
            return _FakeResponse(status_code, None, '{"detail":"Not Found"}')
        return _FakeResponse(200, {"object": "list",
                                   "data": [{"id": i} for i in ids]})
    return _get


def _boom(*args, **kwargs):
    raise ConnectionError("连接被拒绝")


def _openai_embedding_config(config: AppConfig) -> AppConfig:
    """强制走"内网 OpenAI 兼容端点"分支的配置副本。

    2026-09-17（D63）起默认配置是**本地** provider（sentence_transformers），
    而本文件的 HTTP 分支用例测的是内网端点行为，故显式构造该分支的配置。
    """
    embedding = replace(config.embedding, provider="openai_api",
                        api_base="http://model.internal.example:50180/v1", api_key="k")
    return replace(config, embedding=embedding)


# --------------------------------------------------------------------------- #
# 文本模型
# --------------------------------------------------------------------------- #
def test_probe_llm_ok_when_model_id_matches(config: AppConfig) -> None:
    expected = config.llm.models["fast"].model_name
    result = probe_llm(config, http_get=_models_get([expected, "other-model"]))

    assert result.ok is True
    assert result.model_ids == [expected, "other-model"]


def test_probe_llm_flags_model_id_mismatch(config: AppConfig) -> None:
    """模型名与服务端不一致必须报错（实证 #3：Qwen3-32B-FP8 曾 404）。"""
    result = probe_llm(config, http_get=_models_get(["Served-Only-This"]))

    assert result.ok is False
    assert "不一致" in result.detail or "不在服务端列表" in result.detail


def test_probe_llm_reports_http_error(config: AppConfig) -> None:
    result = probe_llm(config, http_get=_models_get([], status_code=502))
    assert result.ok is False
    assert "502" in result.detail


def test_probe_llm_reports_network_error(config: AppConfig) -> None:
    result = probe_llm(config, http_get=_boom)
    assert result.ok is False
    assert "ConnectionError" in result.detail


# --------------------------------------------------------------------------- #
# 向量模型
# --------------------------------------------------------------------------- #
def test_probe_embedding_ok_reports_dimension(config: AppConfig) -> None:
    cfg = _openai_embedding_config(config)

    def _post(url, headers=None, json=None, timeout=None):
        assert url.endswith("/embeddings")
        assert json["model"] == cfg.embedding.model_name
        return _FakeResponse(200, {"data": [{"embedding": [0.1] * 1024}]})

    result = probe_embedding(cfg, http_post=_post)
    assert result.ok is True
    assert result.dimension == 1024


def test_probe_embedding_reports_502(config: AppConfig) -> None:
    """真实场景：内网 embedding 端点返回 502（服务未起）→ 自检必须如实报出。"""
    def _post(url, headers=None, json=None, timeout=None):
        return _FakeResponse(502, None, '{"detail":"Bad Gateway"}')

    result = probe_embedding(_openai_embedding_config(config), http_post=_post)
    assert result.ok is False
    assert "502" in result.detail


def test_probe_embedding_missing_payload(config: AppConfig) -> None:
    def _post(url, headers=None, json=None, timeout=None):
        return _FakeResponse(200, {"object": "list"})

    result = probe_embedding(_openai_embedding_config(config), http_post=_post)
    assert result.ok is False


def test_probe_embedding_local_provider_takes_local_branch(config: AppConfig) -> None:
    """本地 provider **不走 HTTP**，而是报"本地模型是否可用"（D63）。

    这里用一个本地不存在的模型名，验证：不误报为"端点不可用"，而是给出
    "本地未找到该模型 + 放哪里"的指引（不联网、不加载模型）。
    """
    cfg = replace(config, embedding=replace(
        config.embedding, provider="sentence_transformers",
        model_name="models/definitely-not-here"))
    result = probe_embedding(cfg, http_post=_boom)          # 传 boom：证明没走 HTTP

    assert result.ok is False
    assert "本地未找到该模型" in result.detail
    assert result.name == "向量 Embedding（本地）"


# --------------------------------------------------------------------------- #
# 多模态模型
# --------------------------------------------------------------------------- #
def test_probe_vlm_ok_but_notes_not_enabled(config: AppConfig) -> None:
    vlm = replace(config.vlm, api_base="http://vlm/v1", api_key="k", enabled=False)
    result = probe_vlm(replace(config, vlm=vlm),
                       http_get=_models_get([config.vlm.model_name]))

    assert result.ok is True
    assert "enabled=false" in result.detail          # 未接入任何流程，必须讲清楚


def test_probe_vlm_without_endpoint(config: AppConfig) -> None:
    result = probe_vlm(replace(config, vlm=replace(config.vlm, api_base="")))
    assert result.ok is False
    assert "未配置" in result.detail


def test_probe_all_covers_three_endpoints(config: AppConfig) -> None:
    """三个端点都要探测到（向量端点名称随 provider 变化：本地会带"（本地）"）。"""
    results = probe_all(_openai_embedding_config(config), http_get=_boom, http_post=_boom)
    names = [item.name for item in results]

    assert names[:2] == ["文本 LLM", "多模态 VLM"]
    assert names[2].startswith("向量 Embedding")
    assert all(item.ok is False for item in results)
    assert all(item.to_dict()["detail"] for item in results)


@pytest.mark.parametrize("field", ["base_url", "model_name"])
def test_probe_result_dict_shape(config: AppConfig, field: str) -> None:
    payload = probe_llm(config, http_get=_boom).to_dict()
    assert set(payload) >= {"name", "base_url", "model_name", "ok", "detail",
                            "model_ids", "dimension"}
    assert field in payload
