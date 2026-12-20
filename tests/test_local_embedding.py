"""本地嵌入模型接入（2026-09-17，D63）。

背景：内网 bgem3 端点 `:50180` 持续 502 → 知识库检索全程降级。改用**本地
bge-base-zh-v1.5（768 维）**后检索恢复。切换涉及三个必须守住的点：

1. **离线加载**：配置 `local_files_only=true` 时不得联网——实测不加 `HF_HUB_OFFLINE`
   时，模型明明在本地，底层仍会向 HuggingFace Hub 做 etag 检查而**卡死**（`kb-rebuild` 挂住）；
2. **本地模型识别**：本地目录与 HF 缓存两种放法都要认；
3. **自检要说实话**：本地 provider 下"🔍 自检"必须报"本地加载可用 + 维度"，
   而不是误报"向量端点不可用"。

（不加载真实模型：真实加载在 `run.py models` 中验证，测试只守住判定与降级路径。）
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config import AppConfig


def test_apply_offline_env_sets_hf_flags(monkeypatch) -> None:
    """local_files_only=True → 设置 HF 离线环境变量（幂等，不覆盖已有值）。"""
    from src.knowledge.knowledge_manager import _apply_offline_env

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    _apply_offline_env(True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    monkeypatch.setenv("HF_HUB_OFFLINE", "keep-me")
    _apply_offline_env(True)
    assert os.environ["HF_HUB_OFFLINE"] == "keep-me"       # 只设不覆盖

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _apply_offline_env(False)
    assert "HF_HUB_OFFLINE" not in os.environ              # 非离线模式不设


def test_local_model_available_detects_directory(tmp_path: Path) -> None:
    """本地目录放法：目录存在即视为可用（不联网、不做进一步校验）。"""
    from src.knowledge.knowledge_manager import local_model_available

    model_dir = tmp_path / "bge-base-zh-v1.5"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    assert local_model_available(str(model_dir)) is True
    assert local_model_available(str(tmp_path / "not-here")) is False


def test_probe_reports_missing_local_model_with_guide(config: AppConfig) -> None:
    """本地模型不存在时：明确报错并给出**放哪儿**的指引（而不是静默降级）。"""
    from src.validation.model_probe import probe_local_embedding

    config.embedding.__dict__  # frozen dataclass：只读检查，避免误改
    result = probe_local_embedding(_config_with_model(config, "models/definitely-missing"))

    assert result.ok is False
    assert "本地未找到该模型" in result.detail
    assert "models/" in result.detail
    assert result.name == "向量 Embedding（本地）"


def test_probe_embedding_routes_local_provider(config: AppConfig) -> None:
    """provider=本地时，probe_embedding 走本地分支（不会去请求 HTTP 端点）。"""
    from src.validation import model_probe

    called: dict = {}

    def _fake_local(cfg):
        called["hit"] = True
        return model_probe.ProbeResult("向量 Embedding（本地）", "x", "x", True, "ok", dimension=768)

    original = model_probe.probe_local_embedding
    try:
        model_probe.probe_local_embedding = _fake_local
        result = model_probe.probe_embedding(_config_with_local_provider(config))
    finally:
        model_probe.probe_local_embedding = original

    assert called.get("hit") is True
    assert result.dimension == 768


# --------------------------------------------------------------------------- #
def _config_with_model(config: AppConfig, model_name: str):
    """返回一个 embedding.model_name 被替换的配置副本（frozen dataclass）。"""
    import dataclasses

    return dataclasses.replace(
        config, embedding=dataclasses.replace(config.embedding, model_name=model_name))


def _config_with_local_provider(config: AppConfig):
    import dataclasses

    return dataclasses.replace(
        config,
        embedding=dataclasses.replace(config.embedding, provider="sentence_transformers"),
    )
