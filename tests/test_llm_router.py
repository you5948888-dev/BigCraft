"""LLM 路由与客户端测试（模块 M07）。

重点：**routing 表必须覆盖全部 task_type**（防漏配）—— 属配置覆盖率测试。
"""

from __future__ import annotations

import pytest

from src.config import AppConfig
from src.llm import LLMClient, LLMError, LLMRouter
from src.llm.llm_client import ModelConfig
from src.llm import llm_router as router_module

#: 代码中声明的全部任务类型常量
DECLARED_TASK_TYPES = [
    value for name, value in vars(router_module).items()
    if name.startswith("TASK_") and isinstance(value, str)
]


# --------------------------------------------------------------------------- #
# 路由表覆盖率
# --------------------------------------------------------------------------- #
def test_routing_covers_all_declared_task_types(config: AppConfig) -> None:
    """每个声明的 task_type 都必须在 config.yaml 的 llm.routing 中有配置。"""
    routing = config.llm.routing
    missing = [task for task in DECLARED_TASK_TYPES if task not in routing]
    assert missing == [], f"routing 表漏配: {missing}"


def test_routing_targets_exist_in_models(config: AppConfig) -> None:
    """routing 指向的档位必须在 llm.models 中定义。"""
    models = set(config.llm.models)
    unknown = {tier for tier in config.llm.routing.values() if tier not in models}
    assert unknown == set(), f"routing 指向了未定义的模型档位: {unknown}"


def test_no_orphan_model_tiers(config: AppConfig) -> None:
    """定义了但从未被路由使用的档位（提示性检查）。"""
    used = set(config.llm.routing.values())
    defined = set(config.llm.models)
    assert defined <= used, f"存在未被任何任务使用的模型档位: {defined - used}"


def test_tier_of_returns_configured_tier(config: AppConfig) -> None:
    router = LLMRouter(config.llm)
    assert router.tier_of("section_writing") == "quality"
    assert router.tier_of("requirement_extraction") == "fast"


def test_tier_of_falls_back_to_fast(config: AppConfig) -> None:
    """未配置的 task_type 回退 fast，不抛异常。"""
    router = LLMRouter(config.llm)
    assert router.tier_of("not_configured_task") == "fast"


def test_model_for_returns_model_config(config: AppConfig) -> None:
    model = config.llm.model_for("section_writing")
    assert isinstance(model, ModelConfig)
    assert model.model_name == config.llm.models["quality"].model_name


# --------------------------------------------------------------------------- #
# 模型能力开关（Qwen3 推理模型：temperature 支持 + 思考模式可关）
# --------------------------------------------------------------------------- #
def test_temperature_capability_consistency(config: AppConfig) -> None:
    """配置自洽：不支持 temperature 的模型，temperature 必须为 None。"""
    for tier, model in config.llm.models.items():
        if not model.supports_temperature:
            assert model.temperature is None, f"{tier} 配置自洽性错误"


def _assert_params_follow_capabilities(captured: dict, model: ModelConfig,
                                       llm_config) -> None:
    """断言客户端参数**跟随模型能力配置**（而不是硬编码某个服务端的行为）。"""
    assert captured["model"] == model.model_name
    assert captured["base_url"] == llm_config.base_url
    if model.supports_temperature and model.temperature is not None:
        assert captured["temperature"] == model.temperature
    else:
        assert "temperature" not in captured
    if model.disable_thinking:
        assert captured["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    else:
        assert "extra_body" not in captured


def test_client_params_follow_model_capabilities(config: AppConfig, monkeypatch) -> None:
    """客户端参数随配置走：temperature 仅"支持"时传入；思考开关仅"需要关"时透传。

    2026-09-17（D55）：文本模型切到 DeepSeek 官方 API 后 `disable_thinking=false`，
    因此本测试改为**跟随配置断言**，不再把内网 vLLM 的 `extra_body` 写死——
    否则换服务端就会误报（本次即为误报来源）。
    """
    captured: dict = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    client = LLMClient(config.llm)

    built = client._build_client("fast")
    assert isinstance(built, FakeChatOpenAI)
    _assert_params_follow_capabilities(captured, config.llm.models["fast"], config.llm)

    captured.clear()                           # captured 为共享 dict，需清空再断言 quality
    client._build_client("quality")
    _assert_params_follow_capabilities(captured, config.llm.models["quality"], config.llm)


def test_client_passes_extra_body_when_thinking_disabled(monkeypatch) -> None:
    """内网 vLLM（Qwen3）档位：``disable_thinking=true`` 必须透传关闭思考的 extra_body。

    这条分支在切到官方 API 后不再被真实配置覆盖，故用**构造配置**单独守住，
    避免将来切回内网时该能力悄悄失效。
    """
    from src.config import LLMConfig, ModelConfig

    llm_config = LLMConfig(
        models={"fast": ModelConfig(model_name="qwen3-27b-fp8", temperature=0.3,
                                    max_tokens=2048, supports_temperature=True,
                                    disable_thinking=True)},
        routing={"section_writing": "fast"}, retry_times=1, retry_delay_sec=0.01,
        request_timeout_sec=60, json_fallback_to_fast=True,
        api_key="test", base_url="http://10.0.0.1:8000/v1",
    )
    captured: dict = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    LLMClient(llm_config)._build_client("fast")

    assert captured["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert captured["temperature"] == 0.3


def test_client_omits_temperature_when_unsupported(config: AppConfig, monkeypatch) -> None:
    """supports_temperature=False 时必须裁剪该参数（如未来接入 deepseek-reasoner）。"""
    from dataclasses import replace

    captured: dict = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    quality = replace(config.llm.models["quality"],
                      supports_temperature=False, temperature=None,
                      disable_thinking=False)
    llm_cfg = replace(config.llm, models={**config.llm.models, "quality": quality})

    client = LLMClient(llm_cfg)
    built = client._build_client("quality")
    assert isinstance(built, FakeChatOpenAI)
    assert "temperature" not in captured
    assert "extra_body" not in captured


# --------------------------------------------------------------------------- #
# 缺少 API Key 时明确报错（不静默）
# --------------------------------------------------------------------------- #
def test_client_raises_without_api_key(config: AppConfig) -> None:
    cfg = type(config.llm)(**{**config.llm.__dict__, "api_key": ""})
    client = LLMClient(cfg)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        client._build_client("fast")


def test_client_concurrent_build_returns_same_instance(config: AppConfig,
                                                       monkeypatch) -> None:
    """并发生成时多线程构建同一档位客户端：只建一次、共享同一实例。"""
    import threading

    import src.llm.llm_client as mod

    build_count = {"n": 0}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            build_count["n"] += 1

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)

    client = LLMClient(config.llm)
    results: list = []
    errors: list[Exception] = []

    def worker():
        try:
            results.append(client._build_client("fast"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert all(r is results[0] for r in results)     # 同一实例
    assert build_count["n"] == 1                     # 仅构建一次（双检锁）


# --------------------------------------------------------------------------- #
# JSON 提取（离线可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ('{"a": 1}', {"a": 1}),
    ('[1, 2, 3]', [1, 2, 3]),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('前置说明\n```json\n[{"k": "v"}]\n```\n后置说明', [{"k": "v"}]),
    ('模型说：{"a": 1} 完毕', {"a": 1}),
    ('这是 [1, 2] 数组', [1, 2]),
])
def test_extract_json_variants(raw: str, expected) -> None:
    assert LLMClient.extract_json(raw) == expected


@pytest.mark.parametrize("raw", ["", "没有 JSON 的纯文本", "{不合法", None])
def test_extract_json_returns_none(raw) -> None:
    assert LLMClient.extract_json(raw) is None


# --------------------------------------------------------------------------- #
# JSON 韧性解析（2026-09-14 事故：脏/截断输出导致整块需求丢失）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    # 截断数组：丢弃最后一个半截元素，救回已完成部分
    ('[{"a": 1}, {"b": 2}, {"c":', [{"a": 1}, {"b": 2}]),
    # 尾随逗号
    ('[{"a": 1}, {"b": 2},]', [{"a": 1}, {"b": 2}]),
    # 中文全角双引号充当定界符
    ('{"a": 1}', {"a": 1}),
    # 字符串内裸换行（LLM 常见错误）
    ('[{"a": "第一行\n第二行"}]', [{"a": "第一行\n第二行"}]),
    # 截断对象：悬空键被丢弃
    ('{"a": 1, "b":', {"a": 1}),
    # JSONL：多行多对象必须收全（不得只取第一行）
    ('{"a": 1}\n{"b": 2}', [{"a": 1}, {"b": 2}]),
])
def test_extract_json_repairs_dirty_output(raw, expected) -> None:
    assert LLMClient.extract_json(raw) == expected


def test_extract_json_truncated_multiline_array() -> None:
    """缩进的多行数组被截断 → 保留完整元素并补闭合符。"""
    raw = '[\n {"source_text": "a"},\n {"source_text": "b"},\n {"source_text":'
    assert LLMClient.extract_json(raw) == [{"source_text": "a"}, {"source_text": "b"}]


def test_extract_json_prefers_array_over_object() -> None:
    """数组优先：截断数组不得退化成首个对象。"""
    assert LLMClient.extract_json('[{"a": 1}, {"b":') == [{"a": 1}]


def test_extract_json_ignores_brackets_inside_strings() -> None:
    """字符串内的括号不算结构（否则会切出非法 JSON）。"""
    assert LLMClient.extract_json('{"text": "[未闭合", "n": 1}') == {"text": "[未闭合", "n": 1}


def test_extract_jsonl_none_for_plain_json() -> None:
    """普通缩进 JSON 不应被 JSONL 误判。"""
    assert LLMClient.extract_jsonl('{\n "a": 1,\n "b": 2\n}') is None


# --------------------------------------------------------------------------- #
# 截断识别（finish_reason=length）：不原样重试，交由上层缩小输入
# --------------------------------------------------------------------------- #
def test_call_json_returns_partial_when_truncated_but_repairable(config: AppConfig) -> None:
    """截断但能救回部分结果时：返回已抢救部分，并置位截断标记供上层补全。"""
    from src.llm.llm_client import LLMClient as _Client

    client = _Client(config.llm)

    def _fake_call(task_type, system_prompt, user_prompt, tier=None):
        client._tls.last_truncated = True              # 模拟 finish_reason=length
        return '[{"source_text": "a"}, {"source_text":'

    client.call = _fake_call                            # type: ignore[method-assign]
    result = client.call_json("requirement_extraction", "s", "u")

    assert result == [{"source_text": "a"}]
    assert client.was_truncated() is True


def test_call_json_raises_truncated_error_without_retry(config: AppConfig) -> None:
    """截断且救不出内容时：抛 LLMTruncatedError，且不原样重试（同输入必然再截断）。"""
    from src.llm.llm_client import LLMClient as _Client, LLMTruncatedError

    client = _Client(config.llm)
    calls: list[str] = []

    def _fake_call(task_type, system_prompt, user_prompt, tier=None):
        calls.append(user_prompt)
        client._tls.last_truncated = True
        return "输出被截断，这里没有合法 JSON"

    client.call = _fake_call                            # type: ignore[method-assign]
    with pytest.raises(LLMTruncatedError, match="max_tokens"):
        client.call_json("requirement_extraction", "s", "u")
    assert len(calls) == 1                              # 严格提示重试被跳过


def test_was_truncated_false_by_default(config: AppConfig) -> None:
    assert LLMClient(config.llm).was_truncated() is False


# --------------------------------------------------------------------------- #
# JSON 解析三级兜底（2026-09-14：实测解析失败会静默丢需求点）
# --------------------------------------------------------------------------- #
def test_call_json_strict_retry_recovers(config: AppConfig) -> None:
    """首次返回非 JSON 时，追加严格提示重试一次并成功。"""
    responses = iter(["这是一段解释文字，没有 JSON", '[{"ok": true}]'])
    client = LLMClient(config.llm)
    client.call = lambda *a, **k: next(responses)        # type: ignore[method-assign]

    assert client.call_json("requirement_extraction", "s", "u") == [{"ok": True}]


def test_call_json_raises_when_all_attempts_fail(config: AppConfig) -> None:
    client = LLMClient(config.llm)
    client.call = lambda *a, **k: "仍然没有 JSON"          # type: ignore[method-assign]

    with pytest.raises(LLMError, match="无法解析为 JSON"):
        client.call_json("requirement_extraction", "s", "u")


def test_call_json_strict_suffix_applied(config: AppConfig) -> None:
    """重试时必须在用户提示后追加严格 JSON 要求。"""
    seen: list[str] = []

    def _fake_call(task_type, system_prompt, user_prompt, tier=None):
        seen.append(user_prompt)
        return "无 JSON" if len(seen) == 1 else "[]"

    client = LLMClient(config.llm)
    client.call = _fake_call                              # type: ignore[method-assign]
    client.call_json("requirement_extraction", "s", "原始提示")

    assert seen[0] == "原始提示"
    assert "只输出合法 JSON" in seen[1]


def test_call_json_strict_retry_can_be_disabled(config: AppConfig) -> None:
    from dataclasses import replace

    cfg = replace(config.llm, json_strict_retry=False, json_fallback_to_fast=False)
    calls: list[str] = []
    client = LLMClient(cfg)
    client.call = lambda *a, **k: calls.append("x") or "无 JSON"   # type: ignore[method-assign]

    with pytest.raises(LLMError):
        client.call_json("requirement_extraction", "s", "u")
    assert len(calls) == 1                                # 未重试


# --------------------------------------------------------------------------- #
# Router 便捷方法（用替身客户端，不发网络请求）
# --------------------------------------------------------------------------- #
class _StubClient:
    def __init__(self, json_result=None, text="text"):
        self.json_result = json_result
        self.text = text
        self.calls: list[str] = []

    def call(self, task_type, system_prompt, user_prompt, tier=None):
        self.calls.append(task_type)
        return self.text

    def call_json(self, task_type, system_prompt, user_prompt, tier=None):
        self.calls.append(task_type)
        return self.json_result


def test_router_convenience_methods_use_correct_task_type(config: AppConfig) -> None:
    stub = _StubClient(json_result=[])
    router = LLMRouter(config.llm, client=stub)

    assert router.extract_requirements("s", "u") == []
    assert router.analyze_scoring("s", "u") == []
    assert router.detect_risks("s", "u") == []
    assert stub.calls == ["requirement_extraction", "scoring_analysis", "risk_detection"]


def test_router_text_methods(config: AppConfig) -> None:
    stub = _StubClient(text="## 章节")
    router = LLMRouter(config.llm, client=stub)
    assert router.write_section("s", "u") == "## 章节"
    assert router.generate_plan("s", "u") == "## 章节"
    assert stub.calls == ["section_writing", "plan_generation"]


def test_router_dict_methods_normalize_type(config: AppConfig) -> None:
    """返回类型不符时归一化为 {} / []，不抛异常。"""
    router = LLMRouter(config.llm, client=_StubClient(json_result=[1, 2]))
    assert router.generate_outline("s", "u") == {}
    assert router.check_compliance("s", "u") == {}
    assert router.generate_deviation("s", "u") == {}


# --------------------------------------------------------------------------- #
# 包壳返回解包（2026-09-14 事故：评分标准被"静默归零"）
# --------------------------------------------------------------------------- #
def test_router_unwraps_list_from_object(config: AppConfig) -> None:
    """模型把数组包在对象里返回 → 必须解包，不得静默返回空。"""
    items = [{"section_name": "技术方案完整性", "max_score": 15}]
    stub = _StubClient(json_result={"items": items})
    router = LLMRouter(config.llm, client=stub)

    assert router.analyze_scoring("s", "u") == items

    stub.json_result = {"data": [{"source_text": "系统应支持审计。"}]}
    assert router.extract_requirements("s", "u") == [{"source_text": "系统应支持审计。"}]


def test_router_unwraps_dict_from_single_element_list(config: AppConfig) -> None:
    """模型返回单元素数组包裹的对象 → 取首个 dict。"""
    payload = {"overall_assessment": "基本响应，存在 1 处缺口"}
    stub = _StubClient(json_result=[payload])
    router = LLMRouter(config.llm, client=stub)

    assert router.check_compliance("s", "u") == payload


def test_router_returns_empty_for_non_json_types(config: AppConfig) -> None:
    """真·无法解包时（如字符串/数字）仍返回空，不抛异常。"""
    router = LLMRouter(config.llm, client=_StubClient(json_result="这不是 JSON"))
    assert router.analyze_scoring("s", "u") == []
    assert router.check_compliance("s", "u") == {}


def test_router_was_truncated_safe_without_client_support(config: AppConfig) -> None:
    """替身客户端没有 was_truncated 时返回 False（健康检查不得影响主流程）。"""
    router = LLMRouter(config.llm, client=_StubClient(json_result=[]))
    assert router.was_truncated() is False


# --------------------------------------------------------------------------- #
# LLM 错误分类与网关降级（FR-042，实证 #20：504 时每章空耗 9 分钟、日志整页 HTML）
# --------------------------------------------------------------------------- #
_HTML_504 = ("<html><head><title>504 Gateway Time-out</title></head>"
             "<body><center><h1>504 Gateway Time-out</h1></center>"
             "<hr><center>nginx/1.25.2</center></body></html>")


class _FlakyGateway:
    """单档位假客户端：``mode=quality`` 恒 504（HTML 异常），``mode=fast`` 正常。"""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls = 0

    def invoke(self, messages):  # noqa: ANN001
        self.calls += 1
        if self.mode == "quality":
            raise RuntimeError(_HTML_504)
        return type("R", (), {"content": "降级生成的内容", "response_metadata": {}})()


def _client_with(config, monkeypatch) -> tuple[LLMClient, dict[str, _FlakyGateway]]:
    """构建 LLMClient，并让 ``_build_client`` 按档位返回可观测的假客户端。"""
    from src.llm.llm_client import LLMClient as _C

    fakes = {"quality": _FlakyGateway("quality"), "fast": _FlakyGateway("fast")}
    client = _C(config.llm)
    client._build_client = lambda tier: fakes[tier]   # type: ignore[method-assign]
    monkeypatch.setattr("src.llm.llm_client.time.sleep", lambda s: None)
    return client, fakes


def test_classify_error_extracts_status_and_strips_html(config) -> None:
    """网关 504 的整页 HTML 必须压成一句话，且归类为 gateway。"""
    from src.llm.llm_client import _classify_error

    kind, brief = _classify_error(RuntimeError(_HTML_504), 180)

    assert kind == "gateway"
    assert "504" in brief
    assert "<" not in brief and "nginx" not in brief


def test_classify_error_timeout_and_rate_limit(config) -> None:
    from src.llm.llm_client import _classify_error

    assert _classify_error(RuntimeError("Request timed out: 180s"), 180)[0] == "timeout"
    assert _classify_error(RuntimeError("Error code: 429 - rate limit exceeded"), 180)[0] == "rate_limit"


def test_gateway_error_message_is_concise(config, monkeypatch) -> None:
    """重试耗尽后的异常必须简洁可读（不得整页 HTML），并带 kind 供降级判断。"""
    from dataclasses import replace

    from src.llm.llm_client import LLMError

    cfg = replace(config, llm=replace(config.llm, gateway_fallback_to_fast=False))
    client, fakes = _client_with(cfg, monkeypatch)

    try:
        client.call("section_writing", "s", "u", tier="quality")
        raised = None
    except LLMError as exc:
        raised = exc
    assert raised is not None
    assert raised.kind == "gateway"
    assert "504" in str(raised) and "<" not in str(raised)


def test_quality_gateway_timeout_falls_back_to_fast(config, monkeypatch) -> None:
    """quality 档网关超时 → 自动降级 fast 档单次重写（宁要降级稿，不要失败章）。"""
    client, fakes = _client_with(config, monkeypatch)

    content = client.call("section_writing", "s", "u", tier="quality")

    assert content == "降级生成的内容"
    assert fakes["quality"].calls == config.llm.retry_times  # 先把重试预算用完
    assert fakes["fast"].calls == 1                          # 降级只打一发


def test_gateway_fallback_can_be_disabled(config, monkeypatch) -> None:
    from dataclasses import replace

    from src.llm.llm_client import LLMError

    cfg = replace(config, llm=replace(config.llm, gateway_fallback_to_fast=False))
    client, fakes = _client_with(cfg, monkeypatch)

    try:
        client.call("section_writing", "s", "u", tier="quality")
        raised = None
    except LLMError as exc:
        raised = exc
    assert raised is not None and raised.kind == "gateway"
    assert fakes["fast"].calls == 0                          # 开关关闭 → 不降级


# --------------------------------------------------------------------------- #
# 档位熔断（FR-045，实证 #21/22）：quality 挂了之后，后续章节不该再各重试 3 次
# --------------------------------------------------------------------------- #
def test_tier_breaker_skips_retries_after_first_gateway_failure(config, monkeypatch) -> None:
    """quality 首次网关失败后进入冷却 → 后续调用**直接**走 fast（不再耗重试预算）。"""
    client, fakes = _client_with(config, monkeypatch)

    first = client.call("section_writing", "s", "u", tier="quality")
    assert first == "降级生成的内容"
    assert fakes["quality"].calls == config.llm.retry_times      # 首次：用完重试预算
    assert client.tier_status().get("quality", 0) > 0            # 已熔断

    second = client.call("section_writing", "s", "u", tier="quality")
    assert second == "降级生成的内容"
    assert fakes["quality"].calls == config.llm.retry_times      # 第二次：0 次新尝试
    assert fakes["fast"].calls == 2                              # 两次都走 fast


def test_tier_breaker_can_be_disabled(config, monkeypatch) -> None:
    """冷却设为 0 → 不熔断，行为退回 FR-042 的逐次降级。"""
    from dataclasses import replace

    cfg = replace(config, llm=replace(config.llm, gateway_cooldown_sec=0))
    client, fakes = _client_with(cfg, monkeypatch)

    client.call("section_writing", "s", "u", tier="quality")
    client.call("section_writing", "s", "u", tier="quality")

    assert client.tier_status() == {}
    assert fakes["quality"].calls == cfg.llm.retry_times * 2     # 每次都重试


def test_tier_breaker_does_not_block_fast(config, monkeypatch) -> None:
    """fast 档自身失败不应把自己熔断（没有更低的档可降）。"""
    client, fakes = _client_with(config, monkeypatch)
    fakes["fast"].mode = "quality"                               # 让 fast 也 504

    try:
        client.call("section_writing", "s", "u", tier="fast")
    except Exception:  # noqa: BLE001 - 预期抛错
        pass

    assert "fast" not in client.tier_status()
