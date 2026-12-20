"""LLM 调用客户端（模块 M07）。

设计依据 docs/03 §4.2 / §6：
- 通过 langchain-openai ``ChatOpenAI`` 接口封装，便于切换模型（依据 D06）；
- 每个模型带 ``supports_temperature`` 能力开关，组装参数时按开关裁剪
  （``deepseek-reasoner`` 不支持 temperature / top_p）；
- 统一重试、超时、异常与日志；
- ``call_json`` 解析失败且 ``json_fallback_to_fast=true`` 时，降级 fast 档重试一次。

2026-09-14 加固（真实事故：长文档 CHUNK-0000 提取失败、评分标准静默 0 项）：
- **截断识别**：读取 ``finish_reason``，若为 ``length`` 说明输出被 ``max_tokens`` 截断，
  抛 :class:`LLMTruncatedError`，让上层**缩小输入**重试（同样输入重试必然再截断）；
- **韧性解析**：括号配对取首个完整 JSON、截断后丢弃半截元素补闭合、清理尾随逗号、
  全角引号、字符串内裸换行、JSONL 逐行兜底。
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from loguru import logger

from src.config import LLMConfig, ModelConfig


class LLMError(Exception):
    """LLM 调用失败（重试耗尽或返回不可解析）。

    ``kind`` 为错误类别（``gateway`` / ``timeout`` / ``rate_limit`` / ``client`` /
    ``other``），供上层决定是否自动降级与给出行动指引（FR-042，实证 #20）。
    """

    def __init__(self, message: str, kind: str = "") -> None:
        super().__init__(message)
        self.kind = kind


class LLMTruncatedError(LLMError):
    """模型输出被 ``max_tokens`` 截断，JSON 不完整。

    与普通解析失败的区别：**重试同样输入必然再次截断**，
    故上层应缩小输入（切分/减少条目）后重试，而非原样重试。
    """


#: 从模型输出中提取 JSON 的候选模式
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

#: 网关类错误（服务端过载/超时）：重试有用，但要有退避；多次失败应降级而非硬刚
_SERVER_RETRYABLE = ("gateway", "timeout", "rate_limit")

#: HTTP 状态码（异常文本里常直接嵌着 504 之类）
_STATUS_RE = re.compile(r"\b(4\d\d|5\d\d)\b")

#: 去掉 HTML 标签（nginx 网关错误页整页塞进异常文本，实证 #20）
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _classify_error(exc: BaseException, timeout_sec: int) -> tuple[str, str]:
    """把底层异常归类为 ``(kind, 简洁消息)``。

    背景（实证 #20）：网关 504 时异常文本是**整页 nginx HTML**，直接打进日志
    与生成结果，既刷屏又不可读。本函数负责：
    ① 从异常属性/文本中识别 HTTP 状态码与超时特征；
    ② 去掉 HTML 标签，压成一句话。
    """
    text = str(exc) or type(exc).__name__
    low = text.lower()
    status = getattr(exc, "status_code", None)
    if status is None:
        match = _STATUS_RE.search(text)
        status = int(match.group(1)) if match else None

    if status in (502, 503, 504) or "gateway time-out" in low or "bad gateway" in low \
            or "service unavailable" in low:
        return "gateway", f"模型网关错误（HTTP {status or '5xx'}，服务端过载或 upstream 超时）"
    if "timed out" in low or "timedout" in low or "timeout" in low or "time-out" in low:
        return "timeout", f"模型请求超时（超过 {timeout_sec}s 无响应）"
    if status == 429 or "rate limit" in low:
        return "rate_limit", "模型服务限流（HTTP 429），请稍后重试"
    clean = _HTML_TAG_RE.sub(" ", text)
    clean = " ".join(clean.split())
    if status and 400 <= status < 500:
        return "client", f"请求被拒绝（HTTP {status}）：{clean[:200]}"
    return "other", (clean[:200] or type(exc).__name__)

#: 中文全角双引号（模型偶用其充当 JSON 字符串定界符）
_FULLWIDTH_QUOTES = str.maketrans({"“": '"', "”": '"'})

#: 尾随逗号：``{"a": 1,}`` / ``[1, 2,]``
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")

#: 截断后悬空的键：``{"a": 1, "b":}`` → 丢弃 ``"b":``
_DANGLING_KEY_RE = re.compile(r',\s*"[^"]*"\s*:\s*(?=[}\]])')


def _scan_balanced_json(text: str, opener: str, closer: str) -> str | None:
    """扫描首个**括号配对**的 JSON 片段；未闭合（截断）时尽力补全。

    - 用**括号栈**判断嵌套：``[`` 内的 ``{}`` 也参与配对，故
      ``[{"a":1},{"b":`` 能识别出"第一个元素已完整闭合"；
    - 正确处理字符串内的括号与转义，不会把 ``"[1,2]"`` 里的括号算作结构；
    - 截断场景：丢弃最后一个不完整元素后补上闭合符
      （``[{"a":1},{"b":`` → ``[{"a":1}]``），抢救已完成的部分结果。
    """
    start = text.find(opener)
    if start == -1:
        return None

    stack: list[str] = []
    in_string = False
    escaped = False
    last_element_end = -1

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if not stack:
                continue
            stack.pop()
            if not stack:                           # 顶层闭合 → 完整 JSON 片段
                return text[start:i + 1]
            if len(stack) == 1:                    # 顶层元素刚闭合 → 记录可用截断点
                last_element_end = i

    if last_element_end > start:                    # 截断：保留完整元素
        return text[start:last_element_end + 1] + closer
    return text[start:] + closer                    # 退化：直接补闭合符


def _repair_json_text(text: str) -> str:
    """常见脏 JSON 修复：全角引号、字符串内裸换行/制表符、尾随逗号、悬空键。"""
    s = text.translate(_FULLWIDTH_QUOTES)

    out: list[str] = []
    in_string = False
    escaped = False
    for ch in s:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            elif ch == "\n":
                out.append("\\n")
                continue
            elif ch == "\r":
                continue
            elif ch == "\t":
                out.append("\\t")
                continue
        elif ch == '"':
            in_string = True
        out.append(ch)

    return _TRAILING_COMMA_RE.sub(r"\1", _DANGLING_KEY_RE.sub("", "".join(out)))


class LLMClient:
    """LLM 调用客户端（线程安全：客户端缓存构建加锁，支持并发生成）。"""

    def __init__(self, llm_config: LLMConfig) -> None:
        self.config = llm_config
        self._clients: dict[str, Any] = {}
        self._build_lock = threading.Lock()
        #: 线程局部状态：记录本线程最近一次调用是否被 max_tokens 截断
        #: （并发环境下不同线程各自独立，不能放实例字段）
        self._tls = threading.local()
        self._tls.last_truncated = False
        #: token 用量累计（FR-055）：tier → {"input": n, "output": n, "calls": n}
        self._usage: dict[str, dict[str, int]] = {}
        self._usage_lock = threading.Lock()
        #: 档位熔断（FR-045，实证 #21/22）：tier → 冷却截止时间戳。
        #: 网关类错误连续失败说明该档位服务不可用，冷却期内直接走降级档，
        #: 避免"每个章节各重试 3 次"把 20+ 分钟浪费在必然失败的请求上。
        self._tier_unavailable: dict[str, float] = {}
        self._breaker_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 客户端构建
    # ------------------------------------------------------------------ #
    def _build_client(self, tier: str) -> Any:
        """构建并缓存指定档位的 ChatOpenAI 实例（并发安全，双检锁）。"""
        if tier in self._clients:
            return self._clients[tier]

        with self._build_lock:
            if tier in self._clients:                # 双检：并发时只构建一次
                return self._clients[tier]

            model: ModelConfig = self.config.models[tier]
            if not self.config.api_key:
                raise LLMError(
                    "缺少 LLM_API_KEY，请在 .env 中配置"
                    "（旧名 DEEPSEEK_API_KEY 仍兼容，但推荐使用新名）"
                )

            try:
                from langchain_openai import ChatOpenAI
            except ImportError as exc:  # pragma: no cover - 依赖未安装
                raise LLMError(
                    "未安装 langchain-openai，请先执行 pip install -r requirements.txt"
                ) from exc

            params: dict[str, Any] = {
                "model": model.model_name,
                "api_key": self.config.api_key,
                "timeout": self.config.request_timeout_sec,
                "max_tokens": model.max_tokens,
                # 关键（实证 #20）：openai SDK 自带 max_retries=2，会与外层重试**相乘**
                # （3 次外层 × 3 次内部 = 9 次真实请求）。重试策略统一由本类负责。
                "max_retries": 0,
            }
            if self.config.base_url:
                params["base_url"] = self.config.base_url
            # 按模型能力裁剪参数：不支持 temperature 的模型（如 deepseek-reasoner）不传该参数
            if model.supports_temperature and model.temperature is not None:
                params["temperature"] = model.temperature
            # Qwen3 系列推理模型：关闭思考模式（vLLM 经 chat_template_kwargs 透传），
            # 保证 JSON 输出稳定、避免 token 被思考内容耗尽导致 content 为空（2026-09-13 实测）
            if model.disable_thinking:
                params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

            self._clients[tier] = ChatOpenAI(**params)
            return self._clients[tier]

    # ------------------------------------------------------------------ #
    # 调用
    # ------------------------------------------------------------------ #
    def call(self, task_type: str, system_prompt: str, user_prompt: str,
             tier: str | None = None) -> str:
        """调用 LLM 并返回文本结果。

        Args:
            task_type: 任务类型（用于日志）。
            system_prompt: 系统提示词。
            user_prompt: 用户提示词。
            tier: 显式指定档位；为 None 时按路由表推断。
        """
        return self._invoke(task_type, system_prompt, user_prompt, tier)[0]

    def was_truncated(self) -> bool:
        """本线程最近一次调用是否因 ``max_tokens`` 被截断。

        上层据此判断"结果可能被削掉尾部"，进而缩小输入重试
        （见 :class:`LLMTruncatedError`）。
        """
        return bool(getattr(self._tls, "last_truncated", False))

    @staticmethod
    def _finish_reason(response: Any) -> str:
        """提取 ``finish_reason``（OpenAI 兼容响应在 ``response_metadata`` 内）。"""
        meta = getattr(response, "response_metadata", None) or {}
        if not isinstance(meta, dict):
            return ""
        return str(meta.get("finish_reason") or "").lower()

    def _invoke(self, task_type: str, system_prompt: str, user_prompt: str,
                tier: str | None = None) -> tuple[str, str]:
        """实际调用（返回 ``(文本, finish_reason)``）。

        错误处理（FR-042，实证 #20：网关 504 时每章空耗 9 分钟、日志整页 HTML）：
        ① 异常**分类**（gateway/timeout/rate_limit/client/other）并压成一句话；
        ② 网关类错误**指数退避**后重试；
        ③ 重试耗尽且当前是 quality 档 → **自动降级 fast 档**单次重写（宁要降级稿，
           不要失败章——与"占位项防静默漏检"同一哲学：观测到问题必须改变流程走向）。
        """
        model_tier = tier or self.config.tier_of(task_type)
        messages = [("system", system_prompt), ("human", user_prompt)]
        self._tls.last_truncated = False

        # 熔断：该档位近期已被判定不可用 → 直接走降级档，不再浪费重试预算
        if (model_tier != "fast" and self.config.gateway_fallback_to_fast
                and self._tier_in_cooldown(model_tier)):
            logger.warning("档位 {} 处于网关故障冷却期（{:.0f}s 后恢复），"
                           "本次直接用 fast 档: task={}",
                           model_tier,
                           self._tier_unavailable.get(model_tier, 0) - time.time(),
                           task_type)
            return self._invoke_with_retries("fast", messages, task_type, attempts=1)

        try:
            return self._invoke_with_retries(model_tier, messages, task_type,
                                             attempts=self.config.retry_times)
        except LLMError as exc:
            kind = getattr(exc, "kind", "")
            if kind in _SERVER_RETRYABLE and model_tier != "fast":
                self._mark_tier_unavailable(model_tier)     # FR-045：熔断该档位
            if kind not in _SERVER_RETRYABLE or model_tier == "fast" \
                    or not self.config.gateway_fallback_to_fast:
                raise
            logger.warning(
                "LLM 调用重试耗尽且为网关类错误，自动降级 fast 档重写: "
                "task={} tier={} 原因={}",
                task_type, model_tier, exc,
            )
            try:
                content, finish_reason = self._invoke_with_retries(
                    "fast", messages, task_type, attempts=1)
                logger.warning("已用 fast 档完成降级生成: task={}（质量可能略低，"
                               "建议服务恢复后对该文档重新生成）", task_type)
                return content, finish_reason
            except LLMError as fallback_exc:
                raise LLMError(
                    f"{exc}；降级 fast 档仍失败：{fallback_exc}", kind=kind
                ) from fallback_exc

    # ------------------------------------------------------------------ #
    # 档位熔断（FR-045，实证 #21/22）
    # ------------------------------------------------------------------ #
    def _tier_in_cooldown(self, tier: str) -> bool:
        with self._breaker_lock:
            return self._tier_unavailable.get(tier, 0.0) > time.time()

    def _mark_tier_unavailable(self, tier: str) -> None:
        """把档位标记为冷却中（网关类错误连续失败后的确定性结论）。"""
        cooldown = max(0, int(getattr(self.config, "gateway_cooldown_sec", 0) or 0))
        with self._breaker_lock:
            self._tier_unavailable[tier] = time.time() + cooldown
        if cooldown:
            logger.warning("档位 {} 已熔断，{}s 内的调用将直接走 fast 档（FR-045）",
                           tier, cooldown)

    def tier_status(self) -> dict[str, float]:
        """各档位熔断剩余秒数（供自检/日志）。"""
        now = time.time()
        with self._breaker_lock:
            return {tier: round(until - now, 1)
                    for tier, until in self._tier_unavailable.items()
                    if until > now}

    # ------------------------------------------------------------------ #
    # token 用量与成本（FR-055，批次 3-3）
    #   背景：过去 LLM 调用**不采集 usage**，成本完全是黑盒——
    #   一份标书跑完花了多少 token/多少钱，页面与日志都答不上来。
    #   现按档位累计；单价由配置提供（留空只算 token，不猜价格，见 D38 同源原则）。
    # ------------------------------------------------------------------ #
    def usage_snapshot(self, reset: bool = False) -> dict[str, Any]:
        """返回累计 token 用量与（可选）估算费用。

        Args:
            reset: 是否清零累计值（页面"本次生成"统计用）。
        """
        with self._usage_lock:
            by_tier = {tier: dict(values) for tier, values in self._usage.items()}
            if reset:
                self._usage.clear()
        input_tokens = sum(v.get("input", 0) for v in by_tier.values())
        output_tokens = sum(v.get("output", 0) for v in by_tier.values())
        calls = sum(v.get("calls", 0) for v in by_tier.values())
        cost = self._estimate_cost(by_tier)
        return {
            "by_tier": by_tier,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "calls": calls,
            "cost_estimate": cost,
            "currency": "CNY",
            "pricing_configured": bool(self.config.pricing),
        }

    def _estimate_cost(self, by_tier: dict[str, dict[str, int]]) -> float | None:
        """按配置单价估算费用；未配置单价返回 None（**不猜价格**）。"""
        pricing = getattr(self.config, "pricing", None) or {}
        if not pricing:
            return None
        total = 0.0
        for tier, values in by_tier.items():
            model_name = self.config.models[tier].model_name if tier in self.config.models else tier
            price = pricing.get(model_name) or pricing.get(tier)
            if not price:
                continue
            total += (values.get("input", 0) / 1000.0) * float(price.get("input", 0) or 0)
            total += (values.get("output", 0) / 1000.0) * float(price.get("output", 0) or 0)
        return round(total, 4)

    def _record_usage(self, tier: str, response: Any) -> None:
        """从响应中采集 token 用量（langchain ``usage_metadata`` 或 OpenAI ``token_usage``）。"""
        usage = getattr(response, "usage_metadata", None)
        if not isinstance(usage, dict):
            meta = getattr(response, "response_metadata", None) or {}
            usage = meta.get("token_usage") if isinstance(meta, dict) else None
        if not isinstance(usage, dict):
            return
        prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if not prompt and not completion:
            return
        with self._usage_lock:
            bucket = self._usage.setdefault(tier, {"input": 0, "output": 0, "calls": 0})
            bucket["input"] += prompt
            bucket["output"] += completion
            bucket["calls"] += 1

    def _invoke_with_retries(self, model_tier: str, messages: list,
                             task_type: str, attempts: int) -> tuple[str, str]:
        """带重试的单档位调用（``attempts`` 允许降级路径只打一发）。"""
        client = self._build_client(model_tier)
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                started = time.time()
                response = client.invoke(messages)
                content = getattr(response, "content", None)
                finish_reason = self._finish_reason(response)
                if content is None or not str(content).strip():
                    raise LLMError("模型返回内容为空")
                self._tls.last_truncated = finish_reason == "length"
                self._record_usage(model_tier, response)      # FR-055：采集 token 用量
                logger.debug(
                    "LLM 调用成功 task={} tier={} 耗时={:.1f}s finish_reason={}",
                    task_type, model_tier, time.time() - started, finish_reason or "-",
                )
                return str(content), finish_reason
            except Exception as exc:  # noqa: BLE001 - 统一分类与重试
                last_error = exc
                kind, brief = _classify_error(exc, self.config.request_timeout_sec)
                logger.warning(
                    "LLM 调用失败 task={} tier={} 第{}/{}次 [{}]: {}",
                    task_type, model_tier, attempt, attempts, kind, brief,
                )
                if attempt < attempts:
                    # 网关类错误指数退避（服务端过载时立刻重打只会更糟）
                    multiplier = (2 ** (attempt - 1)) if kind in _SERVER_RETRYABLE else 1
                    time.sleep(self.config.retry_delay_sec * attempt * multiplier)

        kind, brief = _classify_error(last_error, self.config.request_timeout_sec)
        raise LLMError(
            f"LLM 调用失败（已重试 {attempts} 次，{kind}）: {brief}", kind=kind
        ) from last_error

    #: JSON 解析失败时追加的严格提示（2026-09-14：实测可救回解析失败）
    STRICT_JSON_SUFFIX = (
        "\n\n【输出格式强制要求】只输出合法 JSON，不要输出任何解释、前后缀、Markdown 代码块标记。"
        "若没有内容，输出 []。"
    )

    def call_json(self, task_type: str, system_prompt: str, user_prompt: str,
                  tier: str | None = None) -> Any:
        """调用 LLM 并解析为 JSON（dict / list）。

        三级兜底：① 原样调用 → ② 同档位追加严格 JSON 提示重试
        （``json_strict_retry``）→ ③ 降级 fast 档重试（``json_fallback_to_fast``）。

        **截断特例**：若 ``finish_reason == length``（输出被 ``max_tokens`` 截断），
        则不再原样重试（必然再次截断），而是
        - 能救出部分结果 → 告警返回（上层应缩小输入补全，避免漏项）；
        - 完全救不出 → 抛 :class:`LLMTruncatedError`，提示上层缩小输入。
        """
        model_tier = tier or self.config.tier_of(task_type)
        self._tls.last_truncated = False          # 若 call 被替身覆盖，保持干净状态
        raw = self.call(task_type, system_prompt, user_prompt, tier=model_tier)
        truncated = self.was_truncated()
        parsed = self.extract_json(raw)
        if parsed is not None:
            if truncated:
                logger.warning(
                    "模型输出被 max_tokens 截断，已抢救出部分结果 "
                    "task={} tier={}（结果可能不完整，应由上层缩小输入补全）",
                    task_type, model_tier,
                )
            return parsed

        if truncated:
            raise LLMTruncatedError(
                f"LLM 输出被 max_tokens 截断，JSON 不完整"
                f"（task={task_type}, tier={model_tier}）：请缩小输入后重试"
            )

        # ② 同档位严格提示重试（模型偶尔会夹杂解释文字导致解析失败）
        if self.config.json_strict_retry:
            logger.warning("JSON 解析失败，追加严格提示重试: task={}", task_type)
            raw = self.call(task_type, system_prompt,
                            user_prompt + self.STRICT_JSON_SUFFIX, tier=model_tier)
            if self.was_truncated():
                raise LLMTruncatedError(
                    f"LLM 输出被 max_tokens 截断（task={task_type}, tier={model_tier}）"
                    "：请缩小输入后重试"
                )
            parsed = self.extract_json(raw)
            if parsed is not None:
                return parsed

        # ③ 降级 fast 档
        if self.config.json_fallback_to_fast and model_tier != "fast":
            logger.warning("JSON 解析仍失败，降级 fast 档重试: task={}", task_type)
            raw = self.call(task_type, system_prompt, user_prompt, tier="fast")
            parsed = self.extract_json(raw)
            if parsed is not None:
                return parsed

        raise LLMError("LLM 返回内容无法解析为 JSON")

    # ------------------------------------------------------------------ #
    # JSON 提取（可单测）
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_json(text: str) -> Any | None:
        """尽力从文本中提取 JSON 对象或数组；失败返回 None。

        依次尝试（后者为前者的"修复版"）：
        ① 原样 → ② 代码块围栏 → ③ JSONL 逐行 → ④ 括号配对的 ``[...]``
        → ⑤ 括号配对的 ``{...}`` → ⑥ 上述候选的脏数据修复版
        （全角引号/裸换行/尾随逗号/悬空键/截断补全）。

        两个顺序约定：
        - **数组优先于对象**：需求提取期望数组，截断的 ``[{"a":1},{"b":``
          应救回 ``[{"a":1}]`` 而非退化成 ``{"a":1}``；
        - **JSONL 先于括号扫描**：多行多对象输出必须收全，不能只取第一行。
        """
        if not text or not isinstance(text, str):
            return None

        strict: list[str] = [text.strip()]
        for match in _FENCE_RE.findall(text):
            strict.append(match.strip())

        # ①② 原样与围栏内容先做**精确解析**（可信度最高，必须先于一切启发式）
        for candidate in strict:
            if not candidate:
                continue
            try:
                return json.loads(candidate)
            except (json.JSONDecodeError, TypeError):
                continue

        # ③ JSONL：多行多对象收全（否则会被括号扫描截成第一行那一个）
        jsonl = LLMClient.extract_jsonl(text)
        if jsonl is not None:
            return jsonl

        # ④⑤ 括号配对（数组优先）：**片段与其修复版相邻**，避免低优先候选抢先命中
        #     （如 ``[{"a":1},{"b":2},]`` 必须由数组的修复版救回，而非退化成首个对象）
        candidates: list[str] = []
        seen: set[str] = set()

        def _collect(candidate: str | None) -> None:
            for variant in (candidate, _repair_json_text(candidate or "")):
                if variant and variant not in seen:
                    seen.add(variant)
                    candidates.append(variant)

        for opener, closer in (("[", "]"), ("{", "}")):
            _collect(_scan_balanced_json(text, opener, closer))

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except (json.JSONDecodeError, TypeError):
                continue
        return None

    @staticmethod
    def extract_jsonl(text: str) -> list[Any] | None:
        """按行解析多个 JSON 对象（模型偶尔逐行输出，而非一个数组）。

        仅在**识别到 ≥2 个**整行对象时生效：
        - 单行对象交由常规候选处理（避免把 dict 任务的返回强转成 list）；
        - 多行缩进的普通 JSON 无整行对象，天然不触发。
        """
        if not text or not isinstance(text, str):
            return None
        objects: list[Any] = []
        for line in text.splitlines():
            line = _repair_json_text(line.strip().rstrip(","))
            if line.startswith("{") and line.endswith("}"):
                try:
                    objects.append(json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    continue
        return objects if len(objects) >= 2 else None
