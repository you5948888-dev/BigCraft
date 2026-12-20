"""类型化配置访问层（AppConfig）。

依据 docs/03 §5.1：
- 集中声明所有配置路径与默认值；
- 各模块只接收类型化对象，禁止以字符串路径直接 ``config.get(...)``；
- 路径缺失或结构非法 → 启动即失败（fail-fast）。

配置来源分两层（依据 D08）：
- ``.env``      : 敏感信息（API Key 等），不进版本控制；
- ``config.yaml`` / ``document_types.yaml`` : 业务配置，进版本控制。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# 项目根目录：src/config.py -> src -> <root>
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_DOC_TYPES_PATH = PROJECT_ROOT / "config" / "document_types.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

VALID_LEVELS = ("MUST", "SHOULD", "MAY")


class ConfigError(Exception):
    """配置缺失或结构非法。启动阶段抛出，禁止带病运行。"""


# --------------------------------------------------------------------------- #
# 加载工具
# --------------------------------------------------------------------------- #
def _require(data: dict, key: str, ctx: str) -> Any:
    """从映射中取必填项，缺失即抛 ConfigError。"""
    if not isinstance(data, dict) or key not in data or data[key] is None:
        raise ConfigError(f"缺少配置项: {ctx}.{key}")
    return data[key]


def _first_env(*names: str) -> str:
    """按顺序取第一个有值的环境变量；命中非首选名时提示迁移。

    用途：变量改名期间的向后兼容（如 ``LLM_API_KEY`` ← 旧名 ``DEEPSEEK_API_KEY``），
    既保证既有部署不被打破，又能把"该改配置了"明确告诉运维。
    """
    for index, name in enumerate(names):
        value = os.getenv(name, "").strip()
        if value:
            if index > 0:
                print(f"[配置提示] 环境变量 {name} 已更名为 {names[0]}"
                      f"（旧名仍兼容，建议尽快更新 .env）")
            return value
    return ""


def _load_yaml(path: Path) -> dict:
    """加载 YAML，根节点必须是映射。"""
    if not path.exists():
        raise ConfigError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件根节点必须为映射: {path}")
    return data


# --------------------------------------------------------------------------- #
# 配置数据类
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParserConfig:
    provider: str
    ocr_enabled: bool                       # 官方协议 is_ocr
    timeout: int
    max_file_size_mb: int
    poll_interval_sec: int
    #: 官方协议参数（v4 批量解析）
    language: str = "ch"
    model_version: str = "vlm"              # pipeline / vlm / MinerU-HTML
    enable_formula: bool = True
    enable_table: bool = True


@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    temperature: float | None
    max_tokens: int
    supports_temperature: bool
    #: True 时经 chat_template_kwargs 关闭 Qwen3 系列的思考模式
    #（保证 JSON 输出稳定、降低 token 消耗；vLLM OpenAI 兼容端点透传）
    disable_thinking: bool = False


@dataclass(frozen=True)
class LLMConfig:
    models: dict[str, ModelConfig]
    routing: dict[str, str]
    retry_times: int
    retry_delay_sec: float
    request_timeout_sec: int
    json_fallback_to_fast: bool
    api_key: str
    base_url: str
    #: JSON 解析失败时，同档位追加"只输出 JSON"严格提示重试一次
    json_strict_retry: bool = True
    #: 网关类错误（502/503/504/超时/429）重试耗尽后，非 fast 档自动降级 fast 档
    #: 单次重写（FR-042，实证 #20：宁要降级稿，不要失败章）。设为 false 可关闭。
    gateway_fallback_to_fast: bool = True
    #: 档位熔断冷却秒数（FR-045，实证 #21/22）：网关类错误连续失败后，
    #: 该档位在冷却期内直接被跳过（走 fast），避免每章节重复浪费重试预算。0 = 关闭。
    gateway_cooldown_sec: int = 180
    #: token 计价（FR-055，3-3 批次）：``{模型名或档位: {"input": 元/千token, "output": 元/千token}}``。
    #: **留空则只统计 token、不估算费用**——价格以服务方官方价目为准，
    #: 由运维填写，系统不猜（D38 同源：不编造数字）。
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    def tier_of(self, task_type: str) -> str:
        """按路由表返回任务所属模型档位；未配置时回退 fast。"""
        return self.routing.get(task_type, "fast")

    def model_for(self, task_type: str) -> ModelConfig:
        """按任务类型返回模型配置。"""
        return self.models[self.tier_of(task_type)]


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str
    model_name: str
    device: str
    #: True 时仅使用本地已下载的模型，绝不触发联网下载（避免离线环境下长时间挂起）
    local_files_only: bool = True
    #: provider=openai_api 时使用（从 .env 读取：EMBEDDING_API_KEY / EMBEDDING_API_BASE_URL）
    api_key: str = ""
    api_base: str = ""


@dataclass(frozen=True)
class VLMConfig:
    """多模态模型（VLM）配置。

    2026-09-15 新增并**实测**：端点 50179 对外 id 为 ``DeepDecide-vl-7b``
    （vLLM 实际加载 Qwen2.5-VL-32B-Instruct，``max_model_len=20000``），文本调用已通。

    用途**预留**：招标文件中的图纸/截图/图章、扫描件的图像级理解。
    当前解析链路走 MinerU（自带 OCR 与版面分析），因此 ``enabled=false`` 时
    不参与任何流程；启用前需先有明确调用方（避免"配置了没人用"的死配置）。
    ``api_key`` / ``api_base`` 从 .env 读取：``VLM_API_KEY`` / ``VLM_API_BASE_URL``。
    """

    provider: str
    model_name: str
    enabled: bool = False
    max_tokens: int = 2048
    temperature: float | None = 0.2
    api_key: str = ""
    api_base: str = ""

    @property
    def ready(self) -> bool:
        """是否具备实际调用条件（已启用且端点/模型名齐备）。"""
        return bool(self.enabled and self.api_base and self.model_name)


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int
    min_tokens: int
    overlap_ratio: float
    keep_table_with_context: bool


@dataclass(frozen=True)
class ReviewGateConfig:
    enabled: bool


@dataclass(frozen=True)
class RequirementClassificationConfig:
    version: int
    scope: str
    negation_prefixes: list[str]
    example_leads: list[str]
    interceptors: list[str]
    levels: dict[str, list[str]]
    rule_level_priority: str
    llm_rule_conflict_policy: str
    default_level: str
    review_when: list[str]
    review_gate: ReviewGateConfig


@dataclass(frozen=True)
class StrategyRule:
    when: dict
    then: str


@dataclass(frozen=True)
class KnowledgeConfig:
    chroma_persist_dir: str
    top_k: int
    similarity_threshold: float
    #: 示例数据是否**参与生成**（C24/FR-031）：默认 `True` = **排除**。
    #: 理由：知识库无真实资料时，宁可"引用为空"（如实），也不能把示例资质当真实内容
    #: 写进标书；演示检索链路时可临时改为 `false`（此时引用会带"示例数据"标注）。
    exclude_example_data: bool = True
    #: 中标项目回流内容的检索加权（FR-017）：相似度 +boost，让"中标方案"优先被参考。
    #: 0 = 不加权（仍可检索到，只是不优先）。
    won_bid_boost: float = 0.05


#: 默认分册归类（FR-053，D60）：键=分册名，值=该分册的文档编号（顺序=合并顺序）。
#: 之所以给出默认值：即使 config.yaml 没写 `bid_volumes`，合并成册也能工作；
#: 想调整分册口径（如把"技术偏离表"放进商务标），**改配置即可，不改代码**（原则 1）。
DEFAULT_BID_VOLUMES: dict[str, list[str]] = {
    "商务标": ["DOC-01", "DOC-03", "DOC-05"],
    "技术标": ["DOC-06", "DOC-07", "DOC-08", "DOC-09", "DOC-10", "DOC-13", "DOC-14"],
    "资格标": ["DOC-02", "DOC-04", "DOC-11", "DOC-12"],
    "内部材料（不进标书）": ["DOC-15", "DOC-16"],
}


@dataclass(frozen=True)
class GenerationConfig:
    """并发生成配置。

    文档之间相互独立，LLM 调用为 I/O 密集，线程池并行可显著缩短批量生成时长；
    ``workers=1`` 时退化为串行（旧行为）。
    ``doc_timeout_sec`` 为单文档看门狗：并行模式下超时即标记该文档失败并继续，
    避免异常挂起耗尽整夜（2026-09-13 事故后的加固）。
    """

    workers: int = 4
    doc_timeout_sec: int = 1800
    #: 单章**目标字数**（FR-052，3-1 批次）：注入 Prompt 引导篇幅；0 表示不限制
    section_target_words: int = 900
    #: 单章**最低期望字数**：低于此值在"需人工处理章节"中提示（属提示，不阻断）
    section_min_words: int = 400
    #: 每章保留的历史快照条数（FR-056，4-1 批次）；0 = 不裁剪（谨慎：快照是纯文本，增长很慢）
    section_history_keep: int = 20


@dataclass(frozen=True)
class DatabaseConfig:
    path: str


@dataclass(frozen=True)
class OutputConfig:
    default_font_heading: str
    default_font_body: str
    default_font_size_pt: int
    #: 正文行距（倍数），依据 docs/12 Q-08 定稿：1.5
    line_spacing: float
    page_margin_cm: dict[str, float]


@dataclass(frozen=True)
class ComplianceConfig:
    must_response_threshold: float
    should_response_threshold: float
    taboo_words_file: str
    rules_file: str
    #: 错别字与用字规范词表（FR-061 / C26）：词表驱动、专家可维护（原则 1）
    typo_words_file: str = "knowledge_base/rule/typo_words.json"
    #: 查重相似度阈值（FR-016）：字符 4-gram + Jaccard，≥ 该值即报；默认 0.75 偏保守
    duplication_threshold: float = 0.75
    #: 查重最短比对段落长度：太短的段落（"详见附件"）比对没有意义
    duplication_min_chars: int = 60


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    file: str
    rotation: str
    retention: str


@dataclass(frozen=True)
class BlindingConfig:
    """暗标（匿名化）配置（FR-057，4-1 批次）。

    暗标 = 评审前隐去投标人身份：**生成时不注入公司资料**、正文不得出现
    公司名/人名/标识，**导出时清空文档属性**（作者/公司等元数据）。
    ``exclude_docs`` 用于保留"必须署名"的文档（如 DOC-01 投标函）——
    这类文档本来就要写投标人名称，纳入暗标约束反而会生成出错误内容。
    """

    #: 投标人公司名称（多个）：既是暗标自查的比对词，也是生成期的禁用词来源
    company_names: list[str] = field(default_factory=list)
    #: 新建项目默认是否暗标（每个项目可单独开关，以项目设置为准）
    default_mode: bool = False
    #: 不参与暗标约束的文档编号（必须署名的文档：投标函 / 企业简介 / 拟派人员介绍）
    exclude_docs: list[str] = field(default_factory=lambda: ["DOC-01", "DOC-02", "DOC-12"])
    #: 导出暗标文件时写入的封面/页眉替代名（留空则用"投标文件"）
    anonymized_label: str = "投标文件"


@dataclass(frozen=True)
class DocumentTypeSpec:
    """单个文档类型规格（来自 document_types.yaml）。"""

    doc_id: str
    key: str
    name: str
    generator: str
    llm_tier: str | None
    knowledge_bases: list[str]
    output_format: str
    priority: str
    generator_params: dict = field(default_factory=dict)
    source_categories: list[str] = field(default_factory=list)
    is_system_output: bool = False


@dataclass(frozen=True)
class AppConfig:
    """全局配置对象（唯一配置入口）。"""

    parser: ParserConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    vlm: VLMConfig
    chunking: ChunkingConfig
    requirement_classification: RequirementClassificationConfig
    categories: list[str]
    strategy_rules: list[StrategyRule]
    response_criteria: dict[str, str]
    deviation_criteria: dict[str, str]
    knowledge: KnowledgeConfig
    generation: GenerationConfig
    database: DatabaseConfig
    output: OutputConfig
    compliance: ComplianceConfig
    logging: LoggingConfig
    #: 暗标（匿名化）配置（FR-057，4-1 批次）；未配置段时用内置默认
    blinding: BlindingConfig
    document_types: dict[str, DocumentTypeSpec]
    #: 分册归类（FR-053，3-2 批次）：`{"商务标": ["DOC-01", ...], ...}`。
    #: 键即分册名，值为该分册包含的文档编号（顺序即合并顺序）。
    bid_volumes: dict[str, list[str]]

    # -- 便捷访问 ---------------------------------------------------------- #
    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    def doc_type_spec(self, doc_type: str) -> DocumentTypeSpec:
        """按 doc_id / key 查找文档类型规格。"""
        if doc_type in self.document_types:
            return self.document_types[doc_type]
        for spec in self.document_types.values():
            if spec.key == doc_type:
                return spec
        raise ConfigError(f"未注册的文档类型: {doc_type}")

    def bid_document_types(self) -> dict[str, DocumentTypeSpec]:
        """返回 16 种投标文档（排除系统输出文档）。"""
        return {k: v for k, v in self.document_types.items() if not v.is_system_output}

    # -- 加载 -------------------------------------------------------------- #
    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        document_types_path: str | Path | None = None,
        env_path: str | Path | None = None,
    ) -> "AppConfig":
        """按 .env → config.yaml → document_types.yaml 顺序加载配置。"""
        env_file = Path(env_path) if env_path else DEFAULT_ENV_PATH
        if env_file.exists():
            load_dotenv(env_file)

        raw = _load_yaml(Path(config_path) if config_path else DEFAULT_CONFIG_PATH)
        raw_doc_types = _load_yaml(
            Path(document_types_path) if document_types_path else DEFAULT_DOC_TYPES_PATH
        )

        return cls(
            parser=cls._build_parser(raw),
            llm=cls._build_llm(raw),
            embedding=cls._build_embedding(raw),
            vlm=cls._build_vlm(raw),
            chunking=cls._build_chunking(raw),
            requirement_classification=cls._build_requirement_classification(raw),
            categories=list(_require(raw, "categories", "root")),
            strategy_rules=cls._build_strategy_rules(raw),
            response_criteria=dict(_require(raw, "response_criteria", "root")),
            deviation_criteria=dict(_require(raw, "deviation_criteria", "root")),
            knowledge=cls._build_knowledge(raw),
            generation=cls._build_generation(raw),
            database=DatabaseConfig(path=_require(_require(raw, "database", "root"), "path", "database")),
            output=cls._build_output(raw),
            compliance=cls._build_compliance(raw),
            logging=cls._build_logging(raw),
            blinding=cls._build_blinding(raw),
            document_types=cls._build_document_types(raw_doc_types),
            bid_volumes=cls._build_bid_volumes(raw),
        )

    # -- 各段构建 ---------------------------------------------------------- #
    @staticmethod
    def _build_parser(raw: dict) -> ParserConfig:
        s = _require(raw, "parser", "root")
        return ParserConfig(
            provider=_require(s, "provider", "parser"),
            ocr_enabled=bool(_require(s, "ocr_enabled", "parser")),
            timeout=int(_require(s, "timeout", "parser")),
            max_file_size_mb=int(_require(s, "max_file_size_mb", "parser")),
            poll_interval_sec=int(_require(s, "poll_interval_sec", "parser")),
            # model_version 支持 .env 的 MINERU_MODEL 覆盖（用户已填 vlm）
            model_version=os.getenv("MINERU_MODEL", "") or s.get("model_version", "vlm"),
            language=s.get("language", "ch"),
            enable_formula=bool(s.get("enable_formula", True)),
            enable_table=bool(s.get("enable_table", True)),
        )

    @staticmethod
    def _build_llm(raw: dict) -> LLMConfig:
        """文本模型段。

        **变量命名（2026-09-15 修正）**：本项目当前接的是**公司内网部署的 vLLM 端点**
        （OpenAI 兼容），并非 DeepSeek 官方服务。历史上因 D04 先定 DeepSeek、后于
        Q-11 换成内网模型，变量名被留用为 ``DEEPSEEK_*``，容易误导运维。
        现统一为中性命名，并保留旧名兼容：

        ==================  ==============================  ==========================
        推荐（新）            旧名（兼容，已弃用）             说明
        ==================  ==============================  ==========================
        ``LLM_API_KEY``       ``DEEPSEEK_API_KEY``            文本模型密钥
        ``LLM_API_BASE_URL``  ``DEEPSEEK_API_BASE_URL``       文本模型端点（须含 /v1）
        ``LLM_MODEL``         ``COMPANY_TEXT_MODEL``（未使用） 覆盖 yaml 里的 model_name
        ==================  ==============================  ==========================
        """
        s = _require(raw, "llm", "root")
        models_raw = _require(s, "models", "llm")
        #: .env 的 LLM_MODEL 可整体覆盖各档位模型名（服务端换模型时改一行 .env 即可）
        model_override = os.getenv("LLM_MODEL", "").strip()
        models: dict[str, ModelConfig] = {}
        for tier, spec in models_raw.items():
            models[tier] = ModelConfig(
                model_name=model_override
                or _require(spec, "model_name", f"llm.models.{tier}"),
                temperature=spec.get("temperature"),
                max_tokens=int(_require(spec, "max_tokens", f"llm.models.{tier}")),
                supports_temperature=bool(spec.get("supports_temperature", True)),
                disable_thinking=bool(spec.get("disable_thinking", False)),
            )
        return LLMConfig(
            models=models,
            routing=dict(_require(s, "routing", "llm")),
            retry_times=int(s.get("retry_times", 3)),
            retry_delay_sec=float(s.get("retry_delay_sec", 2)),
            request_timeout_sec=int(s.get("request_timeout_sec", 180)),
            json_fallback_to_fast=bool(s.get("json_fallback_to_fast", True)),
            api_key=_first_env("LLM_API_KEY", "DEEPSEEK_API_KEY"),
            base_url=_first_env("LLM_API_BASE_URL", "DEEPSEEK_API_BASE_URL"),
            json_strict_retry=bool(s.get("json_strict_retry", True)),
            gateway_fallback_to_fast=bool(s.get("gateway_fallback_to_fast", True)),
            gateway_cooldown_sec=int(s.get("gateway_cooldown_sec", 180)),
            # 计价（FR-055）：留空 = 只统计 token 不估费用（价格以服务方官方为准，不猜）
            pricing={str(k): {str(kk): float(vv) for kk, vv in (v or {}).items()}
                     for k, v in (s.get("pricing") or {}).items()
                     if isinstance(v, dict)},
        )

    @staticmethod
    def _build_embedding(raw: dict) -> EmbeddingConfig:
        s = _require(raw, "embedding", "root")
        return EmbeddingConfig(
            provider=_require(s, "provider", "embedding"),
            # .env 的 EMBEDDING_MODEL 可覆盖（与 LLM_MODEL / VLM_MODEL 同款做法：
            # 换模型只改一行 .env，尤其是"本地目录 ↔ HF 名"之间切换时）
            model_name=os.getenv("EMBEDDING_MODEL", "").strip()
            or _require(s, "model_name", "embedding"),
            device=s.get("device", "cpu"),
            local_files_only=bool(s.get("local_files_only", True)),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
            api_base=os.getenv("EMBEDDING_API_BASE_URL", ""),
        )

    @staticmethod
    def _build_vlm(raw: dict) -> VLMConfig:
        """多模态模型段（可选段：缺省即视为未启用）。

        模型名支持 ``.env`` 的 ``VLM_MODEL`` 覆盖（与 ``MINERU_MODEL`` 同款做法）——
        服务端换模型时改 .env 即可，无需改代码。
        """
        s = raw.get("vlm") or {}
        temperature = s.get("temperature")
        return VLMConfig(
            provider=s.get("provider", "openai_api"),
            model_name=os.getenv("VLM_MODEL", "") or s.get("model_name", ""),
            enabled=bool(s.get("enabled", False)),
            max_tokens=int(s.get("max_tokens", 2048)),
            temperature=None if temperature is None else float(temperature),
            api_key=os.getenv("VLM_API_KEY", ""),
            api_base=os.getenv("VLM_API_BASE_URL", ""),
        )

    @staticmethod
    def _build_chunking(raw: dict) -> ChunkingConfig:
        s = _require(raw, "chunking", "root")
        return ChunkingConfig(
            max_tokens=int(_require(s, "max_tokens", "chunking")),
            min_tokens=int(s.get("min_tokens", 300)),
            overlap_ratio=float(_require(s, "overlap_ratio", "chunking")),
            keep_table_with_context=bool(s.get("keep_table_with_context", True)),
        )

    @staticmethod
    def _build_requirement_classification(raw: dict) -> RequirementClassificationConfig:
        s = _require(raw, "requirement_classification", "root")
        gate_raw = s.get("review_gate") or {}
        return RequirementClassificationConfig(
            version=int(s.get("version", 1)),
            scope=s.get("scope", "requirement"),
            negation_prefixes=list(_require(s, "negation_prefixes", "requirement_classification")),
            example_leads=list(s.get("example_leads", [])),
            interceptors=list(s.get("interceptors", [])),
            levels={k: list(v) for k, v in _require(s, "levels", "requirement_classification").items()},
            rule_level_priority=s.get("rule_level_priority", "highest"),
            llm_rule_conflict_policy=s.get("llm_rule_conflict_policy", "highest"),
            default_level=s.get("default_level", "SHOULD"),
            review_when=list(s.get("review_when", [])),
            review_gate=ReviewGateConfig(enabled=bool(gate_raw.get("enabled", True))),
        )

    @staticmethod
    def _build_strategy_rules(raw: dict) -> list[StrategyRule]:
        rules = _require(raw, "strategy_rules", "root")
        if not isinstance(rules, list) or not rules:
            raise ConfigError("strategy_rules 必须是非空列表")
        out: list[StrategyRule] = []
        for idx, item in enumerate(rules):
            when = _require(item, "when", f"strategy_rules[{idx}]")
            then = _require(item, "then", f"strategy_rules[{idx}]")
            out.append(StrategyRule(when=dict(when), then=then))
        return out

    @staticmethod
    def _build_generation(raw: dict) -> GenerationConfig:
        s = raw.get("generation") or {}
        return GenerationConfig(
            workers=max(1, int(s.get("workers", 4))),
            doc_timeout_sec=max(0, int(s.get("doc_timeout_sec", 1800))),
            section_target_words=max(0, int(s.get("section_target_words", 900))),
            section_min_words=max(0, int(s.get("section_min_words", 400))),
            section_history_keep=max(0, int(s.get("section_history_keep", 20))),
        )

    @staticmethod
    def _build_blinding(raw: dict) -> BlindingConfig:
        """暗标配置（FR-057）。整段可缺省——未配置时用内置默认（不开启、无公司名）。"""
        section = raw.get("blinding")
        if not isinstance(section, dict):
            return BlindingConfig()
        names = [str(n).strip() for n in (section.get("company_names") or [])
                 if str(n).strip()]
        default_excludes = ["DOC-01", "DOC-02", "DOC-12"]
        excludes = [str(d).strip() for d in (section.get("exclude_docs") or default_excludes)
                    if str(d).strip()]
        return BlindingConfig(
            company_names=names,
            default_mode=bool(section.get("default_mode", False)),
            exclude_docs=excludes or default_excludes,
            anonymized_label=str(section.get("anonymized_label") or "投标文件"),
        )

    @staticmethod
    def _build_bid_volumes(raw: dict) -> dict[str, list[str]]:
        """分册归类（FR-053）。缺配置时用内置默认（商务/技术/资格 + 内部材料）。"""
        volumes = raw.get("bid_volumes")
        if not isinstance(volumes, dict) or not volumes:
            return dict(DEFAULT_BID_VOLUMES)
        out: dict[str, list[str]] = {}
        for name, doc_types in volumes.items():
            if isinstance(doc_types, list) and doc_types:
                out[str(name)] = [str(item) for item in doc_types]
        return out or dict(DEFAULT_BID_VOLUMES)

    @staticmethod
    def _build_knowledge(raw: dict) -> KnowledgeConfig:
        s = _require(raw, "knowledge", "root")
        return KnowledgeConfig(exclude_example_data=bool(s.get("exclude_example_data", True)),
                               won_bid_boost=float(s.get("won_bid_boost", 0.05)),
            chroma_persist_dir=_require(s, "chroma_persist_dir", "knowledge"),
            top_k=int(s.get("top_k", 5)),
            similarity_threshold=float(s.get("similarity_threshold", 0.65)),
        )

    @staticmethod
    def _build_output(raw: dict) -> OutputConfig:
        s = _require(raw, "output", "root")
        return OutputConfig(
            default_font_heading=s.get("default_font_heading", "黑体"),
            default_font_body=s.get("default_font_body", "宋体"),
            default_font_size_pt=int(s.get("default_font_size_pt", 12)),
            line_spacing=float(s.get("line_spacing", 1.5)),
            page_margin_cm=dict(s.get("page_margin_cm", {})),
        )

    @staticmethod
    def _build_compliance(raw: dict) -> ComplianceConfig:
        s = _require(raw, "compliance", "root")
        return ComplianceConfig(
            must_response_threshold=float(s.get("must_response_threshold", 0.98)),
            should_response_threshold=float(s.get("should_response_threshold", 0.90)),
            taboo_words_file=_require(s, "taboo_words_file", "compliance"),
            rules_file=_require(s, "rules_file", "compliance"),
            typo_words_file=str(s.get("typo_words_file")
                                or "knowledge_base/rule/typo_words.json"),
            duplication_threshold=float(s.get("duplication_threshold", 0.75)),
            duplication_min_chars=max(0, int(s.get("duplication_min_chars", 60))),
        )

    @staticmethod
    def _build_logging(raw: dict) -> LoggingConfig:
        s = _require(raw, "logging", "root")
        return LoggingConfig(
            level=s.get("level", "INFO"),
            file=_require(s, "file", "logging"),
            rotation=s.get("rotation", "10 MB"),
            retention=s.get("retention", "30 days"),
        )

    @staticmethod
    def _build_document_types(raw: dict) -> dict[str, DocumentTypeSpec]:
        table = _require(raw, "document_types", "root")
        specs: dict[str, DocumentTypeSpec] = {}
        for doc_id, item in table.items():
            specs[doc_id] = DocumentTypeSpec(
                doc_id=doc_id,
                key=_require(item, "key", f"document_types.{doc_id}"),
                name=_require(item, "name", f"document_types.{doc_id}"),
                generator=_require(item, "generator", f"document_types.{doc_id}"),
                llm_tier=item.get("llm_tier"),
                knowledge_bases=list(item.get("knowledge_bases", [])),
                output_format=item.get("output_format", "docx"),
                priority=item.get("priority", "P1"),
                generator_params=dict(item.get("generator_params", {})),
                source_categories=list(item.get("source_categories", [])),
                is_system_output=bool(item.get("is_system_output", False)),
            )
        return specs


_cached: AppConfig | None = None


def get_config(reload: bool = False) -> AppConfig:
    """获取全局配置（带进程内缓存）。"""
    global _cached
    if _cached is None or reload:
        _cached = AppConfig.load()
    return _cached
