# BidCraft — AI投标文件编写系统
# API 接口文档

| 项目名称 | BidCraft |
|---------|---------|
| 文档编号 | BIDCRAFT-API-001 |
| 版本 | R0.1 |
| 状态 | 与实际代码一致 |
| 覆盖范围 | `src/` 全部公开接口 + CLI |

> 本文档依据**实际生成的代码**编写，签名与行为均可直接对照源码验证。
> 所有路径以项目根目录为基准。

---

## 1. 使用总览

系统对外暴露三种调用方式：

| 方式 | 入口 | 适用场景 |
|------|------|---------|
| Python API | `BidWritingPipeline`（`src/pipeline.py`） | 集成到其他系统、自动化脚本 |
| 命令行 | `run.py` | 运维、批处理、CI |
| Web UI | `web/app.py` + 5 个页面 | 业务人员日常使用 |

统一初始化方式：

```python
from src.pipeline import BidWritingPipeline

pipeline = BidWritingPipeline()          # 自动加载配置、建库、初始化知识库
```

---

## 2. `src/config.py` — 配置访问层

### 2.1 `AppConfig`

类型化配置对象，**唯一配置入口**。各模块禁止以字符串路径直接访问 YAML。

```python
@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    parser: ParserConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    requirement_classification: RequirementClassificationConfig
    categories: list[str]
    strategy_rules: list[StrategyRule]
    response_criteria: dict[str, str]
    deviation_criteria: dict[str, str]
    knowledge: KnowledgeConfig
    database: DatabaseConfig
    output: OutputConfig
    compliance: ComplianceConfig
    logging: LoggingConfig
    document_types: dict[str, DocumentTypeSpec]
```

| 方法 | 签名 | 说明 |
|------|------|------|
| `load` | `AppConfig.load(config_path=None, document_types_path=None, env_path=None) -> AppConfig` | 按 `.env` → `config.yaml` → `document_types.yaml` 顺序加载；缺项即抛 `ConfigError` |
| `get_config` | `get_config(reload: bool = False) -> AppConfig` | 进程内缓存的全局配置 |
| `doc_type_spec` | `doc_type_spec(doc_type: str) -> DocumentTypeSpec` | 支持 `DOC-06` 或 `technical_proposal` 两种写法；未注册抛 `ConfigError` |
| `bid_document_types` | `bid_document_types() -> dict[str, DocumentTypeSpec]` | 返回 16 种投标文档（排除系统输出） |

**异常**：

| 异常 | 触发条件 |
|------|---------|
| `ConfigError` | 配置文件不存在 / 根节点非映射 / 必填项缺失 |

**示例**：

```python
from src.config import get_config

config = get_config()
config.llm.tier_of("section_writing")        # -> "quality"
config.llm.model_for("section_writing").model_name
config.doc_type_spec("DOC-10").generator     # -> "DeviationTableGenerator"
len(config.bid_document_types())             # -> 16
```

### 2.2 关键子配置

| 类 | 关键字段 | 说明 |
|----|---------|------|
| `ModelConfig` | `model_name / temperature / max_tokens / supports_temperature` | `supports_temperature=False` 时 `LLMClient` 自动裁剪 temperature；`model_name` 可被 `.env` 的 `LLM_MODEL` 整体覆盖 |
| `EmbeddingConfig` | `provider / model_name / device / local_files_only / api_key / api_base` | **当前（D63）：`provider=sentence_transformers` + 本地 `BAAI/bge-base-zh-v1.5`（768 维）**；`local_files_only=True`（默认）时**强制 HF 离线**（`HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`，实证 #25）且不触发下载。`model_name` 支持 `.env` 的 `EMBEDDING_MODEL` 覆盖，可写**本地目录**（`models/<名>`）或 HF 规范名；`provider=openai_api` 时走内网 bgem3（可切回，见 docs/10 §4.2） |
| `VLMConfig` | `provider / model_name / enabled / max_tokens / temperature / api_key / api_base` | **多模态模型（预留）**：`enabled=false` 时不参与任何流程；`ready` 属性判断是否具备调用条件 |
| `RequirementClassificationConfig` | `levels / interceptors / negation_prefixes / example_leads / default_level / rule_level_priority / llm_rule_conflict_policy / review_when / review_gate` | 三段式判定的全部可配置项 |
| `ReviewGateConfig` | `enabled` | `True` 时存在 `needs_review=1` 即阻断生成 |
| `StrategyRule` | `when: dict / then: str` | 结构化 DSL，`op ∈ {is_true,in,contains_any,default}` |

---

## 3. `src/pipeline.py` — 主流程（核心 API）

### 3.1 `BidWritingPipeline`

```python
class BidWritingPipeline:
    def __init__(
        self,
        config: AppConfig | None = None,
        db_manager: DatabaseManager | None = None,
        ensure_knowledge_base: bool = True,
    ) -> None
```

| 参数 | 说明 |
|------|------|
| `config` | 为空时使用 `get_config()` |
| `db_manager` | 为空时按 `config.database.path` 创建；**测试可注入临时库** |
| `ensure_knowledge_base` | `True` 时首次运行自动导入 `knowledge_base/` 预置数据；失败不阻塞 |

### 3.2 分步接口

| 方法 | 签名 | 返回 | 说明 |
|------|------|------|------|
| `step_parse` | `step_parse(file_path: str \| Path, parsed_raw: dict \| None = None) -> str` | `project_id` | Phase 0 解析。`parsed_raw` 用于**离线/测试注入**，跳过 MinerU API |
| `step_analyze` | `step_analyze(project_id, progress=None) -> RequirementAnalysis` | 需求分析结果 | Phase 1：分块 → 需求提取 → 等级判定 → 评分分析 → 风险识别。`progress(phase, done, total)` 供前端展示进度；**同一项目已在分析中时抛 `AnalysisInProgressError`**（防重复触发抢资源）。结果含 `failed_chunks`（>0 表示需求清单可能不完整） |
| `step_generate` | `step_generate(project_id: str, doc_types: list[str] \| None = None, workers: int \| None = None, progress=None) -> dict` | 批量生成结果 | Phase 2。**入口执行 ReviewGate**；`progress(phase, done, total)` 为**文档粒度**进度（FR-034，phase 形如"生成 DOC-06 技术方案"）；生成成功后章节正文落库 `bid_sections`（D37） |
| `step_check` | `step_check(project_id: str, use_llm: bool = True) -> ComplianceReport` | 合规报告 | Phase 3：响应完整性 + 合规规则 |
| `run_full` | `run_full(file_path, doc_types=None, parsed_raw=None, generate=True) -> dict` | 汇总结果 | 一键执行四阶段 |

### 3.3 辅助接口

| 方法 | 说明 |
|------|------|
| `load_requirements(project_id, include_placeholders=True)` | 从库读取需求点（`RequirementPoint` 列表）；生成/合规检查传 `False` 以排除提取失败占位项 |
| `load_sections(project_id)` | 读取已生成的技术方案章节（内存缓存 → **落库章节** → 回退数据库重建）；供在线预览与合规规则检查共用 |
| `pending_reviews(project_id)` | 待人工复核的需求点 |
| `review_requirement(req_id, mandatory_level)` | 人工确认等级并解除复核标记 |

### 3.3.1 章节持久化与人工修改（FR-035，2026-09-15 新增）

| 方法 | 签名 | 说明 |
|------|------|------|
| `generated_doc_types` | `(project_id) -> list[str]` | 已生成且**章节已落库**的文档编号（供"章节编辑"下拉框） |
| `load_document_sections` | `(project_id, doc_type, version=None) -> list[BidSection]` | 按文档读章节，**只认数据库**（含人工修改），默认最新版本 |
| `update_section` | `(section_id, content, title=None) -> int` | 人工修改单章正文（不重跑 LLM），置 `edited_by_human=1` 并记操作日志；返回受影响行数 |
| `reexport_document` | `(project_id, doc_type) -> str` | **读库重新导出 docx**（复用原输出路径、更新 `generation_tasks` 字数/章节数），**不调用 LLM** |

> 设计约定（D37）：**结构化章节是唯一事实源，docx 是导出物**——
> 人工改一段不必重跑整篇，重生成也不会静默覆盖人工成果。

### 3.3.2 生成增强与项目删除（FR-046 ~ FR-048，2026-09-17，D58）

| 方法 | 签名 | 说明 |
|------|------|------|
| `supports_section_regen` | `(doc_type) -> bool` | 该文档是否支持单章重生成（逐章生成的如 DOC-06 为 `True`；整篇单 Prompt 的为 `False`） |
| `regenerate_section` | `(project_id, section_id, note="") -> BidSection` | **单章重新生成**：按最新需求重映射 + 重新检索 + 注入 `note` 补充要求；结果落库为 `gen_status='regenerated'`（**不置人工标记**）并记日志 `regenerate_section`；不支持的文档抛 `ValueError`（含指引） |
| `document_status` | `(project_id) -> list[dict]` | 每文档**最新版本**总览：编号/名称/版本/状态/字数/章节数/人工修改数/**失败章节数**/文件是否存在/错误 |
| `sections_needing_attention` | `(project_id, doc_type=None) -> list[dict]` | 需人工处理章节：**生成失败**（error）与**正文偏薄**（< 200 字，warning），含 `issue` 与 `severity` |
| `generation_settings` | `(project_id=None) -> dict` | 生成参数快照：并发/单文档超时/两档模型名/端点/网关降级与熔断策略/档位熔断剩余秒数/上次检索是否降级 |
| `probe_dependencies` | `(timeout=8) -> list[dict]` | 只读探测**文本 / 多模态 / 向量**三端点（复用 `src/validation/model_probe.py`），返回 `{name, base_url, model_name, ok, detail, dimension}` |
| `build_generation_context` | `(project_id, doc_type=None, version=None) -> GenerationContext` | 构造生成上下文（`step_generate` 与单章重生成**共用**，避免两条链路漂移） |
| `project_overview` | `(project_id) -> dict` | 影响面总览：各表记录数（`usage`）+ 产物文件数/字节数与目录（删除前预览用） |
| `delete_project` | `(project_id, remove_files=True) -> dict` | **删除项目**：单事务级联 8 张子表 + projects；`remove_files` 时删除 `data/output/<id>/`（**仅限输出目录下的直接子目录**）；`operation_logs` 保留；返回 `{deleted, counts, usage, files_removed, bytes_removed}`；项目不存在返回 `{deleted: False, reason}` |

> 数据库层对应 `DatabaseManager.delete_project` / `project_usage` / `count_sections_by_status` /
> `list_problem_sections` / `latest_document_rows`；`update_bid_section` 新增
> `gen_status` 与 `kb_citations` 可选参数（人工修改与 AI 重生成口径分开）。

### 3.3.3 生成质量与交付形态（FR-050 ~ FR-055，2026-09-17，D59–D61）

| 方法 | 签名 | 说明 |
|------|------|------|
| `default_outline` | `(doc_type="DOC-06") -> list[dict]` | 默认大纲（模板 → 扁平条目），供页面首屏与"恢复默认" |
| `load_outline` | `(project_id, doc_type="DOC-06") -> list[dict]` | **有效大纲**：项目自定义优先，否则默认模板（与生成时实际使用的结构一致） |
| `outline_source` | `(project_id) -> "custom" \| "default"` | 大纲来源（页面如实标注） |
| `save_outline` | `(project_id, items, doc_type="DOC-06") -> int` | 校验（空标题剔除 / 层级 1~3 / 非空）后落库 `project_outlines`，记日志 `edit_outline`；非法输入抛 `ValueError` |
| `reset_outline` | `(project_id) -> int` | 删除项目自定义大纲（**不改全局模板文件**） |
| `scoring_coverage` | `(project_id, doc_type=None) -> dict` | **评分点覆盖校验**（零 LLM）：`{total_items, covered, partial, missing, total_score, covered_score, coverage_rate, item_rate, items[]}`；`doc_type=None` 校验全部已生成文档；记日志 `scoring_coverage` |
| `assemble_bid` | `(project_id, include_inner=False) -> dict` | **分册合并成一本标书**：`{volumes[{name,path,docs,missing,word_count}], skipped_inner, empty_volumes, total_word_count}`；分册口径取 `config.bid_volumes`；记日志 `assemble` |
| `package_outputs` | `(project_id) -> str` | 打包项目产物为 zip（不含 zip 自身；空目录抛 `ValueError`）；记日志 `package` |
| `llm_usage` | `(reset=False) -> dict` | 累计 token 用量与（可选）估算费用：`{input_tokens, output_tokens, total_tokens, calls, cost_estimate, currency, pricing_configured, by_tier}` |
| `scoring_items` | `(project_id) -> list[ScoringItem]` | 评分项（内存缓存 → 回退数据库），供生成上下文与覆盖校验共用 |
| `doc_type_names` | `() -> dict[str, str]` | `{文档编号: 中文名}` |

**生成取消（FR-054）**：`step_generate(..., cancel_check=callable)` 与
`regenerate_section(..., cancel_check=callable)` 接受"是否已取消"回调；
回调节点在**章节之间 / 文档之间**，命中即抛 `GenerationCancelled`（
`src/generator/generators/base.py`），该文档记为"已被用户取消"，`BatchResult.cancelled=True`。
**已完成章节照常落库**（取消是止损，不是回滚）。

### 3.3.2 检查闭环批次新增（FR-019/020/024，2026-09-16）

| 方法 | 签名 | 说明 |
|------|------|------|
| `replay_parse` | `(project_id) -> ParsedDocument` | 按 `data/parsed/{project_id}.json` 原始产物**重新标准化**（FR-019 调试入口，不写库）；解析时自动留存原始 content_list |
| `scoring_status` | `(project_id) -> dict` | 评分分析三态（FR-020）：`no_hit`（未定位，附关键词命中统计）/ `no_items`（命中未解析出，建议人工确认）/ `ok` |
| `latest_document_path` | `(project_id, doc_type="DOC-06") -> str \| None` | 最近一次生成的文档输出路径（暗标自查/格式比对用） |

**阶段级门禁（FR-024）**：`step_generate` 前置"项目必须有需求点"、`step_check` 前置"必须有已生成正文"，
不满足抛 `StageError`（消息即补做路径）。与 `ReviewGateError` 组成两级拦截。

### 3.4 异常

```python
class ReviewGateError(RuntimeError):
    pending_count: int      # 待复核需求数量
```

触发条件：`step_generate` 时 `review_gate.enabled=true` 且存在 `needs_review=1` 的需求。

**示例**：

```python
from src.pipeline import BidWritingPipeline, ReviewGateError

pipeline = BidWritingPipeline()

try:
    result = pipeline.step_generate(project_id, ["DOC-06"])
except ReviewGateError as exc:
    print(f"需先复核 {exc.pending_count} 条需求")
    for req in pipeline.pending_reviews(project_id):
        pipeline.review_requirement(req.req_id, req.mandatory_level)
    result = pipeline.step_generate(project_id, ["DOC-06"])
```

**`step_generate` 返回结构**：

```json
{
  "total": 2,
  "succeeded": ["DOC-01", "DOC-05"],
  "failed": [],
  "results": {
    "DOC-01": {"output": "data/output/<pid>/DOC-01_cover_letter_v1.docx", "error": null},
    "DOC-06": {"output": null, "error": "..."}
  }
}
```

**`run_full` 返回结构**：

```json
{
  "project_id": "P7b0d7221",
  "requirements_summary": {"total": 42, "MUST": 15, "SHOULD": 20, "MAY": 7,
                            "needs_review": 6, "categories": {}},
  "pending_reviews": 6,
  "generated_documents": {"blocked": "...", "pending_reviews": 6},
  "compliance_report": {"total": 42, "fully_responded": 38, "response_rate": 90.48,
                        "critical_gaps": ["P7b0d7221-REQ-003"], "assessment": "..."}
}
```

---

## 4. `src/database/db_manager.py` — 数据访问

### 4.1 `DatabaseManager`

```python
DatabaseManager(db_path: str | Path)          # 支持 with 语句
```

**连接**：`connect()` / `conn` / `close()` / `__enter__` / `__exit__`（启用 `PRAGMA foreign_keys=ON`，`row_factory=sqlite3.Row`）

**迁移与通用查询**：

| 方法 | 说明 |
|------|------|
| `init_db()` | 执行迁移（幂等），创建 13 张表 + 索引（含 id_sections / project_outlines / id_section_versions） |
| `execute(sql, params=())` | 执行并提交 |
| `executemany(sql, seq)` | 批量执行 |
| `query(sql, params=())` | 返回 `list[sqlite3.Row]` |
| `query_one(sql, params=())` | 返回 `sqlite3.Row \| None` |
| `table_names()` | 现有表名 |
| `distinct_categories()` | `requirements.category` 去重取值（供配置校验） |

**领域方法**：

| 分组 | 方法 |
|------|------|
| 项目 | `create_project(name, tender_file, project_type, buyer_name, project_code, project_id)` / `get_project` / `list_projects` / `update_project_status` / `update_project_meta(**fields)` |
| 解析 | `insert_parsed_document(...)` / `insert_document_blocks(doc_id, blocks)` / `get_document_blocks(doc_id)` |
| 需求 | `insert_requirements(project_id, requirements)` / `query_requirements(project_id, needs_review, mandatory_level, category, status)` / `count_pending_reviews(project_id)` / `update_requirement_level(req_id, level, needs_review, review_reason)` |
| 任务 | `create_generation_task` / `finish_generation_task` / `latest_task_version` |
| **章节** | `insert_bid_sections(project_id, doc_type, version, sections)`（同版本先清后写，幂等）/ `get_bid_sections(project_id, doc_type=None, version=None)`（默认取最新版本）/ `update_bid_section(section_id, content, title=None)` / `count_edited_sections(project_id, doc_type)` |
| 检查 | `insert_compliance_check(project_id, report, task_id)` |
| 知识库 | `insert_kb_document(kb_id, source_file, file_format, doc_type, chunk_count, metadata)` / `list_kb_documents(kb_id=None)` / `delete_kb_document(kb_id, source_file)` |
| 审计 | `log_operation(action, project_id, operator, detail, duration_sec, status, error_msg)` / **`query_operation_logs(project_id=None, limit=200)`**（时间倒序，供操作时间线 FR-037 与导出） |
| 反馈 | `insert_bid_result(project_id, result, score, feedback)` |

> **注意**：`sqlite3.Row` 不支持 `.get()`；转换为领域对象请使用
> `RequirementPoint.from_mapping(row)`，其内部会 `dict(row)`。

---

## 5. `src/analyzer/` — 需求分析

### 5.1 `SemanticChunker`

```python
SemanticChunker(config.chunking).chunk(document: ParsedDocument) -> list[Chunk]
```

遵循 5 条原则：需求完整性 / 表格跟随 / ≤2500 token / 携带 heading_path / 12% 重叠。
重叠带两条护栏：不整块复制、重叠量不超过 `max_tokens`。

### 5.2 `RequirementExtractor`

```python
RequirementExtractor(config, llm_router, prompt_builder=None, classifier=None)
    .extract(document, chunks, scoring_items=None, progress=None) -> RequirementAnalysis
```

流程：逐 chunk 调 LLM（fast）→ 字段映射（`has_numeric_indicator → has_numeric`）→
按原文前 50 字去重 → 分配 `{project_id}-REQ-001` → 交给分类器。

- **单 chunk 失败不中断**，但必须走"三级降级链"而非静默丢弃（实证 #14）：
  整块 → **二分重试**（截断时，输入变小适配 `max_tokens`）→ **规则兜底**
  （命中等级关键词的句子落为需求点，全部 `needs_review=1`）→ **占位项**
  （`is_placeholder=1` + `needs_review=1`，触发 ReviewGate 阻断生成，强制人工补录）；
- 返回的 `RequirementAnalysis` 带两个计数：`failed_chunks`（彻底失败分片数）、
  `fallback_chunks`（规则兜底分片数），并写入 `operation_logs`；
- `progress(done, total)`：逐块进度回调（回调自身异常被吞掉，不影响主流程）。

`BidWritingPipeline.load_requirements(project_id, include_placeholders=True)`：
占位项默认返回（供审核页展示缺口）；**生成与合规检查内部传 `False`**，
避免"提取失败占位"被当作真实需求写进正文或计入响应缺口。

### 5.3 `RequirementClassifier`（规则权威）

```python
RequirementClassifier(config).classify(requirements: list[RequirementPoint]) -> list[RequirementPoint]
```

| 方法 | 说明 |
|------|------|
| `determine_level(text) -> LevelDecision` | 单条判定，返回 `(level, reason, matched_keyword)`——`matched_keyword` 是**决定等级的裁决词** |
| `find_all_matches(text) -> {level: [keyword]}` | 返回**全部有效命中**（按等级分组、长度降序；拦截词内部/被否定/示例语境不计入）——FR-041 关键词透明度 |
| `classify(requirements)` | 批量回填等级 / 策略 / 优先级 / 复核标记 / **命中关键词** |
| `determine_strategy(req) -> str` | 读取 `config.strategy_rules`（**顶层**） |

判定结果回填字段：`mandatory_level`、`response_strategy`、`response_priority`、
`needs_review`、`level_conflict`、`review_reason`、`has_numeric`、`numeric_detail`、
**`mandatory_keywords`（FR-041）**。

**命中关键词口径（FR-041，D48）**：裁决词排第一（它决定了等级），其余有效命中按长度降序补充，
与 LLM 提取候选合并去重，上限 10 条——专家复核时"这条为什么被判 MUST"直接可见，
无需再猜。词库唯一来源是 `config.yaml`，**界面只读**（改词必须走 100 条分级回归）。

### 5.4 `ScoringAnalyzer` / `RiskDetector`

```python
ScoringAnalyzer(config, llm_router, prompt_builder=None).analyze(document) -> list[ScoringItem]
RiskDetector(config, llm_router, prompt_builder=None).detect(document) -> list[RiskItem]
```

两者均复用 `scoring_analysis` 模板（`RiskDetector` 传 `extraction_target="风险点"`）。
`RiskDetector` 额外用 `knowledge_base/rule/compliance_rules.json` 做本地规则命中补充。

---

## 6. `src/generator/` — 文档生成

### 6.1 `DocumentFactory`

```python
DocumentFactory(config, **deps)
# deps: llm_router / prompt_builder / knowledge_manager / rag_retriever /
#       db_manager / docx_exporter / xlsx_exporter
```

| 方法 | 说明 |
|------|------|
| `create(doc_type) -> BaseGenerator` | 按 `DOC-xx` 或注册键解析并实例化；未注册抛 `UnsupportedDocType` |
| `generate(doc_type, context) -> GeneratedDocument` | 生成单个文档 |
| `generate_all(doc_types, context) -> BatchResult` | 批量生成，**失败隔离** |
| `available_types(bid_only=True)` | 可用文档编号（16 / 17） |
| `resolve_spec(doc_type) -> DocumentTypeSpec` | 解析文档类型规格 |

### 6.2 `GenerationContext`

```python
@dataclass
class GenerationContext:
    project_id: str
    project_name: str = ""
    buyer_name: str = ""
    project_type: str = "software"
    requirements: list[RequirementPoint] = []
    scoring_items: list[ScoringItem] = []
    risks: list[RiskItem] = []
    sections: list[BidSection] = []          # 已生成章节（供模拟评标复用）
    output_dir: Path = PROJECT_ROOT / "data" / "output"
    version: int = 1
    company_info: str = ""
    extra: dict = {}
```

辅助：`must_requirements` / `must_count` / `requirements_payload()`。

### 6.3 `GeneratedDocument` / `BatchResult`

```python
GeneratedDocument(doc_type, name, output_path, word_count, sections_count,
                  error_message, responding_req_ids, sections)
    .ok -> bool
    .content -> str

BatchResult(documents: dict[str, GeneratedDocument])
    .succeeded -> list[str]
    .failed -> list[str]
    .to_dict() -> dict
```

### 6.4 `BaseGenerator`

| 成员 | 说明 |
|------|------|
| 类属性 | `doc_type / key / name / prompt_template / task_type / llm_tier / knowledge_bases / output_format` |
| `generate(context) -> GeneratedDocument` | 抽象方法 |
| `retrieve(query, kb_ids, context)` | RAG 检索（失败返回占位文本，不阻塞） |
| `render_prompt(context, **extra)` | 渲染模板，返回 `(system, user)` |
| `output_path(context, suffix=None)` | `data/output/<pid>/<DOC>_<key>_v<n>.<ext>` |
| `export_docx(context, sections, title)` | 导出 Word |
| `markdown_to_sections(markdown, default_title="")` | 静态工具 |

`SimpleDocumentGenerator`：通用「渲染 Prompt → LLM → Markdown → Word」流程。

### 6.5 `PromptBuilder`

```python
PromptBuilder(template_dir=None)      # 默认 config/prompts
    .render(template_name, part="user.j2", **context) -> str
    .build(template_name, **context) -> tuple[str, str]     # (system, user)
    .list_templates() -> list[str]
```

`StrictUndefined`：模板变量缺失直接报错，避免产出错误 Prompt。
异常：`PromptTemplateNotFound`。

---

## 7. `src/checker/` — 合规检查

### 7.1 `ResponseChecker`

```python
ResponseChecker(config, llm_router, prompt_builder=None)
    .check(requirements, sections, use_llm=True) -> ComplianceReport
```

| 静态/类方法 | 说明 |
|------------|------|
| `keyword_scan(requirement_text, proposal_text) -> KeywordVerdict` | 第一层关键词扫描 |
| `extract_keywords(text) -> list[str]` | 中文 2-gram + 英文词，去停用词 |

阈值：`≥0.6 → likely_responded`、`≥0.3 → partially_matched`、`<0.3 → likely_missed`。
合并策略：**LLM 优先，关键词补充**；每条结果记录 `source ∈ {llm, keyword}` 与
`keyword_verdict / keyword_ratio` 以便追溯。

### 7.2 `ComplianceEngine`

```python
ComplianceEngine(config)
    .check_all(sections) -> ComplianceResult
    .check_taboo(content) -> list[ComplianceFinding]
    .check_rules(content) -> list[ComplianceFinding]
    .check_format(sections) -> list[ComplianceFinding]
```

`ComplianceResult.passed`：无 `critical` 级发现即为通过。

### 7.3 `QualityAssessor`

```python
QualityAssessor(config, llm_router, prompt_builder=None)
    .assess(sections, scoring_items=None) -> QualityReport
```

`QualityReport`：`scores / total_score / max_total / improvement_suggestions`，
派生属性 `percentage`、`meets_target`（目标区间 `75–80`，见 `TARGET_SCORE_RANGE`）。

### 7.3.1 引用溯源（FR-026/027，批次 3）

```python
RAGRetriever.retrieve_with_citations(query, kb_ids=None, context="", top_k=None)
    -> (拼接文本, [{kb_id, source, score, snippet, ref}])
pipeline.citation_report(project_id, doc_type="DOC-06") -> dict
    # sections[]: {section_id, title, word_count,
    #              responding: [{req_id, description, location, level, source_text, keywords}],
    #              citations: [...]}
    # kb_source_counts: {来源文件: 命中章节次数}
```

**单入口采集**：`BaseGenerator.retrieve` 是全部生成器唯一的检索入口，命中自动采集；
工厂挂载到文档与每个章节，落库 `bid_sections.kb_citations`（老库自动 ALTER 补列）。
`ref` 为稳定引用标识（kb://库/来源#内容摘要哈希）。

### 7.4 `RejectionChecker`（FR-023，废标风险 8 维度）

```python
RejectionChecker()
    .check(requirements, sections) -> RejectionReport      # 纯规则，零 LLM
    .classify_dimensions(text) -> set[str]
```

`RejectionReport.to_dict()`：`passed / total / critical / dimension_matrix / findings[]`；
finding 含 `dimension / severity / message / evidence / req_id / location / suggestion`。
两层机制、响应覆盖判定与规则口径见《04_详细设计说明书》§4.4；
规则用例集：`tests/fixtures/rejection_rules_cases.yaml`（50 条，D43 先行）。

### 7.5 `ConsistencyChecker`（FR-021，一致性）

```python
ConsistencyChecker().check(sections) -> ConsistencyReport
```

五类检查（amount_case / amount_sum / date_conflict / duration_conflict / missing_unit），
**0 误报设计**（解析不了就跳过）。详见《04_详细设计说明书》§4.5。

### 7.6 `FormatChecker`（FR-022，D45 期望共用）

```python
FormatChecker(config).check(docx_path) -> FormatReport
```

读回 docx 与 `config.output` 逐项比对（页边距/字体/字号/行距/TOC/页码/标题层级）。
`FormatReport.to_dict()`：`passed / items[{item, expected, actual, passed}]`。

### 7.7 `DarkBidChecker`（FR-040，暗标亮标自查）

```python
DarkBidChecker().check(docx_path, company_names=None) -> DarkBidReport
```

四层探测零 LLM（公司名 / docx 元数据 / 图片计数 / 隐藏白字），口径见 D44；
`DarkBidReport.to_dict()`：`passed / stats{image_count} / findings[{layer, severity, …}]`。

---

## 8. `src/knowledge/` — 知识库

### 8.1 `KnowledgeManager`

```python
KnowledgeManager(config)
    .collection(kb_id) -> Collection                       # 惰性创建
    .ingest(kb_id, documents) -> int
    .search(kb_id, query, top_k=5, where=None) -> list[RetrievedChunk]
    .search_across(kb_ids, query, top_k=5) -> list[RetrievedChunk]
    .smart_search(query, context="", top_k=5) -> list[RetrievedChunk]
    .list_knowledge_bases() -> list[dict]
    .get_kb_stats(kb_id) -> dict
    .delete(kb_id, ids) -> int
    .update(kb_id, documents) -> int
    .reset(kb_id) -> None
    .count_by_source(kb_id, source_file) -> int              # 某来源的向量条数
    .delete_by_source(kb_id, source_file) -> int             # 按来源删除，返回条数
    .route(query, context="") -> dict[str, int]              # 静态：智能选库
```

- 6 个 Collection：`kb_company / kb_project / kb_industry / kb_template / kb_material / kb_rule`
- `smart_search` 选库规则见 `SMART_ROUTING`；无命中时查全库
- Embedding：显式注入（**禁用 Chroma 内置默认**）；`local_files_only=True` 时本地无模型则跳过

### 8.2 `RAGRetriever`

```python
RAGRetriever(config, knowledge_manager=None)
    .retrieve_chunks(query, kb_ids=None, context="", top_k=None) -> list[RetrievedChunk]
    .retrieve(query, kb_ids=None, context="", top_k=None) -> str
```

按 `config.knowledge.similarity_threshold` 过滤；全部低于阈值时保留原始前 `top_k` 条。
单条内容截断至 `MAX_ITEM_CHARS`（800 字符）。

### 8.3 `KnowledgeIngestor`

```python
KnowledgeIngestor(config, knowledge_manager=None, db_manager=None)
    # 预览（只算不写）
    .build_documents(kb_id, file_path, doc_type="") -> list[dict] | None   # 不写任何存储
    .preview_file(kb_id, file_path, doc_type="") -> dict                    # 分块明细 + 统计
    # 入库
    .ingest_file(kb_id, file_path, doc_type="") -> int
    .ingest_json_to_kb(kb_id, json_path, doc_type="") -> int
    .ingest_text_file(kb_id, file_path, doc_type="") -> int
    .ingest_document_file(kb_id, file_path, doc_type="") -> int     # PDF/Word，经 MinerU
    .ingest_directory(kb_id, dir_path, doc_type="") -> int
    .ingest_company_data(root=None) -> int
    .ingest_rules(root=None) -> int
    .ingest_historical_bid(file_path, kb_id="project") -> int
    .ingest_all_defaults() -> dict[str, int]
```

支持格式：JSON / TXT / MD / PDF / DOC / DOCX。

**`preview_file` 返回结构**（Web「上传与分块预览」据此渲染，**预览阶段不写入向量库与索引表**）：

```json
{
  "source_file": "案例.pdf", "file_format": "pdf", "kb_id": "project",
  "chunk_count": 12, "total_chars": 18600, "avg_chars": 1550, "blocks": 240,
  "chunks": [{"序号": 1, "ID": "project-案例-CHUNK-0000", "字符数": 1520,
              "内容预览": "…前 200 字…", "来源": "案例.pdf",
              "章节路径": "第三章 > 3.2", "页码": 12}]
}
```

> 预览与入库使用同一构建逻辑（`build_documents`），故**预览条数 == 入库条数**（有测试保障）。

---

## 9. `src/output/` — 导出

### 9.1 `DocxExporter`

```python
DocxExporter(config)
    .export(sections, project_name, output_path,
            subtitle="投标技术文件", with_cover=True, with_toc=True) -> str
    .export_table(rows, output_path, title="", headers=None) -> str
```

支持 `**加粗**` 标记、封面、目录域（Word 中右键更新）、页眉（项目名）、页脚（页码）、
页边距与中文字体（`eastAsia` 单独设置）。

### 9.2 `XlsxExporter`

```python
XlsxExporter()
    .export_deviation(rows, output_path, sheet_name="偏离表", title="") -> str
    .export_sheet(headers, rows, output_path, sheet_name="Sheet1") -> str
```

偏离表列头固定为 `序号 | 招标要求 | 偏离状态 | 投标响应 | 说明`，自动编号 + 冻结表头 +
自动换行；同时兼容中/英文键名。

---

## 10. `src/validation/config_validator.py` — 配置校验

```python
ConfigValidator(config, db_manager=None, project_root=None)
    .validate_all() -> list[str]        # 返回错误列表，空列表表示通过
    .validate_or_raise() -> None        # 不通过抛 RuntimeError
    .check_categories() / .check_levels() / .check_document_types()
    .check_rule_json() / .check_prompt_templates()
    .deferred: list[str]                # 依赖后续批次而暂缓的项（不计入错误）
```

CLI：`python run.py verify` 或 `python -m src.validation.config_validator`

---

## 11. `src/llm/` — 模型调用

```python
LLMClient(config.llm)
    .call(task_type, system_prompt, user_prompt, tier=None) -> str
    .call_json(task_type, system_prompt, user_prompt, tier=None) -> Any
    .extract_json(text) -> Any | None                       # 静态
```

- 端点/密钥来自 `.env`：`LLM_API_BASE_URL` / `LLM_API_KEY`（旧名 `DEEPSEEK_API_BASE_URL` /
  `DEEPSEEK_API_KEY` 仍兼容，命中旧名会打印迁移提示——本项目接的是**公司内网 vLLM**）
- 按 `supports_temperature` 裁剪参数；重试 `retry_times` 次（指数退避）
- **`call_json` 三级兜底**：① 原样调用 → ② 同档位追加"只输出合法 JSON"严格提示重试
  （`json_strict_retry`）→ ③ 降级 `fast` 档重试（`json_fallback_to_fast`）；
  全部失败才抛 `LLMError`
- 缺少 API Key 时抛 `LLMError`（明确信息，不静默）

```python
LLMRouter(config.llm, client=None)
    .call / .call_json / .tier_of
    .extract_requirements / .analyze_scoring / .detect_risks / .generate_outline
    .write_section / .generate_deviation / .generate_plan
    .check_compliance / .assess_quality
```

---

## 12. 命令行接口（`run.py`）

| 命令 | 参数 | 说明 |
|------|------|------|
| `web` | `--port 8501` | 启动 Streamlit（**subprocess 方式**，不以 import 启动） |
| `parse` | `--file` | 解析招标文件，输出 `project_id` |
| `generate` | `--file` 或 `--project-id`；`--doc-types DOC-06,DOC-01` | 生成文档；命中门禁时退出码 `2` |
| `check` | `--project-id` | 合规检查，输出 JSON |
| `ingest` | `--kb`、`--dir` 或 `--file` | 知识库导入 |
| `replay` | `--project-id` | **按原始解析产物重放标准化**（FR-019 调试入口）：输出块数/页数/标题块清单，便于调参对比，不写库 |
| `verify` | — | 配置一致性校验（配置项之间是否自洽） |
| `models` | `--timeout 10`、`--strict` | **模型端点自检**：逐个探测文本/多模态/向量端点，报出 HTTP 状态、服务端 `/v1/models` 的 id 列表，并校验**配置的模型名是否真在服务端列表中**；`--strict` 时未启用的 VLM 不可用也算失败 |

**退出码**：`0` 成功 / `1` 异常（含 `models` 探到不可用端点）/ `2` 被 ReviewGate 阻断 / `130` 用户中断。

---

## 13. 错误处理约定

> **FR-042（实证 #20）**：`LLMError` 携带 `kind` 属性，底层异常一律**分类 + 压缩**，
> 禁止把整页网关 HTML 打进日志与生成结果。

| kind | 含义 | 处置 |
|------|------|------|
| `gateway` | 网关错误（HTTP 502/503/504，nginx "Gateway Time-out" 等） | 指数退避重试；quality 档重试耗尽 → **自动降级 fast 档单次重写**（`llm.gateway_fallback_to_fast`，默认开） |
| `timeout` | 请求超时（超过 `request_timeout_sec`） | 同上 |
| `rate_limit` | 限流（HTTP 429） | 退避重试；同样可降级 |
| `client` | 请求被拒（HTTP 4xx，如鉴权/参数） | 不降级，直接报错（重试无意义） |
| `other` | 其余（含"模型返回内容为空"） | 常规重试 |

示例：网关 504 时旧实现抛出的异常文本是**整页 nginx HTML**；现在是
`LLM 调用失败（已重试 3 次，gateway）: 模型网关错误（HTTP 504，服务端过载或 upstream 超时）`。

| 异常 | 抛出位置 | 调用方建议 |
|------|---------|-----------|
| `ConfigError` | `src/config.py` | 启动阶段直接终止并打印 |
| `StageError` | `step_generate` / `step_check`（FR-024 阶段门禁） | 消息即补做路径（"请先在「① 招标解析」…"），透传给用户 |
| `ReviewGateError` | `step_generate` | 提示先复核，不要吞掉 |
| `UnsupportedDocType` | `DocumentFactory.create` | 校验用户输入的文档类型 |
| `PromptTemplateNotFound` | `PromptBuilder.render` | 部署时由 `config_validator` 提前拦截 |
| `LLMError` | `LLMClient` | 重试耗尽后记录并降级/中断 |
| `MinerUParseError` | `MinerUAPIParser` | 提示检查文件格式与 API 配置 |

**容错原则**：需求提取、评分分析、风险识别、RAG 检索、单章节生成等环节**失败不中断主流程**，
但必须写日志；涉及门禁与配置一致性的失败必须**显式中断**。

---

## 14. `web/common.py` — Web 层公共工具与**后台任务**

Web 层页面互相独立，长任务（解析/分析/生成/检查/知识库导入，耗时可达数分钟至十多分钟）
**不得同步跑在按钮回调里**——Streamlit 在用户交互时会重新执行脚本，正在运行的调用会被终止
（表现为"点了生成、切个页面就没了"）。统一改用后台任务 API：

```python
from web.common import start_task, watch_task, is_running, running_tasks

# 启动：worker 接收 emit(phase, done, total) 上报进度；异常被兜住写入 task["error"]
start_task("generate", "生成 6 种文档",
           lambda emit: pipeline.step_generate(project_id, docs))

# 监视（页面顶部调用一次）：运行中显示进度并自动刷新；完成后回调处理结果
watch_task("generate", on_finished=_on_generate_done)
```

| API | 说明 |
|-----|------|
| `start_task(task_id, label, worker)` | 后台线程执行；**同名任务运行中则复用**（防重复点击并发抢资源）；异常不抛到主线程 |
| `watch_task(task_id, on_finished=None, refresh_seconds=2.0)` | 运行中：展示进度 + `st.rerun()` 自动刷新（不阻塞后台）；完成/失败：移出登记表并回调 |
| `is_running(task_id)` / `running_tasks()` | 判断/列举运行中任务（用于按钮置灰与侧边栏面板） |
| `task_label(task)` | 形如 `生成 6 种文档（并发生成中 3/6）` |
| `render_sidebar()` | 统一侧边栏，含**全局任务面板**：任何页面都可见「⏳ 后台任务运行中」及进度 |

**约定的任务 ID**：`parse` / `analyze`（页1，形成任务链）、`generate` / `check`（页2，生成后自动接续检查）、
`check_manual`（页3）、`kb_preview` / `kb_ingest` / `kb_import_dir` / `kb_reset`（页4）、
`regenerate_hist`（页5）。

**注意事项**：后台线程内**禁止调用任何 `st.*` 接口**（只更新普通 dict 进度字段）；
上传文件句柄 `getbuffer()` 必须先在主线程落盘，再交给后台任务。

---

## 15. `src/validation/model_probe.py` — **模型端点自检**（实证 #17）

本系统全部能力挂在三个**外部内网模型端点**上（文本 LLM / 向量 Embedding / 多模态 VLM），
端点换地址、服务重启、模型换 id 都会直接打穿主流程。故提供统一探活：

```python
from src.validation.model_probe import probe_all, probe_llm, probe_vlm, probe_embedding

probe_all(config, timeout=10) -> list[ProbeResult]
# ProbeResult: name / base_url / model_name / ok / detail / model_ids / dimension
```

| 探测项 | 判定内容 |
|--------|---------|
| `probe_llm` | `GET {base}/models` 可达，且**配置的 `model_name` 出现在服务端 id 列表中**（正对实证 #3 的 404 风险） |
| `probe_vlm` | 同上；`vlm.enabled=false` 时在 `detail` 中明确标注"尚未接入任何流程" |
| `probe_embedding` | 直接 `POST {base}/embeddings`，回**向量维度**（比只看 `/models` 更能证明"真能干活"） |

设计约束：**只读探测**（不写库、不改配置）；异常一律转成 `ProbeResult`，不抛出。
需注入 `http_get`/`http_post` 以便离线单测（`tests/test_model_probe.py`）。

CLI：`python run.py models`（见 §12）。

---

## 16. 批次 4-1/4-2 新增接口（FR-056 ~ FR-059，2026-09-17）

### 16.1 `pipeline.BidWritingPipeline` — 章节版本历史（FR-056）

| 方法 | 说明 | 返回 |
|------|------|------|
| `section_history(section_id, limit=50)` | 章节历史清单（新的在前；含来源/字数/时间/**片段预览**，不拉全文） | `list[dict]`（`version_id`/`revision`/`source_label`/`chars`/`preview`…） |
| `section_version_count(project_id=None)` | 快照总条数（页面提示与验证用） | `int` |
| `section_diff(section_id, version_id=None)` | **快照 ↔ 当前正文**行级差异（不传则取最近快照） | `{available, lines, added, removed, changed, chars_before, chars_after, delta_chars, truncated}`；无历史时 `{available: False, reason}` |
| `rollback_section(version_id)` | 回滚到指定快照（**回滚前当前稿另存一版**） | `{section_id, revision, chars, kept_snapshot_id, title}` |
| `purge_section_history(project_id=None)` | 按 `generation.section_history_keep` 裁剪 | `int`（清理条数） |

### 16.2 暗标生成与导出（FR-057）

| 方法 | 说明 | 返回 |
|------|------|------|
| `is_blind(project_id)` | 是否暗标（`blind_mode` 为 `NULL` 时跟随 `blinding.default_mode`） | `bool` |
| `set_blind_mode(project_id, enabled)` | 写入项目级开关（留操作日志） | `None` |
| `blind_company_names()` | 配置里的投标人公司名列表 | `list[str]` |
| `blind_summary(project_id)` | 页面提示用摘要（开关/公司名是否已配置/不受约束的文档） | `dict` |
| `blind_check(project_id, doc_type=None)` | 对**已导出文件**跑暗标自查（不传 doc_type 时含合并分册） | `{checked_files, critical_count, passed, names_configured, reports, hint}` |
| `blind_status(project_id)` | 最近一次导出后的自查结果（无则 `None`） | `dict \| None` |
| `DocxExporter.export(..., anonymize=True)` / `apply_anonymization(doc)` | 清空文档属性（作者/最后修改者/备注…），返回被清字段名 | `list[str]` |
| `BidAssembler.assemble(..., anonymize=True)` | 分册合并同样清属性 | — |

### 16.3 评分缺口补章（FR-058）

| 方法 | 说明 | 返回 |
|------|------|------|
| `scoring_gaps(project_id, doc_type="DOC-06")` | 未覆盖 + 疑似覆盖的评分项（按分值降序） | `list[dict]` |
| `fill_scoring_gap(project_id, section_name, note="", doc_type="DOC-06", cancel_check=None)` | 生成一个新章节 → 落库 → **同步写入项目大纲** → 重算覆盖率 | `{section_id, title, chars, gen_status, outline_updated, coverage_before, coverage_after, usage}`；重名/未知评分项抛 `ValueError` |

### 16.4 磁盘卫生与备份（FR-059）

| 方法 | 说明 | 返回 |
|------|------|------|
| `output_orphans()` | 列出无项目归属的产物目录（文件数/占用/样例） | `list[dict]` |
| `cleanup_output_orphans(names=None)` | 清理孤立目录（安全约束：只删 `data/output` 下直接子目录） | `{directories, files, bytes, names}` |
| `backup_database(retain=10)` | SQLite **在线备份**到 `data/db/backups/` 并按保留策略清理 | `{path, bytes, pruned, retain}` |
| `list_database_backups()` | 已有备份列表（新的在前） | `list[dict]` |

### 16.5 `DatabaseManager` 新增方法

| 方法 | 说明 |
|------|------|
| `snapshot_bid_section(section_id, source="edit", force=False)` | 写前留档（内容指纹一致则跳过，返回 0） |
| `snapshot_document_sections(project_id, doc_type, version, source="doc_regen")` | 整篇重生成前逐章留档 |
| `list_section_versions(section_id, limit=50)` / `get_section_version(version_id)` | 读历史（含 `preview` 片段） |
| `restore_bid_section(version_id)` | 回滚（回滚前先给当前稿留档） |
| `purge_section_versions(keep=20, project_id=None)` | 裁剪历史 |
| `insert_bid_section(...)` | 新增单章（ID 带 `G` 前缀，供补章） |
| `set_project_blind_mode(project_id, enabled)` / `project_blind_mode(project_id)` | 暗标开关读写 |

### 16.6 `src/generator/section_history.py`（零依赖）

| 函数 | 说明 |
|------|------|
| `content_hash(text)` | 内容指纹（sha1 前 16 位），用于快照去重 |
| `preview(text, limit=160)` | 单行摘要（页面预览） |
| `diff_text(old, new, context_lines=2, max_lines=400)` | `difflib` 行级差异 + 统计（+/- 行数、字数变化、截断标记） |

---

## 17. 第五轮新增接口（FR-060 ~ FR-062，2026-09-17，D66）

### 17.1 `pipeline.BidWritingPipeline`

| 方法 | 说明 | 返回 |
|------|------|------|
| `typo_report(project_id, doc_type="DOC-06", extra_sections=None)` | 错别字与用字规范检查（词表驱动，零 LLM）；`doc_type=None` 检查**全部已生成文档** | `{total, by_severity, checked_sections, dict_entries, findings[], scope_note}` |
| `knowledge_data_status()` | 知识库数据状态（示例/真实/空），供页面与 CLI 提示"当前没有真实内容" | `{bases[], placeholder_bases[], has_real_content, is_placeholder, headline, next_step}` |
| `blind_check(...)`（字段增强） | 新增 **`complete`**：配了公司名且检查到文件才算"完整比对"——区分"通过"与"通过但比对不完整" | — |
| `sections_needing_attention(...)`（字段增强） | 新增 **`issues[]` / `meta_hit` / `meta_evidence`**：支持"生成失败 / 过程性说明 / 正文偏薄"同时命中并各自给证据 | — |

### 17.2 `src/checker/typo_checker.py`（新，零 LLM）

| 项 | 说明 |
|----|------|
| `TypoChecker(config, word_file=None)` | 词表路径取 `compliance.typo_words_file`（默认 `knowledge_base/rule/typo_words.json`） |
| `check(sections) -> TypoReport` | 逐章逐段检查；词表缺失/非法时**如实降级为空表**并记日志 |
| 词表结构 | `typos[]`: `wrong`/`right`/`severity`/`note`/**`context`**/**`exclude_context`**；`character_rules{}`: 3 项字符级规则开关 |
| 报告 | `{total, by_severity, checked_sections, dict_entries, findings[], scope_note}`；`scope_note` 明示"**不承诺查全**" |

### 17.3 `src/knowledge/data_status.py`（新，零 LLM）

| 函数 | 说明 |
|------|------|
| `scan_knowledge_data(root=None)` | 按库扫描 `_example` 标记，返回四态（`placeholder/mixed/real/empty`）与可展示结论 |
| `print_status(root=None)` | CLI 输出（`python run.py kb-status`） |
| `load_example_files(root=None)` | 列出所有含示例标记的文件（逐条展示） |

**CLI**：`python run.py kb-status` → 打印逐库明细与结论；**返回码 1 = 仍是示例/空库**（可用于交付前门禁与 CI）。

### 17.4 `DatabaseManager.list_problem_sections`（签名增强）

```python
list_problem_sections(project_id, doc_type=None, max_chars=120, markers=())
```
新增 `markers`：可疑词列表 → 用 `LIKE` 命中并返回 `preview`（前 240 字），
供"过程性说明"检测使用（与"生成失败/正文过短"条件为 **OR** 关系）。

### 17.5 示例数据隔离（C24/FR-031，2026-09-17）

| 位置 | 变更 |
|------|------|
| `KnowledgeConfig` | 新增 **`exclude_example_data: bool = True`**（配置项 `knowledge.exclude_example_data`；默认**排除**示例数据参与生成） |
| `KnowledgeIngestor._build_from_json` | 元数据新增 **`is_example`**（记录级或文件级 `_example` 推导）；`_` 前缀字段不再进入元数据 |
| `RAGRetriever.retrieve_chunks(...)` | 新增 `include_example: bool \| None = None`；按配置**剔除示例条目**并记录 **`retriever.last_excluded_example`**（顺序：检索 → 排除示例 → 阈值 → 兜底） |
| `RAGRetriever.retrieve_with_citations(...)` | 引用条目新增 **`example: bool`**；放行示例数据时，注入文本头追加 `EXAMPLE_INJECT_NOTE`（"示例数据·不得作为我方资质/业绩/案例写入"） |
| `GeneratedDocument` | 新增 **`example_excluded: int`**（本次生成被排除的示例条目数） |
| `pipeline.generation_settings()` | 新增 `exclude_example_data` / `knowledge_is_placeholder`（页 2 **生成前**即可说明） |
| `pipeline.step_generate()` | 返回与操作日志新增 `example_excluded`；页 2 据此说明"引用为空是**数据原因**" |

> ⚠ **升级注意**：`is_example` 是向量库元数据，**必须 `python run.py kb-rebuild` 后才生效**
> （老索引无该字段，等价于 false = 不排除）。

---

## 18. 第七轮新增接口（FR-016 查重 / FR-017 反馈学习，2026-09-17，D69/D70）

### 18.1 `src/checker/duplication_checker.py`（新，零 LLM）

| 项 | 说明 |
|----|------|
| `similarity(left, right)` | 字符 4-gram shingle 的 Jaccard 相似度（0~1），纯函数、可单测 |
| `DuplicationChecker(config)` | 阈值取 `compliance.duplication_threshold`（默认 0.75）；最短段落 `duplication_min_chars`（默认 60） |
| `check(sections, external_texts=None)` | 内部两两比对 + （可选）与 `[{"source","text"}]` 外部文本比对 |
| 报告 | `{total, duplicate_ratio(%), checked_sections, checked_paragraphs, total_chars, duplicate_chars, threshold, findings[], scope_note}`；发现项含 `kind(internal/external)`/`similarity`/`section_title`/`counterpart`/`evidence`/`suggestion` |

### 18.2 `pipeline.BidWritingPipeline`（FR-016 / FR-017）

| 方法 | 说明 | 返回 |
|------|------|------|
| `duplication_report(project_id, doc_type="DOC-06", include_kb=True)` | 查重（`doc_type=None` 检查全部已生成文档）；`include_kb` 时与素材/历史标书比对 | 查重报告 + `doc_type` + `kb_texts`（比对文本条数） |
| `_knowledge_texts(limit=200)` | 取素材/历史标书文本，**排除示例数据** | `[{"source","text"}]` |
| `record_bid_result(project_id, result, score=None, feedback="", harvest=True)` | 记录 `won`/`lost`；中标时自动回流 | `{id, result, harvested_sections}`；非法结果抛 `ValueError` |
| `harvest_won_sections(project_id, doc_type="DOC-06", only_edited=False)` | 章节回流到项目案例库（`from_won_bid` / `is_example=False`） | 回流条数 |
| `bid_result_history(project_id=None)` | 结果记录（新在前，含 `result_label`） | `list[dict]` |
| `bid_result_stats()` | 统计（总数/中标/未中标/中标率） | `dict` |
| `build_generation_context(...)` | **变更**：现在会填充 `sections`（该项目已落库的技术标章节）——修复 DOC-15 在正常路径必然失败的缺口 | `GenerationContext` |

### 18.3 `RAGRetriever`（FR-017 加权）

| 项 | 说明 |
|----|------|
| `won_bid_boost` | 取 `knowledge.won_bid_boost`（默认 0.05，0 = 关闭）：命中 `from_won_bid` 的条目排序分 `= 相似度 + boost` |
| `_rank_score(chunk)` | 排序分计算（只影响**排序**，不改变相似度数值本身） |
