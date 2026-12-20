"""BidCraft 命令行入口。

用法::

    python run.py web                                   # 启动 Web 界面
    python run.py parse --file 招标文件.pdf              # 解析招标文件
    python run.py generate --file 招标文件.pdf            # 一键生成（默认技术方案）
    python run.py generate --file xx.pdf --doc-types DOC-06,DOC-01
    python run.py check --project-id abc123             # 合规检查
    python run.py ingest --kb company --dir knowledge_base/company
    python run.py replay --project-id abc123            # 按原始解析产物重放标准化（FR-019）
    python run.py verify                                # 配置一致性校验
    python run.py models                                # 模型端点自检（连通性 + 模型 id）
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_console() -> None:
    """Windows 控制台默认 GBK，统一为 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):  # pragma: no cover
            pass


def _print(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #
def cmd_web(args: argparse.Namespace) -> int:
    """通过 subprocess 启动 Streamlit（不得以 import 方式启动）。"""
    app = PROJECT_ROOT / "web" / "app.py"
    if not app.exists():
        print(f"[ERROR] 未找到 Web 入口: {app}")
        return 1
    command = [sys.executable, "-m", "streamlit", "run", str(app),
               "--server.port", str(args.port)]
    print("[INFO] 启动 Web 界面:", " ".join(command))
    return subprocess.call(command)


def cmd_parse(args: argparse.Namespace) -> int:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline()
    project_id = pipeline.step_parse(args.file)
    _print({"project_id": project_id, "status": "parsed"})
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from src.pipeline import FULL_DOC_TYPES, BidWritingPipeline, ReviewGateError

    pipeline = BidWritingPipeline()
    doc_types = _parse_doc_types(args.doc_types)

    if args.project_id:
        project_id = args.project_id
    else:
        project_id = pipeline.step_parse(args.file)
        pipeline.step_analyze(project_id)

    try:
        result = pipeline.step_generate(project_id, doc_types or list(FULL_DOC_TYPES))
    except ReviewGateError as exc:
        print(f"[BLOCKED] {exc}")
        return 2

    _print({"project_id": project_id, **result})
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline()
    report = pipeline.step_check(args.project_id)
    _print({
        "total": report.total_requirements,
        "fully_responded": report.fully_responded,
        "partially_responded": report.partially_responded,
        "not_responded": report.not_responded,
        "response_rate": report.response_rate,
        "critical_gaps": report.critical_gaps,
        "assessment": report.overall_assessment,
    })
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(ensure_knowledge_base=False)
    if args.dir:
        count = pipeline.ingestor.ingest_directory(args.kb, args.dir)
    elif args.file:
        count = pipeline.ingestor.ingest_file(args.kb, args.file)
    else:
        count = (pipeline.ingestor.ingest_company_data()
                 if args.kb == "company" else pipeline.ingestor.ingest_rules())
    _print({"kb": args.kb, "ingested": count})
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """按留存的原始解析产物重新标准化（FR-019，调试入口，不写库）。

    用途：标题推断等标准化规则调参时，直接重放历史文档，
    无需重新调 MinerU API（省时省钱且结果可复现）。
    """
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(ensure_knowledge_base=False)
    document = pipeline.replay_parse(args.project_id)
    titles = [b.content for b in document.title_blocks()]
    _print({
        "project_id": args.project_id,
        "total_blocks": document.total_blocks,
        "total_pages": document.total_pages,
        "title_blocks": len(titles),
        "titles": titles[:50],
        "note": "仅重放标准化，未写库；调整 DocumentStandardizer 后可反复运行对比",
    })
    return 0


def cmd_kb_rebuild(args: argparse.Namespace) -> int:
    """重建知识库索引（**换 embedding 模型/维度后必做**）。

    为什么必须重建：向量库里存的是**按旧模型算出来的向量**（内网 bgem3 = 1024 维）。
    换成 768 维的 bge-base 后维度不匹配，检索会直接不可用（Chroma 会报维度不一致）。
    本命令：按新配置清空指定（默认全部）知识库 → 重新导入预置 JSON → 回显各库条数。
    """
    from src.config import get_config
    from src.knowledge.knowledge_manager import KB_IDS
    from src.pipeline import BidWritingPipeline

    config = get_config(reload=True)          # 让 .env / config.yaml 的改动立即生效
    pipeline = BidWritingPipeline(config=config, ensure_knowledge_base=False)
    kb_ids = list(args.kb or KB_IDS)
    for kb_id in kb_ids:
        pipeline.knowledge.reset(kb_id)
    ingested: dict[str, int] = {}
    if not args.no_ingest:
        ingested = pipeline.ingestor.ingest_all_defaults()
    counts = {kb_id: pipeline.knowledge.get_kb_stats(kb_id)["count"] for kb_id in KB_IDS}
    _print({
        "provider": config.embedding.provider,
        "model": config.embedding.model_name,
        "reset": kb_ids,
        "ingested": ingested,
        "counts": counts,
        "note": "旧向量按旧模型生成，换模型后必须重建；未重建时检索会因维度不一致而不可用",
    })
    print(f"[OK] 知识库索引已按 {config.embedding.provider} / {config.embedding.model_name} 重建")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from src.validation.config_validator import main as verify_main

    return verify_main()


def cmd_kb_status(args: argparse.Namespace) -> int:
    """知识库数据状态自检：**当前有没有真实内容**（示例数据会直接进标书，必须说在明处）。

    返回码：0 = 已有非示例资料；1 = 仍是示例/空库（此时结论只能用"功能验证通过"）。
    """
    from src.knowledge.data_status import print_status, scan_knowledge_data

    print_status()
    return 1 if scan_knowledge_data()["is_placeholder"] else 0


def cmd_models(args: argparse.Namespace) -> int:
    """模型端点自检（实证 #17）：连通性 + 模型 id 是否与配置一致。

    返回码：0 = 全部可用；1 = 存在不可用端点（**含未启用的 VLM 仅在 --strict 时计入**）。
    """
    from src.config import get_config
    from src.validation.model_probe import probe_all

    results = probe_all(get_config(reload=True), timeout=args.timeout)
    _print([item.to_dict() for item in results])

    # 未启用的 VLM 不参与任何流程，其不可用不算故障（--strict 时才计入）
    blocking = [item for item in results
                if not item.ok and (args.strict or item.name != "多模态 VLM")]
    if blocking:
        print("[WARN] 端点不可用：" +
              "；".join(f"{item.name} → {item.detail}" for item in blocking))
        return 1
    print("[OK] 模型端点自检通过" + ("" if args.strict else "（未启用的 VLM 不计入）"))
    return 0


# --------------------------------------------------------------------------- #
def _parse_doc_types(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py", description="BidCraft — AI 投标文件编写系统（Release R0.1）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_web = sub.add_parser("web", help="启动 Streamlit Web 界面")
    p_web.add_argument("--port", type=int, default=8501, help="监听端口（默认 8501）")
    p_web.set_defaults(func=cmd_web)

    p_parse = sub.add_parser("parse", help="解析招标文件")
    p_parse.add_argument("--file", required=True, help="招标文件路径")
    p_parse.set_defaults(func=cmd_parse)

    p_gen = sub.add_parser("generate", help="生成投标文档")
    p_gen.add_argument("--file", help="招标文件路径（与 --project-id 二选一）")
    p_gen.add_argument("--project-id", help="已有项目 ID")
    p_gen.add_argument("--doc-types", help="文档类型，逗号分隔，如 DOC-06,DOC-01")
    p_gen.set_defaults(func=cmd_generate)

    p_check = sub.add_parser("check", help="执行合规检查")
    p_check.add_argument("--project-id", required=True)
    p_check.set_defaults(func=cmd_check)

    p_ingest = sub.add_parser("ingest", help="导入知识库")
    p_ingest.add_argument("--kb", required=True,
                          choices=["company", "project", "industry", "template", "material", "rule"])
    p_ingest.add_argument("--dir", help="目录路径")
    p_ingest.add_argument("--file", help="单个文件路径")
    p_ingest.set_defaults(func=cmd_ingest)

    p_replay = sub.add_parser("replay", help="按原始解析产物重放标准化（FR-019 调试入口）")
    p_replay.add_argument("--project-id", required=True)
    p_replay.set_defaults(func=cmd_replay)

    p_verify = sub.add_parser("verify", help="配置一致性校验")
    p_verify.set_defaults(func=cmd_verify)

    p_kbstatus = sub.add_parser(
        "kb-status", help="知识库数据状态自检（是否仍为示例/空库）")
    p_kbstatus.set_defaults(func=cmd_kb_status)

    p_kbrebuild = sub.add_parser(
        "kb-rebuild", help="重建知识库索引（换 embedding 模型/维度后必做）")
    p_kbrebuild.add_argument("--kb", action="append",
                             choices=["company", "project", "industry", "template",
                                      "material", "rule"],
                             help="只重建指定库（可重复：--kb company --kb rule）；默认全部")
    p_kbrebuild.add_argument("--no-ingest", action="store_true",
                             help="只清空索引，不重新导入预置数据")
    p_kbrebuild.set_defaults(func=cmd_kb_rebuild)

    p_models = sub.add_parser("models", help="模型端点自检（连通性 + 模型 id 一致性）")
    p_models.add_argument("--timeout", type=int, default=10, help="单端点超时秒数（默认 10）")
    p_models.add_argument("--strict", action="store_true",
                          help="严格模式：未启用的 VLM 不可用也算失败")
    p_models.set_defaults(func=cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:  # pragma: no cover
        print("\n[INFO] 已中断")
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI 顶层兜底
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
