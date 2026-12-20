"""分册合并成"一本标书" + 产物打包（FR-053 / 批次 3-2，D60）。

**为什么需要它**：招标方要的是**一本标书**。系统此前只产出 16 个独立文件，
最后一步靠人手工拼——最典型的失误是"**漏册、页码乱、目录对不上**"，而这一步恰恰没人替你检查。

**设计取舍**（陈总口径：合并是导出层职责，生成器只管产出章节）：

1. **数据源是数据库里的章节**（D37：结构化章节是唯一事实源），而不是拼接已有 docx：
   - 跨文档拼接样式/编号最容易错乱；
   - 从库取章节能保证**人工修改过的内容一定进最终标书**（docx 只是导出物）。
2. **样式唯一来源**：封面/目录域/页眉页脚/字体全部复用 :class:`DocxExporter`，
   避免"同一本书两种样式"。
3. **不伪造内容**：表格/表单类文档（如偏离表）没有章节落库时，在分册末尾以**清单页**列出
   "见单独文件"，并在结果里如实标记为 ``missing``（D38：不猜、不编）。
4. 输出：``data/output/<project_id>/标书_<分册名>.docx``；``package()`` 可打包全部产物为 zip。
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from src.config import PROJECT_ROOT, AppConfig
from src.models.proposal import BidSection
from src.output.docx_exporter import DocxExporter

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

#: 分册名包含此关键词即视为"内部材料"，默认不进标书（可显式包含）
INNER_VOLUME_HINT = "内部"

#: 分册内"文档标题"层级（各文档章节在此基础上 +1，最多到 4 级）
DOC_TITLE_LEVEL = 1


@dataclass
class VolumeResult:
    """单个分册的合并结果。"""

    name: str
    path: str
    docs: list[str] = field(default_factory=list)        # 实际并入的文档编号
    missing: list[str] = field(default_factory=list)     # 分册内但无章节（表格/表单类）
    word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": self.path, "docs": list(self.docs),
                "missing": list(self.missing), "word_count": self.word_count}


@dataclass
class AssemblyResult:
    """整本标书的合并结果。"""

    project_id: str
    volumes: list[VolumeResult] = field(default_factory=list)
    skipped_inner: list[str] = field(default_factory=list)
    empty_volumes: list[str] = field(default_factory=list)

    @property
    def total_word_count(self) -> int:
        return sum(v.word_count for v in self.volumes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "volumes": [v.to_dict() for v in self.volumes],
            "skipped_inner": list(self.skipped_inner),
            "empty_volumes": list(self.empty_volumes),
            "total_word_count": self.total_word_count,
        }


class BidAssembler:
    """把已落库的章节按分册合并成"一本标书"。"""

    def __init__(self, config: AppConfig, exporter: DocxExporter | None = None) -> None:
        self.config = config
        self.exporter = exporter or DocxExporter(config)

    # ------------------------------------------------------------------ #
    def assemble(
        self,
        project_id: str,
        project_name: str,
        sections_provider: Callable[[str], list[BidSection]],
        doc_names: dict[str, str] | None = None,
        volumes: dict[str, list[str]] | None = None,
        include_inner: bool = False,
        output_dir: str | Path | None = None,
        anonymize: bool = False,
    ) -> AssemblyResult:
        """按分册合并成标书。

        Args:
            sections_provider: ``doc_type -> list[BidSection]``（按库读取，含人工修改）。
            doc_names: ``doc_type -> 中文名``（用于文档标题与清单页）。
            volumes: 分册归类；缺省取 ``config.bid_volumes``。
            include_inner: 是否把"内部材料"（模拟评标报告/投标策略建议书）也合并进去。
            output_dir: 缺省 ``data/output/<project_id>``。
            anonymize: 暗标导出（FR-057）——合并后的每一册都清空文档属性。
        """
        volume_map = volumes or self.config.bid_volumes
        names = doc_names or self._doc_type_names()
        target_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR / project_id
        result = AssemblyResult(project_id=project_id)

        for volume_name, doc_types in volume_map.items():
            if INNER_VOLUME_HINT in volume_name and not include_inner:
                result.skipped_inner.append(volume_name)
                continue
            volume = self._build_volume(
                project_id, project_name, volume_name, doc_types, names,
                sections_provider, target_dir, anonymize=anonymize)
            if volume is None:
                result.empty_volumes.append(volume_name)      # 该册一个文档都没生成
                continue
            result.volumes.append(volume)

        logger.info("标书合并完成: project_id={} 分册={} 跳过内部={} 空册={}",
                    project_id, [v.name for v in result.volumes],
                    result.skipped_inner, result.empty_volumes)
        return result

    # ------------------------------------------------------------------ #
    def _build_volume(self, project_id: str, project_name: str, volume_name: str,
                      doc_types: list[str], names: dict[str, str],
                      sections_provider: Callable[[str], list[BidSection]],
                      target_dir: Path, anonymize: bool = False) -> VolumeResult | None:
        """构建单个分册；该册内一个文档都没有章节时返回 None（不产出空册）。"""
        included: list[tuple[str, list[BidSection]]] = []
        missing: list[str] = []
        for doc_type in doc_types:
            sections = sections_provider(doc_type) or []
            if sections:
                included.append((doc_type, sections))
            else:
                missing.append(doc_type)
        if not included:
            return None

        doc = self.exporter.new_document()
        self.exporter.add_cover(doc, project_name or project_id,
                                f"投标文件 · {volume_name}")
        self.exporter.add_toc(doc)

        word_count = 0
        for index, (doc_type, sections) in enumerate(included):
            if index:                                   # 文档之间分页（分册内不跨页混排）
                self.exporter.add_page_break(doc)
            title = f"{doc_type} {names.get(doc_type, '')}".strip()
            self.exporter.add_section(doc, BidSection(
                section_id=f"{doc_type}-title", title=title,
                level=DOC_TITLE_LEVEL, content=""))
            for section in sections:
                self.exporter.add_section(doc, self._shift_level(section))
                word_count += len(section.content or "")

        if missing:
            self._add_missing_note(doc, missing, names)

        self.exporter.add_header_footer(doc, project_name or project_id)
        if anonymize:
            self.exporter.apply_anonymization(doc)      # FR-057：暗标导出清属性
        path = target_dir / f"标书_{self._safe(volume_name)}.docx"
        self.exporter.save(doc, path)
        logger.info("分册合并: {}（文档 {} 个，缺失 {} 个，{} 字）",
                    path.name, len(included), len(missing), word_count)
        return VolumeResult(name=volume_name, path=str(path),
                            docs=[doc_type for doc_type, _ in included],
                            missing=missing, word_count=word_count)

    def _add_missing_note(self, doc, missing: list[str], names: dict[str, str]) -> None:
        """表格/表单类文档没有章节可合并 → 在分册末列出"见单独文件"（不编内容）。"""
        self.exporter.add_page_break(doc)
        self.exporter.add_section(doc, BidSection(
            section_id="missing-note", title="未并入本册的文档（表格/表单类）",
            level=DOC_TITLE_LEVEL, content=""))
        lines = [
            f"- {doc_type} {names.get(doc_type, '')}：该文档为表格/表单类，"
            f"请使用单独产物文件（`data/output/<项目>/{doc_type}_*.docx|.xlsx`）。"
            for doc_type in missing
        ]
        self.exporter.add_section(doc, BidSection(
            section_id="missing-list", title="", level=DOC_TITLE_LEVEL,
            content="\n".join(lines)))

    @staticmethod
    def _shift_level(section: BidSection) -> BidSection:
        """章节层级整体下移一级（文档名占 1 级），并夹在 1~4 级之间。"""
        level = min(max(int(section.level or 1) + 1, 1), 4)
        return BidSection(
            section_id=section.section_id, title=section.title, level=level,
            content=section.content, responding_req_ids=list(section.responding_req_ids),
            kb_citations=list(section.kb_citations), gen_status=section.gen_status,
        )

    # ------------------------------------------------------------------ #
    def package(self, project_id: str, zip_name: str | None = None,
                output_dir: str | Path | None = None) -> str:
        """把该项目产物目录内全部文件打包为 zip，返回 zip 路径。

        ``zip`` 自身不被打包（避免自引用）；目录为空时抛 ``ValueError``（不产出空包骗人）。
        """
        target_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR / project_id
        if not target_dir.is_dir():
            raise ValueError(f"该项目还没有产物目录：{target_dir}")
        zip_path = target_dir / (zip_name or f"{project_id}_投标文件包.zip")
        files = [p for p in sorted(target_dir.rglob("*"))
                 if p.is_file() and p.resolve() != zip_path.resolve()]
        if not files:
            raise ValueError("产物目录为空，无法打包")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=str(path.relative_to(target_dir)))
        logger.info("产物打包完成: {}（{} 个文件）", zip_path.name, len(files))
        return str(zip_path)

    # ------------------------------------------------------------------ #
    def _doc_type_names(self) -> dict[str, str]:
        return {doc_id: spec.name for doc_id, spec in self.config.bid_document_types().items()}

    @staticmethod
    def _safe(name: str) -> str:
        """文件名安全化（去掉 Windows 非法字符）。"""
        for char in '\\/:*?"<>|':
            name = name.replace(char, "_")
        return name.strip() or "标书"
