"""Web 层公共工具（Pipeline 复用、状态管理、后台任务）。

说明：Streamlit 各页面互相独立，为避免重复构造 Pipeline（含 LLM/知识库客户端），
统一在此处以 ``st.cache_resource`` 缓存单例。

**后台任务机制（2026-09-15）**：生成/检查/导入等任务耗时可达数分钟，
若同步跑在按钮回调里，**任何一次页面交互或切换都会终止本次脚本运行**，
任务随之中断（表现为"莫名其妙结束了"）。故统一改为：
任务在**后台线程**执行，进度写入 ``session_state``，页面轮询展示；
切换页面/刷新不影响任务，侧边栏统一显示全局任务状态。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config  # noqa: E402
from src.pipeline import BidWritingPipeline  # noqa: E402

#: 项目 ID 在 session_state 中的键名
SESSION_PROJECT_KEY = "current_project_id"

#: 后台任务登记表在 session_state 中的键名
TASKS_KEY = "_background_tasks"

#: 进度回调类型：``emit(phase, done, total)``
ProgressEmitter = Callable[[str, int, int], None]


@st.cache_resource(show_spinner=False)
def get_pipeline() -> BidWritingPipeline:
    """全局唯一的 Pipeline 实例。"""
    return BidWritingPipeline(ensure_knowledge_base=False)


def get_config_cached():
    """全局配置。"""
    return get_config()


def set_project(project_id: str) -> None:
    st.session_state[SESSION_PROJECT_KEY] = project_id


def get_project() -> str | None:
    return st.session_state.get(SESSION_PROJECT_KEY)


def require_project() -> str | None:
    """要求已选择项目；否则给出**可执行**的引导并返回 None。"""
    project_id = get_project()
    if not project_id:
        st.warning("尚未选择项目：请先在「① 招标解析」上传并解析一份招标文件"
                   "（也可用左侧栏的**项目切换器**选择已有项目）。")
        goto_page("parse", "→ 去「① 招标解析」创建项目")
    return project_id


# --------------------------------------------------------------------------- #
# 项目与状态展示（各页统一口径）
# --------------------------------------------------------------------------- #
#: 项目状态 → 中文徽标（与 docs/05 §3.1 的状态迁移一致）
STATUS_LABELS = {
    "created": "🆕 已创建",
    "parsing": "📥 解析中",
    "parsed": "📄 已解析",
    "analyzing": "🧠 分析中",
    "generating": "📝 生成中",
    "completed": "✅ 已完成",
}

#: 生成任务状态 → 中文徽标
TASK_STATUS_LABELS = {
    "pending": "⏸ 待生成",
    "generating": "⏳ 生成中",
    "completed": "✅ 成功",
    "failed": "❌ 失败",
}

#: 章节状态 → 中文徽标（D58）
SECTION_STATUS_LABELS = {
    "ok": "✅ 正常",
    "failed": "❌ 生成失败",
    "regenerated": "🔁 已重生成",
}

#: 切换项目时需要清空的"页面级结果缓存"（属于上一个项目，不能串台）
_PROJECT_SCOPED_KEYS = (
    "check_report", "gen_docs", "hist_regen_result", "reexport_path",
    "auto_check_pending", "check_auto_report", "parse_result", "view_section_id",
)


def status_label(status: str | None) -> str:
    """项目状态 → 中文徽标（未知状态原样返回，不伪造）。"""
    return STATUS_LABELS.get((status or "").strip(), status or "—")


def list_project_options(limit: int = 200) -> list[dict[str, str]]:
    """返回项目下拉选项：``[{id, name, status, status_label, created_at}]``（新→旧）。"""
    rows = get_pipeline().db.list_projects()[:limit]
    return [
        {
            "id": row["id"],
            "name": row["name"] or "（未命名）",
            "status": row["status"] or "created",
            "status_label": status_label(row["status"]),
            "created_at": row["created_at"] or "",
        }
        for row in rows
    ]


def project_selector(key: str = "project_switcher",
                     label: str = "当前项目") -> str | None:
    """**全局项目切换器**：任何页面都能切换项目，并显示项目状态。

    Streamlit 各页面独立渲染，用户常在页 2/3 才发现"选错项目"——
    统一切换器放在侧边栏，切换时清空属于上一个项目的页面缓存，避免结果串台。
    """
    options = list_project_options()
    if not options:
        st.selectbox(label, ["（暂无项目）"], disabled=True, key=f"{key}_empty")
        return None

    ids = [item["id"] for item in options]
    labels = {item["id"]: f"{item['name']} · {item['id']} · {item['status_label']}"
              for item in options}
    current = get_project()
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox(label, ids, index=index,
                          format_func=lambda pid: labels.get(pid, pid), key=key)
    if chosen and chosen != current:
        _clear_project_scoped_state()
        set_project(chosen)
        st.rerun()
    if not current and chosen:
        set_project(chosen)
    return chosen


def _clear_project_scoped_state() -> None:
    """清空与项目绑定的页面级缓存（切换项目时必须调用，防止结果串台）。"""
    for key in _PROJECT_SCOPED_KEYS:
        st.session_state.pop(key, None)


def set_flash(message: str, icon: str = "✅") -> None:
    """登记一条操作反馈（下一次渲染时以 toast 弹出）。"""
    st.session_state["_flash"] = (message, icon)


def show_flash() -> None:
    """展示并消费操作反馈（``st.toast``；无内容则什么都不做）。"""
    pending = st.session_state.pop("_flash", None)
    if not pending:
        return
    message, icon = pending
    toaster = getattr(st, "toast", None)
    if callable(toaster):
        toaster(message, icon=icon)
    else:                                          # 低版本退化
        st.success(message)


def human_bytes(size: int) -> str:
    """字节 → 人类可读（KB/MB/GB）。"""
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def sections_to_rows(sections: list[Any], show_status: bool = True) -> list[dict[str, Any]]:
    """章节对象 → 表格行（标题/层级/字数/状态/引用数），供各页复用。"""
    rows: list[dict[str, Any]] = []
    for section in sections:
        item = {
            "层级": int(getattr(section, "level", 1) or 1),
            "章节标题": getattr(section, "title", "") or "（无标题章节）",
            "字数": len(getattr(section, "content", "") or ""),
        }
        if show_status:
            item["状态"] = SECTION_STATUS_LABELS.get(
                getattr(section, "gen_status", "ok") or "ok", "—")
        item["引用数"] = len(getattr(section, "kb_citations", None) or [])
        rows.append(item)
    return rows


def doc_type_options() -> dict[str, str]:
    """返回 ``{DOC 编号: 名称}``（仅 16 种投标文档）。"""
    config = get_config_cached()
    return {doc_id: spec.name for doc_id, spec in config.bid_document_types().items()}


def render_sidebar() -> None:
    """统一侧边栏：**项目切换器** + 全局后台任务面板 + 当前状态摘要。"""
    with st.sidebar:
        st.markdown("### BidCraft")
        st.caption("AI 投标文件编写系统 · R0.1")
        project_selector()
        project_id = get_project()
        if project_id:
            project = get_pipeline().db.get_project(project_id)
            if project:
                st.caption(f"状态：{status_label(project['status'])}")
            candidates = [("parse", "① 招标解析"), ("generate", "② 方案生成"),
                          ("check", "③ 合规检查"), ("history", "⑤ 历史项目")]
            columns = st.columns(2)
            for index, (key, name) in enumerate(candidates):
                with columns[index % 2]:
                    goto_page(key, name)
        st.divider()

        # ---------------------------------------------------------------- #
        # 知识库数据状态（C24/FR-031 的可执行落点）
        #   D35 口径必须**每页可见**：知识库若仍是示例数据，结论只能写
        #   "功能验证通过"——不能让使用者误以为资质/业绩是真实内容。
        # ---------------------------------------------------------------- #
        _render_knowledge_data_badge()

        tasks = running_tasks()
        if tasks:
            st.markdown("**⏳ 后台任务运行中**")
            for task in tasks:
                st.caption(f"· {task_label(task)}")
            st.caption("任务在后台执行，切换页面不会中断；回到对应页面查看结果。")
            if st.button("🔄 刷新任务状态", key="refresh_bg_tasks"):
                st.rerun()
            st.divider()
        st.caption("提示：待复核需求会**阻断**方案生成（硬门禁）。")


def _render_knowledge_data_badge() -> None:
    """侧边栏知识库数据状态徽标（示例/真实），一次会话内缓存扫描结果。"""
    try:
        status = st.session_state.get("kb_data_status")
        if status is None:
            status = get_pipeline().knowledge_data_status()
            st.session_state["kb_data_status"] = status
    except Exception:  # noqa: BLE001 - 状态探测失败不应影响页面
        return
    with st.expander(
            "⚠️ 知识库数据状态：**无真实内容**" if status.get("is_placeholder")
            else "✅ 知识库数据状态", expanded=False):
        if status.get("is_placeholder"):
            st.error(status.get("headline", ""))
            st.caption("影响：生成的资质/业绩/案例引用不可作为投标依据；"
                       "对外结论只能表述为“**功能验证通过**”（D35 口径）。")
        else:
            st.caption(status.get("headline", ""))
        st.dataframe(
            [{"知识库": item["label"], "文件": item["files"],
              "示例文件": item["example_files"], "状态": item["status_label"]}
             for item in status.get("bases", [])],
            width="stretch", hide_index=True)
        for item in status.get("bases", []):
            if item["status"] in ("placeholder", "mixed") and item["examples"]:
                st.caption(f"· {item['label']}：" + "；".join(item["examples"][:3]))
        if status.get("is_placeholder"):
            st.caption("下一步：" + status.get("next_step", ""))
        st.caption("命令：`python run.py kb-status`（返回码 1 = 仍是示例/空库）")


# --------------------------------------------------------------------------- #
# 后台任务（长任务不因页面切换/交互而中断）
# --------------------------------------------------------------------------- #
def _task_registry() -> dict[str, dict]:
    return st.session_state.setdefault(TASKS_KEY, {})


def get_task(task_id: str) -> dict | None:
    """读取任务状态（不存在返回 None）。"""
    return _task_registry().get(task_id)


def pop_task(task_id: str) -> None:
    _task_registry().pop(task_id, None)


def running_tasks() -> list[dict]:
    """当前会话中仍在运行的任务。"""
    return [t for t in _task_registry().values() if t.get("status") == "running"]


def is_running(task_id: str) -> bool:
    task = get_task(task_id)
    return bool(task and task.get("status") == "running")


def task_label(task: dict) -> str:
    """形如 ``方案生成（生成技术方案 3/6）``。"""
    phase = task.get("phase") or ""
    done, total = task.get("done") or 0, task.get("total") or 0
    if phase and total:
        return f"{task.get('label', '')}（{phase} {done}/{total}）"
    if phase:
        return f"{task.get('label', '')}（{phase}）"
    return str(task.get("label", ""))


def start_task(task_id: str, label: str,
               worker: Callable[[ProgressEmitter], Any]) -> dict:
    """在后台线程执行长任务。

    Args:
        task_id: 任务标识（同一页面/功能固定一个，便于渲染时对齐）。
        label: 界面展示名，如"方案生成"。
        worker: 任务体，接收 ``emit(phase, done, total)`` 用于上报进度。

    已存在同名运行中任务时**直接复用**（防重复点击造成多路并发抢资源）。
    任务异常被记录在 ``task["error"]``，不抛到 Streamlit 主线程。
    """
    existing = get_task(task_id)
    if existing and existing.get("status") == "running":
        return existing

    task: dict = {"id": task_id, "label": label, "status": "running",
                  "phase": "", "done": 0, "total": 0,
                  "started_at": time.time(), "finished_at": None,
                  "result": None, "error": None,
                  # FR-054：协作式取消信号（worker 在章节间/文档间检查）
                  "_cancel_event": threading.Event()}
    _task_registry()[task_id] = task

    def _emit(phase: str, done: int = 0, total: int = 0) -> None:
        task.update(phase=phase, done=done, total=total)

    def _run() -> None:
        try:
            task["result"] = worker(_emit)
            task["status"] = "done"
        except BaseException as exc:  # noqa: BLE001 - 后台线程必须兜住一切
            task["status"] = "error"
            task["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            task["cancelled"] = bool(task["_cancel_event"].is_set())
            task["finished_at"] = time.time()

    threading.Thread(target=_run, daemon=True, name=f"bg-{task_id}").start()
    return task


# --------------------------------------------------------------------------- #
# 任务取消（FR-054，批次 3-3）
#   长任务（一次生成 29 分钟）发现选错文档类型时，过去只能干等——
#   现改为**协作式取消**：在"章节之间 / 文档之间"这类安全边界停止，
#   已完成章节照常落库，不做回滚（取消是止损，不是撤销）。
# --------------------------------------------------------------------------- #
def cancel_task(task_id: str) -> bool:
    """请求取消后台任务（仅在运行中有效）；返回是否受理。"""
    task = get_task(task_id)
    if not task or task.get("status") != "running":
        return False
    event = task.get("_cancel_event")
    if event is not None:
        event.set()
    task.update(phase="正在中止（当前章节完成后停止）…")
    return True


def cancel_checker(task_id: str) -> Callable[[], bool]:
    """构造交给 pipeline 的取消回调。

    注意：返回的闭包**直接读线程事件**，不碰 ``st.session_state``——
    它会从后台线程被调用，访问 Streamlit 状态是不安全的。
    """
    task = get_task(task_id)
    event = task.get("_cancel_event") if task else None
    if event is None:
        return lambda: False
    return lambda: bool(event.is_set())


def watch_task(task_id: str, on_finished: Callable[[dict], None] | None = None,
               refresh_seconds: float = 2.0) -> dict | None:
    """页面侧的任务监视器（每个长任务在页面顶部调用一次）。

    - 任务不存在 → 返回 None；
    - 运行中 → 展示进度、等待 ``refresh_seconds`` 后 ``st.rerun()``
      （**中断本页渲染**，但不影响后台线程；期间可自由切换到其他页面）；
    - 已完成/失败 → 移出登记表，调用 ``on_finished(task)`` 并返回该任务。
    """
    task = get_task(task_id)
    if task is None:
        return None
    if task["status"] == "running":
        elapsed = int(time.time() - (task.get("started_at") or time.time()))
        done, total = int(task.get("done") or 0), int(task.get("total") or 0)
        with st.status(f"⏳ {task_label(task)}", expanded=True):
            if total:                       # FR-034：文档粒度进度可见，不再是黑盒等待
                st.progress(min(1.0, done / total),
                            text=f"{task.get('phase') or '处理中'} —— {done}/{total}")
            else:
                st.progress(0.0, text=task.get("phase") or "处理中…")
            st.write(f"任务在**后台**执行，已运行 {elapsed} 秒——"
                     "**可自由切换到其他页面，任务不会中断**；完成后回到本页查看结果。")
            # FR-054：中止（在章节/文档边界停止，已完成成果保留）
            if st.button("⛔ 中止任务", key=f"cancel_{task_id}"):
                cancel_task(task_id)
                st.rerun()
        time.sleep(refresh_seconds)
        st.rerun()
    pop_task(task_id)
    if on_finished is not None:
        on_finished(task)
    return task


def show_task_error(task: dict | None, prefix: str = "任务失败") -> None:
    if task and task.get("status") == "error":
        st.error(f"{prefix}：{task.get('error')}")


def show_errors(errors: list[str], title: str = "出现以下问题") -> None:
    if errors:
        st.error(title)
        for err in errors:
            st.write(f"- {err}")


def dataframe_safe(rows: list[dict[str, Any]]):
    """统一的表格展示（无数据时给出提示）。"""
    if not rows:
        st.info("暂无数据")
        return
    st.dataframe(rows, width="stretch")


# --------------------------------------------------------------------------- #
# 交互体验组件（FR-032~FR-039；借鉴参考项目：智标"问题+定位+建议"、
# 易标"工作流可见"、OpenCheck"补交清单"式指引）
#
# 设计约定（D41）：
#   - 每条告警必须带"下一步动作"（actionable_*）；
#   - 每个空状态必须给"从这里开始"（empty_state）；
#   - 定位信息只能来自真实字段（页码/章节/块），没有就写"未定位"，绝不猜测。
# --------------------------------------------------------------------------- #
#: 页面路径 → 展示名（用于空状态里的跳转引导）
PAGES = {
    "parse": ("pages/1_招标解析.py", "① 招标解析"),
    "generate": ("pages/2_方案生成.py", "② 方案生成"),
    "check": ("pages/3_合规检查.py", "③ 合规检查"),
    "kb": ("pages/4_知识库管理.py", "④ 知识库管理"),
    "history": ("pages/5_历史项目.py", "⑤ 历史项目"),
}


def goto_page(key: str, label: str | None = None) -> None:
    """页面跳转引导（Streamlit ≥1.31 用 page_link，否则退化为文字提示）。"""
    path, name = PAGES.get(key, ("", key))
    text = label or f"去「{name}」"
    linker = getattr(st, "page_link", None)
    if linker is not None and path:
        try:
            linker(path, label=text)
            return
        except Exception:  # noqa: BLE001 - 低版本或路径异常时退化
            pass
    st.caption(f"→ {text}")


def step_bar(steps: list[str], current: str) -> None:
    """流程步骤条：让用户随时知道"我在第几步、下一步是什么"。"""
    parts = []
    for index, name in enumerate(steps, start=1):
        if name == current:
            parts.append(f"**▶ {index}. {name}**")
        else:
            parts.append(f"{index}. {name}")
    st.caption(" → ".join(parts))


def actionable_error(problem: str, next_step: str | None = None,
                     page: str | None = None) -> None:
    """错误提示 + **可执行的下一步**（只报错不给办法 = 用户卡住）。"""
    st.error(f"**{problem}**")
    if next_step:
        st.warning(f"**下一步**：{next_step}")
    if page:
        goto_page(page)


def actionable_warning(problem: str, next_step: str | None = None,
                       page: str | None = None) -> None:
    st.warning(f"**{problem}**")
    if next_step:
        st.caption(f"下一步：{next_step}")
    if page:
        goto_page(page)


def empty_state(title: str, hint: str, page: str | None = None,
                label: str | None = None) -> None:
    """空状态引导：说清"现在缺什么 + 从哪里开始"，而不是一句"暂无数据"。"""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.write(hint)
        if page:
            goto_page(page, label)


def location_text(page: int | None, heading_path: list[str] | str | None,
                  fallback: str = "未定位") -> str:
    """把"页码 + 章节路径"拼成人类可读定位串；无信息时显式写"未定位"。"""
    if isinstance(heading_path, str):
        path = heading_path.strip()
    else:
        path = " / ".join(heading_path or [])
    bits = []
    if path:
        bits.append(path)
    if page:
        bits.append(f"第 {page} 页")
    return " · ".join(bits) if bits else fallback


def build_xlsx_bytes(headers: list[str], rows: list[list[Any]],
                     sheet_name: str = "Sheet1") -> bytes:
    """在内存中构造 xlsx（导出用，不落盘）。"""
    import io

    from openpyxl import Workbook
    from openpyxl.styles import Font

    book = Workbook()
    sheet = book.active
    sheet.title = sheet_name[:31] or "Sheet1"
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append(list(row))
    for column in sheet.columns:                       # 简单列宽自适应
        width = max((len(str(c.value)) for c in column if c.value is not None), default=8)
        sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 60)
    sheet.freeze_panes = "A2"
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def export_button(label: str, headers: list[str], rows: list[list[Any]],
                  file_stem: str, key: str, project_id: str | None = None) -> None:
    """导出按钮：文件名含项目 ID 与时间戳（D41），便于留档与追溯。"""
    if not rows:
        st.caption(f"{label}：暂无可导出的数据")
        return
    stamp = time.strftime("%Y%m%d_%H%M")
    prefix = f"{project_id}_" if project_id else ""
    st.download_button(
        label,
        data=build_xlsx_bytes(headers, rows),
        file_name=f"{prefix}{file_stem}_{stamp}.xlsx",
        key=key,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def build_workbook_bytes(sheets: list[tuple[str, list[str], list[list[Any]]]]) -> bytes:
    """多工作表导出（FR-025：检查报告 = 汇总页 + 明细页，冻结表头）。"""
    import io

    from openpyxl import Workbook
    from openpyxl.styles import Font

    book = Workbook()
    book.remove(book.active)
    for sheet_name, headers, rows in sheets:
        sheet = book.create_sheet((sheet_name or "Sheet")[:31])
        sheet.append(headers)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for row in rows:
            sheet.append(list(row))
        for column in sheet.columns:
            width = max((len(str(c.value)) for c in column if c.value is not None),
                        default=8)
            sheet.column_dimensions[column[0].column_letter].width = \
                min(max(width + 2, 10), 60)
        sheet.freeze_panes = "A2"
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def export_workbook_button(label: str,
                           sheets: list[tuple[str, list[str], list[list[Any]]]],
                           file_stem: str, key: str,
                           project_id: str | None = None) -> None:
    """多 sheet 导出按钮（任一 sheet 有数据即可导出）。"""
    if not any(rows for _, _, rows in sheets):
        st.caption(f"{label}：暂无可导出的数据")
        return
    stamp = time.strftime("%Y%m%d_%H%M")
    prefix = f"{project_id}_" if project_id else ""
    st.download_button(
        label,
        data=build_workbook_bytes(sheets),
        file_name=f"{prefix}{file_stem}_{stamp}.xlsx",
        key=key,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def status_counts(items: list[Any], predicate) -> int:
    """小工具：统计满足条件的元素数量（各页复用）。"""
    return sum(1 for item in items if predicate(item))


def danger_confirm(project_id: str, key: str, require_text: str | None = None,
                   label: str = "我确认删除该项目及其全部生成结果（不可恢复）") -> bool:
    """危险操作二次确认：**勾选 + 输入项目 ID** 两关，防误删。

    删除是本系统唯一的不可恢复操作，故不能只靠一次点击。
    """
    confirmed = st.checkbox(label, key=f"{key}_checkbox")
    expected = require_text or project_id
    typed = st.text_input(f"请输入 `{expected}` 以确认（区分大小写）", key=f"{key}_text")
    return bool(confirmed and typed.strip() == expected)


def section_attention_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """"需人工处理章节"清单 → 表格行（各页统一口径）。"""
    return [
        {
            "文档": item.get("doc_type", ""),
            "章节": item.get("title", ""),
            "字数": item.get("chars", 0),
            "问题": item.get("issue", ""),
            "证据（片段）": item.get("meta_evidence") or "",
            "人工改过": "是" if item.get("edited_by_human") else "否",
        }
        for item in items
    ]


def highlight_hits(text: str, keywords: list[str], max_hits: int = 12) -> str:
    """把命中词用红色背景标出（Streamlit markdown ``:red-background[]``）。

    FR-027 原文定位高亮：需求卡片、章节溯源面板共用——
    "点开引用就能看到关键词在原文哪里"，定位信息全部来自真实字段。
    """
    import re as _re

    if not text or not keywords:
        return text or ""
    words = sorted({k for k in keywords if k}, key=len, reverse=True)[:20]
    if not words:
        return text
    pattern = _re.compile("|".join(_re.escape(k) for k in words))
    out: list[str] = []
    pos, count = 0, 0
    for match in pattern.finditer(text):
        out.append(text[pos:match.start()])
        out.append(f":red-background[{match.group(0)}]")
        pos = match.end()
        count += 1
        if count >= max_hits:
            break
    out.append(text[pos:])
    return "".join(out)
