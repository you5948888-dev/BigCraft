"""MinerU API 物理层解析器（模块 M01）。

依据 D07：使用 MinerU **云端 API**（mineru.net），不做本地部署。

对接协议（官方 v4 批量解析 API，2026-09-13 按 mineru.net/apiManage/docs 实现，
替代原占位端点 TODO(待确认:MinerU-API)）：

    1. POST {base}/api/v4/file-urls/batch                    申请预签名上传链接
       （Bearer 鉴权；请求体含 model_version / language / enable_formula /
        enable_table / files[{name, is_ocr, data_id}]）
    2. PUT  {file_urls[0]}                                   上传文件
       （预签名 URL：**不得携带** Authorization / Content-Type 头；
        上传完成后服务端自动提交解析任务）
    3. GET  {base}/api/v4/extract-results/batch/{batch_id}   轮询至 done / failed
    4. 下载 full_zip_url 并在内存解压
       → full.md（markdown）、content_list.json（content_list）、images/

限制（官方）：单文件 ≤200MB、≤200 页；支持 PDF / 图片 / doc / docx。
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import ParserConfig

# --------------------------------------------------------------------------- #
# 官方协议端点与常量（集中管理，换协议只改这里）
# --------------------------------------------------------------------------- #
BATCH_UPLOAD_REQUEST_PATH = "/api/v4/file-urls/batch"
BATCH_RESULT_PATH = "/api/v4/extract-results/batch/{batch_id}"

#: 任务状态（官方枚举）
STATE_WAITING_FILE = "waiting-file"
STATE_PENDING = "pending"
STATE_RUNNING = "running"
STATE_CONVERTING = "converting"
STATE_DONE = "done"
STATE_FAILED = "failed"

#: 官方支持的文件格式（招标场景：PDF / Word / 扫描图片）
SUPPORTED_SUFFIXES = (
    ".pdf", ".doc", ".docx",
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp",
)

#: 单文件大小上限（官方 200MB，与 config.max_file_size_mb 双重校验）
OFFICIAL_MAX_FILE_MB = 200

_RESULT_ZIP_MD = "full.md"
_RESULT_ZIP_CONTENT_LIST = "content_list.json"
_RESULT_ZIP_IMAGE_MARK = "images/"


class MinerUParseError(Exception):
    """MinerU 解析失败。"""


class MinerUAPIParser:
    """MinerU 云端 API 解析器（官方 v4 批量协议）。"""

    def __init__(self, parser_config: ParserConfig, api_key: str, base_url: str,
                 transport: Any = None) -> None:
        self.config = parser_config
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/")
        #: 测试注入点（httpx.MockTransport）
        self._transport = transport

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def parse(self, file_path: str | Path) -> dict[str, Any]:
        """解析招标文件，返回 MinerU 结构化结果。

        Returns:
            ``{"task_id"(=batch_id), "markdown", "content_list", "images", "metadata"}``
        """
        path = Path(file_path)
        self._validate_file(path)
        content = path.read_bytes()

        with self._client() as client:
            batch_id, upload_url = self._request_upload_url(client, path)
            self._upload_file(upload_url, content)
            zip_url = self._poll(client, batch_id)

        return self._fetch_result(batch_id, zip_url, path.name)

    # ------------------------------------------------------------------ #
    # Step 1：本地校验
    # ------------------------------------------------------------------ #
    def _validate_file(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"不支持的文件格式: {path.suffix}（支持 {'/'.join(SUPPORTED_SUFFIXES)}；"
                f"WPS(.wps) 请先转换为 PDF/Word）"
            )
        size_mb = path.stat().st_size / 1024 / 1024
        if size_mb > min(self.config.max_file_size_mb, OFFICIAL_MAX_FILE_MB):
            raise ValueError(
                f"文件过大: {size_mb:.1f}MB，超过限制 "
                f"{min(self.config.max_file_size_mb, OFFICIAL_MAX_FILE_MB)}MB"
            )

    def _client(self) -> Any:
        """构建带鉴权的 httpx 客户端（惰性导入便于无依赖环境静态检查）。"""
        if not self.api_key:
            raise MinerUParseError("缺少 MINERU_API_KEY，请在 .env 中配置")
        if not self.base_url:
            raise MinerUParseError("缺少 MINERU_API_BASE_URL，请在 .env 中配置")
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            raise MinerUParseError("未安装 httpx，请先执行 pip install -r requirements.txt") from exc

        return httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.config.timeout,
            transport=self._transport,
        )

    def _plain_client(self) -> Any:
        """构建无鉴权头的 httpx 客户端（预签名 URL 专用）。"""
        import httpx

        return httpx.Client(timeout=self.config.timeout, transport=self._transport)

    # ------------------------------------------------------------------ #
    # Step 2：申请上传链接
    # ------------------------------------------------------------------ #
    def _request_upload_url(self, client: Any, path: Path) -> tuple[str, str]:
        """申请预签名上传链接，返回 (batch_id, upload_url)。"""
        body = {
            "enable_formula": bool(self.config.enable_formula),
            "enable_table": bool(self.config.enable_table),
            "language": self.config.language,
            "model_version": self.config.model_version,
            "files": [{
                "name": path.name,
                "is_ocr": bool(self.config.ocr_enabled),
                "data_id": path.stem[:128],
            }],
        }
        resp = client.post(BATCH_UPLOAD_REQUEST_PATH, json=body)
        payload = self._parse_response(resp, "申请上传链接")

        data = payload.get("data") or {}
        batch_id = data.get("batch_id")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MinerUParseError(f"申请上传链接响应缺少 batch_id/file_urls: {payload}")

        logger.info("MinerU 批量任务已创建: batch_id={} model={}",
                    batch_id, self.config.model_version)
        return str(batch_id), str(urls[0])

    # ------------------------------------------------------------------ #
    # Step 3：上传文件（预签名 URL，不带任何附加请求头）
    # ------------------------------------------------------------------ #
    def _upload_file(self, upload_url: str, content: bytes) -> None:
        with self._plain_client() as plain:
            resp = plain.put(upload_url, content=content)
        if resp.status_code >= 400:
            raise MinerUParseError(
                f"上传文件失败: HTTP {resp.status_code} - {resp.text[:300]}"
            )
        logger.info("MinerU 文件已上传（{} bytes），服务端自动提交解析", len(content))

    # ------------------------------------------------------------------ #
    # Step 4：轮询解析结果
    # ------------------------------------------------------------------ #
    def _poll(self, client: Any, batch_id: str) -> str:
        """轮询直至完成，返回 full_zip_url。"""
        deadline = time.time() + self.config.timeout
        last_state = ""
        while time.time() < deadline:
            resp = client.get(BATCH_RESULT_PATH.format(batch_id=batch_id))
            item = self._first_result(self._parse_response(resp, "查询解析结果"))

            state = str(item.get("state") or "")
            last_state = state
            if state == STATE_DONE:
                zip_url = item.get("full_zip_url")
                if not zip_url:
                    raise MinerUParseError(f"解析完成但未返回 full_zip_url: {item}")
                return str(zip_url)
            if state == STATE_FAILED:
                raise MinerUParseError(f"MinerU 解析失败: {item.get('err_msg') or item}")

            progress = item.get("extract_progress") or {}
            logger.debug("MinerU 解析中: state={} {}/{}页",
                         state, progress.get("extracted_pages", "?"),
                         progress.get("total_pages", "?"))
            time.sleep(self.config.poll_interval_sec)

        raise TimeoutError(
            f"MinerU 解析超时（>{self.config.timeout}s）: batch_id={batch_id}, state={last_state}"
        )

    @staticmethod
    def _first_result(payload: dict) -> dict:
        """从批量查询响应中取本文件的结果项（兼容单文件端点结构）。"""
        data = payload.get("data") or {}
        results = data.get("extract_result") or []
        if results:
            return results[0]
        if data.get("state"):                       # 单文件端点：data 即结果
            return data
        raise MinerUParseError(f"解析结果中未找到 extract_result: {payload}")

    # ------------------------------------------------------------------ #
    # Step 5：下载并解压结果
    # ------------------------------------------------------------------ #
    def _fetch_result(self, batch_id: str, zip_url: str, file_name: str) -> dict[str, Any]:
        with self._plain_client() as plain:
            resp = plain.get(zip_url)
        self._raise_for_status(resp, "下载解析结果")

        markdown = ""
        content_list: list | dict = []
        images: dict[str, bytes] = {}

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            names = zf.namelist()
            for info in zf.infolist():
                name = info.filename
                if name.endswith(_RESULT_ZIP_MD):
                    markdown = zf.read(info).decode("utf-8", errors="replace")
                elif name.endswith(_RESULT_ZIP_CONTENT_LIST):
                    content_list = json.loads(zf.read(info).decode("utf-8"))
                elif _RESULT_ZIP_IMAGE_MARK in name:
                    images[Path(name).name] = zf.read(info)

        if not markdown and not content_list:
            raise MinerUParseError(
                f"结果压缩包中未找到 {(_RESULT_ZIP_MD)} / {_RESULT_ZIP_CONTENT_LIST}: {names}"
            )

        logger.info("MinerU 解析完成: batch_id={} markdown={}字 content_list={}块 images={}张",
                    batch_id, len(markdown), len(content_list) if isinstance(content_list, list) else 1,
                    len(images))
        return {
            "task_id": batch_id,
            "markdown": markdown,
            "content_list": content_list,
            "images": images,
            "metadata": {"file_name": file_name, "model_version": self.config.model_version},
        }

    # ------------------------------------------------------------------ #
    # 响应解析与错误处理
    # ------------------------------------------------------------------ #
    def _parse_response(self, resp: Any, action: str) -> dict:
        """校验 HTTP 状态与业务码（官方：code=0 成功，A0202 等=错误）。"""
        self._raise_for_status(resp, action)
        payload = resp.json()
        code = payload.get("code")
        if code not in (None, 0, "0"):
            raise MinerUParseError(
                f"{action}失败: code={code} msg={payload.get('msg', '')}"
            )
        return payload

    @staticmethod
    def _raise_for_status(resp: Any, action: str) -> None:
        if resp.status_code >= 400:
            raise MinerUParseError(
                f"{action}失败: HTTP {resp.status_code} - {resp.text[:300]}"
            )
