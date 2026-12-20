"""废标风险检查器（模块 M04 扩展，FR-023）。

依据李工评审意见（docs/12）：检查能力必须**按 8 维度组织**，并且用**已提取的
MUST 需求驱动逐条核验**——"别只堆关键词规则"。

两层机制：

1. **维度归类（规则文本扫描）**：把每条需求点的原文归入 8 维度
   （资质资格 / 签字盖章 / 格式要求 / 实质性响应 / 时间节点 / 必填字段 / ★强制条款），
   形成"本标书在各维度的强制要求分布"——专家按维度核对，不再面对无结构的条文海；
2. **条款缺失核验（MUST 驱动，critical）**：每条 MUST 级需求点，若没有任何已生成
   章节响应它（`responding_req_ids`）→ **废标级发现**，带需求点定位与补齐建议。

规则口径由用例集锁定：`tests/fixtures/rejection_rules_cases.yaml`（50 条，D43 要求
**先于实现编写**）。修改维度规则必须让该用例集 100% 通过。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger

from src.models.proposal import BidSection
from src.models.requirement import LEVEL_MUST, RequirementPoint

# --------------------------------------------------------------------------- #
# 8 维度检测规则（强特征词；命中即归类，不做"弱词+情态词"的组合——
# 用例集锁定的口径，改规则必须先改用例集）
# --------------------------------------------------------------------------- #
DIMENSION_PATTERNS: dict[str, tuple[str, ...]] = {
    "qualification": (
        "资质", "认证", "CMMI", "ISO", "业绩", "职称", "许可证",
        "数字证书", "供应商注册", "资格证",
    ),
    "signature": ("盖章", "公章", "印章", "签章", "密封", "签字"),
    "format": (
        "A4", "装订", "份数", "正本", "副本", "页码", "目录", "活页",
        "双面打印", "页边距", "字体", "号字", "行距", "格式编制",
    ),
    "substantial": (
        "负偏离", "重大偏差", "实质性响应", "实质性要求", "无效投标",
        "无效标", "视为无效", "否决", "偏离表", "不响应",
    ),
    "deadline": (
        "截止时间", "截标", "开标时间", "投标有效期", "有效期", "工期",
        "服务期", "交货期", "日历天", "逾期", "递交",
    ),
    "required_field": (
        "保证金", "投标总价", "大写金额", "授权委托", "授权书", "营业执照",
        "税务登记", "开户", "账号", "报价表", "资格证明", "基本账户", "缺项",
    ),
    "star_clause": ("★", "▲", "＊", "强制要求", "逐条响应"),
}

#: 维度中文名（前端展示）
DIMENSION_LABELS = {
    "qualification": "资质资格",
    "signature": "签字盖章",
    "format": "格式要求",
    "substantial": "实质性响应",
    "deadline": "时间节点",
    "required_field": "必填字段",
    "star_clause": "★强制条款",
    "clause_missing": "条款缺失",
}

#: 维度 → 处置建议（D41：每条告警必须带"下一步"）
DIMENSION_SUGGESTIONS = {
    "qualification": "核对资质证书在有效期内并附复印件，按资质要求逐项编写响应",
    "signature": "检查对应页面是否预留签字盖章位，打印后逐页盖章",
    "format": "按招标文件格式要求核对纸张/份数/装订/页码/目录",
    "substantial": "逐条对照★条款与实质性要求，确保无负偏离并填写偏离表",
    "deadline": "核对投标有效期/工期/服务期承诺，确保覆盖招标要求且前后一致",
    "required_field": "核对必填字段（报价/保证金/授权书等）是否齐全并按要求填写",
    "star_clause": "★条款为废标项，必须逐条响应且不得负偏离",
    "clause_missing": "在对应章节补充对该 MUST 需求的明确响应（写明承诺值/做法）",
}


@dataclass
class RejectionFinding:
    """单条废标风险发现。"""

    dimension: str
    severity: str                     # critical / warning
    message: str
    evidence: str = ""
    req_id: str = ""                  # MUST 驱动核验时关联的需求点
    location: str = ""                # 需求点定位（页码/章节）
    suggestion: str = ""

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension, "severity": self.severity,
            "message": self.message, "evidence": self.evidence,
            "req_id": self.req_id, "location": self.location,
            "suggestion": self.suggestion,
        }


@dataclass
class RejectionReport:
    """废标风险检查报告。"""

    findings: list[RejectionFinding] = field(default_factory=list)
    #: 维度 → 命中需求点数（不含 clause_missing；供前端展示"强制要求分布"）
    dimension_matrix: dict[str, int] = field(default_factory=dict)

    @property
    def critical_findings(self) -> list[RejectionFinding]:
        return [f for f in self.findings if f.severity == "critical"]

    @property
    def passed(self) -> bool:
        return not self.critical_findings

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "total": len(self.findings),
            "critical": len(self.critical_findings),
            "dimension_matrix": dict(self.dimension_matrix),
            "findings": [f.to_dict() for f in self.findings],
        }


class RejectionChecker:
    """废标风险检查器（纯规则，不调用 LLM）。"""

    def __init__(self) -> None:
        self.patterns = DIMENSION_PATTERNS

    # ------------------------------------------------------------------ #
    # 维度归类
    # ------------------------------------------------------------------ #
    def classify_dimensions(self, text: str) -> set[str]:
        """返回文本命中的维度集合（一肩多跨属多个维度，交由专家判断）。"""
        if not text:
            return set()
        return {
            dimension
            for dimension, patterns in self.patterns.items()
            if any(pattern in text for pattern in patterns)
        }

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def check(self, requirements: list[RequirementPoint],
              sections: list[BidSection]) -> RejectionReport:
        """两层检查：维度归类（warning 汇总）+ MUST 驱动核验（critical）。"""
        report = RejectionReport()

        # 层 1：维度归类（只统计，不逐条刷屏）
        matrix: dict[str, int] = {}
        for req in requirements:
            for dimension in self.classify_dimensions(req.source_text):
                matrix[dimension] = matrix.get(dimension, 0) + 1
        report.dimension_matrix = {
            dim: count for dim, count in sorted(matrix.items(), key=lambda kv: -kv[1])
        }
        if matrix:
            logger.info("废标维度分布: {}",
                        {DIMENSION_LABELS.get(k, k): v for k, v in report.dimension_matrix.items()})

        # 层 2：MUST 驱动核验（条款缺失 = 废标级）
        for req in requirements:
            if req.mandatory_level != LEVEL_MUST or req.is_placeholder:
                continue
            if self._responded(req, sections):
                continue
            location_bits = []
            if req.source_heading_path:
                location_bits.append(" / ".join(req.source_heading_path))
            if req.source_page:
                location_bits.append(f"第 {req.source_page + 1} 页")
            report.findings.append(RejectionFinding(
                dimension="clause_missing",
                severity="critical",
                message=f"MUST 级需求 {req.req_id} 在已生成章节中无任何响应",
                evidence=(req.description or req.source_text)[:120],
                req_id=req.req_id,
                location=" · ".join(location_bits) or "未定位",
                suggestion=DIMENSION_SUGGESTIONS["clause_missing"],
            ))

        if report.critical_findings:
            logger.warning("废标核验发现 {} 条 MUST 级条款缺失", len(report.critical_findings))
        return report

    # ------------------------------------------------------------------ #
    # 响应覆盖判断（MUST 驱动核验的依据）
    # ------------------------------------------------------------------ #
    #: 判定"响应覆盖"所需的最小共享片段数（防止单个巧合词造成漏报）
    MIN_OVERLAP_TOKENS = 2

    @classmethod
    def _responded(cls, req: RequirementPoint, sections: list[BidSection]) -> bool:
        """MUST 需求是否已被真实响应。

        判据（两关都过才算响应）：
        ① 有章节在 ``responding_req_ids`` 中声明响应了该需求；
        ② 该章节正文与需求原文存在**实质内容重叠**（≥2 个共享二元片段）——
           防止"挂了 req_id 但正文驴唇不对马嘴"的假响应（用例 RQ-083 锁定）。
        """
        for section in sections:
            content = (section.content or "").strip()
            if not content or req.req_id not in (section.responding_req_ids or []):
                continue
            if cls._overlap_count(req.source_text, content) >= cls.MIN_OVERLAP_TOKENS:
                return True
        return False

    @staticmethod
    def _overlap_count(source: str, content: str) -> int:
        """统计需求原文与响应正文的共享二元片段数（中英文混合，按滑窗切分）。"""
        source = (source or "").strip()
        content = content or ""
        if len(source) < 2:
            return 0
        bigrams = {source[i: i + 2] for i in range(len(source) - 1)}
        # 过滤纯标点/空白片段
        bigrams = {bg for bg in bigrams if any(ch.isalnum() for ch in bg)}
        return sum(1 for bg in bigrams if bg in content)
