"""需求等级判定器（模块 M02）——系统最关键的规则引擎。

依据 docs/04 §2.3，采用**三段式**判定，替代原"子串匹配 + 固定窗口护栏"：

1. **归一化**：全角→半角（NFKC）、去零宽字符、繁简统一；
2. **最长匹配 + 区间占用**：关键词按长度降序匹配；拦截词表优先匹配并占用其字符区间，
   使"须/应/可/如"等单字词不会在拦截词内部误命中；
3. **作用域判断**：命中词左侧 ≤4 字含否定前缀 → 本次命中无效；
   左侧 ≤6 字含示例引导词 → 降级为 MAY 并标记复核。

等级判定以本规则引擎为**唯一权威**，LLM 判定仅作候选（原则3）。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from loguru import logger

from src.config import AppConfig, RequirementClassificationConfig, StrategyRule
from src.models.requirement import (
    LEVEL_MAY,
    LEVEL_MUST,
    LEVEL_SHOULD,
    LEVELS,
    REVIEW_EXAMPLE_CONTEXT,
    REVIEW_LEVEL_CONFLICT,
    REVIEW_NO_KEYWORD_HIT,
    RequirementPoint,
)

# 零宽与不可见字符
_ZW_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")

# 常见繁体→简体映射（覆盖判定关键词所需字符）
# TODO(待确认:Q-02)：如需完整繁简转换，可引入 opencc 等成熟方案
_TRAD_TO_SIMP = str.maketrans({
    "應": "应", "須": "须", "當": "当", "嚴": "严", "務": "务",
    "優": "优", "議": "议", "薦": "荐", "並": "并", "證": "证",
    "標": "标", "準": "准", "發": "发", "條": "条", "約": "约",
    "歸": "归", "於": "于", "個": "个", "設": "设", "備": "备",
    "夠": "够", "確": "确", "們": "们", "與": "与", "為": "为",
    "統": "统", "戶": "户", "級": "级", "網": "网", "絡": "络",
    "環": "环", "維": "维", "護": "护", "測": "测", "試": "试",
    "價": "价", "費": "费", "據": "据", "庫": "库", "組": "组",
})

# 等级优先级（用于冲突裁决与 rule_level_priority）
_LEVEL_RANK = {LEVEL_MUST: 3, LEVEL_SHOULD: 2, LEVEL_MAY: 1}

# 强制数值量词：出现即视为"含数值指标"（即使 LLM 漏判）
_NUMERIC_KEYWORDS = ("不低于", "不少于", "不得少于", "不得低于")

# 数值 + 单位（用于抽取 numeric_detail）
_NUMERIC_RE = re.compile(
    r"\d+(?:\.\d+)?\s*"
    r"(?:%|％|个|人|台|套|年|月|日|天|小时|分钟|秒|次|条|项|万|千|百|亿|"
    r"TB|GB|MB|KB|TPS|QPS|ms|s|并发|用户|节点|核|路|间|层)"
)

# 响应优先级（对外数值：MUST→5 / SHOULD→3 / MAY→1）
_PRIORITY_MAP = {LEVEL_MUST: 5, LEVEL_SHOULD: 3, LEVEL_MAY: 1}


@dataclass
class LevelDecision:
    """单条判定的结果。"""

    level: str | None
    reason: str | None = None
    matched_keyword: str | None = None


class RequirementClassifier:
    """需求等级判定器（纯规则，不调用 LLM）。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        rc: RequirementClassificationConfig = config.requirement_classification
        self.rc = rc
        self.levels: dict[str, list[str]] = rc.levels
        self.interceptors: list[str] = rc.interceptors
        self.negations: list[str] = rc.negation_prefixes
        self.example_leads: list[str] = rc.example_leads
        self.default_level: str = rc.default_level
        self.rule_priority: str = rc.rule_level_priority
        self.conflict_policy: str = rc.llm_rule_conflict_policy
        self.review_when: set[str] = set(rc.review_when)
        self.review_gate_enabled: bool = rc.review_gate.enabled
        # 顶层 strategy_rules（注意：不在 requirement_classification 之下）
        self.strategy_rules: list[StrategyRule] = config.strategy_rules

    # ------------------------------------------------------------------ #
    # 阶段 1：归一化
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize(text: str) -> str:
        """全角→半角、去零宽字符、繁简统一。"""
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = _ZW_RE.sub("", normalized)
        return normalized.translate(_TRAD_TO_SIMP)

    # ------------------------------------------------------------------ #
    # 阶段 2：最长匹配 + 区间占用
    # ------------------------------------------------------------------ #
    def _occupied_spans(self, text: str) -> list[tuple[int, int]]:
        """拦截词优先匹配，返回其占用的字符区间列表。"""
        spans: list[tuple[int, int]] = []
        for word in sorted(self.interceptors, key=len, reverse=True):
            if not word:
                continue
            start = 0
            while (idx := text.find(word, start)) != -1:
                spans.append((idx, idx + len(word)))
                start = idx + len(word)
        return spans

    @staticmethod
    def _in_spans(idx: int, spans: list[tuple[int, int]]) -> bool:
        return any(start <= idx < end for start, end in spans)

    # ------------------------------------------------------------------ #
    # 阶段 3：作用域判断
    # ------------------------------------------------------------------ #
    def _negated(self, text: str, idx: int) -> bool:
        """命中词左侧 ≤4 字内**含**否定前缀 → 本次命中无效。"""
        left = text[max(0, idx - 4): idx]
        return any(neg in left for neg in self.negations)

    def _example_context(self, text: str, idx: int) -> bool:
        """命中词左侧 ≤6 字内含示例引导词 → 示例语境。"""
        left = text[max(0, idx - 6): idx]
        return any(lead in left for lead in self.example_leads)

    def _hit_kind(self, text: str, idx: int, spans: list[tuple[int, int]]) -> str:
        """命中词有效性分类：``valid`` / ``intercepted`` / ``negated`` / ``example``。"""
        if self._in_spans(idx, spans):
            return "intercepted"
        if self._negated(text, idx):
            return "negated"
        if self._example_context(text, idx):
            return "example"
        return "valid"

    # ------------------------------------------------------------------ #
    # 核心判定
    # ------------------------------------------------------------------ #
    def _levels_in_order(self) -> list[str]:
        """按 rule_level_priority 决定等级的检查顺序（决定"多等级取高/取低"）。"""
        if self.rule_priority == "lowest":
            return list(reversed(LEVELS))
        return list(LEVELS)

    def determine_level(self, raw_text: str) -> LevelDecision:
        """对单条文本判定等级（可单测）。"""
        text = self._normalize(raw_text)
        if not text:
            return LevelDecision(None, REVIEW_NO_KEYWORD_HIT)

        spans = self._occupied_spans(text)
        example_hit = False

        for level in self._levels_in_order():
            for keyword in sorted(self.levels.get(level, []), key=len, reverse=True):
                if not keyword:
                    continue
                start = 0
                while (idx := text.find(keyword, start)) != -1:
                    start = idx + len(keyword)
                    if self._in_spans(idx, spans):        # 落在拦截词内部 → 无效
                        continue
                    if self._negated(text, idx):          # 被否定 → 无效
                        continue
                    if self._example_context(text, idx):  # 示例语境 → 降级
                        example_hit = True
                        continue
                    return LevelDecision(level, None, keyword)

        if example_hit:
            return LevelDecision(LEVEL_MAY, REVIEW_EXAMPLE_CONTEXT)
        return LevelDecision(None, REVIEW_NO_KEYWORD_HIT)

    def find_all_matches(self, raw_text: str) -> dict[str, list[str]]:
        """返回文本中**全部有效命中**的关键词（按等级分组，FR-041 关键词透明度）。

        与 :meth:`determine_level` 的区别：那个只取"裁决用的第一个命中词"，
        本方法把所有有效命中都找出来（用于前端展示"这条为什么被判 MUST"）。

        有效性口径与判定一致：跳过拦截词内部、被否定的命中；
        **示例语境**的命中不计入（它是语境降级而非等级证据，计入反而误导）。
        返回 ``{等级: [关键词（长度降序，去重）]}``。
        """
        text = self._normalize(raw_text)
        if not text:
            return {}

        spans = self._occupied_spans(text)
        matches: dict[str, set[str]] = {}
        for level, keywords in self.levels.items():
            for keyword in sorted(keywords, key=len, reverse=True):
                if not keyword:
                    continue
                start = 0
                while (idx := text.find(keyword, start)) != -1:
                    start = idx + len(keyword)
                    if self._hit_kind(text, idx, spans) == "valid":
                        matches.setdefault(level, set()).add(keyword)
        return {level: sorted(found, key=len, reverse=True)
                for level, found in matches.items()}

    # ------------------------------------------------------------------ #
    # 批量分类
    # ------------------------------------------------------------------ #
    def classify(self, requirements: list[RequirementPoint]) -> list[RequirementPoint]:
        """对需求点列表回填等级、策略、优先级、复核标记与**命中关键词**（FR-041）。"""
        for req in requirements:
            # 幂等保护：仅当候选为空时记录 LLM 等级，避免二次调用制造假冲突
            if not req.llm_suggested_level:
                req.llm_suggested_level = req.mandatory_level or ""
            llm_level = req.llm_suggested_level

            decision = self.determine_level(req.source_text)
            self._fill_matched_keywords(req, decision)

            if decision.level is None:
                req.mandatory_level = self.default_level
                self._mark_review(req, decision.reason or REVIEW_NO_KEYWORD_HIT)
            elif llm_level and llm_level != decision.level:
                req.level_conflict = True
                self._mark_review(
                    req, f"{REVIEW_LEVEL_CONFLICT}: llm={llm_level}, rule={decision.level}"
                )
                req.mandatory_level = self._resolve_conflict(llm_level, decision.level)
            else:
                req.mandatory_level = decision.level
                if decision.reason:      # example_context
                    self._mark_review(req, decision.reason)

            # 优先级映射：MUST→5 / SHOULD→3 / MAY→1
            req.response_priority = _PRIORITY_MAP.get(req.mandatory_level, 3)
            self._ensure_numeric(req)
            req.response_strategy = self.determine_strategy(req)

        return requirements

    # ------------------------------------------------------------------ #
    # 命中关键词回填（FR-041，关键词透明度）
    # ------------------------------------------------------------------ #
    #: 单条需求最多保留的命中词数（防御性上限；词表很长时避免把原文塞满标签）
    MAX_MATCHED_KEYWORDS = 10

    def _fill_matched_keywords(self, req: RequirementPoint, decision: LevelDecision) -> None:
        """把规则引擎实际命中的关键词写回需求点。

        设计意图（对标智标/易标/OpenCheck 的关键词透明度）：专家复核时最常问的是
        "**这条为什么被判 MUST？命中了哪个词？**"——只回等级不回命中词，
        复核就只能凭感觉。口径：

        - **裁决词排第一**（``decision.matched_keyword``，即决定等级的那个词）；
        - 其余按长度降序补充（全部等级的有效命中，含落选等级——多等级命中本身就是
          复核时需要看到的信息）；
        - 与 LLM 提取阶段给出的关键词**合并去重**（LLM 候选不丢，但规则命中排前）；
        - 无命中则保持为空（不造假数据）。
        """
        matched: list[str] = []
        if decision.matched_keyword:
            matched.append(decision.matched_keyword)
        for keywords in self.find_all_matches(req.source_text).values():
            for keyword in keywords:
                if keyword not in matched:
                    matched.append(keyword)
        for keyword in req.mandatory_keywords:      # LLM 候选关键词保留在末尾
            if keyword not in matched:
                matched.append(keyword)
        req.mandatory_keywords = matched[: self.MAX_MATCHED_KEYWORDS]

    # ------------------------------------------------------------------ #
    # 数值型需求与 numeric_detail 强绑定（依据李工评审意见 #14）
    # ------------------------------------------------------------------ #
    def _ensure_numeric(self, req: RequirementPoint) -> None:
        """即使 LLM 漏判，含强制数值量词/数值+单位的原文也视为含数值指标。

        否则 ``exceed`` 策略拿不到可比对象，写出来的方案仍是空话。
        """
        if req.has_numeric and req.numeric_detail:
            return

        text = self._normalize(req.source_text)
        has_quantifier = any(kw in text for kw in _NUMERIC_KEYWORDS)
        match = _NUMERIC_RE.search(text)

        if has_quantifier or match:
            req.has_numeric = True
            if not req.numeric_detail and match:
                req.numeric_detail = match.group(0).strip()

    # ------------------------------------------------------------------ #
    def _mark_review(self, req: RequirementPoint, reason: str | None) -> None:
        if not reason:
            return
        key = reason.split(":")[0].strip()
        if key in self.review_when:
            req.needs_review = True
            req.review_reason = reason

    def _resolve_conflict(self, llm_level: str, rule_level: str) -> str:
        """LLM 与规则不一致时的裁决。"""
        if self.conflict_policy == "highest":
            return max(llm_level, rule_level, key=lambda lv: _LEVEL_RANK.get(lv, 0))
        if self.conflict_policy == "lowest":
            return min(llm_level, rule_level, key=lambda lv: _LEVEL_RANK.get(lv, 0))
        return rule_level  # 默认以规则为准

    # ------------------------------------------------------------------ #
    # 响应策略映射（读取 config 顶层 strategy_rules 的结构化 DSL）
    # ------------------------------------------------------------------ #
    def determine_strategy(self, req: RequirementPoint) -> str:
        for rule in self.strategy_rules:
            if self._match_condition(rule.when, req):
                return rule.then
        return "direct"

    @staticmethod
    def _match_condition(cond: dict, req: RequirementPoint) -> bool:
        field = cond.get("field")
        op = cond.get("op")

        if op == "default":
            return True

        if op == "is_true":
            return bool(getattr(req, field, False))

        value = cond.get("value")
        if op == "in":
            return getattr(req, field, None) in (value or [])
        if op == "contains_any":
            target = getattr(req, field, "") or ""
            return any(kw in target for kw in (value or []))
        return False
