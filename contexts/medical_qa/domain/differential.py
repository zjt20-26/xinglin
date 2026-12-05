"""症状群 → 候选亚健康状态（鉴别方向）的领域逻辑。

设计边界（务必先读）：
- 这里做的是**图谱共现检索**，不是临床鉴别诊断：输入若干症状，取「同时拥有这些症状」
  的 Disease 节点，按吻合度排序；
- 图谱只有「有/无」三元组，没有症状权重、持续时间、人群差异，因此输出必须标注为
  「候选方向」而不是结论；
- 纯函数实现，不依赖 Neo4j / LLM，便于单测。

为什么不能只做「症状名精确匹配」：
图谱里的症状名是组合式的（"发热伴寒战""持续性发热""感染性发热"），
临床最常说的一级主诉"发热"反而是**没有同名节点**的。因此本模块把症状名切成
可检索的词（按「伴/及/和/与、，」等分隔），把"发热"映射到所有含该词的节点，
再据此反查疾病；同时维护一张极小的同义词表（发热↔发烧、湿啰音↔湿罗音）。

排序口径：
1. 吻合词数降序（主信号）；
2. 吻合率 ``coverage = 吻合词数 / 用户描述的词数`` 降序；
3. 常见病先验（``COMMON_DISEASES``，只影响并列时的先后）；
4. Jaccard 降序（惩罚"什么症状都有"的泛化疾病）；
5. 疾病症状总数升序（同等条件下更特异的优先）；
6. 名称升序（仅用于确定性）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from contexts.medical_qa.domain.entities import SymptomOverlap

#: 句读与空白：匹配前统一剔除，避免"发热，咳嗽"因标点断开而漏配
_NOISE_RE = re.compile(r"[\s，,、。；;：:？！?!（）()《》〈〉“”\"'·\-—_/\\]+")

#: 组合症状名的分隔成分（"发热伴寒战" → 发热 / 寒战）
_SEGMENT_SPLIT = re.compile(r"伴|及|和|与|以及|并且|、|，|,")

#: 过于泛化或只是部位/时间修饰、单独出现时没有鉴别价值的词
_STOP_TERMS = frozenset(
    {
        "症状", "表现", "不适", "异常", "明显", "部分", "出现", "可能", "患者", "情况",
        # 时间/程度修饰
        "突发", "反复", "持续", "阵发", "间歇", "加重", "加剧", "轻微", "轻度", "中度", "重度",
        # 部位限定（真正的症状词是"腹痛""胸痛"，不是"上腹""右胸"）
        "上腹", "下腹", "中腹", "左上腹", "右上腹", "左下腹", "右下腹",
        "左胸", "右胸", "前胸", "后背", "双侧", "单侧", "局部", "全身",
    }
)

#: 常见病先验：仅在**吻合度相同**时影响排序，不改变筛选门槛，也不参与过滤。
#: 目的：图谱里"痰饮""消中"这类冷门条目与"肺炎""糖尿病"在共现度上打平时，
#: 优先给出临床更常见的方向（数值越小越常见）。
COMMON_DISEASES: tuple[str, ...] = (
    "感冒", "病毒性感冒", "流行性感冒", "肺炎", "支气管炎", "慢性支气管炎",
    "上呼吸道感染", "哮喘", "肺结核", "高血压", "糖尿病", "冠心病", "心绞痛", "心肌梗死",
    "脑梗死", "脑出血", "脑炎", "脑膜炎", "胃炎", "胃溃疡", "十二指肠溃疡",
    "胃肠炎", "肠炎", "便秘",
    "痛风", "高脂血症", "脂肪肝", "肝硬化", "肾炎", "肾结石", "尿路感染",
    "阑尾炎", "胆囊炎", "胰腺炎", "鼻炎", "鼻窦炎", "咽炎", "扁桃体炎",
    "中耳炎", "湿疹", "荨麻疹", "抑郁症", "失眠", "偏头痛", "颈椎病",
    "腰椎间盘突出", "骨质疏松", "类风湿性关节炎", "骨关节炎", "贫血",
    "甲状腺功能亢进症", "口腔溃疡", "痔疮", "前列腺炎",
)
_COMMON_RANK: dict[str, int] = {name: i for i, name in enumerate(COMMON_DISEASES)}

#: 极小的同义词表（双向匹配用）：key 是**用户可能说出的说法**，value 是图谱里的匹配串。
#: 图谱没有"嗓子疼"这类口语节点，但有 132 个疾病挂着含"咽痛"的症状，因此把口语说法映射过去。
SYMPTOM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "发热": ("发热", "发烧"),
    "发烧": ("发烧", "发热"),
    "湿啰音": ("湿啰音", "湿罗音"),
    "湿罗音": ("湿罗音", "湿啰音"),
    # 咽喉类口语说法 → 图谱的"咽痛"（含「咽痛」「咽喉痛」「吞咽疼痛」等节点）
    "嗓子疼": ("咽痛",),
    "嗓子痛": ("咽痛",),
    "嗓子发炎": ("咽痛", "咽部充血"),
    "喉咙痛": ("咽痛",),
    "咽喉痛": ("咽痛",),
    "咽痛": ("咽痛",),
    "咽干": ("咽部干燥",),
    # 其他高频口语说法
    "拉肚子": ("腹泻",),
    "想吐": ("恶心",),
    "喘不上气": ("呼吸困难",),
    "浑身没劲": ("乏力",),
}

#: 至少描述几个症状才进入症状群模式（单个症状仍走 symptom_disease 固定查询）
MIN_CLUSTER_SIZE = 2

#: 候选病的置信门槛：吻合词数下限 / 吻合率下限
MIN_MATCHED = 2
MIN_COVERAGE = 0.6

#: 回答里最多给出几个候选（多了用户无法取舍，也容易掺入弱相关项）
DEFAULT_TOP_N = 5


def compact(text: str) -> str:
    """去掉空白与标点，便于子串匹配。"""
    return _NOISE_RE.sub("", text or "")


@dataclass(frozen=True)
class Candidate:
    """一个候选亚健康状态及其吻合情况。"""

    disease: str
    matched: tuple[str, ...]        # 与用户描述吻合的词
    total_symptoms: int             # 该疾病在图谱中的症状总数
    coverage: float                 # 吻合词数 / 用户描述的词数
    jaccard: float                  # 吻合词数 / (用户词 ∪ 疾病症状)
    confidence: str                 # 高 / 中

    @property
    def matched_count(self) -> int:
        return len(self.matched)

    def as_text(self) -> str:
        return f"{self.disease}（吻合 {self.matched_count} 项：{'、'.join(self.matched)}）"


class SymptomLexicon:
    """症状词表：把自由文本切成症状词，并给出每个词的图谱检索模式。

    - 完整症状名优先（"发热伴寒战"不会被拆成"发热"+"寒战"两个命中）；
    - 组合名的各分段也作为检索词，解决"发热"没有同名节点的问题；
    - 单字词丢弃（噪声太大）；泛化词按 ``_STOP_TERMS`` 丢弃。
    """

    MIN_TERM_LEN = 2

    def __init__(self, names: Iterable[str], max_terms: int = 8) -> None:
        self.max_terms = max(1, max_terms)
        patterns: dict[str, set[str]] = {}

        def add(term: str, *pats: str) -> None:
            key = (term or "").strip()
            if len(compact(key)) < self.MIN_TERM_LEN or key in _STOP_TERMS:
                return
            patterns.setdefault(key, set()).update(p for p in pats if p)

        for name in names:
            full = (name or "").strip()
            if len(compact(full)) < self.MIN_TERM_LEN:
                continue
            add(full, full)
            for seg in _SEGMENT_SPLIT.split(full):
                seg = (seg or "").strip()
                if compact(seg) != compact(full):
                    add(seg, seg)

        for surface, alts in SYMPTOM_SYNONYMS.items():
            add(surface, *alts)

        self._patterns: dict[str, tuple[str, ...]] = {
            term: tuple(sorted(pats, key=len, reverse=True)) for term, pats in patterns.items()
        }
        self._ordered = sorted(self._patterns, key=lambda t: (-len(compact(t)), t))

    # ---------------- 文本 → 症状词 ----------------
    def match(self, text: str) -> list[str]:
        haystack = compact(text)
        if not haystack:
            return []

        taken = bytearray(len(haystack))
        hits: list[tuple[int, str]] = []
        for term in self._ordered:
            needle = compact(term)
            if len(needle) < self.MIN_TERM_LEN:
                continue
            start = haystack.find(needle)
            while start != -1:
                end = start + len(needle)
                if not any(taken[start:end]):
                    for i in range(start, end):
                        taken[i] = 1
                    hits.append((start, term))
                    if len(hits) >= self.max_terms:
                        break
                start = haystack.find(needle, start + 1)
            if len(hits) >= self.max_terms:
                break

        hits.sort(key=lambda kv: kv[0])
        return list(dict.fromkeys(term for _, term in hits))

    def knows(self, term: str) -> bool:
        """该词本身是否是症状词（用于区分"咳嗽"这类既是病名又是症状的词）。"""
        return (term or "").strip() in self._patterns

    # ---------------- 症状词 → 图谱检索模式 ----------------
    def patterns_for(self, terms: Sequence[str]) -> list[str]:
        """把用户症状词展开成用于 ``s.name CONTAINS ?`` 的匹配串。"""
        out: list[str] = []
        for term in terms:
            out.extend(self._patterns.get(term, (term,)))
        return list(dict.fromkeys(p for p in out if p))

    def covered_terms(self, matched_node_names: Sequence[str], terms: Sequence[str]) -> list[str]:
        """判断图谱命中的症状节点名覆盖了哪些用户症状词。"""
        covered: list[str] = []
        for term in terms:
            pats = self._patterns.get(term, (term,))
            if any(p in node for p in pats for node in matched_node_names):
                covered.append(term)
        return covered


def rank_candidates(
    overlaps: Sequence[SymptomOverlap],
    symptoms: Sequence[str],
    lexicon: SymptomLexicon | None = None,
    min_matched: int = MIN_MATCHED,
    min_coverage: float = MIN_COVERAGE,
    top_n: int = DEFAULT_TOP_N,
) -> list[Candidate]:
    """把「疾病—命中症状节点」原始结果排序成候选列表（含置信筛选）。"""
    described = [s for s in dict.fromkeys(symptoms) if s]
    n = len(described)
    if n < MIN_CLUSTER_SIZE:
        return []

    candidates: list[Candidate] = []
    for row in overlaps:
        nodes = list(dict.fromkeys(row.matched))
        matched = tuple(
            lexicon.covered_terms(nodes, described) if lexicon is not None else nodes
        )
        if len(matched) < min_matched:
            continue
        coverage = len(matched) / n
        if coverage < min_coverage:
            continue
        total = max(int(row.total or 0), len(nodes))
        jaccard = len(matched) / (n + total - len(matched)) if total else 0.0
        candidates.append(
            Candidate(
                disease=row.disease,
                matched=matched,
                total_symptoms=total,
                coverage=round(coverage, 3),
                jaccard=round(jaccard, 3),
                confidence="高" if (coverage >= 0.75 or len(matched) >= 3) else "中",
            )
        )

    unknown_rank = len(_COMMON_RANK) + 1
    candidates.sort(
        key=lambda c: (
            -c.matched_count,
            -c.coverage,
            _COMMON_RANK.get(c.disease, unknown_rank),
            -c.jaccard,
            c.total_symptoms,
            c.disease,
        )
    )
    return candidates[:top_n]


def mask_disease_mentions(
    text: str, terms: Sequence[str], disease_names: Iterable[str]
) -> str:
    """把**完整包住某个症状词**的疾病名遮蔽掉（等宽替换为 □）。

    只处理"疾病名 ⊇ 症状词"的情况：症状词表里存在"糖尿""血压"这类片段，
    不遮蔽的话「糖尿病合并高血压怎么选降压药」会被误判成两个症状而走鉴别分支。

    必须按区间包含判断，不能见字替换：图谱里有病名"热咳"，
    它只是"发热咳嗽"里的偶然相邻片段，直接替换会把"发热""咳嗽"两个真实症状一起破坏。
    """
    haystack = compact(text)
    if not haystack:
        return ""

    spans: list[tuple[int, int]] = []
    for term in dict.fromkeys(terms or []):
        needle = compact(term)
        if len(needle) < 2:
            continue
        start = haystack.find(needle)
        while start != -1:
            spans.append((start, start + len(needle)))
            start = haystack.find(needle, start + 1)
    if not spans:
        return haystack

    chars = list(haystack)
    for name in disease_names:
        needle = compact(name)
        if len(needle) < 2:
            continue
        start = haystack.find(needle)
        while start != -1:
            end = start + len(needle)
            if any(start <= s and e <= end and (end - start) > (e - s) for s, e in spans):
                for i in range(start, end):
                    chars[i] = "□"
            start = haystack.find(needle, start + 1)
    return "".join(chars)


def uncovered_terms(
    overlaps: Sequence[SymptomOverlap], symptoms: Sequence[str], lexicon: SymptomLexicon
) -> list[str]:
    """用户提到、但在整批候选里都没能对应上的症状词。"""
    all_nodes: list[str] = []
    for row in overlaps:
        all_nodes.extend(row.matched)
    covered = set(lexicon.covered_terms(all_nodes, symptoms))
    return [s for s in dict.fromkeys(symptoms) if s not in covered]


def compose_candidate_answer(
    symptoms: Sequence[str],
    candidates: Sequence[Candidate],
    uncovered: Sequence[str] = (),
) -> str:
    """确定性回答文本（LLM 不可用时的兜底，也是生成节点的材料摘要）。"""
    described = "、".join(dict.fromkeys(symptoms))

    if not candidates:
        text = (
            f"针对你描述的「{described}」，现有健康知识库中没有找到同时包含这些症状的亚健康状态，"
            "暂时无法给出候选方向。可以补充更典型的症状或体征后再试，也建议结合医生面诊判断。"
        )
        if uncovered:
            text = text.replace(
                "。可以补充",
                f"。其中「{'、'.join(uncovered)}」未能在候选疾病中找到对应记录。可以补充",
            )
        return text

    lines = [
        f"根据你描述的「{described}」，知识库中同时包含这些症状的亚健康状态有以下 "
        f"{len(candidates)} 个候选方向（按症状吻合程度排序）："
    ]
    for i, c in enumerate(candidates, start=1):
        lines.append(f"{i}. {c.as_text()}")
    if uncovered:
        lines.append(
            f"其中「{'、'.join(uncovered)}」未能在候选疾病中找到对应记录，未参与排序。"
        )
    lines.append(
        "以上为症状共现关系给出的候选方向，不等同于诊断结论；"
        "确需明确诊断时，应结合体征、病程与检查结果由医生判断。"
    )
    return "\n".join(lines)


#: 症状群模式固定附带的提示（进入 caveats，前端提示区展示）
DIFFERENTIAL_CAVEAT = (
    "候选顺序按症状吻合程度排序，不代表患病概率或诊断优先级；"
    "本回答未使用研究文献，仅依据健康知识库中的症状关联关系。"
)
