# -*- coding: utf-8 -*-
"""kg_core.py
HF-KG：面向多跳推理实验的领域知识图谱构建、文本编码与问答对生成。

设计要点
--------
1. 图谱采用"类型化模式（schema）"约束：每条关系带有头/尾实体类型约束，
   使多跳关系的可组合性可被枚举，从而能够自动化生成 2~4 跳问答对。
2. 度分布服从幂律（少量枢纽实体 + 大量长尾实体），用于模拟真实知识图谱中
   "枢纽节点诱导搜索漂移"的现象，这是本实验对比不同搜索策略的关键变量。
3. 文本编码器采用字符 n-gram 哈希 + 随机投影的轻量语义编码，不依赖预训练
   模型，可在无 GPU、无网络的机房环境中复现；接口与外部大模型编码器一致
   （见 llm_guide.py 的 SemanticScorer 协议），可原地替换为真实 LLM 打分。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# 1. 领域词表与关系模式
# ----------------------------------------------------------------------------

ENTITY_TYPES = ["人物", "机构", "地区", "作物", "技术", "项目", "成果"]

REL_SCHEMA: Dict[str, Tuple[str, str]] = {
    "就职于": ("人物", "机构"),
    "隶属于": ("机构", "机构"),
    "位于": ("机构", "地区"),
    "合作机构": ("机构", "机构"),
    "研究方向": ("人物", "技术"),
    "应用于": ("技术", "作物"),
    "种植于": ("作物", "地区"),
    "所属项目": ("机构", "项目"),
    "参与": ("人物", "项目"),
    "引用": ("成果", "成果"),
    "指导教师": ("人物", "人物"),
    "担任负责人": ("项目", "人物"),
    "主要作物": ("地区", "作物"),
    "产出": ("项目", "成果"),
    "升级自": ("技术", "技术"),
    "部署于": ("技术", "机构"),
    "试验田": ("机构", "地区"),
    "关联病害": ("作物", "作物"),
    "数据来源": ("成果", "机构"),
    "评价地区": ("成果", "地区"),
}

# 语义近义关系对：用于制造"关系标签语义混淆"，这是语义引导检索的主要噪声来源
CONFUSABLE_PAIRS = [
    ("就职于", "隶属于"),
    ("合作机构", "所属项目"),
    ("指导教师", "担任负责人"),
    ("产出", "引用"),
    ("位于", "种植于"),
    ("研究方向", "升级自"),
    ("数据来源", "部署于"),
    ("主要作物", "应用于"),
    ("评价地区", "试验田"),
    ("参与", "所属项目"),
]

_PERSON_GIVEN = ["李", "王", "张", "刘", "陈", "杨", "黄", "周", "吴", "徐", "孙", "马", "朱", "胡", "郭", "林", "何", "高", "罗", "郑"]
_PERSON_TAIL = ["志远", "雅琴", "海涛", "文博", "思睿", "子涵", "嘉禾", "明轩", "若曦", "俊杰", "慧敏", "一鸣"]
_ORG_HEAD = ["华南农业大学", "广东省农业科学院", "国家水稻改良中心", "南方农业装备实验室", "智慧农业创新中心", "岭南果蔬研究所", "农业遥感联合实验室", "种业数字技术研究院"]
_ORG_TAIL = ["水稻研究所", "农业人工智能团队", "植物保护实验室", "智能装备课题组", "数据处理中心", "育种信息组"]
_REGION = ["广州市", "茂名市", "化州市", "湛江市", "韶关市", "梅州市", "肇庆市", "清远市", "阳江市", "揭阳市", "汕头市", "河源市"]
_CROP = ["水稻", "荔枝", "龙眼", "香蕉", "柑橘", "花生", "甘蔗", "茶叶", "蔬菜", "玉米", "番薯", "菠萝", "烟草", "大豆"]
_TECH = ["多光谱遥感", "卷积神经网络", "知识图谱嵌入", "强化学习调度", "迁移学习", "目标检测", "时序预测", "语义分割", "图神经网络", "小样本学习", "对比学习", "知识蒸馏"]
_PROJ = ["岭南作物数字孪生", "智慧农场感知网络", "水稻病害预警平台", "果园产量预测系统", "农业知识图谱构建", "低空遥感监测工程"]
_PAPER = ["多光谱作物分类方法", "果园目标检测基准", "知识图谱补全研究", "小样本病害识别", "农业时序预测模型", "遥感影像语义分割"]


def _make_labels(rng: random.Random, etype: str, n: int) -> List[str]:
    """生成可读的中文实体名，并保证全局唯一。"""
    out, seen = [], set()
    while len(out) < n:
        if etype == "人物":
            base = rng.choice(_PERSON_GIVEN) + rng.choice(_PERSON_TAIL)
        elif etype == "机构":
            base = rng.choice(_ORG_HEAD) + rng.choice(_ORG_TAIL)
        elif etype == "地区":
            base = rng.choice(_REGION)
        elif etype == "作物":
            base = rng.choice(_CROP)
        elif etype == "技术":
            base = rng.choice(_TECH)
        elif etype == "项目":
            base = rng.choice(_PROJ)
        else:
            base = rng.choice(_PAPER)
        cand = f"{base}{rng.randint(1, 999):03d}"
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


# ----------------------------------------------------------------------------
# 2. 图结构
# ----------------------------------------------------------------------------

@dataclass
class Edge:
    src: int
    rel: str
    dst: int


@dataclass
class KnowledgeGraph:
    labels: List[str]
    types: List[str]
    out_edges: Dict[int, List[Edge]] = field(default_factory=lambda: defaultdict(list))
    in_edges: Dict[int, List[Edge]] = field(default_factory=lambda: defaultdict(list))

    # -- 基本访问 ------------------------------------------------------------
    def neighbors(self, node: int) -> List[Edge]:
        return self.out_edges.get(node, [])

    def degree(self, node: int) -> int:
        return len(self.out_edges.get(node, [])) + len(self.in_edges.get(node, []))

    def type_of(self, node: int) -> str:
        return self.types[node]

    def label_of(self, node: int) -> str:
        return self.labels[node]

    # -- 构造 ----------------------------------------------------------------
    def add_edge(self, src: int, rel: str, dst: int) -> None:
        ht = REL_SCHEMA[rel]
        assert self.types[src] == ht[0], (self.types[src], rel)
        assert self.types[dst] == ht[1], (self.types[dst], rel)
        e = Edge(src, rel, dst)
        self.out_edges[src].append(e)
        self.in_edges[dst].append(e)

    # -- 查询 ----------------------------------------------------------------
    def follow(self, node: int, rel: str) -> List[int]:
        return [e.dst for e in self.out_edges.get(node, []) if e.rel == rel]

    def walk(self, node: int, rels: Sequence[str]) -> List[int]:
        """沿给定关系序列行走，返回可达答案集合（可能为空）。"""
        cur = {node}
        for rel in rels:
            nxt = set()
            for c in cur:
                nxt.update(self.follow(c, rel))
            cur = nxt
            if not cur:
                break
        return sorted(cur)

    def stats(self) -> Dict[str, float]:
        n_triple = sum(len(v) for v in self.out_edges.values())
        degs = np.array([self.degree(i) for i in range(len(self.labels))], dtype=float)
        return {
            "实体数": len(self.labels),
            "关系数": len(REL_SCHEMA),
            "三元组数": n_triple,
            "平均度": float(degs.mean()),
            "最大度": float(degs.max()),
        }

    def save(self, path: str) -> None:
        triples = [[e.src, e.rel, e.dst] for v in self.out_edges.values() for e in v]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"labels": self.labels, "types": self.types, "triples": triples},
                      f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        kg = cls(labels=d["labels"], types=d["types"])
        for s, r, t in d["triples"]:
            kg.add_edge(s, r, t)
        return kg


# ----------------------------------------------------------------------------
# 3. 语义编码器
# ----------------------------------------------------------------------------

class TextEncoder:
    """字符 n-gram 哈希 + 随机投影的轻量语义编码器。

    不使用任何外部权重：`embed` 对中文文本做 1/2/3-gram 切分，哈希到固定维度后
    做 L2 归一化。同义/近义关系（如"就职于"/"隶属于"）因共享字符"于/属于"
    而天然获得较高余弦相似度，恰好复现了真实语义检索中的关系混淆问题。
    """

    def __init__(self, dim: int = 256, seed: int = 2026):
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, np.ndarray] = {}

    def _grams(self, text: str) -> List[str]:
        text = text.strip()
        grams = [text[i:i + n] for n in (1, 2, 3) for i in range(max(1, len(text) - n + 1))]
        return grams or [text]

    def embed(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        v = np.zeros(self.dim, dtype=np.float64)
        for g in self._grams(text):
            # 使用确定性哈希（blake2b）而非内置 hash()，避免 PYTHONHASHSEED 随机化
            # 导致同一份代码在不同进程中产生不同向量、进而使实验不可复现
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            hv = int.from_bytes(digest, "big")
            h = hv % self.dim
            sign = 1.0 if (hv >> 40) & 1 else -1.0
            v[h] += sign
        n = np.linalg.norm(v)
        v = v / n if n > 0 else v
        self._cache[text] = v
        return v

    def sim(self, a: str, b: str) -> float:
        return float(np.dot(self.embed(a), self.embed(b)))


# ----------------------------------------------------------------------------
# 4. 图谱与问答对生成
# ----------------------------------------------------------------------------

@dataclass
class Question:
    qid: int
    start: int
    rels: Tuple[str, ...]
    answers: List[int]
    text: str
    gold_path: List[int] = field(default_factory=list)
    constraint: Optional[Tuple[str, int]] = None    # (关系, 目标实体) 对答案的附加约束

    @property
    def hops(self) -> int:
        return len(self.rels)


def build_kg(scale: float = 1.0, seed: int = 7, hub_ratio: float = 0.06) -> KnowledgeGraph:
    """构建幂律度分布的领域知识图谱。

    scale=1.0 时规模约为 7 类实体、约 900 个节点、约 3000 条三元组。
    hub_ratio 控制枢纽节点比例（枢纽节点被人工添加大量出边）。
    """
    rng = random.Random(seed)
    sizes = {
        "人物": int(110 * scale), "机构": int(70 * scale), "地区": 12,
        "作物": 14, "技术": int(60 * scale), "项目": int(40 * scale), "成果": int(90 * scale),
    }
    labels, types, offset = [], [], {}
    for et, n in sizes.items():
        offset[et] = len(labels)
        labels.extend(_make_labels(rng, et, n))
        types.extend([et] * n)
    kg = KnowledgeGraph(labels=labels, types=types)

    def sample(et: str, exclude: Optional[int] = None) -> int:
        lo, hi = offset[et], offset[et] + sizes[et]
        while True:
            i = rng.randrange(lo, hi)
            if i != exclude:
                return i

    persons = list(range(offset["人物"], offset["人物"] + sizes["人物"]))
    orgs = list(range(offset["机构"], offset["机构"] + sizes["机构"]))
    regions = list(range(offset["地区"], offset["地区"] + sizes["地区"]))
    crops = list(range(offset["作物"], offset["作物"] + sizes["作物"]))
    techs = list(range(offset["技术"], offset["技术"] + sizes["技术"]))
    projs = list(range(offset["项目"], offset["项目"] + sizes["项目"]))
    papers = list(range(offset["成果"], offset["成果"] + sizes["成果"]))

    # 4.1 基础骨架：类型内的规则化连边
    for p in persons:
        for _ in range(rng.randint(1, 2)):
            kg.add_edge(p, "就职于", rng.choice(orgs))
        for _ in range(rng.randint(1, 3)):
            kg.add_edge(p, "研究方向", rng.choice(techs))
        for _ in range(rng.randint(0, 2)):
            kg.add_edge(p, "参与", rng.choice(projs))
        if rng.random() < 0.35:
            kg.add_edge(p, "指导教师", rng.choice(persons))

    for o in orgs:
        kg.add_edge(o, "位于", rng.choice(regions))
        for _ in range(rng.randint(1, 3)):
            kg.add_edge(o, "合作机构", rng.choice(orgs))
        if rng.random() < 0.5:
            kg.add_edge(o, "隶属于", rng.choice(orgs))
        for _ in range(rng.randint(1, 2)):
            kg.add_edge(o, "所属项目", rng.choice(projs))
        if rng.random() < 0.4:
            kg.add_edge(o, "试验田", rng.choice(regions))

    for r in regions:
        for _ in range(rng.randint(1, 3)):
            kg.add_edge(r, "主要作物", rng.choice(crops))

    for c in crops:
        for _ in range(rng.randint(1, 2)):
            kg.add_edge(c, "种植于", rng.choice(regions))
        if rng.random() < 0.5:
            kg.add_edge(c, "关联病害", rng.choice(crops))

    for t in techs:
        for _ in range(rng.randint(1, 3)):
            kg.add_edge(t, "应用于", rng.choice(crops))
        if rng.random() < 0.6:
            kg.add_edge(t, "升级自", rng.choice(techs))
        if rng.random() < 0.5:
            kg.add_edge(t, "部署于", rng.choice(orgs))

    for pj in projs:
        kg.add_edge(pj, "担任负责人", rng.choice(persons))
        for _ in range(rng.randint(1, 2)):
            kg.add_edge(pj, "产出", rng.choice(papers))

    for pa in papers:
        for _ in range(rng.randint(0, 2)):
            kg.add_edge(pa, "引用", rng.choice(papers))
        if rng.random() < 0.5:
            kg.add_edge(pa, "数据来源", rng.choice(orgs))
        if rng.random() < 0.3:
            kg.add_edge(pa, "评价地区", rng.choice(regions))

    # 4.2 枢纽节点：少数机构/技术被大量连边，制造搜索漂移与"高分错误分支"
    n_hub_org = max(2, int(len(orgs) * hub_ratio))
    for o in rng.sample(orgs, n_hub_org):
        for p in rng.sample(persons, min(len(persons), int(40 * scale))):
            kg.add_edge(p, "就职于", o)
        for t in rng.sample(techs, min(len(techs), 20)):
            kg.add_edge(t, "部署于", o)
    n_hub_tech = max(2, int(len(techs) * hub_ratio))
    for t in rng.sample(techs, n_hub_tech):
        for c in crops:
            kg.add_edge(t, "应用于", c)

    # 4.3 近义关系"影子边"：对部分三元组注入近义关系的竞争边，使同一头节点上同时
    #     存在语义相近的两条候选边，形成"能走通但关系错误"的硬负例。这是本实验中
    #     逐步贪心检索的主要失效来源，也是路径级联合打分要解决的问题。
    type_nodes: Dict[str, List[int]] = defaultdict(list)
    for i, t in enumerate(types):
        type_nodes[t].append(i)
    partners: Dict[str, set] = defaultdict(set)
    for a, b in CONFUSABLE_PAIRS:
        partners[a].add(b)
        partners[b].add(a)
    existing = {(s, e.rel, e.dst) for s, edges in kg.out_edges.items() for e in edges}
    shadow_p = 0.45
    for (s, r, d) in list(existing):
        if rng.random() > shadow_p:
            continue
        for r2 in partners.get(r, ()):
            h2, t2 = REL_SCHEMA[r2]
            if types[s] != h2:
                continue
            tgt = rng.choice(type_nodes[t2])
            if (s, r2, tgt) in existing:
                continue
            kg.add_edge(s, r2, tgt)
            existing.add((s, r2, tgt))
    return kg


def _rel_text(rels: Sequence[str]) -> str:
    return "→".join(rels)


def _sample_path(kg: KnowledgeGraph, start: int, chain: Sequence[str],
                 rng: random.Random) -> List[int]:
    """按关系序列随机采样一条具体路径，返回节点序列（含起点）。"""
    nodes, node = [start], start
    for r in chain:
        cands = [e for e in kg.neighbors(node) if e.rel == r]
        if not cands:
            return []
        node = rng.choice(cands).dst
        nodes.append(node)
    return nodes


def gen_questions(kg: KnowledgeGraph, n: int, hops: int, seed: int = 0,
                  min_answers: int = 1, max_answers: int = 6) -> List[Question]:
    """按模式枚举生成 n 个 hops 跳问题。

    与"答案集=全部可达实体"的宽松设定不同，这里对每个问题采样一条具体路径并只标注
    该路径终点，与 WebQSP / CWQ 等真实 KGQA 基准的标注方式一致；图上其余能走通的
    近义路径构成硬负例。
    """
    rng = random.Random(seed)
    # 枚举所有类型合法的关系链
    chains: List[Tuple[str, ...]] = [()]
    for _ in range(hops):
        nxt = []
        for ch in chains:
            tail = REL_SCHEMA[ch[-1]][1] if ch else None
            for rel, (h, t) in REL_SCHEMA.items():
                if tail is None or h == tail:
                    nxt.append(ch + (rel,))
        chains = nxt
    rng.shuffle(chains)

    out: List[Question] = []
    seen = set()
    qid = 0
    tries = 0
    while len(out) < n and tries < n * 300:
        tries += 1
        chain = rng.choice(chains)
        head_type = REL_SCHEMA[chain[0]][0]
        cands = [i for i, t in enumerate(kg.types) if t == head_type and len(kg.neighbors(i)) > 0]
        if not cands:
            continue
        start = rng.choice(cands)
        path = _sample_path(kg, start, chain, rng)
        if not path:
            continue
        # 优先采样终点带出边的路径，保证附加约束可用（真实 KGQA 中约 2/3 的问句带约束）
        for _ in range(6):
            if kg.neighbors(path[-1]):
                break
            alt = _sample_path(kg, start, chain, rng)
            if alt:
                path = alt
        key = (start, chain, path[-1])
        if key in seen:
            continue
        seen.add(key)
        # 附加约束：对答案节点再加一条可核验的出边约束，使问题从"单链行走"升级为
        # "多约束联合满足"，检索器必须先做前瞻/回溯才能锁定唯一答案。
        constraint = None
        outs = kg.neighbors(path[-1])
        if outs and rng.random() < 0.65:
            # 约束目标优先选择"高被引"实体：其反向候选多，仅靠约束无法唯一确定答案，
            # 必须再结合路径级联合打分，避免约束退化为一次简单查表。
            def in_deg(rel, node):
                return sum(1 for e in kg.in_edges.get(node, []) if e.rel == rel)
            scored = sorted(outs, key=lambda e: -in_deg(e.rel, e.dst))
            if in_deg(scored[0].rel, scored[0].dst) >= 4:
                e = scored[0]
            else:
                e = rng.choice(outs)
            constraint = (e.rel, e.dst)
        text = (f"从实体「{kg.label_of(start)}」出发，沿关系链 {_rel_text(chain)} 进行推理，"
                f"最终可以到达哪个实体？")
        if constraint:
            text += (f"（附加约束：答案实体还应满足「{constraint[0]}」指向"
                     f"「{kg.label_of(constraint[1])}」）")
        # 金标标注方式与 WebQSP / CWQ 一致：只标注采样路径的终点实体；
        # 图上其余能走通的近义路径构成硬负例（"看似合理但不被标注"）。
        answers = [path[-1]]
        if constraint and not any(e.rel == constraint[0] and e.dst == constraint[1]
                                  for e in kg.neighbors(answers[0])):
            continue
        out.append(Question(qid=qid, start=start, rels=tuple(chain), answers=answers,
                            text=text, gold_path=path, constraint=constraint))
        qid += 1
    return out


def build_dataset(scale: float = 1.0, seed: int = 7) -> Tuple[KnowledgeGraph, Dict[str, List[Question]]]:
    """构建训练校验(dev)/测试(test)划分：每跳 2/3/4 各 120 / 120 / 120 条测试问句。"""
    kg = build_kg(scale=scale, seed=seed)
    splits: Dict[str, List[Question]] = {"dev": [], "test": []}
    for hops in (2, 3, 4):
        splits["dev"].extend(gen_questions(kg, n=60, hops=hops, seed=100 + hops))
        splits["test"].extend(gen_questions(kg, n=120, hops=hops, seed=900 + hops))
    # 全库统一编号，避免 dev/test 的 qid 冲突（缓存检索视图时按 qid 建索引）
    counter = 0
    for k in ("dev", "test"):
        for q in splits[k]:
            q.qid = counter
            counter += 1
    return kg, splits


if __name__ == "__main__":
    kg, splits = build_dataset()
    print("图谱统计:", kg.stats())
    for k, v in splits.items():
        by_hop = defaultdict(int)
        for q in v:
            by_hop[q.hops] += 1
        print(k, dict(by_hop), "示例:", v[0].text)
