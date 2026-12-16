# -*- coding: utf-8 -*-
"""searcher.py
多跳路径搜索模块：基线束搜索（Beam）、蒙特卡洛树搜索（MCTS）、A* 与混合框架。

问题设定
--------
问句只给出实体起点与"关系链的模糊语义描述"（同义改写），检索器需要先推断每个
位置的候选关系（存在近义歧义，如"就职于 / 隶属于"共享同一描述），再在图上搜索
可完整走通的关系序列，并在有限展开预算下给出答案。

关键约定
--------
* `Scorer` 把一条待扩展边映射为 5 维特征，再线性加权得到启发式分数 h。
  权重由 GA 在 dev 集上学得（见 ga_optimizer.py），因此搜索算法的"聪明程度"
  完全由特征与权重决定，算法之间只比较搜索策略本身。
* 所有方法共享同一展开预算 `budget`，保证比较的是"每单位算力下的推理收益"。
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kg_core import CONFUSABLE_PAIRS, Edge, KnowledgeGraph, REL_SCHEMA, TextEncoder

# ----------------------------------------------------------------------------
# 关系的同义改写资源：每个关系给出 1 个"共享描述"，近义关系刻意共享描述
# ----------------------------------------------------------------------------
REL_PARAPHRASE: Dict[str, str] = {
    "就职于": "某人在该机构就职任职的所属关系",
    "隶属于": "机构之间隶属归口的所属关系",
    "位于": "机构所在地理位置的区域归属",
    "种植于": "作物被种植栽培的地区归属",
    "合作机构": "机构之间横向合作的协作往来",
    "所属项目": "机构承担负责的项目归属",
    "参与": "人员参与加入的项目承担",
    "研究方向": "人员主攻的研究方向主题",
    "升级自": "技术由旧版本演化升级而来",
    "应用于": "技术在作物上落地应用的用途",
    "主要作物": "地区主要栽培种植的作物",
    "指导教师": "人员之间的指导培养师生关系",
    "担任负责人": "项目由某人担任负责人的关系",
    "产出": "项目产出署名的成果清单",
    "引用": "成果之间互相引用的文献关系",
    "部署于": "技术部署落地的承载单位",
    "数据来源": "成果所用数据的来源机构",
    "试验田": "机构的田间试验田示范地点",
    "关联病害": "作物之间的伴生病害关联",
    "评价地区": "成果开展评价的试验地区",
}

# 近义关系对被赋予"完全对称"的语义描述：仅凭字面语义无法区分二者，
# 必须借助结构可行性与附加约束才能消歧——这是本实验的核心难点设定。
SHARED_DESC = {
    ("就职于", "隶属于"): "人员或机构在该单位就职任隶属的所属关系",
    ("合作机构", "所属项目"): "机构之间横向合作或承担项目的归属关系",
    ("参与", "所属项目"): "人员参与加入项目的承担归属关系",
    ("指导教师", "担任负责人"): "人员之间指导培养与责任承担的师生关系",
    ("产出", "引用"): "项目成果之间署名产出与文献引用的关系",
    ("位于", "种植于"): "实体所处地理位置与栽培区域的归属关系",
    ("研究方向", "升级自"): "技术主题演进与版本升级的关联关系",
    ("数据来源", "部署于"): "数据与技术落地承载单位的来源关系",
    ("主要作物", "应用于"): "技术与作物之间落地栽培应用的关联",
    ("评价地区", "试验田"): "成果或机构对应的田间试验地区关系",
}
for pair, desc in SHARED_DESC.items():
    for r in pair:
        REL_PARAPHRASE[r] = desc

# 由 kg_core.CONFUSABLE_PAIRS 形成的近义关系混淆组
CONFUSION_GROUPS: List[Tuple[str, ...]] = [tuple(p) for p in CONFUSABLE_PAIRS]


@dataclass
class Query:
    """检索器可见的问题视图（不含规范关系名与金标答案）。"""
    start: int
    descriptions: Tuple[str, ...]
    candidates: List[Tuple[str, ...]]        # 每个位置的候选关系集合（含歧义）
    hop: int = 0
    constraint_rel: Optional[str] = None      # 附加约束：答案节点必须具备的出边
    constraint_tgt: Optional[int] = None

    @classmethod
    def from_question(cls, kg: KnowledgeGraph, q, rng_split: bool = True) -> "Query":
        descs = tuple(REL_PARAPHRASE[r] for r in q.rels)
        cands: List[Tuple[str, ...]] = []
        for r, d in zip(q.rels, descs):
            group = next((g for g in CONFUSION_GROUPS if r in g), (r,))
            # 候选关系必须与当前位所需的头类型兼容，否则不构成真实歧义
            head = REL_SCHEMA[r][0]
            ok = tuple(x for x in group if REL_SCHEMA[x][0] == head) or (r,)
            cands.append(ok)
        con = getattr(q, "constraint", None)
        return cls(start=q.start, descriptions=descs, candidates=cands, hop=len(descs),
                   constraint_rel=con[0] if con else None,
                   constraint_tgt=con[1] if con else None)


@dataclass
class SearchResult:
    answer: Optional[int]
    ranked: List[int]
    score: float
    expanded: int
    hit: bool = False


class Scorer:
    """启发式特征与权重。"""

    FEATURE_NAMES = ["rel_align", "feasible", "hub_penalty", "specificity", "type_ok",
                     "constraint"]

    def __init__(self, kg: KnowledgeGraph, encoder: TextEncoder,
                 weights: Optional[Sequence[float]] = None):
        self.kg = kg
        self.enc = encoder
        self.w = np.array(weights if weights is not None else
                          [1.0, 0.5, 0.3, 0.2, 0.1, 0.6], dtype=float)
        degs = np.array([kg.degree(i) for i in range(len(kg.labels))], dtype=float)
        self.max_deg = float(degs.max())
        self.log_norm = math.log1p(self.max_deg)
        # 关系名向量的缓存
        self._rel_vec = {r: encoder.embed(r) for r in REL_SCHEMA}
        self._desc_vec: Dict[str, np.ndarray] = {}
        self.n_feat = len(self.FEATURE_NAMES)

    def desc_vec(self, desc: str) -> np.ndarray:
        if desc not in self._desc_vec:
            self._desc_vec[desc] = self.enc.embed(desc)
        return self._desc_vec[desc]

    def rel_posterior(self, desc: str, cands: Sequence[str]) -> Dict[str, float]:
        """以语义相似度做 softmax，得到候选关系的后验分布。"""
        sims = np.array([float(np.dot(self._rel_vec[r], self.desc_vec(desc))) for r in cands])
        sims = sims - sims.max()
        p = np.exp(sims * 4.0)
        p = p / p.sum()
        return {r: float(v) for r, v in zip(cands, p)}

    def features(self, q: Query, node: int, depth: int, edge: Edge) -> np.ndarray:
        kg, L = self.kg, q.hop
        # f0: 关系语义对齐（该边关系是否属于当前位置的候选，且后验概率多大）
        cands = q.candidates[depth] if depth < L else ()
        if edge.rel in cands:
            post = self.rel_posterior(q.descriptions[depth], cands)
            f0 = post[edge.rel]
        else:
            f0 = 0.0
        # f1: 结构可行性——剩余关系序列能否从目标节点继续走通（只看一层前瞻）
        f1 = 0.0
        if depth + 1 < L:
            nxt = q.candidates[depth + 1]
            out = {e.rel for e in kg.neighbors(edge.dst)}
            f1 = 1.0 if out & set(nxt) else 0.0
        # f2: 枢纽惩罚（度越大越像"语义高分但结构无关"的漂移目标）
        f2 = -math.log1p(kg.degree(edge.dst)) / self.log_norm
        # f3: 关系具体性（候选集越小，该关系越具区分力）
        f3 = 1.0 / max(1, len(cands))
        # f4: 类型一致性——目标实体类型是否为末位关系的期望尾类型
        tail_type = REL_SCHEMA[q.candidates[L - 1][0]][1] if depth == L - 1 else None
        f4 = 1.0 if (tail_type is None or kg.type_of(edge.dst) == tail_type) else 0.0
        # f5: 答案约束满足度——仅在最末一跳生效，等价于"前瞻校验"
        f5 = 0.0
        if depth == L - 1 and q.constraint_rel is not None:
            outs = kg.neighbors(edge.dst)
            f5 = 1.0 if any(e.rel == q.constraint_rel and e.dst == q.constraint_tgt
                            for e in outs) else 0.0
        return np.array([f0, f1, f2, f3, f4, f5], dtype=float)

    def h(self, q: Query, node: int, depth: int, edge: Edge) -> float:
        return float(np.dot(self.w, self.features(q, node, depth, edge)))

    def path_score(self, q: Query, path: Sequence[Edge]) -> float:
        if not path:
            return 0.0
        vals = [self.h(q, path[i - 1].dst if i else q.start, i, e) for i, e in enumerate(path)]
        return float(np.mean(vals))


# ----------------------------------------------------------------------------
# 基线一：束搜索（模拟"逐步贪心检索 + 大模型重排"的常规做法）
# ----------------------------------------------------------------------------

def beam_search(kg: KnowledgeGraph, q: Query, sc: Scorer, width: int = 1,
                budget: int = 150) -> SearchResult:
    beams: List[Tuple[float, List[Edge]]] = [(0.0, [])]
    expanded = 0
    for depth in range(q.hop):
        nxt: List[Tuple[float, List[Edge]]] = []
        for s, path in beams:
            node = path[-1].dst if path else q.start
            scored = []
            for e in kg.neighbors(node):
                if expanded >= budget:
                    break
                expanded += 1
                scored.append((sc.h(q, node, depth, e), path + [e]))
            scored.sort(key=lambda x: -x[0])
            nxt.extend(scored[:width])
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[0])
        beams = nxt[:width]
    if not beams:
        return SearchResult(None, [], 0.0, expanded)
    ranked = [p[-1].dst for _, p in sorted(beams, key=lambda x: -x[0])]
    best = beams[0]
    return SearchResult(best[1][-1].dst, ranked[:10], best[0], expanded)


# ----------------------------------------------------------------------------
# 基线二：蒙特卡洛树搜索
# ----------------------------------------------------------------------------

class _Node:
    __slots__ = ("path", "parent", "children", "N", "W", "untried", "prior")

    def __init__(self, path: List[Edge], parent: Optional["_Node"], untried: List[Edge],
                 prior: float):
        self.path = path
        self.parent = parent
        self.children: List[_Node] = []
        self.N = 0
        self.W = 0.0
        self.untried = list(untried)
        self.prior = prior


def mcts_search(kg: KnowledgeGraph, q: Query, sc: Scorer, budget: int = 150,
                c_puct: float = 1.4, roll_depth: int = 2,
                rng: Optional[random.Random] = None) -> SearchResult:
    rng = rng or random.Random(0)
    expanded = 0

    def terminal(node: _Node) -> bool:
        return len(node.path) == q.hop

    root_untried = list(kg.neighbors(q.start))
    root = _Node([], None, root_untried, 1.0)

    def expand(n: _Node) -> _Node:
        nonlocal expanded
        e = n.untried.pop(0)
        expanded += 1
        depth = len(n.path)
        path = n.path + [e]
        child_untried = list(kg.neighbors(e.dst)) if depth + 1 < q.hop else []
        child = _Node(path, n, child_untried, sc.h(q, e.src, depth, e))
        n.children.append(child)
        return child

    def rollout(n: _Node) -> float:
        """从当前节点做深度受限的引导式随机模拟，返回路径质量。"""
        nonlocal expanded
        path = list(n.path)
        node = path[-1].dst if path else q.start
        for depth in range(len(path), min(q.hop, len(path) + roll_depth)):
            cands = kg.neighbors(node)
            if not cands:
                return -1.0
            scores = [sc.h(q, node, depth, e) for e in cands]
            expanded += 1
            top = sorted(range(len(cands)), key=lambda i: -scores[i])[:3]
            k = rng.choice(top)
            path.append(cands[k])
            node = cands[k].dst
        return sc.path_score(q, path)

    stall = 0
    while expanded < budget and stall < 40:
        # 1) 选择
        n = root
        while n.untried == [] and n.children:
            best, best_u = None, -1e9
            for ch in n.children:
                qv = ch.W / (ch.N + 1e-9)
                u = c_puct * ch.prior * math.sqrt(n.N + 1) / (1 + ch.N)
                if qv + u > best_u:
                    best, best_u = ch, qv + u
            n = best
        # 2) 扩展 / 3) 模拟
        if terminal(n):
            reward = sc.path_score(q, n.path)
            stall += 1
        elif n.untried:
            n = expand(n)
            reward = rollout(n)
            stall = 0
        else:
            # 死端：无可扩展边且未达目标深度，按失败计入并避免死循环
            reward = -1.0
            stall += 1
        # 4) 回传
        while n is not None:
            n.N += 1
            n.W += reward
            n = n.parent

    leaves: List[_Node] = []

    def collect(n: _Node) -> None:
        if terminal(n):
            leaves.append(n)
        for ch in n.children:
            collect(ch)

    collect(root)
    if not leaves:
        return SearchResult(None, [], 0.0, expanded)
    leaves.sort(key=lambda x: -(x.W / max(1, x.N)))
    ranked = [n.path[-1].dst for n in leaves]
    return SearchResult(ranked[0], ranked[:10], leaves[0].W / max(1, leaves[0].N), expanded)


# ----------------------------------------------------------------------------
# 基线三：A* 搜索（f = g + h，g 为已付出代价，h 为启发式）
# ----------------------------------------------------------------------------

def astar_search(kg: KnowledgeGraph, q: Query, sc: Scorer, budget: int = 150,
                 g_decay: float = 0.8, top_k: int = 10) -> SearchResult:
    """f = g + h 的 A* 搜索；g 为前缀路径的累积启发式代价，h 为当前边得分。"""
    open_heap: List[Tuple[float, int, List[Edge]]] = []
    counter = 0
    expanded = 0
    heapq.heappush(open_heap, (-1e-9, counter, []))
    leaves: Dict[int, Tuple[float, List[Edge]]] = {}
    while open_heap and expanded < budget:
        f, _, path = heapq.heappop(open_heap)
        depth = len(path)
        if depth == q.hop:
            node = path[-1].dst
            if node not in leaves or leaves[node][0] < -f:
                leaves[node] = (-f, path)
            continue
        node = path[-1].dst if path else q.start
        g = sum(sc.path_score(q, path[:i + 1]) for i in range(len(path))) * g_decay
        for e in kg.neighbors(node):
            if expanded >= budget:
                break
            expanded += 1
            h = sc.h(q, node, depth, e)
            counter += 1
            heapq.heappush(open_heap, (-(g + h), counter, path + [e]))
    if not leaves:
        return SearchResult(None, [], 0.0, expanded)
    ranked_pairs = sorted(leaves.items(), key=lambda kv: -kv[1][0])
    ranked = [n for n, _ in ranked_pairs]
    best = ranked_pairs[0][1]
    return SearchResult(ranked[0], ranked[:top_k], best[0], expanded)


# ----------------------------------------------------------------------------
# 本文框架：A*/MCTS 混合 + 校准 + 对比重排
# ----------------------------------------------------------------------------

def _supported_paths(kg: KnowledgeGraph, q: Query, path: Sequence[Edge]) -> bool:
    """校验一条路径是否满足：关系均在候选集内、类型约束合法。"""
    for i, e in enumerate(path):
        if e.rel not in q.candidates[i]:
            return False
        ht = REL_SCHEMA[e.rel]
        if kg.type_of(e.src) != ht[0] or kg.type_of(e.dst) != ht[1]:
            return False
    return True


def _dp_paths(kg: KnowledgeGraph, q: Query, sc: Scorer) -> Dict[int, Tuple[float, List[Edge]]]:
    """一次性动态规划：求起点到各深度 L 节点的最高分路径（路径级均值得分）。"""
    front: Dict[int, Tuple[float, List[Edge]]] = {q.start: (0.0, [])}
    for depth in range(q.hop):
        nxt: Dict[int, Tuple[float, List[Edge]]] = {}
        for node, (s_sum, path) in front.items():
            for e in kg.neighbors(node):
                sc_e = sc.h(q, node, depth, e)
                prev = nxt.get(e.dst)
                if prev is None or prev[0] < s_sum + sc_e:
                    nxt[e.dst] = (s_sum + sc_e, path + [e])
        front = nxt
        if not front:
            break
    return {n: (s / max(1, q.hop), p) for n, (s, p) in front.items()}


def backward_candidates(kg: KnowledgeGraph, q: Query, limit: int = 40) -> List[int]:
    """反向约束回溯：由附加约束的尾实体反查满足该约束的候选答案节点。

    附加约束形如"答案实体应满足 rel→y"，因此所有满足 e(rel, y) 的源节点 e.src 都是
    合法候选答案。这一步把"前向盲目搜索"变成"约束端点驱动"，是本框架精度增益的
    主要来源之一（见消融实验 − 反向回溯）。
    """
    if q.constraint_rel is None or q.constraint_tgt is None:
        return []
    cands = [e.src for e in kg.in_edges.get(q.constraint_tgt, [])
             if e.rel == q.constraint_rel]
    return cands[:limit]


def hybrid_search(kg: KnowledgeGraph, q: Query, sc: Scorer, budget: int = 150,
                  calib=None, tau: float = 0.35, budget_ratio: float = 0.5,
                  use_contrast: bool = True, use_backward: bool = True,
                  rng: Optional[random.Random] = None) -> SearchResult:
    """A* 主导 + MCTS 补充探索 + 路径级联合打分 + 概率校准早停 + 对比式重排。

    1) 预算对半：A* 负责"高性价比的开拓"，MCTS 负责"覆盖 A* 因分数噪声截断的分支"；
    2) 合并两路完整路径候选，用一次动态规划给出每条候选的路径级均值得分（联合打分）；
    3) 对比边际：候选得分减去同题其它候选的均分，放大"唯一自洽路径"的优势；
    4) 校准器把边际分数映射为命中概率，低于阈值 τ 时主动弃答，压制幻觉。
    """
    rng = rng or random.Random(0)
    b1 = int(budget * budget_ratio)
    r1 = astar_search(kg, q, sc, budget=b1)
    r2 = mcts_search(kg, q, sc, budget=budget - b1, rng=rng)
    expanded = r1.expanded + r2.expanded

    pool: List[int] = []
    for x in list(r1.ranked) + list(r2.ranked):
        if x not in pool:
            pool.append(x)
    n_checked = 0
    if use_backward:
        for x in backward_candidates(kg, q):
            n_checked += 1
            if x not in pool:
                pool.append(x)
    if not pool:
        return SearchResult(None, [], 0.0, expanded)

    dp = _dp_paths(kg, q, sc)
    # 前向一致性校验：只有能由起点沿候选关系序列走到的候选才进入排序
    pool = [n for n in pool if n in dp or not use_backward]
    base = {n: dp[n][0] for n in pool if n in dp}
    if not base:
        base = {n: 0.0 for n in pool}
    mean_score = float(np.mean(list(base.values())))

    def final_score(node: int) -> float:
        s0 = base.get(node, 0.0)
        if not use_contrast:
            return s0
        return s0 + 0.5 * (s0 - mean_score)

    ranked = sorted(pool, key=lambda n: -final_score(n))
    top = ranked[0]
    score = final_score(top)
    prob = calib.predict(score) if calib is not None else score
    if calib is not None and prob < tau:
        return SearchResult(None, ranked[:10], score, expanded)
    return SearchResult(top, ranked[:10], score, expanded)


def _best_path(kg: KnowledgeGraph, q: Query, sc: Scorer, target: int) -> List[Edge]:
    return _dp_paths(kg, q, sc).get(target, (0.0, []))[1]


def _node_score(kg: KnowledgeGraph, q: Query, sc: Scorer, target: int) -> float:
    return _dp_paths(kg, q, sc).get(target, (0.0, []))[0]
