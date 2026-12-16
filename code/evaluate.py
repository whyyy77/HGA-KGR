# -*- coding: utf-8 -*-
"""evaluate.py
统一评测入口：在同一展开预算下比较各搜索策略，并输出多维指标。

指标定义
--------
Hits@1  ：排序第一的预测实体命中金标答案集的比例（主指标）
Hits@5  ：前 5 个候选中命中金标的比例
MRR     ：金标答案排序倒数的均值（多答案时取最优）
幻觉率  ：给出了答案但答案错误的比例（"自信的错误"，越低越好）
弃答率  ：因校准置信度低于阈值而选择不回答的比例
平均展开：每问句平均展开的边数，衡量算力代价
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from kg_core import KnowledgeGraph
from searcher import (Query, Scorer, astar_search, beam_search, hybrid_search,
                      mcts_search)


@dataclass
class RunRow:
    qid: int
    hops: int
    answer: Optional[int]
    score: float
    expanded: int
    hit1: bool
    hit5: bool
    rr: float


def _rank_metrics(ranked: Sequence[int], gold: Sequence[int]):
    gs = set(gold)
    hit1 = bool(ranked) and ranked[0] in gs
    hit5 = any(x in gs for x in ranked[:5])
    rr = 0.0
    for i, x in enumerate(ranked[:10], start=1):
        if x in gs:
            rr = 1.0 / i
            break
    return hit1, hit5, rr


def run_method(kg: KnowledgeGraph, questions, scorer: Scorer, method: str,
               budget: int = 150, calib=None, tau: float = 0.35,
               use_contrast: bool = True, width: int = 1, budget_ratio: float = 0.5, use_backward: bool = True,
               seed: int = 0, queries: Optional[Dict[int, Query]] = None) -> List[RunRow]:
    rows: List[RunRow] = []
    rng = random.Random(seed)
    for q in questions:
        query = queries[q.qid] if queries else Query.from_question(kg, q)
        if method == "beam":
            r = beam_search(kg, query, scorer, width=width, budget=budget)
        elif method == "mcts":
            r = mcts_search(kg, query, scorer, budget=budget, rng=rng)
        elif method == "astar":
            r = astar_search(kg, query, scorer, budget=budget)
        elif method == "hybrid":
            r = hybrid_search(kg, query, scorer, budget=budget, calib=calib,
                              tau=tau, use_contrast=use_contrast,
                              budget_ratio=budget_ratio, use_backward=use_backward,
                              rng=rng)
        else:
            raise ValueError(method)
        hit1, hit5, rr = _rank_metrics(r.ranked, q.answers)
        rows.append(RunRow(qid=q.qid, hops=q.hops, answer=r.answer, score=r.score,
                           expanded=r.expanded, hit1=hit1, hit5=hit5, rr=rr))
    return rows


def summarize(rows: Sequence[RunRow]) -> Dict[str, float]:
    n = len(rows)
    answered = [r for r in rows if r.answer is not None]
    return {
        "Hits@1": float(np.mean([r.hit1 for r in rows])),
        "Hits@5": float(np.mean([r.hit5 for r in rows])),
        "MRR": float(np.mean([r.rr for r in rows])),
        "幻觉率": float(np.mean([(r.answer is not None) and (not r.hit1) for r in rows])),
        "弃答率": float(np.mean([r.answer is None for r in rows])),
        "覆盖率": len(answered) / max(1, n),
        "平均展开": float(np.mean([r.expanded for r in rows])),
    }


def summarize_by_hop(rows: Sequence[RunRow]) -> Dict[int, Dict[str, float]]:
    out = {}
    for h in sorted({r.hops for r in rows}):
        sub = [r for r in rows if r.hops == h]
        out[h] = summarize(sub)
    return out


def to_records(rows: Sequence[RunRow]) -> List[dict]:
    return [asdict(r) for r in rows]
