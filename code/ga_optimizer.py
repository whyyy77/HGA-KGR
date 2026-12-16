# -*- coding: utf-8 -*-
"""ga_optimizer.py
遗传算法（GA）优化启发式权重。

动机：五个启发式特征（关系语义对齐、结构可行性、枢纽惩罚、关系具体性、类型一致）
的相对重要性强依赖图谱的度分布与问句难度分布，手工调参在跨数据集时极不稳定。
这里把权重向量当作染色体，以适应度（dev 集 Hits@1 与平均展开节点数的折中）驱动
锦标赛选择、模拟二进制交叉与高斯变异，在线学出一组适配当前图谱的权重。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class GAConfig:
    pop_size: int = 14
    generations: int = 10
    elite: int = 2
    crossover_rate: float = 0.8
    mutation_rate: float = 0.25
    mutation_sigma: float = 0.25
    w_min: float = -0.5
    w_max: float = 1.0
    seed: int = 2026


class GeneticWeightOptimizer:
    def __init__(self, cfg: GAConfig, n_feat: int):
        self.cfg = cfg
        self.n_feat = n_feat
        self.rng = random.Random(cfg.seed)
        self.history: List[Tuple[float, float]] = []   # (best_fitness, mean_fitness)
        self.best_w: Optional[np.ndarray] = None
        self.best_fit: float = -1e9

    # -- 算子 ---------------------------------------------------------------
    def _init_pop(self) -> List[np.ndarray]:
        base = [1.0, 0.5, 0.3, 0.2, 0.1, 0.6]
        pop = [np.array(base[: self.n_feat], dtype=float)]
        while len(pop) < self.cfg.pop_size:
            pop.append(np.array([self.rng.uniform(self.cfg.w_min, self.cfg.w_max)
                                 for _ in range(self.n_feat)]))
        return pop

    def _tournament(self, pop: List[np.ndarray], fits: List[float], k: int = 3) -> np.ndarray:
        idx = self.rng.sample(range(len(pop)), k)
        best = max(idx, key=lambda i: fits[i])
        return pop[best]

    def _crossover(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.cfg.crossover_rate:
            return a.copy(), b.copy()
        alpha = self.rng.random()
        return alpha * a + (1 - alpha) * b, (1 - alpha) * a + alpha * b

    def _mutate(self, a: np.ndarray) -> np.ndarray:
        out = a.copy()
        for i in range(len(out)):
            if self.rng.random() < self.cfg.mutation_rate:
                out[i] += self.rng.gauss(0.0, self.cfg.mutation_sigma)
        return np.clip(out, self.cfg.w_min, self.cfg.w_max)

    # -- 主循环 -------------------------------------------------------------
    def fit(self, fitness_fn: Callable[[np.ndarray], float],
            verbose: bool = False) -> np.ndarray:
        pop = self._init_pop()
        for gen in range(self.cfg.generations):
            fits = [fitness_fn(w) for w in pop]
            order = sorted(range(len(pop)), key=lambda i: -fits[i])
            pop = [pop[i] for i in order]
            fits = [fits[i] for i in order]
            self.history.append((float(fits[0]), float(np.mean(fits))))
            if fits[0] > self.best_fit:
                self.best_fit = float(fits[0])
                self.best_w = pop[0].copy()
            if verbose:
                print(f"  [GA] gen={gen:02d} best={fits[0]:.4f} mean={np.mean(fits):.4f} "
                      f"w={np.round(pop[0], 3).tolist()}")
            nxt = pop[: self.cfg.elite]
            while len(nxt) < self.cfg.pop_size:
                p1 = self._tournament(pop, fits)
                p2 = self._tournament(pop, fits)
                c1, c2 = self._crossover(p1, p2)
                nxt.append(self._mutate(c1))
                if len(nxt) < self.cfg.pop_size:
                    nxt.append(self._mutate(c2))
            pop = nxt
        return self.best_w if self.best_w is not None else pop[0]


def weight_fitness(hits: Sequence[bool], expanded: Sequence[int], budget: int,
                   cost_lambda: float = 0.15) -> float:
    """适应度 = Hits@1 − λ·(归一化平均展开代价)。"""
    acc = float(np.mean(hits)) if hits else 0.0
    cost = float(np.mean(expanded)) / max(1, budget) if expanded else 1.0
    return acc - cost_lambda * cost
