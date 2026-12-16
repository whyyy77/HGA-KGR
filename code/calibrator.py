# -*- coding: utf-8 -*-
"""calibrator.py
小样本特征校准（Platt Scaling）与置信度控制。

检索器的启发式分数是"序"而非"概率"：分数 0.6 到底意味着多大可能答对，完全取决于
当前图谱与问句难度。本模块用极少量带标注样本（n=0/10/30/100）拟合一个逻辑回归
p = σ(a·s + b)，把分数映射为可信概率，再交给上层做三件事：

1. 早停：p < τ 时不输出答案（弃答），把"自信的错误"换成"诚实的不知道"；
2. 重排：同一问题的多条候选路径按校准概率排序；
3. 难度自适应：按 p 的分位数把问句划成置信三档，供人工复核。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class PlattCalibrator:
    a: float = 1.0
    b: float = 0.0
    n_fit: int = 0

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "PlattCalibrator":
        s = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=float)
        self.n_fit = len(s)
        if len(s) < 4 or len(set(y.tolist())) < 2:
            # 样本过少或标签单一：退化为恒等映射 + 保守斜率
            self.a, self.b = 2.0, -1.0
            return self
        # 牛顿法求解逻辑回归（等价于 Platt 的原始形式，加入 L2 稳定项）
        X = np.stack([s, np.ones_like(s)], axis=1)
        w = np.array([2.0, -1.0])
        for _ in range(100):
            p = 1.0 / (1.0 + np.exp(-X @ w))
            grad = X.T @ (p - y) + 1e-3 * w
            H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-3 * np.eye(2)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.linalg.norm(step) < 1e-8:
                break
        self.a, self.b = float(w[0]), float(w[1])
        return self

    def predict(self, score: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(self.a * score + self.b))))

    def predict_many(self, scores: Sequence[float]) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        return 1.0 / (1.0 + np.exp(-(self.a * s + self.b)))

    def ece(self, scores: Sequence[float], labels: Sequence[int], n_bins: int = 8) -> float:
        """期望校准误差（Expected Calibration Error），衡量概率是否有意义。"""
        p = self.predict_many(scores)
        y = np.asarray(labels, dtype=float)
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi)
            if m.sum() == 0:
                continue
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
        return float(ece)


def reliability_curve(cal: PlattCalibrator, scores: Sequence[float],
                      labels: Sequence[int], n_bins: int = 8):
    """返回 (bin中心, 平均预测概率, 实际命中率, 样本数)，用于可靠性图。"""
    p = cal.predict_many(scores)
    y = np.asarray(labels, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    centres, preds, accs, counts = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < (hi if hi < 1 else 1.0001))
        if m.sum() == 0:
            continue
        centres.append(float((lo + hi) / 2))
        preds.append(float(p[m].mean()))
        accs.append(float(y[m].mean()))
        counts.append(int(m.sum()))
    return centres, preds, accs, counts
