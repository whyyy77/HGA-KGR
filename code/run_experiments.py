# -*- coding: utf-8 -*-
"""run_experiments.py
一键复现全部实验：GA 权重学习 → 小样本校准 → 主实验 → 消融 → 预算敏感性 →
校准样本量分析 → 产出 CSV / JSON / 论文插图。

用法：
    python run_experiments.py            # 完整实验（约 1~3 分钟）
    python run_experiments.py --quick    # 快速自检（缩小规模）
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np

from calibrator import PlattCalibrator, reliability_curve
from evaluate import RunRow, run_method, summarize, summarize_by_hop, to_records
from ga_optimizer import GAConfig, GeneticWeightOptimizer, weight_fitness
from kg_core import TextEncoder, build_dataset
from searcher import Query, Scorer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULT_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
DEFAULT_W = [1.0, 0.5, 0.3, 0.2, 0.1, 0.6]


def ensure_dirs():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. 主流程
# ---------------------------------------------------------------------------

def main(quick: bool = False):
    ensure_dirs()
    scale = 1.0 if quick else 2.0
    print("[1/6] 构建知识图谱与多跳问答集 ...")
    kg, splits = build_dataset(scale=scale, seed=7)
    dev, test = splits["dev"], splits["test"]
    if quick:
        dev, test = dev[:18], test[:36]
    print("     图谱统计:", kg.stats())
    kg.save(os.path.join(RESULT_DIR, "hfkg_triples.json"))

    enc = TextEncoder(dim=256, seed=2026)
    queries = {q.qid: Query.from_question(kg, q) for q in dev + test}

    # --- 阶段一：GA 学权重 -------------------------------------------------
    print("[2/6] 遗传算法优化启发式权重 ...")
    ga = GeneticWeightOptimizer(GAConfig(pop_size=10 if quick else 14,
                                         generations=6 if quick else 10),
                                n_feat=len(Scorer.FEATURE_NAMES))
    budget_dev = 120

    def fitness(w):
        sc = Scorer(kg, enc, weights=w)
        rows = run_method(kg, dev, sc, "astar", budget=budget_dev, queries=queries)
        return weight_fitness([r.hit1 for r in rows], [r.expanded for r in rows], budget_dev)

    for w in (DEFAULT_W, [0.6, 0.4, 0.5, 0.1, 0.2, 0.9]):
        print(f"     初始个体适应度 {np.round(w,2).tolist()} -> {fitness(np.array(w)):.4f}")
    w_ga = ga.fit(fitness, verbose=True)
    print("     学得权重:", dict(zip(Scorer.FEATURE_NAMES, np.round(w_ga, 3).tolist())))

    sc_def = Scorer(kg, enc, weights=DEFAULT_W)
    sc_ga = Scorer(kg, enc, weights=w_ga)

    # --- 阶段二：小样本校准 ------------------------------------------------
    print("[3/6] 小样本校准（Platt Scaling）...")
    dev_rows = run_method(kg, dev, sc_ga, "hybrid", budget=budget_dev,
                          calib=None, queries=queries)
    dev_scores = [r.score for r in dev_rows]
    dev_labels = [1 if r.hit1 else 0 for r in dev_rows]
    calib_report = []
    cals: Dict[int, PlattCalibrator] = {}
    for n in (0, 10, 30, 100, len(dev_rows)):
        cal = PlattCalibrator()
        if n == 0:
            cal.fit([0.0, 1.0], [0, 1])          # 占位：退化为恒等映射
        else:
            cal.fit(dev_scores[:n], dev_labels[:n])
        cals[n] = cal
        ece = cal.ece(dev_scores, dev_labels) if n > 0 else float("nan")
        calib_report.append({"n_cal": n, "a": cal.a, "b": cal.b, "ECE": ece})
        print(f"     n={n:<4d} a={cal.a:6.3f} b={cal.b:7.3f} ECE={ece:.4f}")
    cal30 = cals[30] if len(dev_rows) >= 30 else cals[len(dev_rows)]

    # --- 阶段三：主实验 ----------------------------------------------------
    print("[4/6] 测试集主实验（预算=150）...")
    BUDGET = 150
    methods = [
        ("Beam(w=1)", dict(method="beam", width=1, scorer=sc_def)),
        ("Beam(w=3)", dict(method="beam", width=3, scorer=sc_def)),
        ("Beam(w=5)", dict(method="beam", width=5, scorer=sc_def)),
        ("MCTS", dict(method="mcts", scorer=sc_def)),
        ("A*", dict(method="astar", scorer=sc_def)),
        ("A*+GA", dict(method="astar", scorer=sc_ga)),
        ("本文框架", dict(method="hybrid", scorer=sc_ga, calib=cal30)),
    ]
    main_rows: Dict[str, List[RunRow]] = {}
    main_summary = {}
    for name, kw in methods:
        sc = kw.pop("scorer")
        rows = run_method(kg, test, sc, budget=BUDGET, queries=queries, **kw)
        main_rows[name] = rows
        main_summary[name] = summarize(rows)
        s = main_summary[name]
        print(f"     {name:<10s} Hits@1={s['Hits@1']:.3f} Hits@5={s['Hits@5']:.3f} "
              f"MRR={s['MRR']:.3f} 幻觉率={s['幻觉率']:.3f} 弃答率={s['弃答率']:.3f} "
              f"展开={s['平均展开']:.1f}")

    per_hop = {name: summarize_by_hop(rows) for name, rows in main_rows.items()}

    # --- 阶段四：消融 ------------------------------------------------------
    print("[5/6] 消融实验 ...")
    ablations = [
        ("完整框架", dict(scorer=sc_ga, calib=cal30, use_contrast=True)),
        ("− GA（默认权重）", dict(scorer=sc_def, calib=cal30, use_contrast=True)),
        ("− 小样本校准", dict(scorer=sc_ga, calib=None, use_contrast=True)),
        ("− 对比重排", dict(scorer=sc_ga, calib=cal30, use_contrast=False)),
        ("− 反向回溯", dict(scorer=sc_ga, calib=cal30, use_backward=False)),
        ("− 全部增强", dict(scorer=sc_def, calib=None, use_contrast=False,
                          use_backward=False)),
    ]
    ab_rows, ab_summary = {}, {}
    for name, kw in ablations:
        rows = run_method(kg, test, budget=BUDGET, method="hybrid", queries=queries, **kw)
        ab_rows[name] = rows
        ab_summary[name] = summarize(rows)
        s = ab_summary[name]
        print(f"     {name:<16s} Hits@1={s['Hits@1']:.3f} 幻觉率={s['幻觉率']:.3f} "
              f"弃答率={s['弃答率']:.3f}")

    # --- 阶段五：预算敏感性与校准样本量 ------------------------------------
    print("[6/6] 预算敏感性与校准样本量分析 ...")
    budgets = [40, 80, 150, 300]
    sweep = {m: {} for m in ("Beam(w=1)", "MCTS", "A*+GA", "本文框架")}
    for b in budgets:
        for name, sc, kw in (
            ("Beam(w=1)", sc_def, dict(method="beam", width=1)),
            ("MCTS", sc_def, dict(method="mcts")),
            ("A*+GA", sc_ga, dict(method="astar")),
            ("本文框架", sc_ga, dict(method="hybrid", calib=cal30)),
        ):
            rows = run_method(kg, test, sc, budget=b, queries=queries, **kw)
            sweep[name][b] = summarize(rows)
        print(f"     budget={b:<4d} " + " ".join(
            f"{k}:{sweep[k][b]['Hits@1']:.3f}" for k in sweep))

    cal_effect = []
    for n, cal in cals.items():
        rows = run_method(kg, test, sc_ga, budget=BUDGET, method="hybrid",
                          calib=cal if n > 0 else None, queries=queries)
        s = summarize(rows)
        cal_effect.append({"n_cal": n, **s})
        print(f"     校准样本 n={n:<4d} Hits@1={s['Hits@1']:.3f} 幻觉率={s['幻觉率']:.3f} "
              f"弃答率={s['弃答率']:.3f}")

    # --- 落盘 --------------------------------------------------------------
    with open(os.path.join(RESULT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "graph": kg.stats(),
            "splits": {"dev": len(dev), "test": len(test)},
            "ga_weights": dict(zip(Scorer.FEATURE_NAMES, w_ga.tolist())),
            "ga_history": ga.history,
            "main": main_summary,
            "per_hop": per_hop,
            "ablation": ab_summary,
            "budget_sweep": {m: {str(b): v for b, v in d.items()} for m, d in sweep.items()},
            "calibration": calib_report,
            "calibration_effect": cal_effect,
            "budget": BUDGET,
        }, f, ensure_ascii=False, indent=2)

    _write_csv(os.path.join(RESULT_DIR, "main_results.csv"), main_summary, per_hop)
    _write_simple_csv(os.path.join(RESULT_DIR, "ablation.csv"), ab_summary)
    _write_simple_csv(os.path.join(RESULT_DIR, "calibration_sample.csv"),
                      {f"n={e['n_cal']}": e for e in cal_effect})
    with open(os.path.join(RESULT_DIR, "case_study.json"), "w", encoding="utf-8") as f:
        json.dump(_case_study(kg, test, sc_ga, cal30, queries), f, ensure_ascii=False, indent=2)

    # --- 作图（可选：绘图脚本不在仓库内，缺失时只写数据）------------------
    try:
        from plots import make_all_figures
    except ImportError:
        make_all_figures = None
    if make_all_figures is not None:
        make_all_figures(summary_path=os.path.join(RESULT_DIR, "summary.json"),
                         fig_dir=FIG_DIR, kg=kg, ga=ga, calib=cal30,
                         dev_scores=dev_scores, dev_labels=dev_labels)
        print("完成：结果已写入", RESULT_DIR, "插图已写入", FIG_DIR)
    else:
        print("完成：结果已写入", RESULT_DIR, "（未提供绘图脚本，本次只导出数据）")


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _write_csv(path: str, summary: Dict[str, dict], per_hop: Dict[str, dict]) -> None:
    cols = ["Hits@1", "Hits@5", "MRR", "幻觉率", "弃答率", "覆盖率", "平均展开"]
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("方法," + ",".join(cols) + "\n")
        for name, s in summary.items():
            f.write(name + "," + ",".join(f"{s[c]:.4f}" for c in cols) + "\n")
        f.write("\n方法,跳数," + ",".join(cols) + "\n")
        for name, d in per_hop.items():
            for hop, s in d.items():
                f.write(f"{name},{hop}," + ",".join(f"{s[c]:.4f}" for c in cols) + "\n")


def _write_simple_csv(path: str, d: Dict[str, dict]) -> None:
    keys = [k for k in next(iter(d.values())).keys()]
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("配置," + ",".join(keys) + "\n")
        for name, s in d.items():
            f.write(name + "," + ",".join(
                (f"{s[k]:.4f}" if isinstance(s[k], float) else str(s[k])) for k in keys) + "\n")


def _case_study(kg, test, sc, cal, queries, k: int = 4):
    """挑几条典型问句，导出其路径与置信度，供论文案例表使用。"""
    out = []
    for q in test[:200]:
        query = queries[q.qid]
        rows = run_method(kg, [q], sc, "hybrid", budget=150,
                          calib=cal, queries=queries)
        r = rows[0]
        out.append({
            "问句": q.text,
            "跳数": q.hops,
            "关系链": list(q.rels),
            "候选关系集": [list(c) for c in query.candidates],
            "金标答案": [kg.label_of(a) for a in q.answers],
            "预测答案": kg.label_of(r.answer) if r.answer is not None else "（弃答）",
            "校准置信度": round(cal.predict(r.score), 4) if r.answer is not None else 0.0,
            "是否命中": r.hit1,
            "展开节点": r.expanded,
        })
        if len(out) >= k * 4:
            break
    hit = [x for x in out if x["是否命中"]]
    miss = [x for x in out if not x["是否命中"] and x["预测答案"] != "（弃答）"]
    abst = [x for x in out if x["预测答案"] == "（弃答）"]
    return {"命中样例": hit[:k], "错误样例": miss[:k], "弃答样例": abst[:k]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(quick=args.quick)
