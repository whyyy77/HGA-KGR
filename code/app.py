# -*- coding: utf-8 -*-
"""app.py
HGA-KGR 多跳推理系统的后端服务（Flask）与内置前端页面。

接口
----
GET  /                     推理演示前端（单页，无需构建工具）
GET  /api/stats            图谱与模型统计
GET  /api/entities?q=xxx   实体名模糊检索
POST /api/reason           多跳推理：给定起点实体、关系链描述、附加约束，返回答案与支持路径
POST /api/batch            批量推理（JSON 列表）

启动
----
    python app.py           # 默认 http://127.0.0.1:5000
    PORT=8080 python app.py
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

from flask import Flask, jsonify, render_template, request

from calibrator import PlattCalibrator
from kg_core import KnowledgeGraph, REL_SCHEMA, TextEncoder, build_dataset
from searcher import (CONFUSION_GROUPS, REL_PARAPHRASE, Query, Scorer,
                      astar_search, beam_search, backward_candidates,
                      hybrid_search, mcts_search)
from llm_guide import AnswerVerifier

HERE = os.path.dirname(os.path.abspath(__file__))

# 描述文本 → 关系名的反查表。REL_PARAPHRASE 里的近义对共享同一描述，
# 因此一条描述会对应多个关系，最终由"头实体类型"筛掉走不通的那些。
DESC2RELS = {}
for _r, _d in REL_PARAPHRASE.items():
    DESC2RELS.setdefault(_d, []).append(_r)
# 早期前端示例里的写法，保留别名，避免旧文字解析不出关系
for _d, _r in {
    "某人在该机构就职任职的所属关系": "就职于",
    "机构所在地理位置的区域归属": "位于",
    "作物被种植栽培的地区归属": "种植于",
    "地区主要栽培种植的作物": "主要作物",
}.items():
    if _r not in DESC2RELS.get(_d, []):
        DESC2RELS.setdefault(_d, []).append(_r)
ROOT = os.path.dirname(HERE)
RESULT_DIR = os.path.join(ROOT, "results")
KG_PATH = os.path.join(RESULT_DIR, "hfkg_triples.json")
SUMMARY_PATH = os.path.join(RESULT_DIR, "summary.json")

app = Flask(__name__, template_folder=os.path.join(HERE, "templates"))

# ---------------------------------------------------------------------------
# 资源加载（进程启动时一次）
# ---------------------------------------------------------------------------
if os.path.exists(KG_PATH):
    KG = KnowledgeGraph.load(KG_PATH)
else:                                     # 首次运行：现场构建并落盘
    KG, _ = build_dataset(scale=2.0, seed=7)
    os.makedirs(RESULT_DIR, exist_ok=True)
    KG.save(KG_PATH)

ENCODER = TextEncoder(dim=256, seed=2026)
VERIFIER = AnswerVerifier(KG)

WEIGHTS = [1.0, 0.5, 0.3, 0.2, 0.1, 0.6]
TAU = 0.35
if os.path.exists(SUMMARY_PATH):
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        _s = json.load(f)
    WEIGHTS = [_s["ga_weights"][k] for k in Scorer.FEATURE_NAMES]
    TAU = _s.get("tau", TAU)

SCORER = Scorer(KG, ENCODER, weights=WEIGHTS)
CALIB = PlattCalibrator()
CALIB.fit([0.2, 0.5, 0.7, 0.9], [0, 1, 1, 1])       # 无标注时的保守默认校准

NAME2ID: Dict[str, int] = {label: i for i, label in enumerate(KG.labels)}


# ---------------------------------------------------------------------------
# 核心推理封装
# ---------------------------------------------------------------------------
def _resolve(name: str) -> Optional[int]:
    if name in NAME2ID:
        return NAME2ID[name]
    hits = [i for i, l in enumerate(KG.labels) if name and name in l]
    return hits[0] if hits else None


def _build_query(start: int, descs: List[str], constraint_rel: Optional[str],
                 constraint_tgt_name: Optional[str]):
    """由前端输入构造检索视图：每个位置给出候选关系（含近义歧义）。

    解析顺序：① 描述文本直接查 REL_PARAPHRASE 反查表（含旧示例别名）；
    ② 查不到再用语义向量兜底；③ 无论哪条路径，都按当前位的头实体类型过滤，
    只保留类型上"走得通"的关系，与实验中 Query.from_question 的做法一致。
    """
    from searcher import CONFUSION_GROUPS  # 局部引用，保持原结构

    cands, cur_types = [], {KG.type_of(start)}
    for i, d in enumerate(descs):
        key = d.strip()
        pool = DESC2RELS.get(key)
        if pool is None:
            scored = sorted(REL_SCHEMA.keys(),
                            key=lambda r: -float(ENCODER.embed(key) @ ENCODER.embed(r)))
            group = next((g for g in CONFUSION_GROUPS if scored[0] in g), (scored[0],))
            pool = [r for r in group if r != "所属项目" or "项目" in key] or list(group)
        ok = [r for r in pool if REL_SCHEMA[r][0] in cur_types]
        if not ok:
            need = "/".join(sorted({REL_SCHEMA[r][0] for r in pool}))
            have = "/".join(sorted(cur_types))
            return None, (f"第 {i + 1} 跳「{key}」要求头实体类型为 {need}，"
                          f"但该位置可达的实体类型是 {have}（起点「{KG.label_of(start)}」"
                          f"是 {KG.type_of(start)}）。请换一条符合类型的关系描述。")
        cands.append(tuple(ok))
        cur_types = {REL_SCHEMA[r][1] for r in ok}

    con_tgt = _resolve(constraint_tgt_name) if constraint_tgt_name else None
    q = Query(start=start, descriptions=tuple(descs), candidates=cands,
              hop=len(descs), constraint_rel=constraint_rel or None,
              constraint_tgt=con_tgt)
    return q, None


def reason(start_name: str, descs: List[str], method: str = "hybrid",
           constraint_rel: Optional[str] = None,
           constraint_tgt: Optional[str] = None, budget: int = 150) -> dict:
    start = _resolve(start_name)
    if start is None:
        return {"ok": False, "msg": f"未找到实体：{start_name}"}
    if not descs:
        return {"ok": False, "msg": "请至少给出 1 跳关系描述"}
    q, err = _build_query(start, descs, constraint_rel, constraint_tgt)
    if q is None:
        return {"ok": False, "msg": err}

    if method == "beam":
        r = beam_search(KG, q, SCORER, width=1, budget=budget)
    elif method == "mcts":
        r = mcts_search(KG, q, SCORER, budget=budget, rng=random.Random(0))
    elif method == "astar":
        r = astar_search(KG, q, SCORER, budget=budget)
    else:
        r = hybrid_search(KG, q, SCORER, budget=budget, calib=CALIB, tau=TAU,
                          rng=random.Random(0))

    prob = CALIB.predict(r.score) if r.answer is not None else 0.0
    verified = VERIFIER.verify(q, r.answer) if r.answer is not None else False
    answer = KG.label_of(r.answer) if r.answer is not None else None

    return {
        "ok": True,
        "method": method,
        "abstain": r.answer is None,
        "answer": answer,
        "answer_type": KG.type_of(r.answer) if r.answer is not None else None,
        "confidence": round(prob, 4),
        "verified": verified,
        "score": round(float(r.score), 4),
        "expanded": r.expanded,
        "candidates": [{"name": KG.label_of(n), "type": KG.type_of(n)} for n in r.ranked[:8]],
        "candidate_rel_sets": [list(c) for c in q.candidates],
        "backward_hits": [KG.label_of(n) for n in backward_candidates(KG, q)[:8]],
        "query_desc": list(descs),
    }


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    stats = KG.stats()
    relations = list(REL_SCHEMA.keys())
    samples = random.Random(3).sample(KG.labels, 12)
    return render_template("index.html", stats=stats, relations=relations,
                           samples=samples, weights=dict(zip(Scorer.FEATURE_NAMES, WEIGHTS)),
                           tau=TAU)


@app.route("/api/stats")
def api_stats():
    return jsonify({"graph": KG.stats(), "weights": dict(zip(Scorer.FEATURE_NAMES, WEIGHTS)),
                    "tau": TAU, "n_relations": len(REL_SCHEMA)})


@app.route("/api/entities")
def api_entities():
    q = request.args.get("q", "")
    hits = [{"id": i, "name": l, "type": KG.type_of(i)}
            for i, l in enumerate(KG.labels) if q and q in l][:20]
    return jsonify({"ok": True, "items": hits})


@app.route("/api/reason", methods=["POST"])
def api_reason():
    data = request.get_json(force=True, silent=True) or {}
    try:
        out = reason(
            start_name=data.get("start", ""),
            descs=data.get("descs", []),
            method=data.get("method", "hybrid"),
            constraint_rel=data.get("constraint_rel"),
            constraint_tgt=data.get("constraint_tgt"),
            budget=int(data.get("budget", 150)),
        )
    except Exception as e:                    # 保证前端拿到结构化错误
        return jsonify({"ok": False, "msg": f"推理异常：{e}"}), 500
    return jsonify(out)


@app.route("/api/batch", methods=["POST"])
def api_batch():
    data = request.get_json(force=True, silent=True) or {}
    items = data.get("items", [])
    return jsonify({"ok": True, "results": [
        reason(**it) if isinstance(it, dict) else {"ok": False, "msg": "格式错误"}
        for it in items]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
