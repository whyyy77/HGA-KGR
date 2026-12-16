# -*- coding: utf-8 -*-
"""llm_guide.py
大模型语义引导接口（可插拔）与答案校验器。

说明
----
本实验在离线机房环境完成，因此默认使用 `LexiconGuide`（基于关系词表的语义打分器）
作为大模型引导的替身，保证实验可复现、无网络依赖；同时提供 `APIGuide`，只要设置
环境变量 OPENAI_BASE_URL / OPENAI_API_KEY / LLM_MODEL 即可把同一接口无缝切换为真实
大模型（如 Qwen、DeepSeek）打分，用于对比"轻量语义编码 vs 大模型语义先验"的增益。

`AnswerVerifier` 负责幻觉抑制的最后一道闸：任何输出答案必须能回溯到一条满足
"关系在候选集内 + 类型约束合法 + 路径长度等于问句跳数"的支持路径，否则拒绝作答。
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

from kg_core import REL_SCHEMA, KnowledgeGraph
from searcher import Query, _supported_paths


class LexiconGuide:
    """轻量语义引导：关系描述 → 候选关系概率分布（词表 + 字符重合度平滑）。"""

    name = "lexicon"

    def __init__(self, encoder):
        self.enc = encoder

    def score(self, desc: str, cands: Sequence[str]) -> Dict[str, float]:
        d = self.enc.embed(desc)
        raw = []
        for r in cands:
            s = float(d @ self.enc.embed(r))
            # 词表先验：描述与关系名共享字符越多，越可能是该关系
            shared = len(set(desc) & set(r))
            raw.append(s + 0.05 * shared)
        m = max(raw) if raw else 0.0
        exp = [pow(2.718281828, 4.0 * (x - m)) for x in raw]
        z = sum(exp) or 1.0
        return {r: e / z for r, e in zip(cands, exp)}


class APIGuide:
    """真实大模型引导（OpenAI 兼容接口），只需配置环境变量即可启用。"""

    name = "llm-api"

    def __init__(self, model: Optional[str] = None, timeout: int = 20):
        self.base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "qwen-plus")
        self.timeout = timeout
        self.cache: Dict[Tuple[str, Tuple[str, ...]], Dict[str, float]] = {}

    def available(self) -> bool:
        return bool(self.base and self.key)

    def score(self, desc: str, cands: Sequence[str]) -> Dict[str, float]:
        key = (desc, tuple(cands))
        if key in self.cache:
            return self.cache[key]
        if not self.available():
            raise RuntimeError("未配置 OPENAI_BASE_URL / OPENAI_API_KEY，无法调用大模型引导")
        prompt = (
            "你是知识图谱关系判别器。给定一句关系的自然语言描述，从候选关系中选出语义最贴切的，"
            "并输出每个候选的匹配概率（和为1，只输出JSON对象，键为关系名，值为小数）。\n"
            f"描述：{desc}\n候选：{list(cands)}"
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        start, end = text.find("{"), text.rfind("}")
        probs = json.loads(text[start:end + 1])
        out = {r: float(probs.get(r, 0.0)) for r in cands}
        z = sum(out.values()) or 1.0
        out = {r: v / z for r, v in out.items()}
        self.cache[key] = out
        return out


class AnswerVerifier:
    """答案校验器：拒绝无法回溯到合法支持路径的输出（幻觉抑制）。"""

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def verify(self, q: Query, answer: Optional[int], path: Optional[List] = None) -> bool:
        if answer is None:
            return False
        if path is not None:
            return _supported_paths(self.kg, q, path)
        # 无显式路径时，反向确认存在一条与候选关系序列一致的路径
        frontier = {q.start: []}
        for depth in range(q.hop):
            nxt = {}
            for node, p in frontier.items():
                for e in self.kg.neighbors(node):
                    if e.rel in q.candidates[depth]:
                        nxt[e.dst] = p + [e]
            frontier = nxt
            if not frontier:
                return False
        return answer in frontier
