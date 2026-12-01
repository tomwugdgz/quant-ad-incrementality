"""SSR（Semantic-Similarity Rating）评分引擎。

算法来源（MIT License）：
- 仓库：https://github.com/pymc-labs/semantic-similarity-rating
- 论文：Maier, B. F., Aslak, U., Fiaschi, L., Pappas, K., Wiecki, T. (2025).
  Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings.

本模块按原仓库 compute.py 逐行对齐核心公式，不新增统计假设：
  γ(r, ℓ) = (1 + cosine(r, ℓ)) / 2
  p_i = (γ_i - min γ + ε·δ_{i,argmin}) / (Σγ - n·min γ + ε)
  温度缩放：p'_i = p_i^(1/T) / Σ_j p_j^(1/T)
  总体 PMF = 各条回答 PMF 的算术平均

嵌入层可插拔：
- 安装 sentence-transformers 时走真实语义嵌入（默认 all-MiniLM-L6-v2，可用环境变量改）。
- 未安装时走确定性字符 n-gram 哈希嵌入。它不是语义嵌入，只做词汇重叠近似，
  返回值明确标注 embedding_mode="deterministic_hash" / semantic_fidelity="lexical_only"，
  绝不冒充论文里的语义相似度。
"""
from __future__ import annotations

import hashlib
import math
import os
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np

# 5 点李克特量表参考句。两套并行，reference_set_id="mean" 时取两套 PMF 均值。
LIKERT_REFERENCE_SETS: Dict[str, List[str]] = {
    "formal": ["非常不满意", "不满意", "一般", "满意", "非常满意"],
    "colloquial": ["差得远", "不太行", "说不好", "还行", "特别好"],
}
LIKERT_POINTS = [1, 2, 3, 4, 5]
DEFAULT_EMBEDDING_MODEL = os.getenv("SSR_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
HASH_DIM = 256


# ---------- 嵌入层 ----------
@lru_cache(maxsize=1)
def _sentence_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """懒加载；不可用时返回 None，由调用方降级到哈希嵌入。"""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        return None
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return None


def _stable_bucket(token: str, dim: int) -> int:
    """稳定哈希，不使用 Python 内置 hash（进程间随机化）。"""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def _hash_encode(texts: Sequence[str], dim: int = HASH_DIM) -> np.ndarray:
    """确定性字符 unigram + bigram 哈希向量，L2 归一化。非语义嵌入。"""
    out = np.zeros((len(texts), dim), dtype=float)
    for row, text in enumerate(texts):
        clean = "".join(str(text).split())
        if not clean:
            continue
        counters: Dict[int, float] = {}
        for i, ch in enumerate(clean):
            counters[_stable_bucket("u:" + ch, dim)] = counters.get(_stable_bucket("u:" + ch, dim), 0.0) + 1.0
            if i + 1 < len(clean):
                bigram = "b:" + ch + clean[i + 1]
                b = _stable_bucket(bigram, dim)
                counters[b] = counters.get(b, 0.0) + 0.5
        for idx, val in counters.items():
            out[row, idx] = val
        norm = np.linalg.norm(out[row])
        if norm > 0:
            out[row] /= norm
    return out


def encode_texts(texts: Sequence[str]) -> tuple[np.ndarray, str]:
    """返回 (嵌入矩阵, 嵌入模式)。真实模型优先，失败则哈希并标注。"""
    if not texts:
        return np.empty((0, HASH_DIM)), "empty"
    model = _sentence_model()
    if model is not None:
        try:
            arr = np.asarray(model.encode(list(texts)), dtype=float)
            if arr.shape[0] == len(texts):
                return arr, "sentence_transformers"
        except Exception:
            pass
    return _hash_encode(texts), "deterministic_hash"


# ---------- 原算法公式（对齐 compute.py） ----------
def gamma_similarity(matrix_responses: np.ndarray, matrix_likert: np.ndarray) -> np.ndarray:
    """γ(r, ℓ) = (1 + cosine) / 2，输出落在 [0,1]。列向量为参考句。"""
    left = np.asarray(matrix_responses, dtype=float)
    right = np.asarray(matrix_likert, dtype=float)
    if left.shape[0] == 0:
        return np.empty((0, right.shape[1]))
    right_norm = np.linalg.norm(right, axis=0)
    right_norm[right_norm == 0] = 1.0
    right = right / right_norm[None, :]
    left_norm = np.linalg.norm(left, axis=1)
    left_norm[left_norm == 0] = 1.0
    left = left / left_norm[:, None]
    return (1 + left.dot(right)) / 2


def similarities_to_pmf(similarities: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
    """SSR 主公式：减去行内最小相似度后归一化，epsilon 平滑最小项。"""
    cos = np.asarray(similarities, dtype=float)
    if cos.shape[0] == 0:
        return np.empty_like(cos)
    cos_min = cos.min(axis=1, keepdims=True)
    cos_sum = cos.sum(axis=1, keepdims=True)
    numerator = cos - cos_min
    if epsilon > 0:
        numerator[np.arange(cos.shape[0]), np.argmin(cos, axis=1)] += epsilon
    denominator = cos_sum - cos.shape[1] * cos_min + epsilon
    # 退化保护：全部 γ 相等时分子分母同为 0（哈希嵌入词汇零重叠会触发）。
    # 按最大熵原则回退为均匀分布，并交给上层计入 degraded_rows 显式披露。
    degenerate = np.abs(denominator.ravel()) < 1e-12
    if np.any(degenerate):
        out = numerator / np.where(degenerate[:, None], 1.0, denominator)
        uniform = 1.0 / cos.shape[1]
        out[degenerate] = uniform
        return out
    return numerator / denominator


def scale_pmf(pmf: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """p'_i = p_i^(1/T) 归一化；T=0 时退化为 one-hot。"""
    p = np.asarray(pmf, dtype=float)
    if p.ndim == 1:
        if temperature == 0:
            if np.all(p == p[0]):
                return p
            out = np.zeros_like(p)
            out[np.argmax(p)] = 1.0
            return out
        scaled = p ** (1.0 / temperature)
        return scaled / scaled.sum()
    if temperature == 0:
        out = np.zeros_like(p)
        out[np.arange(p.shape[0]), np.argmax(p, axis=1)] = 1.0
        uniform = np.all(p == p[:, :1], axis=1)
        out[uniform] = p[uniform]
        return out
    scaled = p ** (1.0 / temperature)
    return scaled / scaled.sum(axis=1, keepdims=True)


def rate_responses(
    texts: Sequence[str],
    reference_set_id: str = "mean",
    temperature: float = 1.0,
    epsilon: float = 0.0,
) -> Dict:
    """把一组消费者评价文本转成 5 点李克特 PMF。

    返回 individual_pmfs（每条一行）、survey_pmf（总体）、embedding_mode 等。
    """
    texts = [str(t) for t in texts]
    if not texts:
        raise ValueError("texts 不能为空")
    if temperature <= 0 or temperature > 5:
        raise ValueError("temperature 必须落在 (0, 5]，如需 one-hot 请传 0 之外的极小值")
    if epsilon < 0:
        raise ValueError("epsilon 不能为负")

    response_matrix, mode = encode_texts(texts)
    sets = ["mean"] if reference_set_id == "mean" else [reference_set_id]
    if reference_set_id != "mean" and reference_set_id not in LIKERT_REFERENCE_SETS:
        raise ValueError(f"未知参考集：{reference_set_id}")

    pmfs_per_set = []
    for sid in sets:
        if sid == "mean":
            ref_ids = sorted(LIKERT_REFERENCE_SETS)
            per_ref = []
            for ref_id in ref_ids:
                ref_matrix, _ = encode_texts(LIKERT_REFERENCE_SETS[ref_id])
                sim = gamma_similarity(response_matrix, ref_matrix.T)
                per_ref.append(similarities_to_pmf(sim, epsilon))
            pmf = np.asarray(per_ref).mean(axis=0)
        else:
            ref_matrix, _ = encode_texts(LIKERT_REFERENCE_SETS[sid])
            sim = gamma_similarity(response_matrix, ref_matrix.T)
            pmf = similarities_to_pmf(sim, epsilon)
        pmfs_per_set.append(scale_pmf(pmf, temperature))

    # 统计在任一参考集上退化为均匀分布的行，作为数据质量信号向上暴露
    degraded = np.zeros(len(texts), dtype=bool)
    for pmf in pmfs_per_set:
        uniform = 1.0 / len(LIKERT_POINTS)
        degraded |= np.all(np.abs(np.asarray(pmf) - uniform) < 1e-9, axis=1)
    individual = np.asarray(pmfs_per_set).mean(axis=0)
    survey = individual.mean(axis=0)
    return {
        "n": len(texts),
        "reference_set_id": reference_set_id,
        "temperature": temperature,
        "epsilon": epsilon,
        "embedding_mode": mode,
        "semantic_fidelity": "semantic_embedding" if mode == "sentence_transformers" else "lexical_only",
        "degraded_rows": int(degraded.sum()),
        "reference_sentences": (
            LIKERT_REFERENCE_SETS["formal"] + LIKERT_REFERENCE_SETS["colloquial"]
            if reference_set_id == "mean"
            else LIKERT_REFERENCE_SETS[reference_set_id]
        ),
        "likert_points": LIKERT_POINTS,
        "individual_pmfs": [[round(float(x), 6) for x in row] for row in individual],
        "survey_pmf": [round(float(x), 6) for x in survey],
    }


def summarize(result: Dict) -> Dict:
    """从 PMF 导出满意度指标。不新增预测，只做期望与信息熵。"""
    pmf = np.asarray(result["survey_pmf"], dtype=float)
    pmf = pmf / pmf.sum()
    points = np.asarray(LIKERT_POINTS, dtype=float)
    mean_score = float(pmf.dot(points))
    top2 = float(pmf[3:].sum())
    bottom2 = float(pmf[:2].sum())
    entropy = float(-np.sum([p * math.log(p) for p in pmf if p > 0]))
    max_entropy = math.log(len(pmf))
    concentration = 1 - entropy / max_entropy
    return {
        "n": result["n"],
        "mean_score": round(mean_score, 4),
        "top2box": round(top2, 4),
        "bottom2box": round(bottom2, 4),
        "entropy": round(entropy, 4),
        "concentration": round(concentration, 4),
        "pmf": result["survey_pmf"],
        "embedding_mode": result["embedding_mode"],
        "semantic_fidelity": result["semantic_fidelity"],
        "degraded_rows": result["degraded_rows"],
    }


def rate_satisfaction(
    texts: Sequence[str],
    reference_set_id: str = "mean",
    temperature: float = 1.0,
    epsilon: float = 0.0,
) -> Dict:
    """一步到位：文本 → PMF → 满意度摘要。"""
    return summarize(rate_responses(texts, reference_set_id, temperature, epsilon))
