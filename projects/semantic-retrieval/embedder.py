#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可插拔文本嵌入接口（雪乃陪学系统 · 语义检索升级原型）

设计思路参考 Sentence-Transformers 的用法（encode 文本 -> 向量 -> 余弦相似度）：
  https://github.com/huggingface/sentence-transformers （Apache-2.0）
本文件为独立实现，未复制其代码；只是借鉴「嵌入模型可替换」的接口思想。

两种后端，同一接口 encode(texts) -> list[list[float]]（已 L2 归一化）：
  1. SentenceTransformerEmbedder：装了 sentence-transformers 时启用，
     默认小模型 paraphrase-multilingual-MiniLM-L12-v2（多语言、CPU 可跑）。
     首次运行会下载模型（约 470MB），弱电脑/无网时不建议。
  2. CharNGramEmbedder：纯标准库降级后端。字符 n-gram 哈希向量 + IDF 加权，
     零依赖、零下载，保证任何环境都能跑通演示与评测。
     注意：它本质仍是字面匹配的向量化，不是真语义模型；
     真语义效果（同义改写也能命中）要装后端 1 才能体现。

用法：
  embedder = get_embedder()            # auto：有 ST 用 ST，没有自动降级
  embedder = get_embedder("ngram")     # 强制降级后端
  embedder = get_embedder("st")        # 强制 ST（没装会抛错并提示安装）
  embedder.fit(corpus_texts)           # ngram 后端用语料估 IDF；ST 后端无操作
  vecs = embedder.encode(["问题1", "问题2"])
"""
import hashlib
import math
import re
from collections import Counter

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def _l2_normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class CharNGramEmbedder:
    """标准库降级后端：字符 n-gram 哈希向量（类似 hashing vectorizer）。

    特征：汉字单字 + 汉字二/三元组 + 英文/数字词；TF 用 1+log，IDF 由 fit 估计。
    哈希到固定维度，维度碰撞用符号哈希抵消一部分噪声。
    """

    name = "char-ngram（标准库降级）"

    def __init__(self, dim=4096):  # 维度大些减少哈希碰撞，内存仍可忽略
        self.dim = dim
        self.idf = {}
        self.default_idf = 1.0

    @staticmethod
    def _features(text):
        text = text.lower()
        feats = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
        han = re.findall(r"[一-鿿]", text)
        feats += han
        feats += [a + b for a, b in zip(han, han[1:])]
        feats += [a + b + c for a, b, c in zip(han, han[1:], han[2:])]
        return feats

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(self._features(t)))
        n = len(texts)
        self.idf = {f: math.log((n + 1) / (c + 1)) + 1.0 for f, c in df.items()}
        # 未见特征（问题里有、语料里没有）给中位 IDF，避免权重过大/过小
        vals = sorted(self.idf.values())
        self.default_idf = vals[len(vals) // 2] if vals else 1.0
        return self

    def _hash(self, feat):
        h = hashlib.md5(feat.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if h[4] % 2 == 0 else -1.0
        return idx, sign

    def encode(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat, cnt in Counter(self._features(text)).items():
                idx, sign = self._hash(feat)
                weight = (1 + math.log(cnt)) * self.idf.get(feat, self.default_idf)
                vec[idx] += sign * weight
            out.append(_l2_normalize(vec))
        return out


class SentenceTransformerEmbedder:
    """真语义后端：sentence-transformers 小模型（可选安装，见 README）。"""

    def __init__(self, model_name=DEFAULT_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError(
                "未安装 sentence-transformers。可选安装：pip install sentence-transformers"
                "（会连带安装 torch，体积较大）；不装也能用标准库降级后端。"
            ) from e
        self.name = f"sentence-transformers:{model_name}"
        self._model = SentenceTransformer(model_name)

    def fit(self, texts):
        return self  # 预训练模型不需要在语料上拟合

    def encode(self, texts):
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


def get_embedder(kind="auto", model_name=DEFAULT_MODEL):
    """kind: auto（有 ST 用 ST，否则降级）/ st（强制 ST）/ ngram（强制降级）。"""
    if kind == "ngram":
        return CharNGramEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder(model_name)
    if kind == "auto":
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception:
            return CharNGramEmbedder()
    raise ValueError(f"未知后端：{kind}（可选 auto/st/ngram）")


def cosine(a, b):
    """两个已归一化向量的余弦相似度 = 点积。"""
    return sum(x * y for x, y in zip(a, b))
