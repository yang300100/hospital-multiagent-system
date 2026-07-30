#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
医学知识库 RAG 模块
使用 TF-IDF + cosine similarity 实现轻量级向量检索
"""

import logging
import os
from typing import Dict, List, Any, Optional
from pathlib import Path

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    TfidfVectorizer = None
    cosine_similarity = None
    np = None

logger = logging.getLogger("Hospital-MultiAgent-System")


class KnowledgeBase:
    """轻量级医学知识库"""

    def __init__(self, knowledge_dir: str = "data/knowledge_base"):
        self.knowledge_dir = Path(knowledge_dir)
        self.documents: List[Dict[str, Any]] = []
        self.vectorizer = None
        self.doc_vectors = None
        self._loaded = False

        if HAS_SKLEARN:
            self._load_documents()
        else:
            logger.warning("scikit-learn 未安装，知识库 RAG 功能不可用。请运行: pip install scikit-learn")

    def _load_documents(self):
        """加载知识文档"""
        if not self.knowledge_dir.exists():
            logger.warning(f"知识库目录不存在: {self.knowledge_dir}")
            return

        for file_path in self.knowledge_dir.glob("*.md"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.documents.append({
                    "id": file_path.stem,
                    "title": file_path.stem,
                    "content": content,
                    "source": str(file_path)
                })
            except Exception as e:
                logger.error(f"加载知识文档失败 {file_path}: {e}")

        if self.documents:
            self._build_index()
            logger.info(f"知识库加载完成: {len(self.documents)} 篇文档")
        else:
            logger.warning("知识库中没有文档")

    def _build_index(self):
        """构建 TF-IDF 索引"""
        if not HAS_SKLEARN or not self.documents:
            return
        try:
            self.vectorizer = TfidfVectorizer(
                tokenizer=self._simple_tokenize,
                token_pattern=None,
                stop_words=None,
                max_features=5000
            )
            texts = [doc["content"] for doc in self.documents]
            self.doc_vectors = self.vectorizer.fit_transform(texts)
            self._loaded = True
        except Exception as e:
            logger.error(f"构建知识库索引失败: {e}")

    def _simple_tokenize(self, text: str) -> List[str]:
        """简单的中文分词（按字符+2-gram）"""
        chars = list(text.strip())
        tokens = chars[:]
        for i in range(len(chars) - 1):
            tokens.append(chars[i] + chars[i+1])
        return tokens

    def query(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """检索相关知识"""
        if not self._loaded or not HAS_SKLEARN:
            return []
        try:
            query_vec = self.vectorizer.transform([query_text])
            similarities = cosine_similarity(query_vec, self.doc_vectors).flatten()
            top_indices = similarities.argsort()[::-1][:top_k]
            results = []
            for idx in top_indices:
                if similarities[idx] > 0.05:  # 最小相似度阈值
                    doc = self.documents[idx]
                    # 提取相关片段（简单实现：取前300字）
                    snippet = doc["content"][:300] + "..." if len(doc["content"]) > 300 else doc["content"]
                    results.append({
                        "id": doc["id"],
                        "title": doc["title"],
                        "snippet": snippet,
                        "similarity": float(similarities[idx]),
                        "source": doc["source"]
                    })
            return results
        except Exception as e:
            logger.error(f"知识库查询失败: {e}")
            return []

    def get_context_for_diagnosis(self, symptoms: List[str]) -> str:
        """为诊断获取知识库上下文"""
        if not symptoms:
            return ""
        query_text = " ".join(symptoms)
        results = self.query(query_text, top_k=2)
        if not results:
            return ""
        contexts = []
        for r in results:
            contexts.append(f"【{r['title']}】(相似度: {r['similarity']:.2f})\n{r['snippet']}")
        return "\n\n".join(contexts)
