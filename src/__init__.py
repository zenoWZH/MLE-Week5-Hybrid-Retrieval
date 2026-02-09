"""
Week 5: Hybrid Retrieval

This package provides hybrid retrieval combining dense and sparse search.
"""

from .bm25_retriever import BM25Retriever
from .fts_retriever import FTSRetriever
from .rank_fusion import RankFusion
from .hybrid_retriever import HybridRetriever

__version__ = "1.0.0"
__all__ = [
    'BM25Retriever',
    'FTSRetriever',
    'RankFusion',
    'HybridRetriever'
]
