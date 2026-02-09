"""
Hybrid Retriever Module

Combines dense and sparse retrieval methods.
"""

from typing import List, Dict, Optional
import sys
sys.path.append('../../Week4_Homework/src')

from .bm25_retriever import BM25Retriever
from .fts_retriever import FTSRetriever
from .rank_fusion import RankFusion

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
except ImportError:
    pass


class HybridRetriever:
    """Hybrid retrieval combining dense and sparse methods."""
    
    def __init__(
        self,
        dense_index_path: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        use_fts: bool = False
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_index_path: Path to FAISS index
            embedding_model: Sentence transformer model
            bm25_k1: BM25 k1 parameter
            bm25_b: BM25 b parameter
            use_fts: Whether to use FTS5 instead of BM25
        """
        # Dense retriever
        self.embedder = SentenceTransformer(embedding_model)
        self.dense_index = None
        if dense_index_path:
            self.dense_index = faiss.read_index(dense_index_path)
        
        # Sparse retriever
        if use_fts:
            self.sparse_retriever = FTSRetriever()
        else:
            self.sparse_retriever = BM25Retriever(k1=bm25_k1, b=bm25_b)
        
        self.documents = []
        self.use_fts = use_fts
    
    def index_documents(self, documents: List[Dict], dense_embeddings: Optional[np.ndarray] = None) -> None:
        """
        Index documents for hybrid search.
        
        Args:
            documents: List of documents
            dense_embeddings: Pre-computed embeddings (optional)
        """
        self.documents = documents
        
        # Index for sparse retrieval
        self.sparse_retriever.index_documents(documents)
        
        # Index for dense retrieval
        if dense_embeddings is not None:
            if self.dense_index is None:
                dimension = dense_embeddings.shape[1]
                self.dense_index = faiss.IndexFlatL2(dimension)
            self.dense_index.add(dense_embeddings.astype('float32'))
    
    def dense_search(self, query: str, k: int = 10) -> List[Dict]:
        """
        Dense vector search.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of results
        """
        if self.dense_index is None:
            return []
        
        query_embedding = self.embedder.encode([query]).astype('float32')
        distances, indices = self.dense_index.search(query_embedding, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result['dense_score'] = 1.0 / (1.0 + float(dist))
                results.append(result)
        
        return results
    
    def sparse_search(self, query: str, k: int = 10) -> List[Dict]:
        """
        Sparse search (BM25 or FTS5).
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of results
        """
        return self.sparse_retriever.search(query, k=k)
    
    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        fusion_method: str = "rrf"
    ) -> List[Dict]:
        """
        Hybrid search combining dense and sparse.
        
        Args:
            query: Search query
            k: Final number of results
            dense_weight: Weight for dense retrieval
            sparse_weight: Weight for sparse retrieval
            fusion_method: Fusion method ('rrf' or 'weighted')
            
        Returns:
            Fused results
        """
        # Get results from both methods
        k_retrieve = k * 2  # Retrieve more for fusion
        dense_results = self.dense_search(query, k=k_retrieve)
        sparse_results = self.sparse_search(query, k=k_retrieve)
        
        # Fuse rankings
        if fusion_method == "rrf":
            fused = RankFusion.reciprocal_rank_fusion([dense_results, sparse_results])
        elif fusion_method == "weighted":
            weights = [dense_weight, sparse_weight]
            score_keys = ['dense_score', 'bm25_score' if not self.use_fts else 'fts_score']
            fused = RankFusion.weighted_fusion(
                [dense_results, sparse_results],
                weights,
                score_keys
            )
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        return fused[:k]
    
    def search(self, query: str, k: int = 5, method: str = "hybrid", **kwargs) -> List[Dict]:
        """
        Search with specified method.
        
        Args:
            query: Search query
            k: Number of results
            method: 'dense', 'sparse', or 'hybrid'
            **kwargs: Additional arguments for hybrid search
            
        Returns:
            Search results
        """
        if method == "dense":
            return self.dense_search(query, k=k)
        elif method == "sparse":
            return self.sparse_search(query, k=k)
        elif method == "hybrid":
            return self.hybrid_search(query, k=k, **kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")
