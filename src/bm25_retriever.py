"""
BM25 Retriever Module

Sparse retrieval using BM25 algorithm.
"""

from rank_bm25 import BM25Okapi
from typing import List, Dict
import numpy as np


class BM25Retriever:
    """BM25 sparse retrieval."""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever.
        
        Args:
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.documents = []
    
    def index_documents(self, documents: List[Dict]) -> None:
        """
        Index documents for BM25 search.
        
        Args:
            documents: List of document dictionaries with 'text' field
        """
        self.documents = documents
        tokenized_corpus = [doc['text'].lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search documents using BM25.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of results with scores
        """
        if self.bm25 is None:
            raise ValueError("No documents indexed")
        
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            result = self.documents[idx].copy()
            result['bm25_score'] = float(scores[idx])
            result['rank'] = len(results)
            results.append(result)
        
        return results
    
    def get_scores(self, query: str) -> np.ndarray:
        """
        Get BM25 scores for all documents.
        
        Args:
            query: Search query
            
        Returns:
            Array of scores
        """
        if self.bm25 is None:
            raise ValueError("No documents indexed")
        
        tokenized_query = query.lower().split()
        return self.bm25.get_scores(tokenized_query)
