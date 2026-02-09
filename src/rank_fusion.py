"""
Rank Fusion Module

Combines rankings from multiple retrieval methods.
"""

from typing import List, Dict
import numpy as np


class RankFusion:
    """Rank fusion algorithms for hybrid retrieval."""
    
    @staticmethod
    def reciprocal_rank_fusion(
        results_list: List[List[Dict]],
        k: int = 60
    ) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF).
        
        Args:
            results_list: List of result lists from different retrievers
            k: Constant for RRF formula (default: 60)
            
        Returns:
            Fused and re-ranked results
        """
        # Collect all unique documents
        doc_scores = {}
        
        for results in results_list:
            for rank, doc in enumerate(results):
                doc_id = doc.get('chunk_id', id(doc))
                
                # RRF score: 1 / (k + rank)
                score = 1.0 / (k + rank)
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'doc': doc,
                        'rrf_score': 0.0
                    }
                
                doc_scores[doc_id]['rrf_score'] += score
        
        # Sort by RRF score
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x['rrf_score'],
            reverse=True
        )
        
        # Return documents with scores
        results = []
        for item in sorted_docs:
            doc = item['doc'].copy()
            doc['rrf_score'] = item['rrf_score']
            results.append(doc)
        
        return results
    
    @staticmethod
    def weighted_fusion(
        results_list: List[List[Dict]],
        weights: List[float],
        score_keys: List[str]
    ) -> List[Dict]:
        """
        Weighted score fusion.
        
        Args:
            results_list: List of result lists
            weights: Weight for each retriever
            score_keys: Score field names for each retriever
            
        Returns:
            Fused and re-ranked results
        """
        if len(results_list) != len(weights) or len(results_list) != len(score_keys):
            raise ValueError("results_list, weights, and score_keys must have same length")
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        # Collect documents
        doc_scores = {}
        
        for results, weight, score_key in zip(results_list, weights, score_keys):
            for doc in results:
                doc_id = doc.get('chunk_id', id(doc))
                score = doc.get(score_key, 0.0)
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'doc': doc,
                        'weighted_score': 0.0
                    }
                
                doc_scores[doc_id]['weighted_score'] += weight * score
        
        # Sort by weighted score
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x['weighted_score'],
            reverse=True
        )
        
        results = []
        for item in sorted_docs:
            doc = item['doc'].copy()
            doc['weighted_score'] = item['weighted_score']
            results.append(doc)
        
        return results
    
    @staticmethod
    def normalize_scores(scores: np.ndarray) -> np.ndarray:
        """
        Min-max normalization.
        
        Args:
            scores: Array of scores
            
        Returns:
            Normalized scores
        """
        if len(scores) == 0:
            return scores
        
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score == min_score:
            return np.ones_like(scores)
        
        return (scores - min_score) / (max_score - min_score)
