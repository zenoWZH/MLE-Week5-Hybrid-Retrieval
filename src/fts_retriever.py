"""
FTS Retriever Module

Full-text search using SQLite FTS5.
"""

import sqlite3
from typing import List, Dict
from pathlib import Path


class FTSRetriever:
    """SQLite FTS5 full-text search retriever."""
    
    def __init__(self, db_path: str = "data/databases/fts_index.db"):
        """
        Initialize FTS retriever.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = None
        self.documents = []
    
    def create_index(self) -> None:
        """Create FTS5 virtual table."""
        self.conn = sqlite3.connect(str(self.db_path))
        cursor = self.conn.cursor()
        
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts 
            USING fts5(chunk_id, paper_id, text, tokenize='porter')
        """)
        
        self.conn.commit()
    
    def index_documents(self, documents: List[Dict]) -> None:
        """
        Index documents for FTS search.
        
        Args:
            documents: List of document dictionaries
        """
        self.documents = documents
        
        if self.conn is None:
            self.create_index()
        
        cursor = self.conn.cursor()
        
        # Clear existing data
        cursor.execute("DELETE FROM documents_fts")
        
        # Insert documents
        for doc in documents:
            cursor.execute(
                "INSERT INTO documents_fts (chunk_id, paper_id, text) VALUES (?, ?, ?)",
                (doc.get('chunk_id', ''), doc.get('paper_id', ''), doc['text'])
            )
        
        self.conn.commit()
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search documents using FTS5.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of results with scores
        """
        if self.conn is None:
            raise ValueError("No index created")
        
        cursor = self.conn.cursor()
        
        cursor.execute("""
            SELECT chunk_id, paper_id, text, rank
            FROM documents_fts
            WHERE documents_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """, (query, k))
        
        results = []
        for row in cursor.fetchall():
            chunk_id, paper_id, text, rank = row
            results.append({
                'chunk_id': chunk_id,
                'paper_id': paper_id,
                'text': text,
                'fts_rank': rank,
                'fts_score': -rank  # Convert rank to score (lower rank = better)
            })
        
        return results
    
    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()
    
    def __del__(self):
        """Cleanup on deletion."""
        self.close()
