"""
Vector Store
Vector database integration for embeddings
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """Vector store for embeddings"""
    
    def __init__(
        self,
        provider: str = "chroma",
        **kwargs
    ):
        """
        Initialize vector store
        
        Args:
            provider: Vector store provider (chroma, pinecone, faiss)
            **kwargs: Provider-specific configuration
        """
        self.provider = provider
        self.store = None
        self._initialize_store(**kwargs)
    
    def _initialize_store(self, **kwargs):
        """Initialize the vector store"""
        if self.provider == "chroma":
            try:
                import chromadb
                persist_dir = kwargs.get('persist_dir', './chroma_db')
                self.client = chromadb.PersistentClient(path=persist_dir)
                self.collection = self.client.get_or_create_collection(
                    name=kwargs.get('collection_name', 'smart_data_ai')
                )
            except ImportError:
                logger.warning("ChromaDB not installed, using in-memory store")
                self.store = {}
        elif self.provider == "pinecone":
            try:
                import pinecone
                api_key = kwargs.get('api_key')
                index_name = kwargs.get('index_name', 'smart-data-ai')
                pinecone.init(api_key=api_key, environment=kwargs.get('environment'))
                self.index = pinecone.Index(index_name)
            except ImportError:
                logger.warning("Pinecone not installed")
        else:
            # In-memory fallback
            self.store = {}
    
    def add_embeddings(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Add embeddings to store
        
        Args:
            ids: Document IDs
            embeddings: Embedding vectors
            metadata: Optional metadata
        """
        if self.provider == "chroma" and hasattr(self, 'collection'):
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadata or [{}] * len(ids)
            )
        elif self.provider == "pinecone" and hasattr(self, 'index'):
            vectors = [
                (id, embedding, meta or {})
                for id, embedding, meta in zip(ids, embeddings, metadata or [{}] * len(ids))
            ]
            self.index.upsert(vectors=vectors)
        else:
            # In-memory
            for id, embedding, meta in zip(ids, embeddings, metadata or [{}] * len(ids)):
                self.store[id] = {'embedding': embedding, 'metadata': meta}
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results
            
        Returns:
            List of similar items with scores
        """
        if self.provider == "chroma" and hasattr(self, 'collection'):
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            return [
                {
                    'id': id,
                    'score': score,
                    'metadata': meta
                }
                for id, score, meta in zip(
                    results['ids'][0],
                    results['distances'][0],
                    results['metadatas'][0]
                )
            ]
        elif self.provider == "pinecone" and hasattr(self, 'index'):
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            return [
                {
                    'id': match.id,
                    'score': match.score,
                    'metadata': match.metadata
                }
                for match in results.matches
            ]
        else:
            # Simple cosine similarity for in-memory
            results = []
            for id, data in self.store.items():
                score = self._cosine_similarity(query_embedding, data['embedding'])
                results.append({
                    'id': id,
                    'score': score,
                    'metadata': data['metadata']
                })
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

