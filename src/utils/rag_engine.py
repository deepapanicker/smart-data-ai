"""
RAG Engine
Retrieval Augmented Generation implementation
"""

import logging
from typing import List, Dict, Any, Optional
from ..llm_integration.openai_client import OpenAIClient
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGEngine:
    """Retrieval Augmented Generation engine"""
    
    def __init__(
        self,
        llm_client: OpenAIClient,
        vector_store: VectorStore
    ):
        """
        Initialize RAG engine
        
        Args:
            llm_client: LLM client for generation
            vector_store: Vector store for retrieval
        """
        self.llm_client = llm_client
        self.vector_store = vector_store
    
    def add_documents(
        self,
        documents: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Add documents to RAG system
        
        Args:
            documents: List of document texts
            metadata: Optional metadata for each document
        """
        # Generate embeddings
        embeddings = []
        for doc in documents:
            embedding = self.llm_client.generate_embeddings(doc)
            embeddings.append(embedding)
        
        # Generate IDs
        ids = [f"doc_{i}" for i in range(len(documents))]
        
        # Add to vector store
        self.vector_store.add_embeddings(
            ids=ids,
            embeddings=embeddings,
            metadata=metadata or [{'text': doc} for doc in documents]
        )
        
        logger.info(f"Added {len(documents)} documents to RAG system")
    
    def query(
        self,
        question: str,
        top_k: int = 5
    ) -> str:
        """
        Query RAG system
        
        Args:
            question: Question to answer
            top_k: Number of documents to retrieve
            
        Returns:
            Answer with context
        """
        # Generate query embedding
        query_embedding = self.llm_client.generate_embeddings(question)
        
        # Retrieve relevant documents
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        # Build context from retrieved documents
        context = "\n\n".join([
            result['metadata'].get('text', '')
            for result in results
        ])
        
        # Generate answer with context
        prompt = f"""
        Context:
        {context}
        
        Question: {question}
        
        Answer the question based on the context provided. If the context doesn't contain enough information, say so.
        """
        
        answer = self.llm_client.generate(prompt)
        return answer
    
    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get relevant documents without generating answer
        
        Args:
            query: Query string
            top_k: Number of documents
            
        Returns:
            List of relevant documents
        """
        query_embedding = self.llm_client.generate_embeddings(query)
        return self.vector_store.search(query_embedding, top_k=top_k)

