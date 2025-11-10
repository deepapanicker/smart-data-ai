"""
RAG (Retrieval Augmented Generation) Example

This example demonstrates RAG implementation for document Q&A.
"""

import sys
import os
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_integration.openai_client import OpenAIClient
from src.utils.vector_store import VectorStore
from src.utils.rag_engine import RAGEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main example function"""
    print("=" * 60)
    print("Smart Data AI - RAG Example")
    print("=" * 60)
    print()
    
    # Initialize components
    print("1. Initializing components...")
    try:
        llm_client = OpenAIClient(api_key=os.getenv('OPENAI_API_KEY'))
        vector_store = VectorStore(provider="chroma")
        rag_engine = RAGEngine(llm_client, vector_store)
        print("   ✅ Components initialized")
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        print("   Please set OPENAI_API_KEY environment variable")
        return
    print()
    
    # Add documents
    print("2. Adding documents to RAG system...")
    documents = [
        "Data engineering is the process of designing and building systems for collecting, storing, and analyzing data.",
        "ETL stands for Extract, Transform, Load - a process for moving data from source systems to data warehouses.",
        "Apache Airflow is an open-source platform for programmatically authoring, scheduling, and monitoring workflows.",
        "dbt (data build tool) is a command-line tool that enables data analysts and engineers to transform data in their warehouses.",
        "Machine learning models require clean, well-structured data for training and inference."
    ]
    
    rag_engine.add_documents(documents)
    print(f"   ✅ Added {len(documents)} documents")
    print()
    
    # Query RAG system
    print("3. Querying RAG system...")
    questions = [
        "What is data engineering?",
        "What does ETL stand for?",
        "What is Apache Airflow used for?"
    ]
    
    for question in questions:
        print(f"   Question: {question}")
        answer = rag_engine.query(question, top_k=3)
        print(f"   Answer: {answer}")
        print()
    
    print("=" * 60)
    print("✅ Example completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()

