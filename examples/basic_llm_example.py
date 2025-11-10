"""
Basic LLM Integration Example

This example demonstrates basic LLM usage with OpenAI.
"""

import sys
import os
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_integration.openai_client import OpenAIClient
from src.llm_integration.llm_prompt_manager import LLMPromptManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main example function"""
    print("=" * 60)
    print("Smart Data AI - Basic LLM Example")
    print("=" * 60)
    print()
    
    # Initialize OpenAI client
    print("1. Initializing OpenAI client...")
    try:
        client = OpenAIClient(
            api_key=os.getenv('OPENAI_API_KEY'),
            model="gpt-4"
        )
        print("   ✅ Client initialized")
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        print("   Please set OPENAI_API_KEY environment variable")
        return
    print()
    
    # Basic generation
    print("2. Generating text...")
    response = client.generate(
        prompt="Explain what data engineering is in 2 sentences.",
        system_prompt="You are a helpful data engineering expert."
    )
    print(f"   Response: {response}")
    print()
    
    # Using prompt manager
    print("3. Using prompt manager...")
    prompt_manager = LLMPromptManager()
    
    prompt = prompt_manager.get_prompt(
        template_name="qa",
        context="Data engineering involves building systems to process and analyze data.",
        question="What is data engineering?"
    )
    
    response = client.generate(prompt)
    print(f"   Response: {response}")
    print()
    
    # Generate embeddings
    print("4. Generating embeddings...")
    text = "This is a sample text for embedding generation."
    embedding = client.generate_embeddings(text)
    print(f"   ✅ Generated embedding with {len(embedding)} dimensions")
    print()
    
    print("=" * 60)
    print("✅ Example completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()

