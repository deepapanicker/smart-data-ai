"""
OpenAI Client
Integration with OpenAI API
"""

import logging
import os
from typing import Dict, List, Any, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)


class OpenAIClient:
    """OpenAI API client"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        temperature: float = 0.7
    ):
        """
        Initialize OpenAI client
        
        Args:
            api_key: OpenAI API key (or use OPENAI_API_KEY env var)
            model: Model to use (gpt-4, gpt-3.5-turbo, etc.)
            temperature: Sampling temperature
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.temperature = temperature
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1000,
        **kwargs
    ) -> str:
        """
        Generate text using OpenAI
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            Generated text
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI API error: {str(e)}")
            raise
    
    def generate_insights(
        self,
        data_summary: Dict[str, Any],
        context: Optional[str] = None
    ) -> str:
        """
        Generate insights from data summary
        
        Args:
            data_summary: Data analysis summary
            context: Additional context
            
        Returns:
            AI-generated insights
        """
        prompt = f"""
        Analyze the following data summary and provide key insights:
        
        {data_summary}
        
        {f'Context: {context}' if context else ''}
        
        Provide 3-5 key insights in a clear, actionable format.
        """
        
        system_prompt = "You are a data analyst expert. Provide clear, actionable insights from data."
        
        return self.generate(prompt, system_prompt=system_prompt)
    
    def answer_question(
        self,
        question: str,
        context: Optional[str] = None
    ) -> str:
        """
        Answer a question with optional context
        
        Args:
            question: Question to answer
            context: Contextual information
            
        Returns:
            Answer
        """
        prompt = question
        if context:
            prompt = f"Context: {context}\n\nQuestion: {question}"
        
        return self.generate(prompt)
    
    def generate_embeddings(
        self,
        text: str,
        model: str = "text-embedding-3-small"
    ) -> List[float]:
        """
        Generate embeddings for text
        
        Args:
            text: Text to embed
            model: Embedding model
            
        Returns:
            Embedding vector
        """
        try:
            response = self.client.embeddings.create(
                model=model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding generation error: {str(e)}")
            raise

