"""
Anthropic Client
Integration with Anthropic Claude API
"""

import logging
import os
from typing import Dict, List, Any, Optional
from anthropic import Anthropic

logger = logging.getLogger(__name__)


class AnthropicClient:
    """Anthropic Claude API client"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-opus-20240229",
        temperature: float = 0.7
    ):
        """
        Initialize Anthropic client
        
        Args:
            api_key: Anthropic API key (or use ANTHROPIC_API_KEY env var)
            model: Model to use
            temperature: Sampling temperature
        """
        self.api_key = api_key or os.getenv('ANTHROPIC_API_KEY')
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
        
        self.client = Anthropic(api_key=self.api_key)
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
        Generate text using Claude
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            Generated text
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=self.temperature,
                system=system_prompt or "You are a helpful assistant.",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                **kwargs
            )
            
            return response.content[0].text
            
        except Exception as e:
            logger.error(f"Anthropic API error: {str(e)}")
            raise
    
    def analyze_data(
        self,
        data_summary: Dict[str, Any],
        question: Optional[str] = None
    ) -> str:
        """
        Analyze data using Claude
        
        Args:
            data_summary: Data analysis summary
            question: Optional specific question
            
        Returns:
            Analysis results
        """
        prompt = f"""
        Analyze this data summary:
        
        {data_summary}
        
        {f'Answer this question: {question}' if question else 'Provide key insights and recommendations.'}
        """
        
        system_prompt = "You are an expert data analyst. Provide clear, actionable insights."
        
        return self.generate(prompt, system_prompt=system_prompt)

