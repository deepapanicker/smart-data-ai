"""
Unit tests for LLM clients
"""

import pytest
from unittest.mock import Mock, patch
from src.llm_integration.openai_client import OpenAIClient
from src.llm_integration.llm_prompt_manager import LLMPromptManager


class TestOpenAIClient:
    """Test cases for OpenAIClient"""
    
    @patch('src.llm_integration.openai_client.OpenAI')
    def test_generate(self, mock_openai):
        """Test text generation"""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        client = OpenAIClient(api_key="test-key")
        response = client.generate("Test prompt")
        
        assert response == "Test response"


class TestLLMPromptManager:
    """Test cases for LLMPromptManager"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.manager = LLMPromptManager()
    
    def test_register_template(self):
        """Test template registration"""
        self.manager.register_template(
            name="test",
            template="Hello {name}",
            variables=["name"],
            description="Test template"
        )
        
        assert "test" in self.manager.list_templates()
    
    def test_get_prompt(self):
        """Test prompt generation from template"""
        prompt = self.manager.get_prompt(
            template_name="qa",
            context="Test context",
            question="Test question"
        )
        
        assert "Test context" in prompt
        assert "Test question" in prompt


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

