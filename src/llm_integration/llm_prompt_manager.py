"""
LLM Prompt Manager
Manages and optimizes prompts for LLM interactions
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PromptTemplate:
    """Prompt template structure"""
    name: str
    template: str
    variables: List[str]
    description: str


class LLMPromptManager:
    """Manage and optimize LLM prompts"""
    
    def __init__(self):
        """Initialize prompt manager"""
        self.templates: Dict[str, PromptTemplate] = {}
        self._load_default_templates()
    
    def _load_default_templates(self):
        """Load default prompt templates"""
        # Data analysis template
        self.register_template(
            name="data_analysis",
            template="""
            Analyze the following data and provide insights:
            
            Data Summary:
            {data_summary}
            
            Please provide:
            1. Key findings
            2. Patterns and trends
            3. Anomalies or outliers
            4. Recommendations
            """,
            variables=["data_summary"],
            description="Template for data analysis"
        )
        
        # Question answering template
        self.register_template(
            name="qa",
            template="""
            Context:
            {context}
            
            Question: {question}
            
            Answer:
            """,
            variables=["context", "question"],
            description="Template for question answering"
        )
        
        # Code generation template
        self.register_template(
            name="code_generation",
            template="""
            Generate {language} code to {task}.
            
            Requirements:
            {requirements}
            
            Constraints:
            {constraints}
            """,
            variables=["language", "task", "requirements", "constraints"],
            description="Template for code generation"
        )
    
    def register_template(
        self,
        name: str,
        template: str,
        variables: List[str],
        description: str = ""
    ):
        """
        Register a new prompt template
        
        Args:
            name: Template name
            template: Template string with {variable} placeholders
            variables: List of variable names
            description: Template description
        """
        self.templates[name] = PromptTemplate(
            name=name,
            template=template,
            variables=variables,
            description=description
        )
        logger.info(f"Registered template: {name}")
    
    def get_prompt(
        self,
        template_name: str,
        **kwargs
    ) -> str:
        """
        Get formatted prompt from template
        
        Args:
            template_name: Name of template
            **kwargs: Variable values
            
        Returns:
            Formatted prompt
        """
        if template_name not in self.templates:
            raise ValueError(f"Template '{template_name}' not found")
        
        template = self.templates[template_name]
        
        # Check all variables are provided
        missing = set(template.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing variables: {missing}")
        
        return template.template.format(**kwargs)
    
    def list_templates(self) -> List[str]:
        """List all available templates"""
        return list(self.templates.keys())
    
    def get_template_info(self, name: str) -> Dict[str, Any]:
        """Get template information"""
        if name not in self.templates:
            raise ValueError(f"Template '{name}' not found")
        
        template = self.templates[name]
        return {
            'name': template.name,
            'description': template.description,
            'variables': template.variables
        }

