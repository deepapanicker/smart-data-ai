"""
MCP Client
Model Context Protocol client implementation
"""

import logging
import httpx
from typing import Dict, List, Any, Optional
import json

logger = logging.getLogger(__name__)


class MCPClient:
    """Model Context Protocol client"""
    
    def __init__(
        self,
        server_url: str,
        api_key: Optional[str] = None,
        timeout: int = 30
    ):
        """
        Initialize MCP client
        
        Args:
            server_url: MCP server URL
            api_key: Optional API key
            timeout: Request timeout
        """
        self.server_url = server_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.client = httpx.Client(
            base_url=self.server_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {}
        )
    
    def get_context(
        self,
        query: str,
        context_type: str = "data",
        limit: int = 10
    ) -> Dict[str, Any]:
        """
        Get context from MCP server
        
        Args:
            query: Query string
            context_type: Type of context (data, schema, metadata)
            limit: Maximum results
            
        Returns:
            Context information
        """
        try:
            response = self.client.post(
                "/mcp/context",
                json={
                    "query": query,
                    "context_type": context_type,
                    "limit": limit
                }
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"MCP context error: {str(e)}")
            raise
    
    def query_with_context(
        self,
        context: Dict[str, Any],
        question: str,
        model: Optional[str] = None
    ) -> str:
        """
        Query with context from MCP
        
        Args:
            context: Context from get_context()
            question: Question to answer
            model: Optional model override
            
        Returns:
            Answer
        """
        try:
            response = self.client.post(
                "/mcp/query",
                json={
                    "context": context,
                    "question": question,
                    "model": model
                }
            )
            response.raise_for_status()
            result = response.json()
            return result.get("answer", "")
        except Exception as e:
            logger.error(f"MCP query error: {str(e)}")
            raise
    
    def get_schema(
        self,
        resource: str
    ) -> Dict[str, Any]:
        """
        Get schema information from MCP server
        
        Args:
            resource: Resource identifier
            
        Returns:
            Schema information
        """
        try:
            response = self.client.get(f"/mcp/schema/{resource}")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"MCP schema error: {str(e)}")
            raise
    
    def execute_tool(
        self,
        tool_name: str,
        parameters: Dict[str, Any]
    ) -> Any:
        """
        Execute a tool via MCP
        
        Args:
            tool_name: Name of tool
            parameters: Tool parameters
            
        Returns:
            Tool execution result
        """
        try:
            response = self.client.post(
                "/mcp/tools/execute",
                json={
                    "tool": tool_name,
                    "parameters": parameters
                }
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"MCP tool execution error: {str(e)}")
            raise
    
    def close(self):
        """Close client connection"""
        self.client.close()

