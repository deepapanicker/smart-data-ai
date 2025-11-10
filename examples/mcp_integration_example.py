"""
MCP Integration Example

This example demonstrates Model Context Protocol integration.
"""

import sys
import os
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mcp_clients.mcp_client import MCPClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main example function"""
    print("=" * 60)
    print("Smart Data AI - MCP Integration Example")
    print("=" * 60)
    print()
    
    # Initialize MCP client
    print("1. Initializing MCP client...")
    server_url = os.getenv('MCP_SERVER_URL', 'http://localhost:8000')
    client = MCPClient(server_url=server_url)
    print(f"   ✅ Connected to MCP server at {server_url}")
    print()
    
    # Get context
    print("2. Getting context from MCP server...")
    try:
        context = client.get_context(
            query="customer data analysis",
            context_type="data",
            limit=5
        )
        print(f"   ✅ Retrieved context: {context}")
    except Exception as e:
        print(f"   ⚠️  Could not get context: {str(e)}")
        print("   Make sure MCP server is running")
    print()
    
    # Query with context
    print("3. Querying with context...")
    try:
        context = {"data": "Sample customer data with 1000 records"}
        answer = client.query_with_context(
            context=context,
            question="What are the key trends in this data?"
        )
        print(f"   Answer: {answer}")
    except Exception as e:
        print(f"   ⚠️  Could not query: {str(e)}")
    print()
    
    print("=" * 60)
    print("✅ Example completed!")
    print("=" * 60)
    print()
    print("Note: This example requires an MCP server to be running.")
    print("See src/mcp_clients/mcp_server.py for server implementation.")


if __name__ == '__main__':
    main()

