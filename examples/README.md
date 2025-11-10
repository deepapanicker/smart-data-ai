# Smart Data AI Examples

This directory contains example scripts demonstrating various features of the Smart Data AI platform.

## Examples

### 1. `basic_llm_example.py`

Basic LLM integration example showing:
- OpenAI client initialization
- Text generation
- Prompt management
- Embedding generation

**Run:**
```bash
export OPENAI_API_KEY=your-api-key
python examples/basic_llm_example.py
```

### 2. `data_analysis_with_ai.py`

Data analysis with AI-powered insights:
- Data cleaning
- Statistical analysis
- AI-generated insights

**Run:**
```bash
export OPENAI_API_KEY=your-api-key
python examples/data_analysis_with_ai.py
```

### 3. `rag_example.py`

Retrieval Augmented Generation (RAG) example:
- Document embedding
- Vector search
- Context-aware Q&A

**Run:**
```bash
export OPENAI_API_KEY=your-api-key
python examples/rag_example.py
```

### 4. `mcp_integration_example.py`

Model Context Protocol (MCP) integration:
- MCP client usage
- Context retrieval
- Query with context

**Run:**
```bash
export MCP_SERVER_URL=http://localhost:8000
python examples/mcp_integration_example.py
```

## Prerequisites

1. **API Keys**: Set environment variables for API keys
   ```bash
   export OPENAI_API_KEY=your-key
   export ANTHROPIC_API_KEY=your-key  # Optional
   export PINECONE_API_KEY=your-key   # Optional
   ```

2. **Dependencies**: Install all requirements
   ```bash
   pip install -r requirements.txt
   ```

3. **MCP Server**: For MCP examples, start the server first
   ```bash
   python -m src.mcp_clients.mcp_server
   ```

## Customization

All examples can be customized:
- Change models (GPT-4, Claude, etc.)
- Adjust parameters (temperature, max_tokens)
- Use different vector stores
- Modify prompts and templates

